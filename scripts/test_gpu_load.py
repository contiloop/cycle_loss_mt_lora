"""
Quick GPU load test - load model and run training batch with actual config settings

Usage:
    python scripts/test_gpu_load.py
    python scripts/test_gpu_load.py --data path/to/parallel_data.json
"""

import argparse
import json
import os
import random
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cyclellm.config import Config
from cyclellm.models import load_model
from cyclellm.generation.prompts import build_translation_prompt
from cyclellm.training import create_optimizer


# Default test data path
DEFAULT_DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "cyclellm", "parallel_dataset_FINAL_580_COMPLETE.json"
)


def load_test_data(data_path, num_samples):
    """Load test data from JSON file"""
    if os.path.exists(data_path):
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # Shuffle and take samples
        random.shuffle(data)
        return data[:num_samples]
    else:
        print(f"Warning: Data file not found at {data_path}")
        print("Using fallback test data...")
        return None


def main():
    parser = argparse.ArgumentParser(description="GPU load test with actual config settings")
    parser.add_argument("--data", "-d", type=str, default=DEFAULT_DATA_PATH,
                        help="Path to parallel data JSON file")
    args = parser.parse_args()

    print("=" * 60)
    print("GPU LOAD TEST (Using Actual Config Settings)")
    print("=" * 60)

    config = Config()

    print(f"\n📋 Config Summary:")
    print(f"   Model: {config.model_name}")
    print(f"   Chat template: {config.chat_template}")
    print(f"   train_batch_size: {config.train_batch_size}")
    print(f"   gradient_accumulation_steps: {config.gradient_accumulation_steps}")
    print(f"   Effective batch size: {config.train_batch_size * config.gradient_accumulation_steps}")

    # Load model
    print("\n[1/4] Loading model...")
    model, tokenizer = load_model(config)

    # Load test data from JSON
    print(f"\n[2/4] Loading {config.train_batch_size} samples from data...")
    test_data = load_test_data(args.data, config.train_batch_size)

    if test_data is None:
        # Fallback data
        test_data = [
            {"source": "Hello world", "target": "안녕하세요", "direction": "en->ko"},
            {"source": "안녕하세요", "target": "Hello", "direction": "ko->en"},
        ]
        # Repeat to match batch size
        while len(test_data) < config.train_batch_size:
            test_data = test_data + test_data
        test_data = test_data[:config.train_batch_size]

    print(f"   Loaded {len(test_data)} samples from {args.data}")

    # Build prompts using actual data
    batch_data = []
    for item in test_data:
        source = item['source']
        target = item['target']
        direction = item['direction']

        prompt = build_translation_prompt(source, direction, tokenizer, use_tags=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False)

        input_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]
        labels = ([-100] * len(prompt_ids)) + target_ids + [tokenizer.eos_token_id]

        batch_data.append({
            'input_ids': input_ids,
            'labels': labels,
            'len': len(input_ids),
        })

    print(f"   Generated {len(batch_data)} samples")
    print(f"   Sequence lengths: min={min(x['len'] for x in batch_data)}, max={max(x['len'] for x in batch_data)}")

    # Test single forward/backward
    print("\n[3/4] Testing single sample forward/backward...")
    model.train()

    single = batch_data[0]
    single_input = torch.tensor([single['input_ids']], dtype=torch.long, device=model.device)
    single_labels = torch.tensor([single['labels']], dtype=torch.long, device=model.device)
    single_mask = torch.ones_like(single_input)

    outputs = model(input_ids=single_input, attention_mask=single_mask, labels=single_labels)
    print(f"   Single sample loss: {outputs.loss.item():.4f}")
    outputs.loss.backward()
    print("   Single backward: OK")
    model.zero_grad(set_to_none=True)

    if torch.cuda.is_available():
        print(f"   GPU after single: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # Test full batch (matching train_batch_size)
    print(f"\n[4/4] Testing full batch (train_batch_size={config.train_batch_size})...")
    optimizer = create_optimizer(model, config)

    # Pad batch
    max_len = max(x['len'] for x in batch_data)
    pad_id = tokenizer.pad_token_id
    batch_size = len(batch_data)

    input_ids_t = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=model.device)
    labels_t = torch.full((batch_size, max_len), -100, dtype=torch.long, device=model.device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=model.device)

    for i, item in enumerate(batch_data):
        seq_len = item['len']
        input_ids_t[i, :seq_len] = torch.tensor(item['input_ids'], dtype=torch.long)
        labels_t[i, :seq_len] = torch.tensor(item['labels'], dtype=torch.long)
        attention_mask[i, :seq_len] = 1

    print(f"   Batch shape: {input_ids_t.shape}")

    # Forward
    outputs = model(input_ids=input_ids_t, attention_mask=attention_mask, labels=labels_t)
    print(f"   Batch loss: {outputs.loss.item():.4f}")

    # Backward
    outputs.loss.backward()
    print("   Batch backward: OK")

    # Optimizer step
    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print("   Optimizer step: OK")

    # Final GPU stats
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("=" * 60)

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n📊 GPU Memory:")
        print(f"   Allocated: {allocated:.2f} GB")
        print(f"   Reserved:  {reserved:.2f} GB")
        print(f"   Total:     {total:.2f} GB")
        print(f"   Usage:     {100 * reserved / total:.1f}%")


if __name__ == "__main__":
    main()
