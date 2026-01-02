"""
Evaluate all checkpoints using COMET (Unbabel) metrics with WMT24 benchmark

Usage:
    python scripts/eval_checkpoints.py --checkpoint-dir checkpoints --max-iter 10
    python scripts/eval_checkpoints.py --checkpoint-dir checkpoints --max-iter 20 --use-reference
    python scripts/eval_checkpoints.py -c checkpoints -m 18 --benchmark wmt24 --num-samples 50
"""

import argparse
import json
import os
import sys
import time
import torch
import warnings
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comet import download_model, load_from_checkpoint
from unsloth import FastLanguageModel

from cyclellm.config import Config
from cyclellm.generation.translation import translate_text_batch

warnings.filterwarnings('ignore')


def load_wmt24_benchmark(num_samples: int = 50):
    """Load WMT24++ Korean-English benchmark data from google/wmt24pp"""
    import random
    from datasets import load_dataset

    print(f"Loading WMT24++ benchmark ({num_samples} samples per direction)...")

    # google/wmt24pp 한영 데이터셋
    ds = load_dataset("google/wmt24pp", "en-ko_KR", trust_remote_code=True)
    train_data = ds['train']

    # 무작위 셔플 (seed 고정으로 재현 가능)
    all_items = list(train_data)
    random.seed(42)
    random.shuffle(all_items)
    selected = all_items[:num_samples]

    ko_sentences: list[str] = []
    en_sentences: list[str] = []
    ko_references: list[str] = []  # ko->en의 정답 (영어)
    en_references: list[str] = []  # en->ko의 정답 (한국어)

    for item in selected:
        # source=영어, target=한국어 (en->ko 방향)
        en_sentences.append(item['source'])
        ko_sentences.append(item['target'])
        ko_references.append(item['source'])  # ko->en 번역의 reference (영어)
        en_references.append(item['target'])  # en->ko 번역의 reference (한국어)

    print(f"  Loaded {len(ko_sentences)} samples (bidirectional)")
    return ko_sentences, en_sentences, ko_references, en_references


def load_checkpoint(model, checkpoint_path):
    """Load LoRA weights from checkpoint into existing model"""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    lora_state_dict = {k: v for k, v in state_dict.items() if "lora_" in k}

    if not lora_state_dict:
        raise ValueError(f"No LoRA weights in {checkpoint_path}")

    model.load_state_dict(lora_state_dict, strict=False)
    return model


def evaluate_checkpoint(model, tokenizer, config, iteration, comet_model, benchmark_data, use_reference=False):
    """Evaluate a single checkpoint using COMET"""
    FastLanguageModel.for_inference(model)
    model.eval()

    ko_inputs, en_inputs, ko_refs, en_refs = benchmark_data
    num_samples = len(ko_inputs)

    results = {
        'iteration': iteration,
        'ko->en': {'samples': [], 'scores': []},
        'en->ko': {'samples': [], 'scores': []},
    }

    # 평가용 config 복사 (max_new_tokens 제한)
    import copy
    eval_config = copy.copy(config)
    eval_config.max_new_tokens_translation = 512  # type: ignore  # 평가시 빠른 생성

    # Korean -> English (one by one for debugging)
    print(f"    [1/4] Translating ko->en ({num_samples} samples)...")
    t0 = time.time()
    ko_en_outputs = []
    for idx, text in enumerate(ko_inputs):
        print(f"      ko->en {idx+1}/{num_samples}...", end=" ", flush=True)
        t1 = time.time()
        out = translate_text_batch(model, tokenizer, [text], 'ko->en', temperature=0.2, config=eval_config, batch_size=1)
        ko_en_outputs.extend(out)
        print(f"done ({time.time()-t1:.1f}s)")
    print(f"    [1/4] Total: {time.time()-t0:.1f}s")

    ko_en_data = []
    for i, (text, rec) in enumerate(zip(ko_inputs, ko_en_outputs)):
        output = rec['output_text']
        sample = {"src": text, "mt": output}
        if use_reference and i < len(ko_refs):
            sample["ref"] = ko_refs[i]
        ko_en_data.append(sample)
        results['ko->en']['samples'].append({'src': text, 'mt': output, 'ref': ko_refs[i] if i < len(ko_refs) else None})

    # English -> Korean (one by one for debugging)
    print(f"    [2/4] Translating en->ko ({num_samples} samples)...")
    t0 = time.time()
    en_ko_outputs = []
    for idx, text in enumerate(en_inputs):
        print(f"      en->ko {idx+1}/{num_samples}...", end=" ", flush=True)
        t1 = time.time()
        out = translate_text_batch(model, tokenizer, [text], 'en->ko', temperature=0.2, config=eval_config, batch_size=1)
        en_ko_outputs.extend(out)
        print(f"done ({time.time()-t1:.1f}s)")
    print(f"    [2/4] Total: {time.time()-t0:.1f}s")

    en_ko_data = []
    for i, (text, rec) in enumerate(zip(en_inputs, en_ko_outputs)):
        output = rec['output_text']
        sample = {"src": text, "mt": output}
        if use_reference and i < len(en_refs):
            sample["ref"] = en_refs[i]
        en_ko_data.append(sample)
        results['en->ko']['samples'].append({'src': text, 'mt': output, 'ref': en_refs[i] if i < len(en_refs) else None})

    # Run COMET evaluation
    if ko_en_data:
        print(f"    [3/4] COMET scoring ko->en...", end=" ", flush=True)
        t0 = time.time()
        ko_en_scores = comet_model.predict(ko_en_data, batch_size=8, gpus=1 if torch.cuda.is_available() else 0)
        results['ko->en']['scores'] = ko_en_scores['scores']
        results['ko->en']['avg_score'] = sum(ko_en_scores['scores']) / len(ko_en_scores['scores'])
        print(f"done ({time.time()-t0:.1f}s)")

    if en_ko_data:
        print(f"    [4/4] COMET scoring en->ko...", end=" ", flush=True)
        t0 = time.time()
        en_ko_scores = comet_model.predict(en_ko_data, batch_size=8, gpus=1 if torch.cuda.is_available() else 0)
        results['en->ko']['scores'] = en_ko_scores['scores']
        results['en->ko']['avg_score'] = sum(en_ko_scores['scores']) / len(en_ko_scores['scores'])
        print(f"done ({time.time()-t0:.1f}s)")

    # Calculate overall average
    all_scores = results['ko->en']['scores'] + results['en->ko']['scores']
    results['avg_score'] = sum(all_scores) / len(all_scores) if all_scores else 0

    print(f"  => iter_{iteration}: ko->en={results['ko->en'].get('avg_score', 0):.4f}, "
          f"en->ko={results['en->ko'].get('avg_score', 0):.4f}, "
          f"avg={results['avg_score']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoints with COMET")
    parser.add_argument("--checkpoint-dir", "-c", type=str, default="checkpoints",
                        help="Directory containing checkpoint files")
    parser.add_argument("--max-iter", "-m", type=int, default=10,
                        help="Maximum iteration number to evaluate")
    parser.add_argument("--use-reference", "-r", action="store_true",
                        help="Use reference-based COMET (requires references)")
    parser.add_argument("--output", "-o", type=str, default="logs/comet_eval.json",
                        help="Output JSON file for results")
    parser.add_argument("--benchmark", "-b", type=str, default="config",
                        choices=["config", "wmt24"],
                        help="Benchmark to use: 'config' (from config.py) or 'wmt24' (WMT24 dataset)")
    parser.add_argument("--num-samples", "-n", type=int, default=50,
                        help="Number of samples per direction for wmt24 benchmark")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("CHECKPOINT EVALUATION WITH COMET")
    print("=" * 60)

    config = Config()

    # Load benchmark data
    if args.benchmark == "wmt24":
        benchmark_data = load_wmt24_benchmark(args.num_samples)
        # WMT24는 reference가 있으므로 자동으로 use_reference 활성화
        if not args.use_reference:
            print("  (WMT24 has references, enabling reference-based COMET)")
            args.use_reference = True
    else:
        # config.py에서 테스트 문장 사용
        ko_inputs = config.test_sentences_ko[:5]
        en_inputs = config.test_sentences_en[:5]
        ko_refs = getattr(config, 'test_references_ko_en', [])
        en_refs = getattr(config, 'test_references_en_ko', [])
        benchmark_data = (ko_inputs, en_inputs, ko_refs, en_refs)
        print(f"Using config.py test sentences ({len(ko_inputs)} per direction)")

    # Find available checkpoints
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoints = []
    for i in range(1, args.max_iter + 1):
        path = checkpoint_dir / f"iter_{i}.pt"
        if path.exists():
            checkpoints.append((i, path))

    if not checkpoints:
        print(f"No checkpoints found in {checkpoint_dir}")
        return

    print(f"Found {len(checkpoints)} checkpoints: iter_{checkpoints[0][0]} ~ iter_{checkpoints[-1][0]}")

    # Load COMET model
    print("\nLoading COMET model...")
    if args.use_reference:
        comet_model_path = download_model("Unbabel/wmt22-comet-da")
        print("Using reference-based COMET (wmt22-comet-da)")
    else:
        comet_model_path = download_model("Unbabel/wmt20-comet-qe-da")
        print("Using reference-free COMET-QE (wmt20-comet-qe-da)")

    comet_model = load_from_checkpoint(comet_model_path)

    # Load base model once
    print("\nLoading base model...")
    from cyclellm.models import load_model
    model, tokenizer = load_model(config)

    print("\nEvaluating checkpoints...")
    print("-" * 60)

    all_results = {
        'timestamp': datetime.now().isoformat(),
        'benchmark': args.benchmark,
        'num_samples': args.num_samples if args.benchmark == "wmt24" else len(benchmark_data[0]),
        'use_reference': args.use_reference,
        'checkpoints': [],
    }

    for iteration, checkpoint_path in checkpoints:
        print(f"\nLoading {checkpoint_path}...")
        model = load_checkpoint(model, checkpoint_path)
        result = evaluate_checkpoint(model, tokenizer, config, iteration, comet_model, benchmark_data, args.use_reference)
        all_results['checkpoints'].append(result)

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE!")
    print(f"Results saved to: {args.output}")
    print("=" * 60)

    # Print summary
    print("\n📊 Summary:")
    print("-" * 50)
    print(f"  {'iter':<6} | {'ko->en':<8} | {'en->ko':<8} | {'avg':<8}")
    print("-" * 50)
    for r in all_results['checkpoints']:
        ko_en = r['ko->en'].get('avg_score', 0)
        en_ko = r['en->ko'].get('avg_score', 0)
        print(f"  iter_{r['iteration']:<2} | {ko_en:.4f}   | {en_ko:.4f}   | {r['avg_score']:.4f}")


if __name__ == "__main__":
    main()
