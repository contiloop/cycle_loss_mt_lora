"""
General chat script with optional LoRA adapter

Usage:
    # With LoRA checkpoint
    python scripts/chat.py --checkpoint checkpoints/iter_5.pt
    python scripts/chat.py --checkpoint checkpoints/iter_5.pt --system "You are a helpful assistant"

    # Base model only (no LoRA)
    python scripts/chat.py --base
    python scripts/chat.py --base --system "You are a translator"
"""

import argparse
import os
import sys
import torch

# A100 Tensor Core 최적화
torch.set_float32_matmul_precision('high')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unsloth import FastLanguageModel, get_chat_template

from cyclellm.config import Config
from cyclellm.models.lora_config import get_lora_config
from cyclellm.models.model_loader import _filter_lora_target_modules


def load_base_model(config=None):
    """Load base model without LoRA"""
    if config is None:
        config = Config()

    print(f"Loading base model: {config.model_name}")

    token = None
    token_env = getattr(config, "hf_token_env", None)
    if token_env:
        token = os.environ.get(str(token_env))

    # Load base model
    model, tokenizer_or_processor = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        dtype=None,
        device_map="cuda:0",
        load_in_4bit=True,
        token=token,
    )

    # 멀티모달 모델의 경우 processor에서 tokenizer 추출
    if hasattr(tokenizer_or_processor, "tokenizer"):
        tokenizer = tokenizer_or_processor.tokenizer
        print("Multimodal model detected, using processor.tokenizer")
    else:
        tokenizer = tokenizer_or_processor

    # Apply chat template if specified
    chat_template = getattr(config, "chat_template", None)
    if chat_template:
        tokenizer = get_chat_template(tokenizer, chat_template=str(chat_template))
        print(f"Chat template applied: {chat_template}")
    elif getattr(tokenizer, "chat_template", None):
        print("Using model's built-in chat template")
    else:
        print("Warning: No chat template available")

    # Configure tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Set to inference mode
    FastLanguageModel.for_inference(model)

    print("Base model loaded successfully!\n")
    return model, tokenizer


def load_model_with_lora(checkpoint_path, config=None):
    """Load model with LoRA adapter from checkpoint"""
    if config is None:
        config = Config()

    print(f"Loading base model: {config.model_name}")

    token = None
    token_env = getattr(config, "hf_token_env", None)
    if token_env:
        token = os.environ.get(str(token_env))

    # Load base model
    model, tokenizer_or_processor = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        dtype=None,
        device_map="cuda:0",
        load_in_4bit=True,
        token=token,
    )

    # 멀티모달 모델의 경우 processor에서 tokenizer 추출
    if hasattr(tokenizer_or_processor, "tokenizer"):
        tokenizer = tokenizer_or_processor.tokenizer
        print("Multimodal model detected, using processor.tokenizer")
    else:
        tokenizer = tokenizer_or_processor

    # Apply chat template if specified
    chat_template = getattr(config, "chat_template", None)
    if chat_template:
        tokenizer = get_chat_template(tokenizer, chat_template=str(chat_template))
        print(f"Chat template applied: {chat_template}")
    elif getattr(tokenizer, "chat_template", None):
        print("Using model's built-in chat template")
    else:
        print("Warning: No chat template available")

    # Configure tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Apply LoRA adapters
    print("Adding LoRA adapters...")
    lora_cfg = get_lora_config(config)
    lora_cfg["target_modules"] = _filter_lora_target_modules(model, lora_cfg.get("target_modules"))
    model = FastLanguageModel.get_peft_model(model, **lora_cfg)

    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Handle different checkpoint formats
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Filter to only LoRA weights
    lora_state_dict = {k: v for k, v in state_dict.items() if "lora_" in k}

    if not lora_state_dict:
        raise ValueError("No LoRA weights found in checkpoint")

    print(f"Loading {len(lora_state_dict)} LoRA parameters...")
    model.load_state_dict(lora_state_dict, strict=False)

    # Set to inference mode
    FastLanguageModel.for_inference(model)

    print("Model with LoRA loaded successfully!\n")
    return model, tokenizer


def chat(model, tokenizer, messages, temperature=0.7, max_new_tokens=512, top_p=0.8, top_k=20):
    """Generate response for chat messages"""
    # Apply chat template and tokenize directly
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=top_p,
            top_k=top_k,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only new tokens
    input_len = input_ids.shape[1]
    generated_ids = outputs[0, input_len:]
    result = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # 모델이 대화를 이어가려고 "You:" 등을 생성하는 경우 잘라냄
    for stop_pattern in ["\nYou:", "\nUser:", "\n사용자:", "\nHuman:"]:
        if stop_pattern in result:
            result = result.split(stop_pattern)[0]

    return result.strip()


def interactive_chat(model, tokenizer, system_prompt=None, temperature=0.7):
    """Interactive chat mode"""
    print("=" * 60)
    print("Interactive Chat Mode")
    print("=" * 60)
    print("Commands:")
    print("  /clear    - Clear conversation history")
    print("  /system   - Show/set system prompt")
    print("  /temp     - Show/set temperature")
    print("  /quit     - Exit")
    print("=" * 60)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
        print(f"System: {system_prompt}\n")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # Commands
        if user_input.lower() == "/quit":
            print("Goodbye!")
            break

        if user_input.lower() == "/clear":
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            print("Conversation cleared.")
            continue

        if user_input.lower().startswith("/system"):
            parts = user_input.split(maxsplit=1)
            if len(parts) > 1:
                system_prompt = parts[1]
                # Update system message
                messages = [m for m in messages if m["role"] != "system"]
                messages.insert(0, {"role": "system", "content": system_prompt})
                print(f"System prompt set: {system_prompt}")
            else:
                current = next((m["content"] for m in messages if m["role"] == "system"), "None")
                print(f"Current system prompt: {current}")
            continue

        if user_input.lower().startswith("/temp"):
            parts = user_input.split()
            if len(parts) > 1:
                try:
                    temperature = float(parts[1])
                    print(f"Temperature set to {temperature:.2f}")
                except ValueError:
                    print("Invalid temperature value")
            else:
                print(f"Current temperature: {temperature:.2f}")
            continue

        # Add user message
        messages.append({"role": "user", "content": user_input})

        # Generate response
        response = chat(model, tokenizer, messages, temperature=temperature)
        print(f"\nAssistant: {response}")

        # Add assistant response to history
        messages.append({"role": "assistant", "content": response})


def main():
    parser = argparse.ArgumentParser(description="Chat with trained LoRA model")
    parser.add_argument("--checkpoint", "-c", type=str, default=None,
                        help="Path to checkpoint .pt file")
    parser.add_argument("--base", "-b", action="store_true",
                        help="Use base model without LoRA")
    parser.add_argument("--system", "-s", type=str, default=None,
                        help="System prompt")
    parser.add_argument("--temperature", "-t", type=float, default=0.7,
                        help="Generation temperature (default: 0.7)")
    parser.add_argument("--message", "-m", type=str, default=None,
                        help="Single message (non-interactive)")

    args = parser.parse_args()

    # Load model
    if args.base:
        model, tokenizer = load_base_model()
    elif args.checkpoint:
        model, tokenizer = load_model_with_lora(args.checkpoint)
    else:
        print("Error: Please provide --checkpoint or --base flag")
        parser.print_help()
        return

    if args.message:
        # Single message mode
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.message})

        response = chat(model, tokenizer, messages, temperature=args.temperature)
        print(f"Assistant: {response}")
    else:
        # Interactive mode
        interactive_chat(model, tokenizer, args.system, args.temperature)


if __name__ == "__main__":
    main()
