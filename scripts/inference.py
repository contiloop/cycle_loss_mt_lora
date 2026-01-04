"""
Inference script for trained CycleLLM model

Usage:
    # With LoRA checkpoint
    python inference.py --checkpoint checkpoints/iter_5.pt --text "Hello world" --direction en->ko
    python inference.py --checkpoint checkpoints/iter_5.pt --interactive

    # Base model only (no LoRA)
    python inference.py --base --interactive
    python inference.py --base --text "Hello world" --direction en->ko
"""

import argparse
import os
import torch
from unsloth import FastLanguageModel, get_chat_template

from cyclellm.config import Config
from cyclellm.generation.prompts import build_translation_prompt
from cyclellm.models.lora_config import get_lora_config
from cyclellm.models.model_loader import _filter_lora_target_modules


def load_trained_model(checkpoint_path, config=None):
    """
    Load a trained model from checkpoint

    Args:
        checkpoint_path: Path to .pt checkpoint file
        config: Optional config object (uses default if None)

    Returns:
        tuple: (model, tokenizer)
    """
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

    # Apply LoRA adapters (must be done before loading weights)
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

    # Filter to only LoRA weights (exclude base model and quantization metadata)
    lora_state_dict = {
        k: v for k, v in state_dict.items()
        if "lora_" in k
    }

    if not lora_state_dict:
        raise ValueError("No LoRA weights found in checkpoint. Keys sample: " + str(list(state_dict.keys())[:5]))

    print(f"Loading {len(lora_state_dict)} LoRA parameters...")

    # Load only LoRA weights
    model.load_state_dict(lora_state_dict, strict=False)

    # Set to inference mode
    FastLanguageModel.for_inference(model)

    print("Model with LoRA loaded successfully!")
    return model, tokenizer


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

    print("Base model loaded successfully!")
    return model, tokenizer


def translate(model, tokenizer, text, direction, temperature=0.2, max_new_tokens=256):
    """
    Translate text using the trained model

    Args:
        model: Trained model
        tokenizer: Tokenizer
        text: Text to translate
        direction: Translation direction ('en->ko' or 'ko->en')
        temperature: Generation temperature
        max_new_tokens: Maximum new tokens to generate

    Returns:
        str: Translated text
    """
    # Build prompt
    prompt = build_translation_prompt(text, direction, tokenizer, use_tags=False)

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.8,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only new tokens
    input_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[0, input_len:]
    result = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return result.strip()


def interactive_mode(model, tokenizer, temperature=0.2):
    """
    Interactive translation mode
    """
    print("\n" + "=" * 60)
    print("Interactive Translation Mode")
    print("=" * 60)
    print("Commands:")
    print("  [text]           - Translate (auto-detect direction)")
    print("  en [text]        - Force English -> Korean")
    print("  ko [text]        - Force Korean -> English")
    print("  temp [value]     - Set temperature (current: {:.2f})".format(temperature))
    print("  quit/exit        - Exit")
    print("=" * 60)

    def detect_language(text):
        """Simple language detection based on character ratio"""
        korean_chars = sum(1 for c in text if '가' <= c <= '힣')
        total_alpha = sum(1 for c in text if c.isalpha() or '가' <= c <= '힣')
        if total_alpha == 0:
            return "en"
        return "ko" if korean_chars / total_alpha > 0.5 else "en"

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        # Parse commands
        if user_input.lower().startswith("temp "):
            try:
                temperature = float(user_input.split()[1])
                print(f"Temperature set to {temperature:.2f}")
            except (ValueError, IndexError):
                print("Usage: temp [value]")
            continue

        # Determine direction
        if user_input.lower().startswith("en "):
            direction = "en->ko"
            text = user_input[3:].strip()
        elif user_input.lower().startswith("ko "):
            direction = "ko->en"
            text = user_input[3:].strip()
        else:
            text = user_input
            src_lang = detect_language(text)
            direction = "ko->en" if src_lang == "ko" else "en->ko"

        if not text:
            print("Please provide text to translate")
            continue

        # Translate
        print(f"\n[{direction}]")
        result = translate(model, tokenizer, text, direction, temperature)
        print(f"→ {result}")


def main():
    parser = argparse.ArgumentParser(description="Inference with trained CycleLLM model")
    parser.add_argument("--checkpoint", "-c", type=str, default=None,
                        help="Path to checkpoint .pt file")
    parser.add_argument("--base", "-b", action="store_true",
                        help="Use base model without LoRA")
    parser.add_argument("--text", "-t", type=str, default=None,
                        help="Text to translate")
    parser.add_argument("--direction", "-d", type=str, default=None,
                        choices=["en->ko", "ko->en"],
                        help="Translation direction (auto-detect if not specified)")
    parser.add_argument("--temperature", type=float, default=0.2,
                        help="Generation temperature (default: 0.2)")
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Maximum new tokens (default: 256)")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Enter interactive mode")

    args = parser.parse_args()

    # Load model
    if args.base:
        model, tokenizer = load_base_model()
    elif args.checkpoint:
        model, tokenizer = load_trained_model(args.checkpoint)
    else:
        print("Error: Please provide --checkpoint or --base flag")
        parser.print_help()
        return

    if args.interactive:
        interactive_mode(model, tokenizer, args.temperature)
    elif args.text:
        # Auto-detect direction if not specified
        if args.direction is None:
            korean_chars = sum(1 for c in args.text if '가' <= c <= '힣')
            total_alpha = sum(1 for c in args.text if c.isalpha() or '가' <= c <= '힣')
            if total_alpha > 0 and korean_chars / total_alpha > 0.5:
                direction = "ko->en"
            else:
                direction = "en->ko"
        else:
            direction = args.direction

        print(f"\nDirection: {direction}")
        print(f"Input: {args.text}")
        result = translate(model, tokenizer, args.text, direction,
                          args.temperature, args.max_tokens)
        print(f"Output: {result}")
    else:
        print("Please provide --text or --interactive flag")
        parser.print_help()


if __name__ == "__main__":
    main()
