"""
Model loading utilities
"""

import os
import torch

from unsloth import FastLanguageModel, get_chat_template

from cyclellm.models.lora_config import get_lora_config


def _filter_lora_target_modules(model, target_modules):
    if not target_modules:
        return target_modules

    present_leaf_names = set()
    for name, _ in model.named_modules():
        if not name:
            continue
        present_leaf_names.add(name.rsplit(".", 1)[-1])

    filtered = [m for m in target_modules if m in present_leaf_names]
    if not filtered:
        raise ValueError(
            "None of the requested LoRA target_modules exist in the loaded model. "
            f"Requested={target_modules}"
        )

    removed = [m for m in target_modules if m not in present_leaf_names]
    if removed:
        print(f"LoRA target_modules filtered (not found in model): {removed}")

    return filtered


def load_model(config):
    """
    Load model and tokenizer with LoRA configuration

    Args:
        config: Configuration object with model settings

    Returns:
        tuple: (model, tokenizer)
    """
    print("🚀 Loading model...")
    print("=" * 60)

    token = None
    token_env = getattr(config, "hf_token_env", None)
    if token_env:
        token = os.environ.get(str(token_env))

    # Load base model
    model, tokenizer_or_processor = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        dtype=None,
        load_in_4bit=True,
        token=token,
        device_map = "cuda:0" # "auto" 대신 0번 GPU를 직접 지칭
    )

    # 멀티모달 모델의 경우 processor에서 tokenizer 추출
    if hasattr(tokenizer_or_processor, "tokenizer"):
        tokenizer = tokenizer_or_processor.tokenizer
        print("Multimodal model detected, using processor.tokenizer")
    else:
        tokenizer = tokenizer_or_processor

    # Apply chat template
    chat_template = getattr(config, "chat_template", None)
    if chat_template:
        # 외부 설정으로 템플릿 강제 적용
        tokenizer = get_chat_template(tokenizer, chat_template=str(chat_template))
        print(f"Chat template applied: {chat_template}")
    elif getattr(tokenizer, "chat_template", None):
        # tokenizer에 내장 템플릿이 있는 경우
        print("Using model's built-in chat template")
    else:
        print("Warning: No chat template available")

    # Apply LoRA adapters
    print("Adding LoRA adapters...")
    lora_cfg = get_lora_config(config)
    lora_cfg["target_modules"] = _filter_lora_target_modules(model, lora_cfg.get("target_modules"))
    model = FastLanguageModel.get_peft_model(model, **lora_cfg)

    # Configure tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Print parameter statistics
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    print("\n" + "=" * 60)
    print("✅ Model loaded!")

    return model, tokenizer
