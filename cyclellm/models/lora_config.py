"""
LoRA configuration utilities
"""


_LORA_TARGET_MODULES_BY_FAMILY = {
    "qwen": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "llama": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "mistral": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}


def _infer_model_family(config):
    model_family = getattr(config, "model_family", None)
    if model_family:
        return str(model_family).strip().lower()

    model_name = str(getattr(config, "model_name", "") or "").lower()
    if "qwen" in model_name:
        return "qwen"
    if "llama" in model_name:
        return "llama"
    if "mistral" in model_name:
        return "mistral"

    return None


def _resolve_target_modules(config):
    override = getattr(config, "lora_target_modules", None)
    if override:
        return override

    family = _infer_model_family(config)
    if not family:
        raise ValueError(
            "Unable to infer model family for LoRA target_modules. "
            "Set config.model_family (e.g., 'qwen', 'llama', 'mistral') or "
            "provide config.lora_target_modules explicitly."
        )

    target_modules = _LORA_TARGET_MODULES_BY_FAMILY.get(family)
    if not target_modules:
        raise ValueError(
            f"Unsupported model_family '{family}' for LoRA target_modules. "
            "Provide config.lora_target_modules explicitly."
        )
    return target_modules


def get_lora_config(config):
    """
    Get LoRA configuration dictionary from config object

    Args:
        config: Configuration object

    Returns:
        dict: LoRA configuration parameters
    """
    target_modules = _resolve_target_modules(config)
    return {
        'r': config.lora_r,
        'lora_alpha': config.lora_alpha,
        'lora_dropout': config.lora_dropout,
        'target_modules': target_modules,
        'bias': "none",
        'use_gradient_checkpointing': "unsloth",
        'random_state': 42,
    }
