"""
LoRA configuration utilities
"""


# 대부분의 최신 Transformer 모델에서 사용되는 기본 LoRA target modules
_DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _resolve_target_modules(config):
    """config에서 target_modules를 가져오거나 기본값 사용"""
    override = getattr(config, "lora_target_modules", None)
    if override:
        return override
    return _DEFAULT_TARGET_MODULES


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
