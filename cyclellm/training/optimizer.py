"""
Optimizer utilities
"""

import torch


def create_optimizer(model, config):
    """
    Create AdamW optimizer for model training

    Args:
        model: The model to optimize
        config: Configuration object

    Returns:
        torch.optim.Optimizer: Configured optimizer
    """
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
