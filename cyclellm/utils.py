"""
Utility functions for CycleLLM
"""

import random
import gc
import numpy as np
import torch


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_memory():
    """Clear GPU and system memory"""
    gc.collect()
    torch.cuda.empty_cache()


def get_model_device(model):
    """Get the device where model parameters are located"""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def get_temperature(iteration, config):
    """Get temperature for current iteration based on schedule"""
    for thresh in sorted(config.temp_schedule.keys(), reverse=True):
        if iteration >= thresh:
            return config.temp_schedule[thresh]
    return 0.8
