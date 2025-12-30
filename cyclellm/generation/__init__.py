"""
Text generation utilities for CycleLLM
"""

from cyclellm.generation.base import batched_generate
from cyclellm.generation.explanation import (
    generate_explanation,
    generate_explanation_batch
)
from cyclellm.generation.translation import (
    translate_text,
    translate_text_batch,
    compute_translation_loss
)
from cyclellm.generation.prompts import (
    build_translation_prompt,
    build_explanation_prompt,
    TRANSLATION_INSTRUCTIONS,
    EXPLANATION_INSTRUCTION
)

__all__ = [
    "batched_generate",
    "generate_explanation",
    "generate_explanation_batch",
    "translate_text",
    "translate_text_batch",
    "compute_translation_loss",
    "build_translation_prompt",
    "build_explanation_prompt",
    "TRANSLATION_INSTRUCTIONS",
    "EXPLANATION_INSTRUCTION",
]
