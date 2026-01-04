"""
Explanation generation utilities
"""

import random
import re
from cyclellm.generation.base import batched_generate, clean_generated_text
from cyclellm.generation.prompts import build_explanation_prompt


EXPLANATION_DIFFICULTIES = ["intro", "intermediate", "expert"]
EXPLANATION_STYLES = ["textbook", "news-analysis", "technical-brief"]


def _trim_explanation_sentences(text, max_sentences=5):
    t = (text or "").strip()
    if not t:
        return ""

    parts = re.split(r"(?<=[.!?。！？])\s+", t)
    parts = [p.strip() for p in parts if p and p.strip()]
    if not parts:
        return t

    parts = parts[:max_sentences]
    out = " ".join(parts).strip()
    if out and out[-1] not in ".!?。！？":
        if len(parts) > 1:
            out = " ".join(parts[:-1]).strip()
    return out.strip()


def sample_explanation_controls():
    """Sample random difficulty and style"""
    difficulty = random.choice(EXPLANATION_DIFFICULTIES)
    style = random.choice(EXPLANATION_STYLES)
    return difficulty, style


def generate_explanation(model, tokenizer, topic, language, temperature, config, instruction=None, difficulty=None, style=None):
    """
    Generate explanation for a single topic

    Args:
        model: Language model
        tokenizer: Tokenizer
        topic: Topic to explain
        language: Target language
        temperature: Sampling temperature
        config: Configuration object
        instruction: Custom instruction (optional)
        difficulty: Difficulty level (optional)
        style: Writing style (optional)

    Returns:
        str: Generated explanation
    """
    from unsloth import FastLanguageModel
    from cyclellm.utils import get_model_device

    FastLanguageModel.for_inference(model)

    dev = get_model_device(model)

    prompt = build_explanation_prompt(topic, language, tokenizer, instruction=instruction, difficulty=difficulty, style=style)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=False,
    ).to(dev)

    import torch
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens_explanation,
            temperature=temperature,
            do_sample=True,
            top_p=0.8,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    ).strip()

    if '\n\n' in generated:
        generated = generated.split('\n\n')[0]

    generated = clean_generated_text(generated)

    generated = _trim_explanation_sentences(generated, max_sentences=5)

    return generated.strip()


def generate_explanation_batch(model, tokenizer, topics, language, temperature, config, batch_size=None, instruction=None, controls=None):
    """
    Generate explanations for multiple topics in batch

    Args:
        model: Language model
        tokenizer: Tokenizer
        topics: List of topics
        language: Target language
        temperature: Sampling temperature
        config: Configuration object
        batch_size: Batch size (optional)
        instruction: Custom instruction (optional)
        controls: List of control dicts with 'difficulty' and 'style' (optional)

    Returns:
        List of generation result dictionaries
    """
    if batch_size is None:
        batch_size = getattr(config, 'generation_batch_size', 4)

    if controls is None:
        controls = []
        for _ in topics:
            d, s = sample_explanation_controls()
            controls.append({'difficulty': d, 'style': s})

    prompts = []
    for topic, ctl in zip(topics, controls):
        prompts.append(
            build_explanation_prompt(
                topic,
                language,
                tokenizer,
                instruction=instruction,
                difficulty=ctl.get('difficulty'),
                style=ctl.get('style'),
            )
        )

    out = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i+batch_size]
        out.extend(
            batched_generate(
                model,
                tokenizer,
                chunk,
                max_new_tokens=config.max_new_tokens_explanation,
                temperature=temperature,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=True,
                top_p=0.8,
            )
        )

    for r in out:
        text = r['output_text']
        if '\n\n' in text:
            text = text.split('\n\n')[0]
        text = clean_generated_text(text)
        text = _trim_explanation_sentences(text, max_sentences=5)
        r['output_text'] = text

    return out
