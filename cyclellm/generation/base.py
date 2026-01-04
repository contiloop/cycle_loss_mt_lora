"""
Base generation utilities
"""

import re
import time
import torch
from unsloth import FastLanguageModel

from cyclellm.utils import get_model_device


def extract_tagged_text(text, tag="trans"):
    """Extract text between XML tags"""
    if text is None:
        return ""

    t = str(text)
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"

    start = t.find(open_tag)
    end = t.find(close_tag)

    if end != -1:
        if start != -1 and start < end:
            inner = t[start + len(open_tag):end]
        else:
            inner = t[:end]
        return inner.strip()

    if start != -1:
        inner = t[start + len(open_tag):]
        return inner.strip()

    return t.strip()


def clean_generated_text(text):
    """Clean generated text by removing unwanted prefixes and quotes"""
    if text is None:
        return ""

    t = str(text).strip()

    # Remove leading punctuation
    t = re.sub(r"^\s*[:\-–—]+\s*", "", t)
    t = re.sub(r"^\s*(Explanation|설명)\s*:\s*", "", t, flags=re.IGNORECASE)

    # Remove quotes
    t = t.strip().strip('"').strip("'")

    return t.strip()


def batched_generate(
    model,
    tokenizer,
    prompts,
    max_new_tokens,
    temperature,
    pad_token_id,
    do_sample=True,
    top_p=0.8,
):
    """
    Generate text for multiple prompts in batch

    Args:
        model: Language model
        tokenizer: Tokenizer
        prompts: List of prompt strings
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        pad_token_id: Padding token ID
        do_sample: Whether to use sampling
        top_p: Top-p sampling parameter

    Returns:
        List of generation result dictionaries
    """
    FastLanguageModel.for_inference(model)
    model.eval()  # 명시적 eval 모드 설정

    dev = get_model_device(model)

    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    orig_padding_side = getattr(tokenizer, "padding_side", None)
    tokenizer.padding_side = "left"

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=False,
        add_special_tokens=False,
    ).to(dev)

    if orig_padding_side is not None:
        tokenizer.padding_side = orig_padding_side

    prompt_lens = inputs.attention_mask.sum(dim=1)
    input_len = inputs.input_ids.shape[1]

    t0 = time.perf_counter()
    with torch.no_grad():
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": do_sample,
            "top_p": top_p,
            "pad_token_id": pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        outputs = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            **generate_kwargs,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results = []
    eos_id = tokenizer.eos_token_id
    for i in range(len(prompts)):
        pl = int(prompt_lens[i].item())
        out_ids = outputs[i][input_len:]

        # Count actual tokens (exclude padding and EOS)
        actual_len = out_ids.shape[0]
        for j in range(out_ids.shape[0]):
            if out_ids[j].item() == pad_token_id or out_ids[j].item() == eos_id:
                actual_len = j
                break

        text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        results.append({
            'prompt': prompts[i],
            'output_text': text,
            'temperature': temperature,
            'max_new_tokens': max_new_tokens,
            'elapsed_ms': elapsed_ms / max(1, len(prompts)),
            'prompt_tokens': pl,
            'output_tokens': actual_len,
            'total_tokens': int(pl + actual_len),
        })

    return results
