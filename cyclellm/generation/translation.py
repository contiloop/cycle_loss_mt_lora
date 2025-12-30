"""
Translation generation utilities
"""
#use tag 나중에 삭제
import re
import torch
from cyclellm.generation.base import batched_generate, clean_generated_text, extract_tagged_text
from cyclellm.generation.prompts import build_translation_prompt
from cyclellm.utils import get_model_device


def _extract_translation_from_generated(raw):
    t = (raw or "").strip()
    if not t:
        return ""

    t = re.sub(r"^\s*<\s*trans\s*>\s*", "", t, flags=re.IGNORECASE)

    cut_patterns = [
        r"</\s*trans\s*>",
        r"<\s*/\s*trans\s*>",
        r"\n\s*/?\s*trans\s*>",
    ]

    cut_at = None
    for pat in cut_patterns:
        m = re.search(pat, t, flags=re.IGNORECASE)
        if m:
            cut_at = m.start() if cut_at is None else min(cut_at, m.start())

    if cut_at is not None:
        t = t[:cut_at]

    if "<trans" in t.lower():
        t = t.split("<trans", 1)[0]

    for marker in ["\n\nEnglish:", "\n\nKorean:", "\n\nExplanation:", "\n\n번역:", "\n\n설명:"]:
        if marker in t:
            t = t.split(marker, 1)[0]

    if "\n\n" in t:
        t = t.split("\n\n", 1)[0]

    t = clean_generated_text(t)

    echo_pat = r"(?i)(professional translator|translate the text|prioritize meaning|preserve numbers|do not add explanations|return only the translation|wrapped in <trans>|write\s*</trans>)"
    if re.search(echo_pat, t):
        return ""

    return t.strip()


def translate_text(model, tokenizer, text, direction, temperature, config, instruction=None, do_sample=None, top_p=None):
    """
    Translate a single text

    Args:
        model: Language model
        tokenizer: Tokenizer
        text: Source text
        direction: Translation direction ('en->ko' or 'ko->en')
        temperature: Sampling temperature
        config: Configuration object
        instruction: Custom instruction (optional)

    Returns:
        str: Translated text
    """
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)

    use_tags = False

    if do_sample is None:
        do_sample = True
    if top_p is None:
        top_p = 0.9

    prompt = build_translation_prompt(text, direction, tokenizer, instruction=instruction, use_tags=use_tags)

    rec = batched_generate(
        model,
        tokenizer,
        [prompt],
        max_new_tokens=config.max_new_tokens_translation,
        temperature=temperature,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=do_sample,
        top_p=top_p,
    )[0]

    raw = clean_generated_text(rec['output_text'])

    if use_tags:
        extracted = _extract_translation_from_generated(raw)
        if not extracted:
            return ""
        return extracted

    extracted = raw
    return extracted.strip()


def translate_text_batch(model, tokenizer, texts, direction, temperature, config, batch_size=None, instruction=None, do_sample=None, top_p=None):
    """
    Translate multiple texts in batch

    Args:
        model: Language model
        tokenizer: Tokenizer
        texts: List of source texts
        direction: Translation direction ('en->ko' or 'ko->en')
        temperature: Sampling temperature
        config: Configuration object
        batch_size: Batch size (optional)
        instruction: Custom instruction (optional)

    Returns:
        List of generation result dictionaries
    """
    if batch_size is None:
        batch_size = getattr(config, 'generation_batch_size', 4)

    use_tags = False

    if do_sample is None:
        do_sample = True
    if top_p is None:
        top_p = 0.9

    prompts = [build_translation_prompt(text, direction, tokenizer, instruction=instruction, use_tags=use_tags) for text in texts]

    out = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i+batch_size]
        out.extend(
            batched_generate(
                model,
                tokenizer,
                chunk,
                max_new_tokens=config.max_new_tokens_translation,
                temperature=temperature,
                pad_token_id=tokenizer.pad_token_id,
                do_sample=do_sample,
                top_p=top_p,
            )
        )

    for r in out:
        raw = clean_generated_text(r['output_text'])
        if use_tags:
            extracted = _extract_translation_from_generated(raw)
            r['output_text'] = extracted
        else:
            r['output_text'] = raw

    return out


def compute_translation_loss(model, tokenizer, source_text, target_text, direction, config):
    """
    Compute translation loss for training

    Args:
        model: Language model
        tokenizer: Tokenizer
        source_text: Source text
        target_text: Target text
        direction: Translation direction
        config: Configuration object

    Returns:
        torch.Tensor: Loss value
    """
    use_tags = False

    prompt = build_translation_prompt(source_text, direction, tokenizer, use_tags=use_tags)

    dev = get_model_device(model)

    prompt_tokens = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(dev)
    prompt_len = prompt_tokens.input_ids.shape[1]

    if use_tags:
        target_text = (target_text or "").rstrip() + "\n</trans>"

    target_tokens = tokenizer(
        " " + (target_text or ""),
        return_tensors="pt",
        add_special_tokens=False,
    ).to(dev)

    eos_token = torch.tensor([[tokenizer.eos_token_id]], device=dev)

    input_ids = torch.cat([
        prompt_tokens.input_ids,
        target_tokens.input_ids,
        eos_token
    ], dim=1)

    attention_mask = torch.ones_like(input_ids)

    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels
    )

    return outputs.loss
