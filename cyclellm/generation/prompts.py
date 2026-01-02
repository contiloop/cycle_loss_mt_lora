"""
Prompt templates for generation
"""

import inspect


def _apply_chat_template(tokenizer, messages, reasoning_effort="low"):
    """
    Apply chat template with optional reasoning_effort parameter.
    Automatically detects if tokenizer supports reasoning_effort.
    """
    sig = inspect.signature(tokenizer.apply_chat_template)
    supports_reasoning = "reasoning_effort" in sig.parameters

    if supports_reasoning and reasoning_effort:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    else:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


TRANSLATION_INSTRUCTIONS = {
    "en->ko": """You are a strictly professional translator. 
Your task is to translate the text from English to natural Korean.

STRICT RULES:
- Output ONLY the translated text.
- NEVER include any introductory remarks, greetings, or conversational filler (e.g., "Sure", "I'd be happy to help").
- DO NOT provide explanations, notes, or alternative options.
- Your response must start immediately with the first word of the translation.""",

    "ko->en": """You are a strictly professional translator. 
Your task is to translate the text from Korean to natural English.

STRICT RULES:
- Output ONLY the translated text.
- NEVER include any introductory remarks, greetings, or conversational filler (e.g., "Sure", "I'd be happy to help").
- DO NOT provide explanations, notes, or alternative options.
- Your response must start immediately with the first word of the translation."""
}

EXPLANATION_INSTRUCTION = """Write a clear, coherent explanation about the topic below.

Requirements:
- One paragraph only (1–2 sentences).
- Use accurate technical terminology and domain knowledge where appropriate.
- Include at least 2 concrete facts, mechanisms, or examples.
- Neutral informative tone.
- Avoid bullet points, headings, and lists.
- Do not translate the topic; write the explanation in the same language as the topic text.
- Start directly with the explanation text (do not start with punctuation like ':').
- Output only the explanation text."""


def build_translation_prompt(text, direction, tokenizer, instruction=None, use_tags=True, tag="trans", reasoning_effort="low"):
    """
    Build translation prompt

    Args:
        text: Source text to translate
        direction: Translation direction ('en->ko' or 'ko->en')
        instruction: Custom instruction (optional)
        use_tags: Whether to use XML tags for output
        tag: Tag name to use
        reasoning_effort: Reasoning effort for gpt-oss models ('low', 'medium', 'high')

    Returns:
        str: Formatted prompt
    """
    if instruction is None:
        instruction = TRANSLATION_INSTRUCTIONS.get(direction, "")

    if use_tags:
        tag_rule = (
            f"Return only the translation wrapped in <{tag}> and </{tag}>. "
            f"The content inside <{tag}>...</{tag}> must be non-empty. "
            f"After finishing the translation, write </{tag}> and stop."
        )
        sys = f"{instruction}\n{tag_rule}"
    else:
        sys = f"{instruction}\nOutput only the translation text.\nSTRICT: Return ONLY the translation. No preamble, no postscript."

    if direction == "en->ko":
        user = f"Translate to Korean:\n{text}"
    else:
        user = f"Translate to English:\n{text}"

    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]

    return _apply_chat_template(tokenizer, messages, reasoning_effort)


def build_explanation_prompt(topic, language, tokenizer, instruction=None, difficulty=None, style=None, reasoning_effort="low"):
    """
    Build explanation generation prompt

    Args:
        topic: Topic to explain
        language: Target language (optional)
        instruction: Custom instruction (optional)
        difficulty: Difficulty level (optional)
        style: Writing style (optional)
        reasoning_effort: Reasoning effort for gpt-oss models ('low', 'medium', 'high')

    Returns:
        str: Formatted prompt
    """
    if instruction is None:
        instruction = EXPLANATION_INSTRUCTION

    header = ""
    if difficulty is not None or style is not None:
        d = difficulty if difficulty is not None else ""
        s = style if style is not None else ""
        header = f"Difficulty: {d}; Style: {s}\n"

    sys = instruction
    user = f"{header}Topic:\n{topic}"
    if language:
        user = f"{user}\n\nLanguage: {language}"

    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]

    return _apply_chat_template(tokenizer, messages, reasoning_effort)
