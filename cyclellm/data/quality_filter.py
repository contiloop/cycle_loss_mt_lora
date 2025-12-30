"""
Quality filtering for translation data

Prevents contaminated or invalid data from entering the training pipeline.
"""

# RLHF refusal patterns - model refuses to do the task
REFUSAL_PATTERNS = [
    "i'm happy to help",
    "i apologize",
    "i can't",
    "i cannot",
    "i'm sorry",
    "i don't see",
    "provide the text",
    "please provide",
    "i'd be happy to",
    "i would be happy",
    "however, i don't see",
    "however, i need",
]

# Prompt echo patterns - model outputs parts of system prompt
CONTAMINATION_PATTERNS = [
    "professional translator",
    "translate the text",
    "the rules are",
    "my task is to translate",
    "translation:",
    "the algorithm is used to translate",
    "output only the translation",
    "strict rules",
    # Korean contamination patterns
    "번역을 번역",
    "글을 번역",
    "당신은 전문 번역가",
    "번역하지 마세요",
    "번역된 텍스트",
]


def is_mostly_korean(text):
    """Check if text is predominantly Korean"""
    if not text:
        return False
    korean_chars = sum(1 for c in text if '가' <= c <= '힣')
    total_chars = sum(1 for c in text if c.isalpha() or '가' <= c <= '힣')
    if total_chars == 0:
        return False
    return korean_chars / total_chars > 0.5


def is_mostly_english(text):
    """Check if text is predominantly English/ASCII"""
    if not text:
        return False
    ascii_chars = sum(1 for c in text if c.isascii() and c.isalpha())
    total_chars = sum(1 for c in text if c.isalpha())
    if total_chars == 0:
        return False
    return ascii_chars / total_chars > 0.7


def has_pattern(text, patterns):
    """Check if text contains any of the patterns"""
    text_lower = (text or "").lower()
    return any(p in text_lower for p in patterns)


def is_valid_explanation(text, expected_lang):
    """
    Validate explanation generation output.

    Args:
        text: Generated explanation text
        expected_lang: Expected language ('ko' or 'en')

    Returns:
        tuple: (is_valid: bool, reason: str)
    """
    if not text:
        return False, "empty"

    if len(text.strip()) < 50:
        return False, "too_short"

    # Check for RLHF refusal patterns
    if has_pattern(text, REFUSAL_PATTERNS):
        return False, "refusal_pattern"

    # Check language matches expected
    if expected_lang == 'ko':
        if not is_mostly_korean(text):
            return False, "wrong_language_expected_ko"
    elif expected_lang == 'en':
        if not is_mostly_english(text):
            return False, "wrong_language_expected_en"

    return True, "ok"


def has_ngram_repetition(text, n=3, max_repeat=3):
    """
    Check if text has excessive n-gram repetition.

    Args:
        text: Text to check
        n: N-gram size (default 3 words)
        max_repeat: Maximum allowed repetitions (default 3)

    Returns:
        bool: True if excessive repetition detected
    """
    if not text:
        return False

    words = text.split()
    if len(words) < n * max_repeat:
        return False

    # Count n-gram occurrences
    ngram_counts = {}
    for i in range(len(words) - n + 1):
        ngram = tuple(words[i:i+n])
        ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1

    # Check if any n-gram appears too many times
    return any(count >= max_repeat for count in ngram_counts.values())


def has_low_diversity(text, threshold=0.45):
    """
    Check if text has low word diversity (sign of repetition/degeneration).

    Args:
        text: Text to check
        threshold: Minimum unique word ratio (default 0.45, tightened from 0.4)

    Returns:
        bool: True if diversity is too low
    """
    if not text:
        return False

    words = text.split()
    if len(words) < 10:
        return False

    unique_ratio = len(set(words)) / len(words)
    return unique_ratio < threshold


def has_hallucination_keywords(input_text, output_text):
    """
    Check if output contains keywords not present in input (hallucination signal).

    Args:
        input_text: Source text
        output_text: Translated text

    Returns:
        bool: True if hallucination detected
    """
    # Translation pairs: if any variant is in input, allow all variants in output
    translation_groups = [
        # Places
        {"korea", "korean", "한국", "대한민국", "south korea"},
        {"seoul", "서울"},
        {"busan", "부산"},
        # Food
        {"kimchi", "김치"},
        {"bibimbap", "비빔밥"},
        {"bulgogi", "불고기"},
        {"soju", "소주"},
        {"jjajangmyeon", "짜장면"},
        {"tteokbokki", "떡볶이"},
        # Culture
        {"hanbok", "한복"},
        # Companies
        {"samsung", "삼성"},
        {"hyundai", "현대"},
        {"kakao", "카카오"},
        {"naver", "네이버"},
    ]

    input_lower = (input_text or "").lower()
    output_lower = (output_text or "").lower()

    for group in translation_groups:
        # Check if any keyword from this group is in output
        output_has = any(kw in output_lower for kw in group)
        if not output_has:
            continue

        # If output has it, check if input has any variant
        input_has = any(kw in input_lower for kw in group)
        if not input_has:
            # Output has keyword but input doesn't have any variant = hallucination
            return True

    return False


def is_valid_translation(input_text, output_text, direction):
    """
    Validate translation output.

    Args:
        input_text: Source text (input to translation)
        output_text: Translated text (output from translation)
        direction: Translation direction ('en->ko' or 'ko->en')

    Returns:
        tuple: (is_valid: bool, reason: str)
    """
    if not output_text:
        return False, "empty_output"

    if len(output_text.strip()) < 10:
        return False, "too_short"

    # Check for n-gram repetition (e.g., "번역은 번역을 번역...")
    if has_ngram_repetition(output_text, n=3, max_repeat=3):
        return False, "ngram_repetition"

    # Check for low word diversity (degeneration)
    if has_low_diversity(output_text):
        return False, "low_diversity"

    # NOTE: Hallucination filter removed - translation quality issues
    # should be fixed through finetuning, not filtering.
    # We only filter: repetition, RLHF patterns, contamination

    # Check for contamination patterns (prompt echo, meta-descriptions)
    # Only check first 200 chars to catch prefix contamination
    if has_pattern(output_text[:200], CONTAMINATION_PATTERNS):
        return False, "contamination_pattern"

    # Check for RLHF refusal patterns
    if has_pattern(output_text[:200], REFUSAL_PATTERNS):
        return False, "refusal_pattern"

    # Parse direction
    src_lang, tgt_lang = direction.split('->')

    # Validate input language (catches upstream explanation errors)
    if src_lang == 'ko' and is_mostly_english(input_text):
        return False, "wrong_input_language"
    if src_lang == 'en' and is_mostly_korean(input_text):
        return False, "wrong_input_language"

    # Validate output language
    if tgt_lang == 'ko' and not is_mostly_korean(output_text):
        return False, "wrong_output_language"
    if tgt_lang == 'en' and not is_mostly_english(output_text):
        return False, "wrong_output_language"

    # Length ratio check (translation shouldn't be too short or too long)
    # Relaxed lower bound from 0.3 to 0.25 to reduce false positives
    ratio = len(output_text) / max(1, len(input_text))
    if ratio < 0.25:
        return False, "output_too_short"
    if ratio > 3.0:
        return False, "output_too_long"

    return True, "ok"
