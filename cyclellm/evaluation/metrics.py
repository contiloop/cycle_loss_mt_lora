"""
Quality metrics for generated text
"""

import re


def char_stats(text):
    """
    Calculate character statistics

    Args:
        text: Input text

    Returns:
        dict: Character statistics
    """
    if not text:
        return {
            'len': 0,
            'hangul': 0,
            'latin': 0,
            'cjk': 0,
            'kana': 0,
        }

    return {
        'len': len(text),
        'hangul': len(re.findall(r"[\uAC00-\uD7A3]", text)),
        'latin': len(re.findall(r"[A-Za-z]", text)),
        'cjk': len(re.findall(r"[\u4E00-\u9FFF]", text)),
        'kana': len(re.findall(r"[\u3040-\u30FF]", text)),
    }


def looks_like_meta(text):
    """Check if text looks like meta-commentary rather than content"""
    if not text:
        return True

    t = text.strip().lower()
    bad = [
        "explanation:",
        "here are",
        "below is",
        "the given",
        "translates to",
        "here is the translation",
        "to ensure accuracy",
        "translation",
        "번역",
        "다음은",
        "이하",
        "결과",
        "当然可以",
        "以下",
        "翻译",
    ]
    return any(b in t for b in bad)


def is_good_explanation(text):
    """
    Check if generated explanation is of good quality

    Args:
        text: Generated explanation

    Returns:
        bool: True if good quality
    """
    if not text:
        return False

    t = text.strip()
    if looks_like_meta(t):
        return False

    t_low = t.lower()
    if "be sure to" in t_low or t_low.startswith("describe ") or t_low.startswith("talk about") or t_low.startswith("explain "):
        return False

    # Check for lists
    if "\n-" in t or "\n*" in t:
        return False

    # Check for sentence markers
    sent_markers = len(re.findall(r"[.!?]", t))
    if sent_markers < 1:
        return False

    return True


def is_good_translation(out_text, direction, source_text=None):
    """
    Check if translation is of good quality

    Args:
        out_text: Translated text
        direction: Translation direction
        source_text: Source text (optional)

    Returns:
        bool: True if good quality
    """
    if not out_text:
        return False

    t = out_text.strip()

    if looks_like_meta(t):
        return False

    st = char_stats(t)

    # No CJK or Kana characters
    if st['cjk'] > 0:
        return False
    if st['kana'] > 0:
        return False

    # Minimum length
    if len(t) < 5:
        return False

    total = max(1, st['len'])
    hangul_ratio = st['hangul'] / total
    latin_ratio = st['latin'] / total

    if direction == "en->ko":
        if st['hangul'] < 3:
            return False
        if hangul_ratio < 0.15:
            return False
        if latin_ratio > 0.6:
            return False

    if direction == "ko->en":
        if st['latin'] < 3:
            return False
        if latin_ratio < 0.15:
            return False
        if hangul_ratio > 0.2:
            return False

    return True


def language_mix_ratio(text, direction):
    """
    Calculate language mixing ratio

    Args:
        text: Text to analyze
        direction: Translation direction

    Returns:
        float: Ratio of unexpected language characters
    """
    if not text:
        return 0.0

    hangul = len(re.findall(r"[\uAC00-\uD7A3]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    total = max(1, len(text))

    if direction == 'ko->en':
        return hangul / total
    return latin / total
