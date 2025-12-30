"""
Usage examples for CycleLLM

This file demonstrates how to use individual components of the framework.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def example_1_load_model():
    """Example 1: Load model and tokenizer"""
    print("\n" + "="*60)
    print("Example 1: Loading Model")
    print("="*60)

    from cyclellm.config import Config
    from cyclellm.models import load_model

    config = Config()
    model, tokenizer = load_model(config)

    print("✅ Model loaded successfully!")
    return model, tokenizer


def example_2_translate():
    """Example 2: Translate text"""
    print("\n" + "="*60)
    print("Example 2: Translation")
    print("="*60)

    from cyclellm.config import Config
    from cyclellm.models import load_model
    from cyclellm.generation import translate_text

    config = Config()
    model, tokenizer = load_model(config)

    # Translate Korean to English
    ko_text = "안녕하세요, 오늘 날씨가 좋네요."
    en_result = translate_text(
        model, tokenizer,
        ko_text,
        direction="ko->en",
        temperature=0.3,
        config=config
    )

    print(f"Korean: {ko_text}")
    print(f"English: {en_result}")

    # Translate English to Korean
    en_text = "Machine learning is transforming the world."
    ko_result = translate_text(
        model, tokenizer,
        en_text,
        direction="en->ko",
        temperature=0.3,
        config=config
    )

    print(f"\nEnglish: {en_text}")
    print(f"Korean: {ko_result}")


def example_3_generate_explanation():
    """Example 3: Generate explanation"""
    print("\n" + "="*60)
    print("Example 3: Explanation Generation")
    print("="*60)

    from cyclellm.config import Config
    from cyclellm.models import load_model
    from cyclellm.generation import generate_explanation

    config = Config()
    model, tokenizer = load_model(config)

    topic = "Explain how neural networks learn from data"
    explanation = generate_explanation(
        model, tokenizer,
        topic=topic,
        language='en',
        temperature=0.7,
        config=config,
        difficulty='intermediate',
        style='textbook'
    )

    print(f"Topic: {topic}")
    print(f"Explanation: {explanation}")


def example_4_batch_translation():
    """Example 4: Batch translation"""
    print("\n" + "="*60)
    print("Example 4: Batch Translation")
    print("="*60)

    from cyclellm.config import Config
    from cyclellm.models import load_model
    from cyclellm.generation import translate_text_batch

    config = Config()
    model, tokenizer = load_model(config)

    texts = [
        "오늘은 좋은 날씨입니다.",
        "인공지능은 미래를 바꾸고 있습니다.",
        "기계 학습은 데이터로부터 배웁니다."
    ]

    results = translate_text_batch(
        model, tokenizer,
        texts,
        direction="ko->en",
        temperature=0.3,
        config=config,
        batch_size=2
    )

    for i, (src, rec) in enumerate(zip(texts, results), 1):
        print(f"\n{i}. KO: {src}")
        print(f"   EN: {rec['output_text']}")
        print(f"   Tokens: {rec['total_tokens']} ({rec['elapsed_ms']:.1f}ms)")


def example_5_custom_config():
    """Example 5: Custom configuration"""
    print("\n" + "="*60)
    print("Example 5: Custom Configuration")
    print("="*60)

    from cyclellm.config import Config

    # Create custom config
    config = Config()

    # Modify settings
    config.num_iterations = 3
    config.samples_per_iteration = 20
    config.learning_rate = 1e-5
    config.train_batch_size = 4

    print("Custom Configuration:")
    print(f"  Iterations: {config.num_iterations}")
    print(f"  Samples per iteration: {config.samples_per_iteration}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Batch size: {config.train_batch_size}")

    # Use in training
    print("\nYou can now use this config in training:")
    print("  from cyclellm.models import load_model")
    print("  model, tokenizer = load_model(config)")


def example_6_evaluation_metrics():
    """Example 6: Evaluation metrics"""
    print("\n" + "="*60)
    print("Example 6: Evaluation Metrics")
    print("="*60)

    from cyclellm.evaluation.metrics import (
        char_stats,
        is_good_translation,
        language_mix_ratio
    )

    # Test Korean text
    ko_text = "안녕하세요, 오늘 날씨가 좋습니다."
    stats = char_stats(ko_text)
    print(f"Text: {ko_text}")
    print(f"Stats: {stats}")

    # Check translation quality
    en_translation = "Hello, the weather is nice today."
    is_good = is_good_translation(en_translation, direction="ko->en")
    print(f"\nTranslation: {en_translation}")
    print(f"Is good quality: {is_good}")

    # Language mix ratio
    mix = language_mix_ratio(en_translation, direction="ko->en")
    print(f"Language mix ratio: {mix:.2%}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CycleLLM Usage Examples")
    parser.add_argument(
        "--example",
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        help="Which example to run (1-6). If not specified, shows all."
    )

    args = parser.parse_args()

    examples = {
        1: example_1_load_model,
        2: example_2_translate,
        3: example_3_generate_explanation,
        4: example_4_batch_translation,
        5: example_5_custom_config,
        6: example_6_evaluation_metrics,
    }

    if args.example:
        examples[args.example]()
    else:
        print("\n" + "🚀"*30)
        print("CycleLLM Usage Examples")
        print("🚀"*30)
        print("\nAvailable examples:")
        print("  1. Load model and tokenizer")
        print("  2. Translate text")
        print("  3. Generate explanation")
        print("  4. Batch translation")
        print("  5. Custom configuration")
        print("  6. Evaluation metrics")
        print("\nRun with: python examples_usage.py --example <number>")
        print("\nExample: python examples_usage.py --example 5")
