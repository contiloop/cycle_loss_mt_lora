"""
Translation evaluation
"""

import torch
import numpy as np
from unsloth import FastLanguageModel

from cyclellm.generation.translation import translate_text_batch
from cyclellm.evaluation.metrics import language_mix_ratio


def evaluate_translation(model, tokenizer, config, logger):
    """
    Phase 3: Translation Quality Evaluation

    Args:
        model: Language model
        tokenizer: Tokenizer
        config: Configuration object
        logger: Training logger
    """
    print("\n" + "=" * 60)
    print("📊 Phase 3: Translation Quality Evaluation")
    print("=" * 60)

    FastLanguageModel.for_inference(model)
    model.eval()  # 명시적 eval 모드 설정
    torch.cuda.empty_cache()  # GPU 캐시 정리

    metrics = {
        'eval_temperature': config.eval_temperature,
        'avg_output_len_chars': 0.0,
        'failure_rate': 0.0,
        'language_mix_ratio': 0.0,
    }

    outputs = []

    batch_size = getattr(config, 'generation_batch_size', 4)

    print("\n🇰🇷 → 🇺🇸 Korean to English:")
    print("-" * 50)
    ko_inputs = config.test_sentences_ko[:5]
    ko_recs = translate_text_batch(
        model,
        tokenizer,
        ko_inputs,
        'ko->en',
        config.eval_temperature,
        config,
        batch_size=batch_size,
        do_sample=True,   # inference.py와 동일하게 sampling 사용
        top_p=0.8,        # 확률 분포 안정화
    )

    for s, rec in zip(ko_inputs, ko_recs):
        out = rec['output_text']
        print(f"  KO: {s}")
        print(f"  EN: {out}\n")
        outputs.append(('ko->en', s, out))

    print("\n🇺🇸 → 🇰🇷 English to Korean:")
    print("-" * 50)
    en_inputs = config.test_sentences_en[:5]
    en_recs = translate_text_batch(
        model,
        tokenizer,
        en_inputs,
        'en->ko',
        config.eval_temperature,
        config,
        batch_size=batch_size,
        do_sample=True,   # inference.py와 동일하게 sampling 사용
        top_p=0.8,        # 확률 분포 안정화
    )

    for s, rec in zip(en_inputs, en_recs):
        out = rec['output_text']
        print(f"  EN: {s}")
        print(f"  KO: {out}\n")
        outputs.append(('en->ko', s, out))

    # Calculate metrics
    total = len(outputs)
    if total > 0:
        out_lens = [len(o[2]) for o in outputs]
        metrics['avg_output_len_chars'] = float(np.mean(out_lens))

        failures = 0
        mix = []
        for direction, _, out in outputs:
            if out is None or len(out.strip()) == 0:
                failures += 1
            mix.append(language_mix_ratio(out, direction))

        metrics['failure_rate'] = float(failures / total)
        metrics['language_mix_ratio'] = float(np.mean(mix)) if mix else 0.0

    if logger is not None:
        logger.log_iteration({
            'eval': metrics,
        })

    # 평가 완료 후 학습 모드로 복귀
    FastLanguageModel.for_training(model)
    model.train()
