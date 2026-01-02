"""
Parallel corpus collection for translation training
"""

import random
from tqdm.auto import tqdm

from cyclellm.data.topics import TOPICS
from cyclellm.data.quality_filter import is_valid_explanation, is_valid_translation
from cyclellm.utils import clear_memory


def collect_parallel_data(model, tokenizer, num_samples, temperature, config, iteration, logger=None, batch_size=None):
    """
    Phase 1: Parallel Corpus Generation

    - Random sample topics_per_iteration topics from language-specific topic pools each iteration
    - Use batched generation to reduce call count
    - If logger exists, save only N generation pairs per iteration (default 3)

    Args:
        model: The language model
        tokenizer: The tokenizer
        num_samples: Number of samples per direction
        temperature: Generation temperature
        config: Configuration object
        iteration: Current iteration number
        logger: Optional training logger
        batch_size: Batch size for generation

    Returns:
        List of parallel data dictionaries with 'source', 'target', 'direction'
    """
    from cyclellm.generation.explanation import generate_explanation_batch
    from cyclellm.generation.translation import translate_text_batch

    stage_temps = getattr(config, 'generation_temp_stages', None)
    if not stage_temps:
        stage_temps = [temperature]

    print(f"\n{'='*60}")
    if stage_temps and len(stage_temps) > 1:
        print(f"📦 Phase 1: Parallel Corpus Generation (iter={iteration}, temp_stages={stage_temps})")
    else:
        print(f"📦 Phase 1: Parallel Corpus Generation (iter={iteration})")
    print(f"{'='*60}")

    if batch_size is None:
        batch_size = getattr(config, 'generation_batch_size', 16)

    def _batch_temperature(batch_idx, num_batches):
        if num_batches <= 0:
            return float(stage_temps[-1])
        stage_idx = int(batch_idx * len(stage_temps) / num_batches)
        if stage_idx >= len(stage_temps):
            stage_idx = len(stage_temps) - 1
        return float(stage_temps[stage_idx])

    topics_per_iter = int(getattr(config, 'topics_per_iteration', 5))

    topics_pool_en = TOPICS['en']
    topics_pool_ko = TOPICS['ko']

    k_en = min(topics_per_iter, len(topics_pool_en))
    k_ko = min(topics_per_iter, len(topics_pool_ko))

    current_topics_en = random.sample(topics_pool_en, k=k_en) if k_en > 0 else []
    current_topics_ko = random.sample(topics_pool_ko, k=k_ko) if k_ko > 0 else []

    print(f"📝 EN topics for this iteration ({len(current_topics_en)}):")
    for t in current_topics_en:
        print(f"   - {t[:80]}")

    print(f"📝 KO topics for this iteration ({len(current_topics_ko)}):")
    for t in current_topics_ko:
        print(f"   - {t[:80]}")

    parallel_data = []
    filtered_counts = {'en->ko': 0, 'ko->en': 0}

    def _should_log_pair(direction):
        if logger is None:
            return False
        max_pairs = getattr(config, 'generation_log_max_pairs_per_iteration', 5)
        if max_pairs is None:
            return True
        key = (logger.current_iteration, direction)
        return logger._generation_pair_counts.get(key, 0) < max_pairs

    print(f"\n🇺🇸 English original → Korean translation")
    topics_en = [current_topics_en[i % max(1, len(current_topics_en))] for i in range(num_samples)] if current_topics_en else []

    num_batches_en = (len(topics_en) + batch_size - 1) // batch_size

    for start in tqdm(range(0, len(topics_en), batch_size), desc="En→Ko (batched)"):
        topic_batch = topics_en[start:start+batch_size]
        batch_idx = start // batch_size
        batch_temp = _batch_temperature(batch_idx, num_batches_en)

        exp_recs = generate_explanation_batch(
            model, tokenizer,
            topic_batch,
            'en',
            batch_temp,
            config,
            batch_size=batch_size,
        )

        en_texts = [((rec.get('output_text') or '').strip()) for rec in exp_recs]
        if not en_texts:
            continue

        tr_recs = translate_text_batch(
            model, tokenizer,
            en_texts,
            "en->ko",
            batch_temp,
            config,
            batch_size=batch_size,
        )

        for topic, exp_rec, en_original, tr_rec in zip(topic_batch, exp_recs, en_texts, tr_recs):
            ko_translated = (tr_rec.get('output_text') or '').strip()

            # Quality filtering: validate explanation
            exp_valid, _ = is_valid_explanation(en_original, 'en')
            if not exp_valid:
                filtered_counts['en->ko'] += 1
                continue

            # Quality filtering: validate translation
            trans_valid, _ = is_valid_translation(en_original, ko_translated, 'en->ko')
            if not trans_valid:
                filtered_counts['en->ko'] += 1
                continue

            # Cycle consistency: 생성된 번역을 input, 원본을 target으로!
            # ko_translated → en_original 방향으로 학습
            parallel_data.append({
                'source': ko_translated,    # 생성된 한국어 (input)
                'target': en_original,      # 영어 원본 (정답!)
                'direction': 'ko->en',      # 역방향 학습
            })

            if _should_log_pair('en->ko'):
                logger.log_generation_pair({
                    'phase': 'collect_parallel_data',
                    'kind': 'pair',
                    'direction': 'en->ko',
                    'topic': topic,
                    'temperature': batch_temp,
                    'model_name': getattr(config, 'model_name', None),
                    'explanation': {
                        'language': 'en',
                        **exp_rec,
                    },
                    'translation': {
                        'direction': 'en->ko',
                        'input_text': en_original,
                        **tr_rec,
                    },
                })

        if (start // batch_size + 1) % 3 == 0:
            clear_memory()

    print(f"\n🇰🇷 Korean original → English translation")
    topics_ko = [current_topics_ko[i % max(1, len(current_topics_ko))] for i in range(num_samples)] if current_topics_ko else []

    num_batches_ko = (len(topics_ko) + batch_size - 1) // batch_size

    for start in tqdm(range(0, len(topics_ko), batch_size), desc="Ko→En (batched)"):
        topic_batch = topics_ko[start:start+batch_size]
        batch_idx = start // batch_size
        batch_temp = _batch_temperature(batch_idx, num_batches_ko)

        exp_recs = generate_explanation_batch(
            model, tokenizer,
            topic_batch,
            'ko',
            batch_temp,
            config,
            batch_size=batch_size,
        )

        ko_texts = [((rec.get('output_text') or '').strip()) for rec in exp_recs]
        if not ko_texts:
            continue

        tr_recs = translate_text_batch(
            model, tokenizer,
            ko_texts,
            "ko->en",
            batch_temp,
            config,
            batch_size=batch_size,
        )

        for topic, exp_rec, ko_original, tr_rec in zip(topic_batch, exp_recs, ko_texts, tr_recs):
            en_translated = (tr_rec.get('output_text') or '').strip()

            # Quality filtering: validate explanation
            exp_valid, _ = is_valid_explanation(ko_original, 'ko')
            if not exp_valid:
                filtered_counts['ko->en'] += 1
                continue

            # Quality filtering: validate translation
            trans_valid, _ = is_valid_translation(ko_original, en_translated, 'ko->en')
            if not trans_valid:
                filtered_counts['ko->en'] += 1
                continue

            # Cycle consistency: 생성된 번역을 input, 원본을 target으로!
            # en_translated → ko_original 방향으로 학습
            parallel_data.append({
                'source': en_translated,    # 생성된 영어 (input)
                'target': ko_original,      # 한국어 원본 (정답!)
                'direction': 'en->ko',      # 역방향 학습
            })

            if _should_log_pair('ko->en'):
                logger.log_generation_pair({
                    'phase': 'collect_parallel_data',
                    'kind': 'pair',
                    'direction': 'ko->en',
                    'topic': topic,
                    'temperature': batch_temp,
                    'model_name': getattr(config, 'model_name', None),
                    'explanation': {
                        'language': 'ko',
                        **exp_rec,
                    },
                    'translation': {
                        'direction': 'ko->en',
                        'input_text': ko_original,
                        **tr_rec,
                    },
                })

        if (start // batch_size + 1) % 3 == 0:
            clear_memory()

    total_filtered = filtered_counts['en->ko'] + filtered_counts['ko->en']
    print(f"\n✅ Generation complete: {len(parallel_data)} pairs (filtered out {total_filtered})")
    if total_filtered > 0:
        print(f"   Filtered: en->ko={filtered_counts['en->ko']}, ko->en={filtered_counts['ko->en']}")

    clear_memory()
    return parallel_data
