"""
Training loop for supervised translation
"""

import random

import torch
import numpy as np
from tqdm.auto import tqdm

from cyclellm.generation.prompts import build_translation_prompt
from cyclellm.utils import get_model_device


def finetune_supervised(model, tokenizer, parallel_data, optimizer, config, logger):
    """
    Phase 2: Supervised Translation Training

    Args:
        model: Language model
        tokenizer: Tokenizer
        parallel_data: List of parallel data dicts
        optimizer: Optimizer
        config: Configuration object
        logger: Training logger

    Returns:
        list: Training losses
    """
    print("\n" + "=" * 60)
    print("🏋️ Phase 2: Supervised Translation Training")
    print("=" * 60)

    model.train()

    losses = []

    train_batch_size = int(getattr(config, 'train_batch_size', 1))
    train_batch_size = max(1, train_batch_size)

    use_tags = False

    dev = get_model_device(model)

    for epoch in range(config.epochs_per_iteration):
        print(f"\n📚 Epoch {epoch + 1}/{config.epochs_per_iteration}")

        epoch_losses = []
        optimizer.zero_grad(set_to_none=True)

        accum_count = 0

        # Pre-encode all samples
        encoded = []
        for sample in parallel_data:
            direction = sample['direction']
            source_text = sample['source']
            target_text = sample['target']

            prompt = build_translation_prompt(source_text, direction, tokenizer, use_tags=use_tags)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids

            if use_tags:
                target_text = (target_text or "").rstrip() + "\n</trans>"

            target_ids = tokenizer(" " + (target_text or ""), add_special_tokens=False).input_ids

            room = int(config.max_seq_length) - len(prompt_ids) - 1
            if room < 0:
                continue
            if len(target_ids) > room:
                target_ids = target_ids[:room]

            input_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]
            labels = ([-100] * len(prompt_ids)) + target_ids + [tokenizer.eos_token_id]

            encoded.append({
                'direction': direction,
                'input_ids': input_ids,
                'labels': labels,
                'len': len(input_ids),
            })

        # Grouped Batching: 길이 정렬 후 배치 단위로 셔플
        # 1. 길이순 정렬 (패딩 최소화)
        encoded.sort(key=lambda x: x['len'])

        # 2. 배치 단위로 그룹화
        batches = []
        for i in range(0, len(encoded), train_batch_size):
            batches.append(encoded[i : i + train_batch_size])

        # 3. 배치 순서 셔플 (학습 순서 무작위화)
        random.shuffle(batches)

        for batch in tqdm(batches, desc=f"Epoch {epoch + 1}"):
            if not batch:
                continue

            max_len = max(x['len'] for x in batch)
            pad_id = tokenizer.pad_token_id

            # Create tensors
            input_ids_t = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=dev)
            labels_t = torch.full((len(batch), max_len), -100, dtype=torch.long, device=dev)
            attention_mask_t = torch.zeros((len(batch), max_len), dtype=torch.long, device=dev)

            for i, ex in enumerate(batch):
                ids = ex['input_ids']
                labs = ex['labels']
                L = len(ids)
                input_ids_t[i, :L] = torch.tensor(ids, dtype=torch.long, device=dev)
                labels_t[i, :L] = torch.tensor(labs, dtype=torch.long, device=dev)
                attention_mask_t[i, :L] = 1

            outputs = model(
                input_ids=input_ids_t,
                attention_mask=attention_mask_t,
                labels=labels_t,
            )

            loss = outputs.loss

            (loss / config.gradient_accumulation_steps).backward()
            accum_count += 1

            if accum_count == config.gradient_accumulation_steps:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    config.max_grad_norm
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

            loss_value = float(loss.detach().cpu().item())
            epoch_losses.append(loss_value)
            losses.append(loss_value)

            if logger is not None:
                lr = optimizer.param_groups[0]['lr'] if optimizer.param_groups else None
                logger.log_step({
                    'loss': loss_value,
                    'epoch': epoch + 1,
                    'lr': lr,
                    'direction': 'mixed',
                    'train_batch_size': len(batch),
                    'train_max_len': int(max_len),
                    'use_translation_tags': use_tags,
                })

        # Handle remaining gradient accumulation
        if accum_count > 0:
            scale = config.gradient_accumulation_steps / float(accum_count)
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    p.grad.mul_(scale)

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                config.max_grad_norm
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        avg_epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        print(f"✅ Epoch {epoch + 1} avg loss: {avg_epoch_loss:.4f}")

    return losses
