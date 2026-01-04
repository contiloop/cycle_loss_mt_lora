"""
Training script using pre-built parallel data from JSON

Usage:
    python scripts/train_from_json.py --data cyclellm/parallel_dataset_FINAL_580_COMPLETE.json
"""

import argparse
import json
import os
import sys
import random
import torch
import warnings
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cyclellm.config import Config
from cyclellm.utils import set_seed, clear_memory
from cyclellm.models import load_model
from cyclellm.training import create_optimizer, finetune_supervised
from cyclellm.evaluation import evaluate_translation
from cyclellm.logger import TrainingLogger

warnings.filterwarnings('ignore')


def main():
    parser = argparse.ArgumentParser(description="Train from JSON parallel data")
    parser.add_argument("--data", "-d", type=str, required=True,
                        help="Path to JSON parallel data file")
    args = parser.parse_args()

    print("\n" + "🚀" * 25)
    print("CYCLELLM: TRAINING FROM JSON DATA")
    print("🚀" * 25)

    # Load JSON data
    print(f"\n📂 Loading data from: {args.data}")
    with open(args.data, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    print(f"   Total samples: {len(all_data)}")

    # Count by direction
    en_ko = sum(1 for d in all_data if d['direction'] == 'en->ko')
    ko_en = sum(1 for d in all_data if d['direction'] == 'ko->en')
    print(f"   en->ko: {en_ko}, ko->en: {ko_en}")

    logger = None
    try:
        # Initialize configuration
        config = Config()

        # Create directories
        os.makedirs(config.save_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)

        set_seed(42)

        print(f"\n📊 Training Plan:")
        print(f"   Iterations: {config.num_iterations}")
        print(f"   Samples/iter: {config.samples_per_iteration * 2}")
        print(f"   Epochs/iter: {config.epochs_per_iteration}")
        print(f"   Grad accum: {config.gradient_accumulation_steps}")
        print(f"   Checkpoints: {config.save_dir}")

        # Load model
        model, tokenizer = load_model(config)

        # Initialize logger
        logger = TrainingLogger(config)

        # Create optimizer
        optimizer = create_optimizer(model, config)

        # Initial evaluation
        print("\n" + "=" * 50)
        print("🎯 INITIAL EVALUATION")
        print("=" * 50)
        evaluate_translation(model, tokenizer, config, logger)

        # Training loop
        for iteration in range(config.num_iterations):
            logger.current_iteration = iteration + 1

            print("\n" + "🔄" * 25)
            print(f"ITERATION {iteration + 1}/{config.num_iterations}")
            print("🔄" * 25)

            start = datetime.now()

            # Sample data for this iteration (균등하게 양방향에서 샘플링)
            samples_per_dir = config.samples_per_iteration
            en_ko_data = [d for d in all_data if d['direction'] == 'en->ko']
            ko_en_data = [d for d in all_data if d['direction'] == 'ko->en']
            random.shuffle(en_ko_data)
            random.shuffle(ko_en_data)
            parallel_data = en_ko_data[:samples_per_dir] + ko_en_data[:samples_per_dir]
            random.shuffle(parallel_data)

            en_ko_cnt = sum(1 for d in parallel_data if d['direction'] == 'en->ko')
            ko_en_cnt = sum(1 for d in parallel_data if d['direction'] == 'ko->en')
            print(f"📦 Using {len(parallel_data)} samples (en->ko: {en_ko_cnt}, ko->en: {ko_en_cnt})")

            # Phase 2: Supervised training
            losses = finetune_supervised(
                model, tokenizer,
                parallel_data,
                optimizer, config, logger
            )

            # Log iteration metrics
            logger.log_iteration({
                'avg_loss': sum(losses) / len(losses) if losses else 0,
                'num_pairs': len(parallel_data),
            })

            # Phase 3: Evaluation
            evaluate_translation(model, tokenizer, config, logger)

            # Save checkpoint
            elapsed = (datetime.now() - start).total_seconds() / 60
            print(f"\n⏱️ Iteration {iteration+1} done in {elapsed:.1f} min")

            checkpoint_path = f"{config.save_dir}/iter_{iteration+1}.pt"
            torch.save({
                'iteration': iteration + 1,
                'model': model.state_dict()
            }, checkpoint_path)
            print(f"💾 Checkpoint saved: {checkpoint_path}")

            # Save logs and plot
            logger.save_logs()
            logger.plot_progress()

        print("\n" + "🎉" * 25)
        print("TRAINING COMPLETE!")
        print("🎉" * 25)

        return logger
    finally:
        if logger is not None:
            logger.finish()


if __name__ == "__main__":
    main()
