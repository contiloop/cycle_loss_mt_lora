"""
Main training script for CycleLLM
"""

import os
import sys
import torch
import warnings
from datetime import datetime

# A100 Tensor Core 최적화
torch.set_float32_matmul_precision('high')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cyclellm.config import Config
from cyclellm.utils import set_seed, clear_memory, get_temperature
from cyclellm.models import load_model
from cyclellm.training import create_optimizer, finetune_supervised
from cyclellm.data import collect_parallel_data
from cyclellm.evaluation import evaluate_translation
from cyclellm.logger import TrainingLogger

warnings.filterwarnings('ignore')


def main():
    """Main training loop"""
    print("\n" + "🚀" * 25)
    print("CYCLELLM: SUPERVISED TRANSLATION LEARNING")
    print("🚀" * 25)

    logger = None
    try:
        # Initialize configuration
        config = Config()
        print(config)

        # Create directories
        os.makedirs(config.save_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)

        # Set random seed
        set_seed(42)

        # Print configuration
        print("\n✅ Configuration loaded!")
        print(f"\n📊 Training Plan:")
        print(f"   Iterations: {config.num_iterations}")
        print(f"   Samples/iter: {config.samples_per_iteration} x 2 directions")
        print(f"   Epochs/iter: {config.epochs_per_iteration}")
        print(f"   Train batch size: {config.train_batch_size}")
        print(f"   Grad accum: {config.gradient_accumulation_steps}")
        print(f"   Topics/iter: {config.topics_per_iteration}")
        print(f"   Gen max_new_tokens (exp/tr): {config.max_new_tokens_explanation}/{config.max_new_tokens_translation}")
        print(f"   Use translation tags: {config.use_translation_tags}")
        print(f"   Checkpoints: {config.save_dir}")
        print(f"   Logs: {config.log_dir}")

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
            temp = get_temperature(iteration, config)

            # Phase 1: Collect parallel data
            parallel_data = collect_parallel_data(
                model, tokenizer,
                config.samples_per_iteration,
                temp, config,
                iteration=iteration,
                logger=logger,
                batch_size=config.generation_batch_size,
            )

            if len(parallel_data) < 10:
                print("⚠️ Not enough data, skipping iteration")
                continue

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
    logger = main()
