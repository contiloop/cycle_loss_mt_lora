"""
Training logger with JSON output and visualization
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from collections import defaultdict
from threading import Thread
import queue


class TrainingLogger:
    """
    Training logger that tracks steps, iterations, and generation pairs
    """

    def __init__(self, config):
        self.config = config
        self.start_time = datetime.now()
        self.run_id = self._allocate_run_id()
        self.config_snapshot = self._make_config_snapshot()
        self.generation_log_config_snapshot_mode = getattr(
            config, 'generation_log_config_snapshot_mode', 'once'
        )
        self._generation_snapshot_logged_iterations = set()
        self.step_logs = []
        self.iteration_logs = []
        self.generation_logs = []
        self.current_iteration = 0
        self.global_step = 0
        self._generation_pair_counts = defaultdict(int)

        # WandB integration
        self.use_wandb = getattr(config, 'use_wandb', False)
        self.wandb_run = None
        if self.use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=getattr(config, 'wandb_project', 'cyclellm'),
                    name=f"run_{self.run_id}",
                    config={
                        'model_name': getattr(config, 'model_name', None),
                        'num_iterations': getattr(config, 'num_iterations', None),
                        'learning_rate': getattr(config, 'learning_rate', None),
                        'batch_size': getattr(config, 'train_batch_size', None),
                    }
                )
                print(f"✅ WandB initialized: {self.wandb_run.name}")
            except ImportError:
                print("⚠️ wandb not installed. Run: pip install wandb")
                self.use_wandb = False

        # Async plotting queue
        self.plot_queue = queue.Queue()
        self.plot_thread = None

    def _json_safe(self, v):
        if v is None or isinstance(v, (str, int, float, bool)):
            return v
        if isinstance(v, (list, tuple)):
            return [self._json_safe(x) for x in v]
        if isinstance(v, dict):
            return {str(k): self._json_safe(val) for k, val in v.items()}
        return str(v)

    def _make_config_snapshot(self):
        attrs = {}
        for cls in reversed(type(self.config).mro()):
            for k, v in cls.__dict__.items():
                if k.startswith('_') or callable(v):
                    continue
                attrs[k] = v

        for k, v in getattr(self.config, "__dict__", {}).items():
            if k.startswith('_') or callable(v):
                continue
            attrs[k] = v

        return {k: self._json_safe(v) for k, v in attrs.items()}

    def _allocate_run_id(self):
        """Allocate a new run ID based on existing runs"""
        base_log_dir = getattr(self.config, 'log_dir', f"{self.config.save_dir}/logs")
        os.makedirs(base_log_dir, exist_ok=True)

        max_n = 0
        try:
            for name in os.listdir(base_log_dir):
                if not name.startswith('run_'):
                    continue
                suffix = name[len('run_'):]
                if suffix.isdigit():
                    max_n = max(max_n, int(suffix))
        except Exception:
            pass

        return str(max_n + 1)

    def log_step(self, metrics):
        """Log training step metrics"""
        self.global_step += 1
        log_entry = {
            'step': self.global_step,
            'iteration': self.current_iteration,
            'timestamp': datetime.now().isoformat(),
            **metrics
        }
        self.step_logs.append(log_entry)

        # Log to WandB
        if self.use_wandb and self.wandb_run:
            import wandb
            wandb.log({
                'train/loss': metrics.get('loss'),
                'train/lr': metrics.get('lr'),
                'train/epoch': metrics.get('epoch'),
                'global_step': self.global_step,
            }, step=self.global_step)

    def log_iteration(self, metrics):
        """Log iteration-level metrics"""
        log_entry = {
            'iteration': self.current_iteration,
            'timestamp': datetime.now().isoformat(),
            **metrics
        }
        self.iteration_logs.append(log_entry)

        # Log to WandB
        if self.use_wandb and self.wandb_run:
            import wandb
            wandb_metrics = {
                'iteration/avg_loss': metrics.get('avg_loss'),
                'iteration/num_pairs': metrics.get('num_pairs'),
            }
            # Add eval metrics if present
            if 'eval' in metrics:
                for k, v in metrics['eval'].items():
                    wandb_metrics[f'eval/{k}'] = v
            wandb.log(wandb_metrics, step=self.global_step)

    def log_generation_pair(self, record):
        """
        Log a generation pair

        Args:
            record: Dictionary with generation info

        Returns:
            bool: True if logged, False if skipped
        """
        max_pairs = getattr(self.config, 'generation_log_max_pairs_per_iteration', 3)
        direction = record.get('direction', None)
        key = (self.current_iteration, direction)

        if max_pairs is not None:
            if self._generation_pair_counts[key] >= max_pairs:
                return False

        mode = self.generation_log_config_snapshot_mode
        include_snapshot = False
        if mode in (True, 'always'):
            include_snapshot = True
        elif mode in (False, None, 'none', 'never'):
            include_snapshot = False
        else:
            it = int(self.current_iteration or 0)
            include_snapshot = it not in self._generation_snapshot_logged_iterations

        log_entry = {
            'iteration': self.current_iteration,
            'timestamp': datetime.now().isoformat(),
            **record,
        }
        if include_snapshot:
            log_entry['config_snapshot'] = self.config_snapshot
            it = int(self.current_iteration or 0)
            if it > 0:
                self._generation_snapshot_logged_iterations.add(it)

        self.generation_logs.append(log_entry)
        self._generation_pair_counts[key] += 1
        return True

    def _iter_slice(self, rows):
        """Get rows for current iteration only"""
        it = int(self.current_iteration or 0)
        if it <= 0:
            return list(rows)
        return [r for r in rows if int(r.get('iteration', -1)) == it]

    def save_logs(self):
        """Save logs to JSON files"""
        base_log_dir = getattr(self.config, 'log_dir', f"{self.config.save_dir}/logs")
        os.makedirs(base_log_dir, exist_ok=True)

        run_dir = f"{base_log_dir}/run_{self.run_id}"
        os.makedirs(run_dir, exist_ok=True)

        iter_tag = max(0, int(self.current_iteration))

        # Save snapshot (current iteration only)
        step_rows = self._iter_slice(self.step_logs)
        iter_rows = self._iter_slice(self.iteration_logs)
        gen_rows = self._iter_slice(self.generation_logs)

        if step_rows:
            with open(f"{run_dir}/steps_{iter_tag}.json", 'w') as f:
                json.dump(step_rows, f, indent=2, ensure_ascii=False)

        with open(f"{run_dir}/iterations_{iter_tag}.json", 'w') as f:
            json.dump(iter_rows, f, indent=2, ensure_ascii=False)

        if gen_rows:
            with open(f"{run_dir}/generations_{iter_tag}.json", 'w') as f:
                json.dump(gen_rows, f, indent=2, ensure_ascii=False)

        print(f"💾 Logs saved! ({run_dir})")

    def _plot_worker(self):
        """Background worker for plotting (runs on CPU)"""
        while True:
            task = self.plot_queue.get()
            if task is None:  # Poison pill to stop thread
                break

            try:
                self._do_plot()
            except Exception as e:
                print(f"⚠️ Plotting error: {e}")
            finally:
                self.plot_queue.task_done()

    def _do_plot(self):
        """Internal plotting function (called from background thread)"""
        if len(self.step_logs) < 5:
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Plot loss curve
        losses = [l['loss'] for l in self.step_logs if 'loss' in l]
        axes[0].plot(losses, alpha=0.5, label='Raw')
        if len(losses) > 10:
            ma = np.convolve(losses, np.ones(10)/10, mode='valid')
            axes[0].plot(range(9, len(losses)), ma, 'r-', lw=2, label='MA-10')
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Step')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Plot iteration metrics - FIX: Filter out entries without avg_loss
        if self.iteration_logs:
            # Only include iterations that have avg_loss > 0
            valid_logs = [l for l in self.iteration_logs if l.get('avg_loss', 0) > 0]
            if valid_logs:
                iters = [l['iteration'] for l in valid_logs]
                avg_loss = [l['avg_loss'] for l in valid_logs]
                axes[1].plot(iters, avg_loss, 'b-o')
                axes[1].set_title('Avg Loss / Iteration')
                axes[1].set_xlabel('Iteration')
                axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{self.config.save_dir}/progress.png", dpi=100)
        plt.close(fig)  # Close instead of show to avoid blocking

    def plot_progress(self, async_mode=True):
        """
        Plot training progress

        Args:
            async_mode: If True, run plotting in background thread (non-blocking)
        """
        if async_mode:
            # Start background thread if not already running
            if self.plot_thread is None or not self.plot_thread.is_alive():
                self.plot_thread = Thread(target=self._plot_worker, daemon=True)
                self.plot_thread.start()

            # Queue the plot task
            self.plot_queue.put(True)
        else:
            # Synchronous mode for notebooks
            self._do_plot()
            plt.show()

    def finish(self):
        """Clean up resources (call at end of training)"""
        # Wait for pending plots
        if self.plot_thread and self.plot_thread.is_alive():
            self.plot_queue.put(None)  # Poison pill
            self.plot_thread.join(timeout=5.0)

        # Close WandB
        if self.use_wandb and self.wandb_run:
            import wandb
            wandb.finish()
            print("✅ WandB run finished")
