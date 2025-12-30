"""
Visualization utilities for training metrics
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curves(step_logs, save_path=None):
    """
    Plot training loss curves

    Args:
        step_logs: List of step log dictionaries
        save_path: Optional path to save figure
    """
    if len(step_logs) < 5:
        print("Not enough data to plot")
        return

    losses = [l['loss'] for l in step_logs if 'loss' in l]

    plt.figure(figsize=(10, 5))
    plt.plot(losses, alpha=0.5, label='Raw Loss')

    if len(losses) > 10:
        ma = np.convolve(losses, np.ones(10)/10, mode='valid')
        plt.plot(range(9, len(losses)), ma, 'r-', lw=2, label='MA-10')

    plt.title('Training Loss')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=100)

    plt.show()


def plot_iteration_metrics(iteration_logs, metric_key='avg_loss', save_path=None):
    """
    Plot iteration-level metrics

    Args:
        iteration_logs: List of iteration log dictionaries
        metric_key: Key of metric to plot
        save_path: Optional path to save figure
    """
    if not iteration_logs:
        print("No iteration logs to plot")
        return

    # Filter out entries without valid metric values
    valid_logs = [l for l in iteration_logs if l.get(metric_key, 0) > 0]

    if not valid_logs:
        print(f"No valid {metric_key} data to plot")
        return

    iters = [l['iteration'] for l in valid_logs]
    values = [l[metric_key] for l in valid_logs]

    plt.figure(figsize=(8, 5))
    plt.plot(iters, values, 'b-o')
    plt.title(f'{metric_key} per Iteration')
    plt.xlabel('Iteration')
    plt.ylabel(metric_key)
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=100)

    plt.show()
