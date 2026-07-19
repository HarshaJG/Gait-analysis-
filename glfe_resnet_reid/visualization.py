from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_history(history, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history.get("train_loss", [])) + 1)

    axes[0].plot(epochs, history.get("train_loss", []), "b-o", markersize=3, label="Train Loss")
    axes[0].plot(epochs, history.get("val_loss", []), "r-o", markersize=3, label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history.get("train_acc", []), "b-o", markersize=3, label="Train Acc")
    axes[1].plot(epochs, history.get("val_acc", []), "r-o", markersize=3, label="Val Acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
