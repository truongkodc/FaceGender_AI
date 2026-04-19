from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def plot_training_history(history_dict: dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_dict.get("loss", []), label="Train Loss")
    plt.plot(epochs, history_dict.get("val_loss", []), label="Val Loss")
    plt.title("Loss theo Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history_dict.get("accuracy", []), label="Train Accuracy")
    plt.plot(epochs, history_dict.get("val_accuracy", []), label="Val Accuracy")
    plt.title("Accuracy theo Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
