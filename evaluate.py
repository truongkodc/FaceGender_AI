from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.utils import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá mô hình FaceGenderAI")
    parser.add_argument("--processed-dir", default="data/processed", help="Thư mục dữ liệu đã chia")
    parser.add_argument("--model-path", required=True, help="Đường dẫn mô hình .keras")
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--name", default="evaluation", help="Tiền tố tên file output")
    return parser.parse_args()


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    figure_dir = ensure_dir(Path(output_dir) / "figures")

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        directory=str(Path(args.processed_dir) / "test"),
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    model = tf.keras.models.load_model(args.model_path)

    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    probs = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_gen.classes

    class_names = [None] * len(test_gen.class_indices)
    for class_name, class_idx in test_gen.class_indices.items():
        class_names[class_idx] = class_name

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    summary = {
        "model_path": args.model_path,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "classes": class_names,
        "classification_report": report,
    }

    save_json(summary, Path(output_dir) / f"{args.name}_summary.json")
    plot_confusion_matrix(cm, class_names, Path(figure_dir) / f"{args.name}_confusion_matrix.png")

    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Đã lưu báo cáo: {Path(output_dir) / f'{args.name}_summary.json'}")
    print(f"Đã lưu confusion matrix: {Path(figure_dir) / f'{args.name}_confusion_matrix.png'}")


if __name__ == "__main__":
    main()
