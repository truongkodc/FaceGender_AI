from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from make_demo_dataset import create_demo_dataset
from src.data_pipeline import create_data_generators, split_and_copy_dataset
from src.model import create_model
from src.utils import ensure_dir, save_json, set_seed
from src.visualization import plot_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy demo FaceGenderAI end-to-end bằng 1 lệnh")
    parser.add_argument("--raw-dir", default="data/demo_raw", help="Thư mục dữ liệu raw dùng cho demo")
    parser.add_argument("--processed-dir", default="data/demo_processed", help="Thư mục dữ liệu đã chia cho demo")
    parser.add_argument("--output-dir", default="outputs/demo", help="Thư mục kết quả demo")
    parser.add_argument("--images-per-class", type=int, default=80, help="Số ảnh mỗi lớp khi tự tạo dữ liệu demo")
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5, help="Số epoch demo (đề xuất 3-8 để chạy nhanh)")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--model-type", choices=["baseline", "transfer"], default="baseline")
    parser.add_argument("--use-existing-raw", action="store_true", help="Dùng dữ liệu có sẵn trong --raw-dir, không tự sinh")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Demo Confusion Matrix")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    output_dir = ensure_dir(args.output_dir)
    models_dir = ensure_dir(Path(output_dir) / "models")
    figures_dir = ensure_dir(Path(output_dir) / "figures")

    print("[1/6] Chuẩn bị dữ liệu demo...")
    if args.use_existing_raw:
        print(f"  - Dùng dữ liệu có sẵn tại: {raw_dir}")
    else:
        stats_raw = create_demo_dataset(
            output_dir=raw_dir,
            images_per_class=args.images_per_class,
            img_size=args.img_size,
            seed=args.seed,
        )
        save_json(stats_raw, Path(output_dir) / "demo_raw_stats.json")
        print(f"  - Đã tạo dữ liệu demo: {stats_raw}")

    split_stats = split_and_copy_dataset(raw_dir=raw_dir, processed_dir=processed_dir, seed=args.seed)
    save_json(split_stats, Path(output_dir) / "split_stats.json")
    print(f"  - Đã chia dữ liệu train/val/test: {split_stats}")

    print("[2/6] Tạo data generators...")
    train_gen, val_gen, test_gen = create_data_generators(
        processed_dir=processed_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
    )

    print(f"[3/6] Huấn luyện mô hình ({args.model_type})...")
    model = create_model(
        model_type=args.model_type,
        input_shape=(args.img_size, args.img_size, 3),
        num_classes=train_gen.num_classes,
        learning_rate=args.learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-6),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    model_path = Path(models_dir) / f"{args.model_type}_demo_model.keras"
    model.save(model_path)

    history_dict = history.history
    save_json(history_dict, Path(output_dir) / f"history_{args.model_type}.json")
    plot_training_history(history_dict, Path(figures_dir) / f"{args.model_type}_training_history.png")

    print("[4/6] Đánh giá mô hình...")
    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    probs = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_gen.classes
    cm = confusion_matrix(y_true, y_pred)

    class_names = [None] * len(test_gen.class_indices)
    for class_name, class_idx in test_gen.class_indices.items():
        class_names[class_idx] = class_name

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    plot_confusion_matrix(cm, class_names, Path(figures_dir) / f"{args.model_type}_confusion_matrix.png")

    metrics = {
        "model_type": args.model_type,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "class_indices": {v: k for k, v in train_gen.class_indices.items()},
        "classification_report": report,
    }
    save_json(metrics, Path(output_dir) / f"metrics_{args.model_type}.json")

    print("[5/6] Demo dự đoán 1 ảnh từ tập test...")
    sample_path = Path(test_gen.filepaths[0])
    sample_img = tf.keras.utils.load_img(sample_path, target_size=(args.img_size, args.img_size))
    sample_arr = tf.keras.utils.img_to_array(sample_img) / 255.0
    sample_arr = np.expand_dims(sample_arr, axis=0)
    sample_probs = model.predict(sample_arr, verbose=0)[0]
    pred_idx = int(np.argmax(sample_probs))
    pred_label = class_names[pred_idx]
    confidence = float(sample_probs[pred_idx])

    demo_prediction = {
        "sample_image": str(sample_path),
        "predicted_label": pred_label,
        "confidence": confidence,
        "probabilities": {class_names[i]: float(p) for i, p in enumerate(sample_probs)},
    }
    save_json(demo_prediction, Path(output_dir) / "demo_prediction.json")

    print("[6/6] Hoàn tất demo!")
    print(f"  - Model: {model_path}")
    print(f"  - Test accuracy: {test_acc:.4f}")
    print(f"  - Demo prediction: {demo_prediction}")
    print(f"  - Xem kết quả tại: {output_dir}")


if __name__ == "__main__":
    main()
