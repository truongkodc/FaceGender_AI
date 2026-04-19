from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from src.data_pipeline import create_data_generators
from src.model import create_model
from src.utils import ensure_dir, save_json, set_seed
from src.visualization import plot_training_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình FaceGenderAI")
    parser.add_argument("--processed-dir", default="data/processed", help="Đường dẫn tập train/val/test đã xử lý")
    parser.add_argument("--model-type", choices=["baseline", "transfer"], default="baseline")
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = ensure_dir(args.output_dir)
    model_dir = ensure_dir(output_dir / "models")
    figure_dir = ensure_dir(output_dir / "figures")

    train_gen, val_gen, test_gen = create_data_generators(
        processed_dir=args.processed_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
    )

    model = create_model(
        model_type=args.model_type,
        input_shape=(args.img_size, args.img_size, 3),
        num_classes=train_gen.num_classes,
        learning_rate=args.learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(test_gen, verbose=0)
    model_path = model_dir / f"{args.model_type}_gender_model.keras"
    model.save(model_path)

    history_dict = history.history
    plot_training_history(history_dict, figure_dir / f"{args.model_type}_training_history.png")

    class_indices = {v: k for k, v in train_gen.class_indices.items()}
    metrics = {
        "model_type": args.model_type,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "epochs": len(history_dict.get("loss", [])),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "class_indices": class_indices,
    }

    save_json(history_dict, output_dir / f"history_{args.model_type}.json")
    save_json(metrics, output_dir / f"metrics_{args.model_type}.json")

    print(f"Đã lưu mô hình: {model_path}")
    print(f"Độ chính xác trên test: {test_acc:.4f}")
    print(f"Đã lưu metrics vào: {output_dir / f'metrics_{args.model_type}.json'}")


if __name__ == "__main__":
    main()
