from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.utils import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dự đoán giới tính từ ảnh khuôn mặt")
    parser.add_argument("--model-path", required=True, help="Đường dẫn mô hình .keras")
    parser.add_argument("--image-path", required=True, help="Ảnh đầu vào cần dự đoán")
    parser.add_argument("--img-size", type=int, default=128, help="Kích thước ảnh khi đưa vào mô hình")
    parser.add_argument(
        "--metrics-path",
        default="",
        help="File metrics_*.json để lấy class_indices (khuyến nghị sử dụng)",
    )
    return parser.parse_args()


def preprocess_image(image_path: str | Path, img_size: int) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image = image.resize((img_size, img_size))
    arr = np.array(image, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def get_class_mapping(metrics_path: str) -> dict[int, str]:
    if not metrics_path:
        return {}
    data = load_json(metrics_path)
    mapping = data.get("class_indices", {})
    return {int(k): v for k, v in mapping.items()}


def main() -> None:
    args = parse_args()

    model = tf.keras.models.load_model(args.model_path)
    x = preprocess_image(args.image_path, args.img_size)
    probs = model.predict(x, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])

    class_mapping = get_class_mapping(args.metrics_path)
    pred_label = class_mapping.get(pred_idx, f"class_{pred_idx}")

    print("===== FaceGenderAI Prediction =====")
    print(f"Image: {args.image_path}")
    print(f"Predicted label: {pred_label}")
    print(f"Confidence: {confidence:.4f}")
    print("Probabilities:")
    for i, p in enumerate(probs):
        name = class_mapping.get(i, f"class_{i}")
        print(f"  - {name}: {float(p):.4f}")


if __name__ == "__main__":
    main()
