from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def _draw_face(label: str, img_size: int, rng: random.Random) -> Image.Image:
    bg_color = (245, 245, 245)
    image = Image.new("RGB", (img_size, img_size), bg_color)
    draw = ImageDraw.Draw(image)

    # Màu da ngẫu nhiên nhẹ
    skin_palette = [(241, 194, 125), (224, 172, 105), (198, 134, 66), (255, 219, 172)]
    skin = rng.choice(skin_palette)

    face_left = int(img_size * 0.2)
    face_top = int(img_size * 0.16)
    face_right = int(img_size * 0.8)
    face_bottom = int(img_size * 0.86)

    # Tóc theo lớp để mô hình dễ học trong demo
    if label == "female":
        hair_color = (90 + rng.randint(-15, 15), 60, 40)
        draw.ellipse(
            [face_left - 16, face_top - 10, face_right + 16, face_bottom + 10],
            fill=hair_color,
        )
    else:
        hair_color = (40, 40, 40)
        draw.rectangle([face_left, face_top - 6, face_right, face_top + 20], fill=hair_color)

    draw.ellipse([face_left, face_top, face_right, face_bottom], fill=skin)

    # Mắt
    eye_y = int(img_size * 0.45)
    eye_w = int(img_size * 0.07)
    eye_h = int(img_size * 0.045)
    left_eye_x = int(img_size * 0.37)
    right_eye_x = int(img_size * 0.63)
    for ex in (left_eye_x, right_eye_x):
        draw.ellipse([ex - eye_w, eye_y - eye_h, ex + eye_w, eye_y + eye_h], fill=(255, 255, 255))
        draw.ellipse([ex - 3, eye_y - 3, ex + 3, eye_y + 3], fill=(30, 30, 30))

    # Mũi
    nose_x = img_size // 2
    draw.polygon(
        [(nose_x, int(img_size * 0.5)), (nose_x - 6, int(img_size * 0.62)), (nose_x + 6, int(img_size * 0.62))],
        fill=(210, 150, 110),
    )

    # Miệng và đặc trưng phân lớp
    mouth_y = int(img_size * 0.72)
    if label == "female":
        draw.arc([int(img_size * 0.38), mouth_y - 10, int(img_size * 0.62), mouth_y + 15], 10, 170, fill=(180, 40, 80), width=3)
        # thêm hoa tai
        draw.ellipse([face_left - 6, int(img_size * 0.62), face_left + 4, int(img_size * 0.72)], fill=(230, 210, 60))
        draw.ellipse([face_right - 4, int(img_size * 0.62), face_right + 6, int(img_size * 0.72)], fill=(230, 210, 60))
    else:
        draw.arc([int(img_size * 0.38), mouth_y - 5, int(img_size * 0.62), mouth_y + 10], 20, 160, fill=(120, 60, 50), width=3)
        # ria mép
        draw.rectangle([int(img_size * 0.43), int(img_size * 0.64), int(img_size * 0.57), int(img_size * 0.67)], fill=(50, 35, 30))

    return image


def create_demo_dataset(output_dir: str | Path, images_per_class: int = 80, img_size: int = 128, seed: int = 42) -> dict:
    rng = random.Random(seed)
    output_dir = Path(output_dir)

    class_names = ["female", "male"]
    summary = {}

    for label in class_names:
        class_dir = output_dir / label
        class_dir.mkdir(parents=True, exist_ok=True)

        for i in range(images_per_class):
            image = _draw_face(label=label, img_size=img_size, rng=rng)
            image.save(class_dir / f"{label}_{i:04d}.png")

        summary[label] = images_per_class

    summary["total"] = images_per_class * len(class_names)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tạo dữ liệu demo giả lập cho FaceGenderAI")
    parser.add_argument("--output-dir", default="data/raw", help="Nơi lưu dữ liệu giả lập")
    parser.add_argument("--images-per-class", type=int, default=80)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = create_demo_dataset(
        output_dir=args.output_dir,
        images_per_class=args.images_per_class,
        img_size=args.img_size,
        seed=args.seed,
    )
    print("Đã tạo dữ liệu demo:", stats)
    print("Lưu ý: Đây là dữ liệu giả lập để trình diễn pipeline, không phải dữ liệu thật từ Kaggle.")


if __name__ == "__main__":
    main()
