from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_images(raw_dir: Path) -> List[Tuple[Path, str]]:
    """Thu thập toàn bộ ảnh theo cấu trúc data/raw/<label>/*.jpg"""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu gốc: {raw_dir}")

    items: List[Tuple[Path, str]] = []
    class_dirs = [d for d in sorted(raw_dir.iterdir()) if d.is_dir()]
    if len(class_dirs) < 2:
        raise ValueError("Cần tối thiểu 2 lớp dữ liệu, ví dụ: female và male.")

    for class_dir in class_dirs:
        label = class_dir.name
        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                items.append((image_path, label))

    if not items:
        raise ValueError("Không tìm thấy ảnh hợp lệ trong data/raw.")

    return items


def _copy_files(file_paths: Sequence[Path], labels: Sequence[str], split_dir: Path) -> None:
    for src, label in zip(file_paths, labels):
        dst_dir = split_dir / label
        dst_dir.mkdir(parents=True, exist_ok=True)

        dst_path = dst_dir / src.name
        if dst_path.exists():
            base, ext = src.stem, src.suffix
            i = 1
            while (dst_dir / f"{base}_{i}{ext}").exists():
                i += 1
            dst_path = dst_dir / f"{base}_{i}{ext}"

        shutil.copy2(src, dst_path)


def split_and_copy_dataset(
    raw_dir: str | Path,
    processed_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, int]:
    """Chia dữ liệu thành train/val/test và copy sang data/processed."""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("Tổng train_ratio + val_ratio + test_ratio phải bằng 1.0")

    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    items = _collect_images(raw_dir)
    paths = [p for p, _ in items]
    labels = [l for _, l in items]

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths,
        labels,
        test_size=(1 - train_ratio),
        random_state=seed,
        stratify=labels,
    )

    val_portion = val_ratio / (val_ratio + test_ratio)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=(1 - val_portion),
        random_state=seed,
        stratify=temp_labels,
    )

    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    (processed_dir / "train").mkdir(parents=True, exist_ok=True)
    (processed_dir / "val").mkdir(parents=True, exist_ok=True)
    (processed_dir / "test").mkdir(parents=True, exist_ok=True)

    _copy_files(train_paths, train_labels, processed_dir / "train")
    _copy_files(val_paths, val_labels, processed_dir / "val")
    _copy_files(test_paths, test_labels, processed_dir / "test")

    return {
        "train": len(train_paths),
        "val": len(val_paths),
        "test": len(test_paths),
        "total": len(items),
    }


def create_data_generators(processed_dir: str | Path, img_size: int = 128, batch_size: int = 32):
    """Tạo generator cho train/val/test theo tuần 2 & tuần 4."""
    processed_dir = Path(processed_dir)

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    eval_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        directory=str(processed_dir / "train"),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
    )

    val_gen = eval_datagen.flow_from_directory(
        directory=str(processed_dir / "val"),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
    )

    test_gen = eval_datagen.flow_from_directory(
        directory=str(processed_dir / "test"),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train_gen, val_gen, test_gen
