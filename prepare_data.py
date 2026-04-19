from __future__ import annotations

import argparse

from src.data_pipeline import split_and_copy_dataset
from src.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chuẩn bị dữ liệu FaceGenderAI")
    parser.add_argument("--raw-dir", default="data/raw", help="Thư mục dữ liệu gốc")
    parser.add_argument("--processed-dir", default="data/processed", help="Thư mục dữ liệu sau khi chia")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-out", default="outputs/split_stats.json", help="File JSON lưu thống kê chia dữ liệu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = split_and_copy_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    save_json(stats, args.stats_out)
    print("Đã chia dữ liệu thành công:", stats)
    print(f"Đã lưu thống kê vào: {args.stats_out}")


if __name__ == "__main__":
    main()
