import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple, Optional

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_annotation_line(line: str) -> Optional[Tuple[List[int], str]]:
    """Extract axis-aligned bbox and transcription from an annotation line.

    Expected format (official SROIE):
        x1,y1,x2,y2,x3,y3,x4,y4,text

    Returns:
        (bbox, text) where bbox = [xmin, ymin, xmax, ymax] or ``None``
        if the line cannot be parsed/contains empty text.
    """

    clean = line.strip("\ufeff\n\r ")
    if not clean:
        return None

    parts = [p.strip() for p in clean.split(",")]

    if len(parts) < 9:
        return None

    coord_parts = parts[:8]
    text = ",".join(parts[8:]).strip()

    if not text:
        return None

    try:
        coords = list(map(float, coord_parts))
    except ValueError:
        return None

    xs = coords[0::2]
    ys = coords[1::2]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    if xmax <= xmin or ymax <= ymin:
        return None

    bbox = [int(round(xmin)), int(round(ymin)), int(round(xmax)), int(round(ymax))]
    return bbox, text


def build_manifest(images_dir: Path, ann_dir: Path) -> List[dict]:
    """Create manifest entries linking image paths to transcription labels."""
    entries: List[dict] = []

    ann_files = sorted(ann_dir.glob("**/*.txt"))
    if not ann_files:
        raise FileNotFoundError(f"Không tìm thấy file nhãn trong {ann_dir}")

    for ann_path in ann_files:
        stem = ann_path.stem

        # Thử nhiều phần mở rộng ảnh phổ biến
        image_path = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
            candidate = images_dir / f"{stem}{ext}"
            if candidate.exists():
                image_path = candidate
                break

        if image_path is None:
            # Một số bộ sau khi crop sẽ đặt ảnh trong cùng thư mục với nhãn
            sibling = ann_path.with_suffix(".jpg")
            if sibling.exists():
                image_path = sibling
            else:
                print(f"[WARN] Không tìm thấy ảnh khớp với {ann_path.name}")
                continue

        with ann_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()

        if not lines:
            print(f"[WARN] File {ann_path.name} không có nội dung")
            continue

        resolved_image_path = image_path.resolve()

        for line in lines:
            parsed = parse_annotation_line(line)
            if not parsed:
                continue

            bbox, text = parsed

            entries.append({
                "image_path": resolved_image_path.as_posix(),
                "label": text,
                "bbox": bbox
            })

    if not entries:
        raise RuntimeError("Không tạo được manifest nào – kiểm tra lại định dạng nhãn.")

    return entries


def split_entries(entries: List[dict], train_ratio: float, seed: int) -> Tuple[List[dict], List[dict]]:
    shuffled = entries.copy()
    random.Random(seed).shuffle(shuffled)

    split_idx = int(len(shuffled) * train_ratio)
    train_entries = shuffled[:split_idx]
    val_entries = shuffled[split_idx:]

    return train_entries, val_entries


def save_manifest(entries: List[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn hoá SROIE recognition dataset -> JSONL manifest")
    parser.add_argument("--images", type=Path, default=Path("data/raw/sroie/images"),
                        help="Thư mục chứa ảnh (mặc định: data/raw/sroie/images)")
    parser.add_argument("--annotations", type=Path, default=Path("data/raw/sroie/annotations"),
                        help="Thư mục chứa file nhãn .txt")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/sroie"),
                        help="Thư mục lưu manifest JSONL")
    parser.add_argument("--train-ratio", type=float, default=0.9,
                        help="Tỉ lệ dữ liệu train so với tổng (mặc định 0.9)")
    parser.add_argument("--seed", type=int, default=42, help="Seed cho random split")

    args = parser.parse_args()

    train_entries, val_entries = split_entries(
        build_manifest(args.images, args.annotations),
        train_ratio=args.train_ratio,
        seed=args.seed
    )

    train_manifest = args.output_dir / "train_manifest.jsonl"
    val_manifest = args.output_dir / "val_manifest.jsonl"

    save_manifest(train_entries, train_manifest)
    save_manifest(val_entries, val_manifest)

    print(f"Train manifest: {train_manifest} ({len(train_entries)} samples)")
    print(f"Val manifest:   {val_manifest} ({len(val_entries)} samples)")


if __name__ == "__main__":
    main()
