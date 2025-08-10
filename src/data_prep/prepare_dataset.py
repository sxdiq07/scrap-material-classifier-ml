import argparse
import shutil
import random
from pathlib import Path
from collections import defaultdict

from sklearn.model_selection import train_test_split
from PIL import Image

ALLOWED_CLASSES = ["plastic", "paper", "metal", "glass", "clothes"]
VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in VALID_IMAGE_EXTS

def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False

def copy_files(file_list, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in file_list:
        shutil.copy2(src, dest_dir / src.name)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="data/raw")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument("--train_size", type=float, default=0.7)
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    class_to_files = defaultdict(list)
    for cls in ALLOWED_CLASSES:
        cls_dir = raw_dir / cls
        if not cls_dir.exists():
            print(f"[WARN] Missing class folder: {cls_dir}")
            cls_dir.mkdir(parents=True, exist_ok=True)
        for p in cls_dir.rglob("*"):
            if p.is_file() and is_image_file(p) and is_valid_image(p):
                class_to_files[cls].append(p)

    for cls, files in class_to_files.items():
        print(f"[INFO] {cls}: {len(files)} images")

    random.seed(args.seed)

    out_train = out_dir / "train"
    out_val = out_dir / "val"
    out_test = out_dir / "test"

    for cls, files in class_to_files.items():
        if not files:
            continue

        train_files, temp_files = train_test_split(
            files, train_size=args.train_size, random_state=args.seed, shuffle=True
        )
        rel_val = args.val_size / (1.0 - args.train_size)
        val_files, test_files = train_test_split(
            temp_files, train_size=rel_val, random_state=args.seed, shuffle=True
        )

        copy_files(train_files, out_train / cls)
        copy_files(val_files, out_val / cls)
        copy_files(test_files, out_test / cls)

    print(f"[DONE] Splits written to: {out_dir}")

if __name__ == "__main__":
    main()