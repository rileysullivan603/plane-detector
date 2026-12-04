"""Split the flat images/ + labels/ folders into a YOLO train/valid/test layout.

The repo ships 727 images and matching YOLO label files in flat folders, but
training needs a proper split. This writes a `dataset/` tree and a `data.yaml`
that the training script points at.

Usage:
    python prepare_dataset.py
    python prepare_dataset.py --train 0.8 --val 0.1 --test 0.1 --seed 0
"""

import argparse
import os
import random
import shutil

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="images")
    parser.add_argument("--labels", default="labels")
    parser.add_argument("--out", default="dataset")
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    assert abs(args.train + args.val + args.test - 1.0) < 1e-6, "splits must sum to 1.0"

    images = [f for f in os.listdir(args.images) if os.path.splitext(f)[1].lower() in IMG_EXTS]
    images.sort()
    random.seed(args.seed)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * args.train)
    n_val = int(n * args.val)
    splits = {
        "train": images[:n_train],
        "valid": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    for split, files in splits.items():
        img_dir = os.path.join(args.out, split, "images")
        lbl_dir = os.path.join(args.out, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        copied = 0
        for img in files:
            stem = os.path.splitext(img)[0]
            label = stem + ".txt"
            src_lbl = os.path.join(args.labels, label)
            shutil.copy2(os.path.join(args.images, img), os.path.join(img_dir, img))
            # A missing label file means "no objects", which is valid for YOLO.
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, os.path.join(lbl_dir, label))
            copied += 1
        print(f"{split}: {copied} images")

    out_abs = os.path.abspath(args.out)
    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {out_abs}\n")
        f.write("train: train/images\n")
        f.write("val: valid/images\n")
        f.write("test: test/images\n\n")
        f.write("nc: 1\n")
        f.write("names: ['airplane']\n")
    print(f"Wrote {yaml_path}")


if __name__ == "__main__":
    main()
