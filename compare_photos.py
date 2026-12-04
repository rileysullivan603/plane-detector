"""Compare the aerial-only detector against the combined detector on a folder of photos.

Annotated outputs are written to <folder>/out/ as old_*.jpg and new_*.jpg.

Usage:
    python compare_photos.py --folder test_photos
"""

import argparse
import glob
import os

import cv2

from detector import PlaneDetector


def avg_conf(dets):
    return sum(d["confidence"] for d in dets) / len(dets) if dets else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="test_photos")
    parser.add_argument("--aerial", default=None, help="aerial weights for both detectors")
    args = parser.parse_args()

    old = PlaneDetector(aerial_path=args.aerial, use_general=False)
    new = PlaneDetector(aerial_path=args.aerial)
    out_dir = os.path.join(args.folder, "out")
    os.makedirs(out_dir, exist_ok=True)

    print(f"aerial weights: {old.aerial_path}")
    print(f"{'photo':12} {'aerial-only':>11} {'avg conf':>8} | {'combined':>8} {'avg conf':>8}")
    for path in sorted(glob.glob(os.path.join(args.folder, "*.jpg"))):
        img = cv2.imread(path)
        od, oimg = old.detect(img)
        nd, nimg = new.detect(img)
        name = os.path.basename(path)
        cv2.imwrite(os.path.join(out_dir, "old_" + name), oimg)
        cv2.imwrite(os.path.join(out_dir, "new_" + name), nimg)
        print(f"{name:12} {len(od):11} {avg_conf(od):8.0%} | {len(nd):8} {avg_conf(nd):8.0%}")


if __name__ == "__main__":
    main()
