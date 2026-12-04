"""Improved training script for the plane detector.

Changes vs. the original run (which was yolo11s, imgsz 480, 40 epochs):
  - imgsz 640      : higher resolution -> much better small/distant-plane recall
  - epochs 150     : the old run plateaued ~epoch 32 only because it stopped at 40
  - patience 30    : real early-stopping so it keeps the genuine best, no wasted epochs
  - model yolo11m  : larger backbone for higher mAP (use yolo11s to stay fast)
  - cos_lr + tuned augmentation for a single small-object class

Run on a GPU machine (e.g. Google Colab) for this to finish in reasonable time.
First create the split with:  python prepare_dataset.py

Usage:
    python train.py
    python train.py --model yolo11s.pt --imgsz 640 --epochs 150 --batch 16
"""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--model", default="yolo11m.pt",
                        help="base weights: yolo11n/s/m/l/x.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default=None,
                        help="e.g. 0 for first GPU, or cpu")
    parser.add_argument("--name", default="train_v2")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        name=args.name,
        workers=args.workers,
        cos_lr=True,
        # The dataset is top-down satellite imagery, so there is no "up":
        # vertical flips are as valid as horizontal ones.
        mosaic=1.0,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        mixup=0.1,
    )

    # Validate the best checkpoint and print the headline metrics.
    metrics = model.val(data=args.data, imgsz=args.imgsz)
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision:{metrics.box.mp:.4f}")
    print(f"Recall:   {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
