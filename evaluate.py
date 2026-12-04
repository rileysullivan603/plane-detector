"""Evaluate weights on a dataset split.

Default mode uses Ultralytics' built-in validator (P / R / mAP) per weights file.
--combined scores the full PlaneDetector (aerial + general models merged) with
simple IoU>=0.5 matching, and also reports the mean confidence of correct hits.

Usage:
    python evaluate.py --weights my_model/train/weights/best.pt --imgsz 480 640
    python evaluate.py --combined --weights my_model/train/weights/best.pt
"""

import argparse
import glob
import os

import cv2
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO


def validate(args):
    print(f"{'weights':55} {'imgsz':>5} {'P':>6} {'R':>6} {'mAP50':>6} {'mAP50-95':>8}")
    for w in args.weights:
        model = YOLO(w)
        for sz in args.imgsz:
            m = model.val(data=args.data, split=args.split, imgsz=sz,
                          batch=8, plots=False, verbose=False)
            print(f"{w:55} {sz:>5} {m.box.mp:6.3f} {m.box.mr:6.3f} "
                  f"{m.box.map50:6.3f} {m.box.map:8.3f}")


def load_labels(label_path, w, h):
    boxes = []
    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h])
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def score_detector(detector, split_dir):
    tp = fp = fn = 0
    hit_confs = []
    for img_path in sorted(glob.glob(os.path.join(split_dir, "images", "*"))):
        img = cv2.imread(img_path)
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gt = load_labels(os.path.join(split_dir, "labels", stem + ".txt"),
                         img.shape[1], img.shape[0])
        dets, _ = detector.detect(img)
        dets.sort(key=lambda d: -d["confidence"])
        pred = torch.tensor([d["bbox"] for d in dets], dtype=torch.float32).reshape(-1, 4)

        matched = set()
        if len(pred) and len(gt):
            ious = box_iou(pred, gt)
            for i, det in enumerate(dets):
                j = int(ious[i].argmax())
                if ious[i, j] >= 0.5 and j not in matched:
                    matched.add(j)
                    tp += 1
                    hit_confs.append(det["confidence"])
                else:
                    fp += 1
        else:
            fp += len(pred)
        fn += len(gt) - len(matched)

    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    c = sum(hit_confs) / len(hit_confs) if hit_confs else 0.0
    return p, r, c, tp, fp, fn


def combined(args):
    from detector import PlaneDetector

    split_dir = os.path.join(os.path.dirname(args.data), args.split)
    print(f"{'detector':55} {'P':>6} {'R':>6} {'hit conf':>8} {'TP':>5} {'FP':>5} {'FN':>5}")
    for w in args.weights:
        for use_general in (False, True):
            det = PlaneDetector(aerial_path=w, use_general=use_general)
            label = f"{w} {'+ general' if use_general else '(aerial only)'}"
            p, r, c, tp, fp, fn = score_detector(det, split_dir)
            print(f"{label:55} {p:6.3f} {r:6.3f} {c:8.0%} {tp:5} {fp:5} {fn:5}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640])
    parser.add_argument("--combined", action="store_true")
    args = parser.parse_args()
    combined(args) if args.combined else validate(args)


if __name__ == "__main__":
    main()
