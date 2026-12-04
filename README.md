# Plane Detector

Airplane detection for both **satellite imagery** and **everyday photos**, built on YOLO11 and served through a small Flask web app.

![Web app](docs/ui.png)

## Results

The original model was a YOLO11s fine-tuned on 727 top-down satellite images. Retraining it with resolution and augmentation choices aimed at small overhead objects improved every metric:

| Satellite model (best checkpoint, held-out validation images) | Original | Retrained |
|---|---|---|
| Recall | 0.71 | **0.87** |
| mAP50 | 0.85 | **0.93** |
| mAP50-95 | 0.44 | **0.50** |

The two runs were validated on different random splits of the same dataset, so treat the comparison as indicative rather than exact. On a separate held-out test split, the retrained model reaches 0.92 precision and 0.93 recall.

| Original model | Retrained model |
|---|---|
| ![Original model on Dubai airport](docs/dubai_old.png) | ![Retrained model on Dubai airport](docs/dubai_new.png) |

*The retrained model also finds the plane cut off at the right edge.*

The satellite-only model barely worked on normal photos: across 7 real-world test photos it produced just 2 detections, at 33–43% confidence. Adding a second, general-purpose model (below) found planes in 6 of the 7 photos, at up to 95% confidence.

![Detection on a photo of a plane in flight](docs/photo_detection.jpg)

## How it works

**Two models, one answer.** The training data is almost entirely overhead satellite imagery, so the fine-tuned model has essentially never seen a plane from the side. Rather than collect and label a new dataset, `detector.py` runs two models on every image:

- **Aerial model:** the fine-tuned YOLO11s (`my_model/train_v2/weights/best.pt`), run at the image size it was trained at (512px).
- **General model:** a stock COCO-pretrained YOLO11m, restricted to COCO's `airplane` class, which covers ground-level and in-flight photos.

**Merging detections.** The two models' boxes are pooled and deduplicated with non-maximum suppression (NMS). NMS alone misses one failure mode: one model boxes only the *tail* of a plane while the other boxes the whole plane. Those boxes overlap too little to count as duplicates. A second pass removes any box that is more than 70% contained inside a higher-confidence box *from the other model*. The rule deliberately skips boxes from the same model, because there a box inside another box is usually a real plane parked behind the one in front.

**Training.** `train.py` fine-tunes from COCO weights at 512px, which is 2× the 256px source images, so small planes cover more pixels. Because overhead shots have no fixed "up", vertical flips are used alongside horizontal ones, plus mosaic and mixup augmentation, a cosine learning-rate schedule, and early stopping. Training ran 60 epochs on a laptop CPU, about 4.5 hours.

**Evaluation.** `evaluate.py` has two modes: Ultralytics' built-in validator (precision, recall, mAP), and a `--combined` mode that scores the full two-model detector by matching predicted boxes to ground truth at IoU ≥ 0.5, and also reports average confidence on correct detections. During evaluation, the original model turned out to score suspiciously well (0.97 recall) on the new test split. That split was drawn from the same 727 images it had originally trained on, so the before-and-after comparison above uses only images each model had not seen during training.

## Project structure

```
app.py                 Flask server: serves the page, POST /detect returns boxes + annotated image
detector.py            Two-model detector, detection merging, and box drawing
templates/index.html   Single-page frontend (vanilla JS/CSS)
my_model/yolo_detect.py  CLI for images, folders, video, and webcams, with ByteTrack tracking
train.py               Training script
prepare_dataset.py     Splits images/ + labels/ into train/valid/test
evaluate.py            Model evaluation (built-in validator or combined detector)
compare_photos.py      Side-by-side aerial-only vs combined detector on a folder of photos
my_model/train/        Original training run (metrics and plots)
my_model/train_v2/     Retrained run (metrics, plots, and the weights the app uses)
images/, labels/       Dataset (YOLO format)
```

## Quickstart

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 and choose an image (or drag one onto the page). The general model (`yolo11m.pt`) downloads automatically on first run.

### API

```bash
curl -F "file=@plane.jpg" -F "conf=0.25" http://127.0.0.1:5000/detect
```

Returns JSON with `count`, a `detections` list (`confidence`, `bbox` in pixel `xyxy`, and `source`: `aerial` or `general`), and the annotated image as a base64 data URL.

### Command line (video and webcam)

```bash
python my_model/yolo_detect.py --model my_model/train_v2/weights/best.pt --source video.mp4 --thresh 0.4
python my_model/yolo_detect.py --model my_model/train_v2/weights/best.pt --source usb0
```

For video and camera sources, it uses ByteTrack so each plane keeps a stable ID across frames. The CLI runs the aerial model only.

### Retraining

```bash
python prepare_dataset.py                       # writes dataset/ with an 80/10/10 split
python train.py --model yolo11s.pt --imgsz 512 --epochs 60
python evaluate.py --combined --weights runs/detect/train_v2/weights/best.pt
```

A GPU is strongly recommended. The same run takes minutes on a free Google Colab T4 instead of hours on a CPU.

## Limitations

- Very small or poorly lit planes (for example, a night landing in fog) are still missed.
- Running two models roughly doubles inference time compared with one.
- The general model is used as-is from COCO and was not fine-tuned on aircraft photos.

## Credits and licenses

- **Dataset:** [planes-4e1ej-jwaaj](https://universe.roboflow.com/sull/planes-4e1ej-jwaaj/dataset/1) by Roboflow user *sull*, licensed CC BY 4.0.
- **Models and training:** [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), licensed AGPL-3.0.
- **CLI script:** based on EdjeElectronics' YOLO deployment script.
- **Example photo:** *Stargazer and Pegasus F43 in flight over Atlantic* (NASA, KSC-20161212-PH LAL01 0009), public domain.
