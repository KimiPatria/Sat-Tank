# Detector training (offline)

This directory is a **separate environment** from the backend, on purpose:

- it depends on `torch` + `ultralytics`; the backend depends only on `onnxruntime`
- it reads files the backend exported; it never touches the backend's database
- its output is a single frozen artifact: `../models/tank_detector.onnx`

The live system can never train — that boundary is structural, not a convention.

## The label loop

1. Backend bootstraps tank boxes from OpenStreetMap footprints (weak labels).
2. Humans review flagged detections in the web UI (confirm / reject / adjust).
3. `POST /api/export/labels` writes `data/training_export/` with corrections applied.
4. `build_dataset.py` upsamples chips 4x and tiles them into 640-px YOLO crops.
5. `train.py` fine-tunes YOLO11n and exports ONNX to `models/`.
6. Restart the backend — it now detects tanks instead of relying on OSM alone.

## Commands

```bash
uv sync                          # installs torch — big download, one time
uv run python build_dataset.py
uv run python train.py --epochs 60
uv run python evaluate.py
```

CPU training works (YOLO11n is small and the dataset is a few hundred tiles);
a GPU just makes it faster.
