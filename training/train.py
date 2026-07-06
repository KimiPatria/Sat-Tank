"""Train YOLO11n on the tank dataset and export the frozen ONNX the backend
serves. This is the ONLY place model weights are ever produced.

    uv run python train.py [--epochs 60]
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATA = HERE / "datasets" / "tanks" / "data.yaml"
TARGET = HERE.parent / "models" / "tank_detector.onnx"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    if not DATA.exists():
        raise SystemExit("no dataset — run build_dataset.py first")

    model = YOLO("yolo11n.pt")  # smallest variant: chips are simple scenes
    model.train(
        data=str(DATA),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        project=str(HERE / "runs"),
        name="tank_detector",
        exist_ok=True,
    )
    onnx_path = model.export(format="onnx", imgsz=640, opset=12)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx_path, TARGET)
    print(f"frozen model deployed -> {TARGET}")
    print("restart the backend to pick it up (loaded once at startup).")


if __name__ == "__main__":
    main()
