"""Evaluate the trained detector on the validation split.

    uv run python evaluate.py [--weights runs/tank_detector/weights/best.pt]
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights", default=str(HERE / "runs" / "tank_detector" / "weights" / "best.pt")
    )
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(data=str(HERE / "datasets" / "tanks" / "data.yaml"))
    print(f"mAP50:     {metrics.box.map50:.3f}")
    print(f"mAP50-95:  {metrics.box.map:.3f}")
    print(f"precision: {metrics.box.mp:.3f}")
    print(f"recall:    {metrics.box.mr:.3f}")


if __name__ == "__main__":
    main()
