"""Build a YOLO training dataset from the backend's label export.

Input:  data/training_export/{images,labels}  — chip PNGs + chip-space YOLO
        labels written by POST /api/export/labels (OSM-bootstrapped boxes with
        human review corrections already applied).
Output: training/datasets/tanks/{images,labels}/{train,val} + data.yaml

Chips are 10 m/px, so an 80 m tank is ~8 px — too small for a 640 detector
head. We upsample 4x (matching UPSAMPLE in backend app/cv/detector.py) and
tile into overlapping 640-px crops. Split is by source scene, never by tile,
so no scene leaks across train/val.

    uv run python build_dataset.py
"""

import hashlib
import shutil
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
EXPORT = REPO / "data" / "training_export"
OUT = Path(__file__).resolve().parent / "datasets" / "tanks"

UPSAMPLE = 4
TILE = 640
STRIDE = 512
VAL_FRACTION = 0.2
KEEP_EMPTY_TILES = 0.1  # a few pure-background tiles reduce false positives


def _split_for(stem: str) -> str:
    digest = int(hashlib.sha1(stem.encode()).hexdigest(), 16) % 100
    return "val" if digest < VAL_FRACTION * 100 else "train"


def _load_labels(path: Path) -> list[tuple[float, float, float, float]]:
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            _, cx, cy, w, h = parts
            boxes.append((float(cx), float(cy), float(w), float(h)))
    return boxes


def build() -> None:
    if not EXPORT.exists():
        raise SystemExit(
            f"no export at {EXPORT} — run the backend and POST /api/export/labels first"
        )
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    n_tiles = {"train": 0, "val": 0}
    n_boxes = 0
    for img_path in sorted((EXPORT / "images").glob("*.png")):
        lbl_path = EXPORT / "labels" / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        split = _split_for(img_path.stem)
        img = Image.open(img_path).convert("RGB")
        big = img.resize((img.width * UPSAMPLE, img.height * UPSAMPLE), Image.BICUBIC)
        W, H = big.size
        # chip-normalized -> upsampled-pixel boxes
        boxes_px = [
            (cx * W, cy * H, w * W, h * H) for cx, cy, w, h in _load_labels(lbl_path)
        ]
        empty_kept = 0
        for ty in range(0, max(H - TILE, 1), STRIDE):
            for tx in range(0, max(W - TILE, 1), STRIDE):
                tile_boxes = []
                for cx, cy, w, h in boxes_px:
                    if tx <= cx < tx + TILE and ty <= cy < ty + TILE:
                        tile_boxes.append(
                            f"0 {(cx - tx) / TILE:.6f} {(cy - ty) / TILE:.6f} "
                            f"{min(w, TILE) / TILE:.6f} {min(h, TILE) / TILE:.6f}"
                        )
                if not tile_boxes:
                    empty_kept += 1
                    if empty_kept > KEEP_EMPTY_TILES * 10:
                        continue
                stem = f"{img_path.stem}_{tx}_{ty}"
                big.crop((tx, ty, tx + TILE, ty + TILE)).save(
                    OUT / "images" / split / f"{stem}.png"
                )
                (OUT / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(tile_boxes), encoding="utf-8"
                )
                n_tiles[split] += 1
                n_boxes += len(tile_boxes)

    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: storage_tank\n",
        encoding="utf-8",
    )
    print(f"dataset ready: {OUT}")
    print(f"  tiles: {n_tiles}, boxes: {n_boxes}")


if __name__ == "__main__":
    build()
