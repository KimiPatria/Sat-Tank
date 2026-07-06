"""Export reviewed detections as a YOLO-format dataset.

The backend owns the DB, so it writes the export; the offline training env
(training/) only reads these files — the two never share code or deps.

Label policy: rejected boxes are dropped, adjusted boxes use the corrected
geometry, confirmed/auto boxes pass through. This is exactly how human review
feeds back into the next detector version.
"""

from sqlmodel import select

from app.config import get_settings
from app.db.models import Correction, Detection, Scene
from app.db.session import session


def export_labels() -> dict:
    settings = get_settings()
    out = settings.data_dir / "training_export"
    img_dir, lbl_dir = out / "images", out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    with session() as s:
        scenes = s.exec(select(Scene)).all()
        n_images = n_boxes = n_adjusted = n_rejected = 0
        for scene in scenes:
            dets = s.exec(select(Detection).where(Detection.scene_id == scene.id)).all()
            if not dets:
                continue
            lines = []
            for d in dets:
                if d.status == "rejected":
                    n_rejected += 1
                    continue
                x, y, w, h = d.x, d.y, d.w, d.h
                if d.status == "adjusted":
                    corr = s.exec(
                        select(Correction)
                        .where(Correction.detection_id == d.id, Correction.action == "adjust")
                        .order_by(Correction.created_at.desc())  # type: ignore[union-attr]
                    ).first()
                    if corr and corr.w:
                        x, y, w, h = corr.x, corr.y, corr.w, corr.h
                        n_adjusted += 1
                # YOLO: class cx cy w h, normalized to image size
                cx, cy = (x + w / 2) / scene.width, (y + h / 2) / scene.height
                lines.append(
                    f"0 {cx:.6f} {cy:.6f} {w / scene.width:.6f} {h / scene.height:.6f}"
                )
                n_boxes += 1
            if not lines:
                continue
            src_png = settings.data_dir / scene.chip_png
            stem = f"{scene.farm_id}_{scene.captured_on.isoformat()}_{scene.id}"
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            dst = img_dir / f"{stem}.png"
            if not dst.exists() and src_png.exists():
                dst.write_bytes(src_png.read_bytes())
            n_images += 1

    return {
        "export_dir": str(out),
        "images": n_images,
        "boxes": n_boxes,
        "adjusted_applied": n_adjusted,
        "rejected_dropped": n_rejected,
    }
