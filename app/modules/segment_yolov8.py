import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

try:
    from ultralytics import YOLO
except Exception as exc:  # pragma: no cover - runtime dependency
    YOLO = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass(frozen=True)
class SegConfig:
    model: str
    conf: float
    iou: float
    device: str
    imgsz: int
    max_det: int
    classes: list[int] | None


def _collect_images(root: Path) -> list[Path]:
    images = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            images.append(path)
    return sorted(images)


def _load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8") or "{}")


def _parse_config(cfg: dict[str, Any]) -> SegConfig:
    classes = cfg.get("classes")
    if isinstance(classes, list):
        classes = [int(x) for x in classes]
    else:
        classes = None

    return SegConfig(
        model=str(cfg.get("model") or "yolov8n.pt"),
        conf=float(cfg.get("conf") or 0.25),
        iou=float(cfg.get("iou") or 0.7),
        device=str(cfg.get("device") or "cpu"),
        imgsz=int(cfg.get("imgsz") or 640),
        max_det=int(cfg.get("max_det") or 300),
        classes=classes,
    )


def _sanitize_label(label: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label)


def _rel_or_abs(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path)


def _clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int]:
    x1i = max(0, min(int(x1), w - 1))
    y1i = max(0, min(int(y1), h - 1))
    x2i = max(0, min(int(x2), w - 1))
    y2i = max(0, min(int(y2), h - 1))
    if x2i <= x1i:
        x2i = min(w - 1, x1i + 1)
    if y2i <= y1i:
        y2i = min(h - 1, y1i + 1)
    return x1i, y1i, x2i, y2i


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--crops_dir", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    if YOLO is None:
        raise RuntimeError(f"ultralytics not installed: {_IMPORT_ERROR}")

    images_dir = Path(args.images_dir)
    out_path = Path(args.out)
    crops_dir = Path(args.crops_dir)
    cfg = _parse_config(_load_config(Path(args.config)))

    images = _collect_images(images_dir)
    if not images:
        raise RuntimeError("no images found in images_dir")

    model = YOLO(cfg.model)

    workspace_root = images_dir.parent
    detections = {
        "model": cfg.model,
        "conf": cfg.conf,
        "iou": cfg.iou,
        "imgsz": cfg.imgsz,
        "device": cfg.device,
        "total_images": len(images),
        "total_objects": 0,
        "images": [],
    }

    for img_idx, img_path in enumerate(images, start=1):
        results = model.predict(
            source=str(img_path),
            conf=cfg.conf,
            iou=cfg.iou,
            device=cfg.device,
            imgsz=cfg.imgsz,
            max_det=cfg.max_det,
            classes=cfg.classes,
            verbose=False,
        )
        res = results[0]
        names = res.names or {}

        with Image.open(img_path) as img:
            img = img.convert("RGB")
            w, h = img.size

            objects = []
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes
                for obj_idx in range(len(boxes)):
                    box = boxes[obj_idx]
                    xyxy = box.xyxy[0].tolist()
                    x1, y1, x2, y2 = _clamp_box(xyxy[0], xyxy[1], xyxy[2], xyxy[3], w, h)
                    conf = float(box.conf[0]) if box.conf is not None else 0.0
                    cls_id = int(box.cls[0]) if box.cls is not None else -1
                    label = names.get(cls_id, str(cls_id))

                    crop = img.crop((x1, y1, x2, y2))
                    label_safe = _sanitize_label(str(label))
                    crop_name = f"{img_idx:05d}_{img_path.stem}_obj{obj_idx + 1:03d}_{label_safe}.jpg"
                    crop_path = crops_dir / crop_name
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(crop_path, quality=92, optimize=True)

                    objects.append({
                        "label": label,
                        "class_id": cls_id,
                        "confidence": conf,
                        "bbox": [x1, y1, x2, y2],
                        "crop": str(crop_path),
                        "crop_rel": _rel_or_abs(crop_path, workspace_root),
                    })

            detections["total_objects"] += len(objects)
            detections["images"].append({
                "image": str(img_path),
                "image_rel": _rel_or_abs(img_path, workspace_root),
                "objects": objects,
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(detections, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
