import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

@dataclass(frozen=True)
class AugParams:
    brightness: float
    contrast: float
    color: float
    hue_shift: float
    flip: str


def _shift_hue(img: Image.Image, shift: float) -> Image.Image:
    # shift is in [-0.5, 0.5] roughly, relative to hue channel range 0-255
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")

    alpha = None
    if img.mode == "RGBA":
        alpha = img.getchannel("A")
        img = img.convert("RGB")

    hsv = img.convert("HSV")
    h, s, v = hsv.split()
    delta = int(shift * 255) % 255
    h = h.point(lambda x: (x + delta) % 255)
    hsv = Image.merge("HSV", (h, s, v))
    rgb = hsv.convert("RGB")

    if alpha is not None:
        r, g, b = rgb.split()
        return Image.merge("RGBA", (r, g, b, alpha))
    return rgb


def _apply_augments(img: Image.Image, params: AugParams) -> Image.Image:
    out = img
    if params.flip == "horizontal":
        out = ImageOps.mirror(out)
    elif params.flip == "vertical":
        out = ImageOps.flip(out)

    out = ImageEnhance.Brightness(out).enhance(params.brightness)
    out = ImageEnhance.Contrast(out).enhance(params.contrast)
    out = ImageEnhance.Color(out).enhance(params.color)
    out = _shift_hue(out, params.hue_shift)
    return out


def _load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8") or "{}")


def _default_ranges() -> dict[str, tuple[float, float]]:
    return {
        "brightness": (0.7, 1.3),
        "contrast": (0.7, 1.3),
        "color": (0.7, 1.3),
        "hue": (-0.12, 0.12),
    }


def _build_params(rng: random.Random, cfg: dict[str, Any], count: int) -> list[AugParams]:
    ranges = _default_ranges()
    for key in ("brightness", "contrast", "color", "hue"):
        if isinstance(cfg.get(key), (list, tuple)) and len(cfg[key]) == 2:
            ranges[key] = (float(cfg[key][0]), float(cfg[key][1]))

    flips = cfg.get("flips") or ["none", "horizontal", "vertical"]
    if not isinstance(flips, list) or not flips:
        flips = ["none"]

    params: list[AugParams] = []
    for _ in range(count):
        params.append(AugParams(
            brightness=rng.uniform(*ranges["brightness"]),
            contrast=rng.uniform(*ranges["contrast"]),
            color=rng.uniform(*ranges["color"]),
            hue_shift=rng.uniform(*ranges["hue"]),
            flip=rng.choice(flips),
        ))
    if params and any(f in flips for f in ("horizontal", "vertical")):
        if all(p.flip == "none" for p in params):
            forced = "horizontal" if "horizontal" in flips else "vertical"
            p0 = params[0]
            params[0] = AugParams(
                brightness=p0.brightness,
                contrast=p0.contrast,
                color=p0.color,
                hue_shift=p0.hue_shift,
                flip=forced,
            )
    return params


def _save_image(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        img = img.convert("RGB")
        img.save(path, quality=92, optimize=True)
    else:
        img.save(path)


def _load_segments(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    crops = data.get("crops") or []
    if not isinstance(crops, list):
        raise RuntimeError("segments.json invalid: crops must be a list")
    return crops


def _rel_or_abs(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    segments_path = Path(args.segments)
    config_path = Path(args.config)
    out_dir = Path(args.out_dir)

    cfg = _load_config(config_path)
    per_image = int(cfg.get("per_image") or 5)
    seed = int(cfg.get("seed") or 1337)
    rng = random.Random(seed)

    crops = _load_segments(segments_path)
    workspace_root = out_dir.parent
    manifest = {
        "per_image": per_image,
        "total_inputs": 0,
        "total_outputs": 0,
        "outputs": [],
    }

    for idx, item in enumerate(crops, start=1):
        src_path = Path(str(item.get("path") or ""))
        if not src_path.exists() or src_path.suffix.lower() not in IMAGE_EXTS:
            continue

        manifest["total_inputs"] += 1
        params_list = _build_params(rng, cfg, per_image)
        with Image.open(src_path) as img:
            for aug_idx, params in enumerate(params_list, start=1):
                out_img = _apply_augments(img, params)
                ext = src_path.suffix.lower() or ".jpg"
                out_name = f"{idx:05d}_{src_path.stem}_aug{aug_idx:02d}{ext}"
                out_path = out_dir / out_name
                _save_image(out_img, out_path)

                manifest["outputs"].append({
                    "source": str(src_path),
                    "source_rel": _rel_or_abs(src_path, workspace_root),
                    "output": str(out_path),
                    "output_rel": _rel_or_abs(out_path, workspace_root),
                    "brightness": params.brightness,
                    "contrast": params.contrast,
                    "color": params.color,
                    "hue_shift": params.hue_shift,
                    "flip": params.flip,
                })
                manifest["total_outputs"] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
