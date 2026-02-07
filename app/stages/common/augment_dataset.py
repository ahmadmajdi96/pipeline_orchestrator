import csv
import json
import random
from pathlib import Path

from app.orchestrator.context import PipelineContext
from app.stages.base import StageResult

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _collect_images(root: Path) -> list[Path]:
    paths: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            paths.append(path)
    return sorted(paths)


def _class_from_path(path: Path, base: Path, root_prefix: str | None) -> str:
    try:
        rel = path.relative_to(base)
    except ValueError:
        return "UNKNOWN"
    parts = list(rel.parts)
    if root_prefix and parts and parts[0] == root_prefix:
        parts = parts[1:]
    if not parts:
        return "UNKNOWN"
    return parts[0] or "UNKNOWN"


def _safe_move(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        # If a file exists, overwrite it
        dest.unlink()
    src.replace(dest)


class BuildAugDatasetStage:
    name = "build_aug_dataset"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        input_dir = ctx.workspace / "input"
        if not input_dir.exists():
            raise RuntimeError("input directory not found (extract_zip likely failed)")

        augmented_dir = ctx.workspace / "augmented"
        manifest_path = augmented_dir / "manifest.json"

        crops_dir = ctx.workspace / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        items: list[tuple[Path, str]] = []
        originals = _collect_images(input_dir)

        # Detect a single top-level directory (e.g., catalog/) to skip for class names
        top_levels = {p.relative_to(input_dir).parts[0] for p in originals if p.relative_to(input_dir).parts}
        root_prefix = next(iter(top_levels)) if len(top_levels) == 1 else None

        # Originals
        for path in originals:
            cls = _class_from_path(path, input_dir, root_prefix)
            items.append((path, cls))

        # Augmented outputs (if available)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8") or "{}")
            outputs = manifest.get("outputs") or []
            for row in outputs:
                out_path = Path(str(row.get("output") or ""))
                src_path = Path(str(row.get("source") or ""))
                if not out_path.exists():
                    continue
                cls = _class_from_path(src_path, input_dir, root_prefix)
                items.append((out_path, cls))

        if not items:
            raise RuntimeError("no images found to build dataset")

        # Shuffle and split
        seed = int(ctx.config.get("split_seed", 42))
        rng = random.Random(seed)
        rng.shuffle(items)

        total = len(items)
        n_train = int(total * 0.75)
        n_val = int(total * 0.15)
        n_test = total - n_train - n_val

        splits = (
            ["train"] * n_train +
            ["val"] * n_val +
            ["test"] * n_test
        )

        csv_path = ctx.workspace / "crop_labels.csv"
        with csv_path.open("w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=["filename", "sku_id", "split"])
            writer.writeheader()

            class_counts: dict[str, int] = {}
            for (src_path, cls), split in zip(items, splits, strict=True):
                class_counts[cls] = class_counts.get(cls, 0) + 1
                safe_cls = cls.replace(" ", "_")
                out_name = f"{safe_cls}_{class_counts[cls]:05d}{src_path.suffix.lower()}"
                dest = crops_dir / out_name
                _safe_move(src_path, dest)
                writer.writerow({
                    "filename": out_name,
                    "sku_id": cls,
                    "split": split,
                })

        return StageResult({
            "crops_dir": str(crops_dir),
            "crop_labels_csv": str(csv_path),
            "total_images": total,
            "train": n_train,
            "val": n_val,
            "test": n_test,
        })
