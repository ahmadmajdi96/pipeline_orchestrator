import json
import zipfile
from pathlib import Path, PurePosixPath

from app.orchestrator.context import PipelineContext
from app.stages.base import StageResult

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _collect_images(root: Path) -> list[Path]:
    paths: list[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            paths.append(path)
    return sorted(paths)


def _is_within_base(path: Path, base: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(base.resolve(strict=False))
        return True
    except ValueError:
        return False


def _safe_extract_zip(zip_path: Path, out_dir: Path) -> int:
    if not zip_path.exists():
        raise RuntimeError(f"zip file not found: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(f"not a zip file: {zip_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        safe_members: list[zipfile.ZipInfo] = []
        for member in zf.infolist():
            if member.is_dir():
                continue

            member_path = PurePosixPath(member.filename.replace("\\", "/"))
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"unsafe path in zip: {member.filename}")
            if member_path.parts and member_path.parts[0] == "__MACOSX":
                continue

            dest = out_dir / Path(*member_path.parts)
            if not _is_within_base(dest, out_dir):
                raise RuntimeError(f"unsafe extract target: {member.filename}")

            safe_members.append(member)

        zf.extractall(out_dir, members=safe_members)
        return len(safe_members)


class ExtractZipStage:
    name = "extract_zip"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        out_dir = ctx.workspace / "input"
        extracted = _safe_extract_zip(ctx.input_path, out_dir)
        return StageResult({"input_dir": str(out_dir), "extracted_files": extracted})


class BuildSegmentsStage:
    name = "list_images"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        input_dir = ctx.workspace / "input"
        if not input_dir.exists():
            raise RuntimeError("input directory not found (extract_zip likely failed)")

        images = _collect_images(input_dir)
        if not images:
            raise RuntimeError("no images found in extracted zip")

        segments_path = ctx.workspace / "segments.json"
        crops = []
        for idx, path in enumerate(images, start=1):
            crops.append({"id": f"img_{idx:05d}", "path": str(path)})

        segments = {"crops": crops}
        segments_path.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")

        return StageResult({"segments_json": str(segments_path), "images_total": len(images)})
