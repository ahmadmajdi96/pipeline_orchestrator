import zipfile
from pathlib import Path

from app.orchestrator.context import PipelineContext
from app.stages.base import StageResult


class ZipDatasetStage:
    name = "zip_dataset"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        crops_dir = ctx.workspace / "crops"
        csv_path = ctx.workspace / "crop_labels.csv"
        if not crops_dir.exists() or not csv_path.exists():
            raise RuntimeError("crops directory or crop_labels.csv not found")

        out_zip = ctx.workspace / "dataset.zip"
        if out_zip.exists():
            out_zip.unlink()

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_path, arcname="crop_labels.csv")
            for path in crops_dir.rglob("*"):
                if path.is_file():
                    arcname = Path("crops") / path.relative_to(crops_dir)
                    zf.write(path, arcname.as_posix())

        return StageResult({"dataset_zip": str(out_zip)})
