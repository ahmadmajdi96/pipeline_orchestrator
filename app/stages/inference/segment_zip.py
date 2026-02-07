import json
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd
from app.stages.base import StageResult

class SegmentZipStage:
    name = "segment_zip"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        module = ctx.module_name("segment_zip") or ctx.module_name("segmentation")
        if not module:
            raise RuntimeError("Missing config.modules.segment_zip")

        images_dir = ctx.workspace / "input"
        if not images_dir.exists():
            raise RuntimeError("input directory not found (extract_zip likely failed)")

        crops_dir = ctx.workspace / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        out_json = ctx.workspace / "detections.json"
        seg_cfg = ctx.workspace / "segment_config.json"
        seg_cfg.write_text(json.dumps(ctx.config.get("segmentation", {}), ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            "python",
            "-m",
            module,
            "--images_dir",
            str(images_dir),
            "--out",
            str(out_json),
            "--crops_dir",
            str(crops_dir),
            "--config",
            str(seg_cfg),
        ]
        res = await run_cmd(cmd, timeout_s=ctx.config.get("segment_zip_timeout_s", 600))
        if res.code != 0:
            raise RuntimeError(f"segmentation failed (code={res.code}): {res.stderr[-800:]}")

        return StageResult({
            "detections_json": str(out_json),
            "crops_dir": str(crops_dir),
            "segment_config": str(seg_cfg),
            "stdout_tail": res.stdout,
            "stderr_tail": res.stderr,
        })
