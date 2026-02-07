from app.stages.base import StageResult
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd

class SegmentStage:
    name = "segment"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        out_json = ctx.workspace / "segments.json"
        module = ctx.module_name("segment")
        if not module:
            raise RuntimeError("Missing config.modules.segment")

        cmd = ["python", "-m", module, "--image", str(ctx.input_path), "--out", str(out_json)]
        res = await run_cmd(cmd, timeout_s=ctx.config.get("segment_timeout_s", 300))

        if res.code != 0:
            raise RuntimeError(f"segmentation failed (code={res.code}): {res.stderr[-800:]}")
        return StageResult({"segments_json": str(out_json), "stdout_tail": res.stdout, "stderr_tail": res.stderr})
