from app.stages.base import StageResult
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd

class PrepareStage:
    name = "prepare"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        module = ctx.module_name("prepare")
        if not module:
            # optional; allow skipping if not configured
            return StageResult({"skipped": True})

        out_dir = ctx.workspace / "prepared"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["python", "-m", module, "--in", str(ctx.input_path), "--out_dir", str(out_dir)]
        res = await run_cmd(cmd, timeout_s=ctx.config.get("prepare_timeout_s", 600))
        if res.code != 0:
            raise RuntimeError(f"prepare failed (code={res.code}): {res.stderr[-800:]}")
        return StageResult({"prepared_dir": str(out_dir), "stdout_tail": res.stdout, "stderr_tail": res.stderr})
