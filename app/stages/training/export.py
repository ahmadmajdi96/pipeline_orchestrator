from app.stages.base import StageResult
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd

class ExportStage:
    name = "export"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        module = ctx.module_name("export")
        if not module:
            return StageResult({"skipped": True})

        out_dir = ctx.workspace / "export"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["python", "-m", module, "--workspace", str(ctx.workspace), "--out_dir", str(out_dir)]
        res = await run_cmd(cmd, timeout_s=ctx.config.get("export_timeout_s", 1200))
        if res.code != 0:
            raise RuntimeError(f"export failed (code={res.code}): {res.stderr[-800:]}")
        return StageResult({"export_dir": str(out_dir), "stdout_tail": res.stdout, "stderr_tail": res.stderr})
