from app.stages.base import StageResult
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd

class EvaluateStage:
    name = "evaluate"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        module = ctx.module_name("evaluate")
        if not module:
            return StageResult({"skipped": True})

        out_json = ctx.workspace / "metrics.json"
        cmd = ["python", "-m", module, "--workspace", str(ctx.workspace), "--out", str(out_json)]
        res = await run_cmd(cmd, timeout_s=ctx.config.get("evaluate_timeout_s", 1200))
        if res.code != 0:
            raise RuntimeError(f"evaluate failed (code={res.code}): {res.stderr[-800:]}")
        return StageResult({"metrics_json": str(out_json), "stdout_tail": res.stdout, "stderr_tail": res.stderr})
