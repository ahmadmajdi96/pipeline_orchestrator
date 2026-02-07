import json
from app.stages.base import StageResult
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd

class TrainStage:
    name = "train"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        module = ctx.module_name("train")
        if not module:
            raise RuntimeError("Missing config.modules.train")

        out_dir = ctx.workspace / "train_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        train_cfg = ctx.workspace / "train_config.json"
        train_cfg.write_text(json.dumps(ctx.config.get("training", {}), ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = ["python", "-m", module, "--config", str(train_cfg), "--out_dir", str(out_dir)]
        res = await run_cmd(cmd, timeout_s=ctx.config.get("train_timeout_s", 3600))
        if res.code != 0:
            raise RuntimeError(f"training failed (code={res.code}): {res.stderr[-800:]}")
        return StageResult({"train_out_dir": str(out_dir), "train_config": str(train_cfg), "stdout_tail": res.stdout, "stderr_tail": res.stderr})
