import json
from app.stages.base import StageResult
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd

class TrainSkuStage:
    name = "train_sku"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        module = ctx.module_name("train_sku")
        if not module:
            raise RuntimeError("Missing config.modules.train_sku")

        input_dir = ctx.workspace / "input"
        if not input_dir.exists():
            raise RuntimeError("input directory not found (extract_zip likely failed)")

        out_dir = ctx.workspace / "model"
        out_dir.mkdir(parents=True, exist_ok=True)

        train_cfg = ctx.workspace / "train_config.json"
        train_cfg.write_text(json.dumps(ctx.config.get("training", {}), ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            "python",
            "-m",
            module,
            "--dataset_dir",
            str(input_dir),
            "--out_dir",
            str(out_dir),
            "--config",
            str(train_cfg),
        ]
        res = await run_cmd(cmd, timeout_s=ctx.config.get("train_timeout_s", 3600))
        if res.code != 0:
            raise RuntimeError(f"training failed (code={res.code}): {res.stderr[-800:]}")

        artifacts = {
            "model_dir": str(out_dir),
            "train_config": str(train_cfg),
            "stdout_tail": res.stdout,
            "stderr_tail": res.stderr,
        }
        for name in ("sku_classifier_logreg.pkl", "label_encoder.pkl", "training_report.json"):
            path = out_dir / name
            if path.exists():
                artifacts[name] = str(path)

        return StageResult(artifacts)
