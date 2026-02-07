import json
from app.stages.base import StageResult
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd

class AugmentStage:
    name = "augment"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        segments_json = ctx.workspace / "segments.json"
        out_dir = ctx.workspace / "augmented"
        out_dir.mkdir(parents=True, exist_ok=True)

        module = ctx.module_name("augment")
        if not module:
            raise RuntimeError("Missing config.modules.augment")

        aug_cfg = ctx.workspace / "augment_config.json"
        aug_cfg.write_text(json.dumps(ctx.config.get("augmentation", {}), ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = ["python", "-m", module, "--segments", str(segments_json), "--config", str(aug_cfg), "--out_dir", str(out_dir)]
        res = await run_cmd(cmd, timeout_s=ctx.config.get("augment_timeout_s", 300))
        if res.code != 0:
            raise RuntimeError(f"augmentation failed (code={res.code}): {res.stderr[-800:]}")
        artifacts = {
            "augment_out_dir": str(out_dir),
            "augment_config": str(aug_cfg),
            "stdout_tail": res.stdout,
            "stderr_tail": res.stderr,
        }
        manifest = out_dir / "manifest.json"
        if manifest.exists():
            artifacts["augment_manifest"] = str(manifest)
        return StageResult(artifacts)
