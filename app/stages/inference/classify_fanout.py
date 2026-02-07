import asyncio
import json
from pathlib import Path
from app.stages.base import StageResult
from app.orchestrator.context import PipelineContext
from app.orchestrator.executor import run_cmd

class ClassifyFanoutStage:
    name = "classify_fanout"
    version = "1"

    async def run(self, ctx: PipelineContext) -> StageResult:
        module = ctx.module_name("classify")
        if not module:
            raise RuntimeError("Missing config.modules.classify")

        segments_path = Path(ctx.workspace / "segments.json")
        if not segments_path.exists():
            raise RuntimeError("segments.json not found (segment stage likely failed)")

        segments = json.loads(segments_path.read_text(encoding="utf-8"))
        crops = segments.get("crops") or []
        if not isinstance(crops, list):
            raise RuntimeError("segments.json invalid: crops must be a list")

        # Concurrency limit
        max_conc = int(((ctx.config.get("classification") or {}).get("max_concurrency")) or 4)
        sem = asyncio.Semaphore(max_conc)

        preds_dir = Path(ctx.workspace / "preds")
        preds_dir.mkdir(parents=True, exist_ok=True)

        async def classify_one(item: dict) -> dict:
            crop_id = str(item.get("id") or "")
            crop_path = str(item.get("path") or "")
            if not crop_id or not crop_path:
                return {"id": crop_id or "unknown", "error": "missing id/path"}

            out_json = preds_dir / f"{crop_id}.json"

            # If rerun and output exists, skip (idempotent)
            if out_json.exists():
                return {"id": crop_id, "out": str(out_json), "skipped": True}

            cmd = ["python", "-m", module, "--image", crop_path, "--out", str(out_json)]
            async with sem:
                res = await run_cmd(cmd, timeout_s=ctx.config.get("classify_timeout_s", 120))
            if res.code != 0:
                return {"id": crop_id, "error": res.stderr[-800:], "code": res.code}
            return {"id": crop_id, "out": str(out_json)}

        tasks = [asyncio.create_task(classify_one(c)) for c in crops]
        results = await asyncio.gather(*tasks)

        # Aggregate
        agg_path = Path(ctx.workspace / "predictions.json")
        agg = {"results": results}
        agg_path.write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")

        return StageResult({
            "predictions_json": str(agg_path),
            "preds_dir": str(preds_dir),
            "total": len(results),
            "max_concurrency": max_conc,
        })
