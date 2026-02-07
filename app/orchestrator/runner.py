import json
from pathlib import Path
from app.domain.enums import JobStatus, StageStatus
from app.orchestrator.context import PipelineContext
from app.orchestrator.registry import PIPELINES
from app.storage.repo import JobRepo, StageRepo

async def run_job(session, job_id: str, jobs_root: str = "./jobs") -> None:
    job_repo = JobRepo(session)
    stage_repo = StageRepo(session)

    job = await job_repo.get_job(job_id)
    if not job:
        return

    await job_repo.set_job_status(job_id, JobStatus.RUNNING)

    workspace = Path(jobs_root) / job.pipeline_type / job_id
    workspace.mkdir(parents=True, exist_ok=True)

    ctx = PipelineContext(
        job_id=job_id,
        input_path=Path(job.input_path),
        workspace=workspace,
        config=json.loads(job.config_json or "{}"),
    )

    stages = PIPELINES.get(job.pipeline_type, [])
    try:
        for st in stages:
            sr = await stage_repo.upsert_stage_run(job_id, st.name, st.version)
            await stage_repo.set_stage_status(sr, StageStatus.RUNNING)

            try:
                result = await st.run(ctx)
                artifacts = dict(result.artifacts)
                stdout_tail = artifacts.pop("stdout_tail", "")
                stderr_tail = artifacts.pop("stderr_tail", "")
                await stage_repo.set_stage_status(
                    sr,
                    StageStatus.SUCCEEDED,
                    stdout_tail=stdout_tail,
                    stderr_tail=stderr_tail,
                    artifacts=artifacts,
                )
            except Exception as e:
                await stage_repo.set_stage_status(sr, StageStatus.FAILED, stderr_tail=str(e))
                raise

        await job_repo.set_job_status(job_id, JobStatus.SUCCEEDED)
    except Exception:
        await job_repo.set_job_status(job_id, JobStatus.FAILED)
