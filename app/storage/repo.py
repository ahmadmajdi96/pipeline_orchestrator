import json
import datetime as dt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.domain.models import Job, StageRun
from app.domain.enums import JobStatus, StageStatus

class JobRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_job(self, job: Job) -> Job:
        self.session.add(job)
        await self.session.commit()
        return job

    async def get_job(self, job_id: str) -> Job | None:
        res = await self.session.execute(select(Job).where(Job.id == job_id))
        return res.scalar_one_or_none()

    async def set_job_status(self, job_id: str, status: JobStatus) -> None:
        job = await self.get_job(job_id)
        if not job:
            return
        job.status = status.value
        job.updated_at = dt.datetime.utcnow()
        await self.session.commit()

class StageRepo:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def upsert_stage_run(self, job_id: str, stage_name: str, stage_version: str) -> StageRun:
        res = await self.session.execute(
            select(StageRun).where(StageRun.job_id == job_id, StageRun.stage_name == stage_name)
        )
        existing = res.scalar_one_or_none()
        if existing:
            return existing

        sr = StageRun(
            job_id=job_id,
            stage_name=stage_name,
            stage_version=stage_version,
            status=StageStatus.PENDING.value,
        )
        self.session.add(sr)
        await self.session.commit()
        return sr

    async def set_stage_status(self, sr: StageRun, status: StageStatus, *, stdout_tail="", stderr_tail="", artifacts=None):
        sr.status = status.value
        if status == StageStatus.RUNNING:
            sr.started_at = dt.datetime.utcnow()
        if status in (StageStatus.SUCCEEDED, StageStatus.FAILED, StageStatus.SKIPPED):
            sr.finished_at = dt.datetime.utcnow()

        sr.stdout_tail = (stdout_tail or "")[-4000:]
        sr.stderr_tail = (stderr_tail or "")[-4000:]
        if artifacts is not None:
            sr.artifacts_json = json.dumps(artifacts, ensure_ascii=False)
        await self.session.commit()
