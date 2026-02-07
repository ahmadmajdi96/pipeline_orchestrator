import json
import uuid
import datetime as dt
import zipfile
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from redis.asyncio import Redis

from app.storage.db import SessionLocal
from app.domain.models import Job, StageRun
from app.domain.enums import JobStatus, PipelineType
from app.api.schemas import SubmitJobRequest, SubmitJobResponse, JobStatusResponse, JobsListResponse, JobListItem
from app.settings import settings
from app.orchestrator.queue import enqueue

router = APIRouter(prefix="/v1", tags=["pipelines"])

async def _save_upload(upload: UploadFile, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with dest.open("wb") as f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            size += len(chunk)
    await upload.close()
    return size

def _is_within(path: Path, base: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(base.resolve(strict=False))
        return True
    except ValueError:
        return False

def _clamp_pagination(offset: int, limit: int, max_limit: int = 5000) -> tuple[int, int]:
    off = max(0, int(offset or 0))
    lim = max(1, int(limit or 1))
    lim = min(lim, max_limit)
    return off, lim

def _new_job_id() -> str:
    ts = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    suffix = uuid.uuid4().hex[:6]
    return f"{ts}_{suffix}"

async def get_db():
    async with SessionLocal() as session:
        yield session

async def get_redis():
    r = Redis.from_url(settings.redis_url, decode_responses=False)
    try:
        yield r
    finally:
        await r.aclose()

@router.post("/jobs", response_model=SubmitJobResponse)
async def submit_job(req: SubmitJobRequest, db: AsyncSession = Depends(get_db), r: Redis = Depends(get_redis)):
    job_id = _new_job_id()
    job = Job(
        id=job_id,
        pipeline_type=req.pipeline_type.value,
        status=JobStatus.QUEUED.value,
        input_path=req.input_path,
        config_json=json.dumps(req.config, ensure_ascii=False),
    )
    db.add(job)
    await db.commit()

    await enqueue(r, job_id)
    return SubmitJobResponse(job_id=job_id, status=job.status)

@router.post("/jobs/augmentation", response_model=SubmitJobResponse)
async def submit_augmentation_job(
    file: UploadFile = File(...),
    config_json: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
    r: Redis = Depends(get_redis),
):
    job_id = _new_job_id()
    workspace = Path(settings.jobs_root) / PipelineType.AUGMENTATION.value / job_id
    input_path = workspace / "input.zip"

    await _save_upload(file, input_path)
    if not zipfile.is_zipfile(input_path):
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid zip")

    try:
        config = json.loads(config_json) if config_json else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="config_json must be valid JSON")

    modules = config.get("modules") or {}
    if "augment" not in modules:
        modules["augment"] = "app.modules.augment_zip"
    config["modules"] = modules

    job = Job(
        id=job_id,
        pipeline_type=PipelineType.AUGMENTATION.value,
        status=JobStatus.QUEUED.value,
        input_path=str(input_path),
        config_json=json.dumps(config, ensure_ascii=False),
    )
    db.add(job)
    await db.commit()

    await enqueue(r, job_id)
    return SubmitJobResponse(job_id=job_id, status=job.status)

@router.post("/jobs/augmentation-dataset", response_model=SubmitJobResponse)
async def submit_augmentation_dataset_job(
    file: UploadFile = File(...),
    config_json: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
    r: Redis = Depends(get_redis),
):
    job_id = _new_job_id()
    workspace = Path(settings.jobs_root) / PipelineType.AUGMENTATION_DATASET.value / job_id
    input_path = workspace / "input.zip"

    await _save_upload(file, input_path)
    if not zipfile.is_zipfile(input_path):
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid zip")

    try:
        config = json.loads(config_json) if config_json else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="config_json must be valid JSON")

    modules = config.get("modules") or {}
    if "augment" not in modules:
        modules["augment"] = "app.modules.augment_zip"
    config["modules"] = modules

    job = Job(
        id=job_id,
        pipeline_type=PipelineType.AUGMENTATION_DATASET.value,
        status=JobStatus.QUEUED.value,
        input_path=str(input_path),
        config_json=json.dumps(config, ensure_ascii=False),
    )
    db.add(job)
    await db.commit()

    await enqueue(r, job_id)
    return SubmitJobResponse(job_id=job_id, status=job.status)

@router.post("/jobs/segmentation", response_model=SubmitJobResponse)
async def submit_segmentation_job(
    file: UploadFile = File(...),
    config_json: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
    r: Redis = Depends(get_redis),
):
    job_id = _new_job_id()
    workspace = Path(settings.jobs_root) / PipelineType.SEGMENTATION.value / job_id
    input_path = workspace / "input.zip"

    await _save_upload(file, input_path)
    if not zipfile.is_zipfile(input_path):
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid zip")

    try:
        config = json.loads(config_json) if config_json else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="config_json must be valid JSON")

    modules = config.get("modules") or {}
    if "segment_zip" not in modules:
        modules["segment_zip"] = "app.modules.segment_yolov8"
    config["modules"] = modules
    seg_cfg = config.get("segmentation") or {}
    if "model" not in seg_cfg:
        seg_cfg["model"] = "/data/yolo_best.pt"
    config["segmentation"] = seg_cfg

    job = Job(
        id=job_id,
        pipeline_type=PipelineType.SEGMENTATION.value,
        status=JobStatus.QUEUED.value,
        input_path=str(input_path),
        config_json=json.dumps(config, ensure_ascii=False),
    )
    db.add(job)
    await db.commit()

    await enqueue(r, job_id)
    return SubmitJobResponse(job_id=job_id, status=job.status)

@router.post("/jobs/training", response_model=SubmitJobResponse)
async def submit_training_job(
    file: UploadFile = File(...),
    config_json: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
    r: Redis = Depends(get_redis),
):
    job_id = _new_job_id()
    workspace = Path(settings.jobs_root) / PipelineType.TRAINING.value / job_id
    input_path = workspace / "input.zip"

    await _save_upload(file, input_path)
    if not zipfile.is_zipfile(input_path):
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid zip")

    try:
        config = json.loads(config_json) if config_json else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="config_json must be valid JSON")

    modules = config.get("modules") or {}
    if "train_sku" not in modules:
        modules["train_sku"] = "app.modules.train_sku"
    config["modules"] = modules

    job = Job(
        id=job_id,
        pipeline_type=PipelineType.TRAINING.value,
        status=JobStatus.QUEUED.value,
        input_path=str(input_path),
        config_json=json.dumps(config, ensure_ascii=False),
    )
    db.add(job)
    await db.commit()

    await enqueue(r, job_id)
    return SubmitJobResponse(job_id=job_id, status=job.status)

@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job(job_id: str, db: AsyncSession = Depends(get_db)):
    job = (await db.execute(select(Job).where(Job.id == job_id))).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    stage_runs = (await db.execute(select(StageRun).where(StageRun.job_id == job_id).order_by(StageRun.id))).scalars().all()
    stages = []
    for sr in stage_runs:
        stages.append({
            "stage_name": sr.stage_name,
            "status": sr.status,
            "started_at": sr.started_at,
            "finished_at": sr.finished_at,
            "artifacts": json.loads(sr.artifacts_json or "{}"),
            "stderr_tail": (sr.stderr_tail or "")[-800:],
        })

    return JobStatusResponse(
        job_id=job.id,
        pipeline_type=job.pipeline_type,
        status=job.status,
        stages=stages,
    )

@router.get("/jobs", response_model=JobsListResponse)
async def list_jobs(
    offset: int = 0,
    limit: int = 50,
    pipeline_type: str | None = None,
    status: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    off, lim = _clamp_pagination(offset, limit, max_limit=500)
    query = select(Job)
    if pipeline_type:
        query = query.where(Job.pipeline_type == pipeline_type)
    if status:
        query = query.where(Job.status == status)

    total = (await db.execute(query)).scalars().all()
    total_count = len(total)

    jobs = (await db.execute(
        query.order_by(Job.created_at.desc()).offset(off).limit(lim)
    )).scalars().all()

    items = [
        JobListItem(
            job_id=j.id,
            pipeline_type=j.pipeline_type,
            status=j.status,
            created_at=j.created_at.isoformat() if j.created_at else "",
            updated_at=j.updated_at.isoformat() if j.updated_at else "",
        )
        for j in jobs
    ]

    return JobsListResponse(jobs=items, total=total_count, offset=off, limit=lim)

@router.get("/jobs/{job_id}/augmentation/manifest")
async def get_augmentation_manifest(
    job_id: str,
    offset: int = 0,
    limit: int = 200,
    source_contains: str | None = None,
    output_contains: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    job = (await db.execute(select(Job).where(Job.id == job_id))).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    base = Path(settings.jobs_root) / job.pipeline_type / job_id
    manifest_path = base / "augmented" / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="manifest not found")

    data = json.loads(manifest_path.read_text(encoding="utf-8") or "{}")
    outputs = data.get("outputs") or []
    if source_contains:
        outputs = [
            o for o in outputs
            if source_contains in str(o.get("source", "")) or source_contains in str(o.get("source_rel", ""))
        ]
    if output_contains:
        outputs = [
            o for o in outputs
            if output_contains in str(o.get("output", "")) or output_contains in str(o.get("output_rel", ""))
        ]

    total = len(outputs)
    off, lim = _clamp_pagination(offset, limit)
    page = outputs[off:off + lim]

    data["outputs"] = page
    data["offset"] = off
    data["limit"] = lim
    data["filtered_total"] = total
    data["returned"] = len(page)
    return data

@router.get("/jobs/{job_id}/segmentation/detections")
async def get_segmentation_detections(
    job_id: str,
    offset: int = 0,
    limit: int = 200,
    label: str | None = None,
    image_contains: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    job = (await db.execute(select(Job).where(Job.id == job_id))).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    base = Path(settings.jobs_root) / job.pipeline_type / job_id
    det_path = base / "detections.json"
    if not det_path.exists():
        raise HTTPException(status_code=404, detail="detections not found")

    data = json.loads(det_path.read_text(encoding="utf-8") or "{}")
    images = data.get("images") or []

    if image_contains:
        images = [
            img for img in images
            if image_contains in str(img.get("image", "")) or image_contains in str(img.get("image_rel", ""))
        ]

    if label:
        filtered = []
        for img in images:
            objs = [o for o in (img.get("objects") or []) if str(o.get("label")) == label]
            if objs:
                filtered.append({**img, "objects": objs})
        images = filtered

    total = len(images)
    off, lim = _clamp_pagination(offset, limit)
    page = images[off:off + lim]

    data["images"] = page
    data["offset"] = off
    data["limit"] = lim
    data["filtered_total_images"] = total
    data["returned_images"] = len(page)
    return data

@router.get("/jobs/{job_id}/files/{rel_path:path}")
async def get_job_file(job_id: str, rel_path: str, db: AsyncSession = Depends(get_db)):
    job = (await db.execute(select(Job).where(Job.id == job_id))).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    base = Path(settings.jobs_root) / job.pipeline_type / job_id
    file_path = (base / rel_path).resolve()
    if not _is_within(file_path, base) or not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path)

@router.get("/jobs/{job_id}/dataset.zip")
async def get_dataset_zip(job_id: str, db: AsyncSession = Depends(get_db)):
    job = (await db.execute(select(Job).where(Job.id == job_id))).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    base = Path(settings.jobs_root) / job.pipeline_type / job_id
    zip_path = (base / "dataset.zip").resolve()
    if not _is_within(zip_path, base) or not zip_path.exists() or not zip_path.is_file():
        raise HTTPException(status_code=404, detail="dataset.zip not found")
    return FileResponse(zip_path, filename="dataset.zip")
