import asyncio
from redis.asyncio import Redis
from app.settings import settings
from app.util.logging import configure_logging
from app.storage.db import init_db, SessionLocal
from app.orchestrator.queue import dequeue
from app.orchestrator.runner import run_job

configure_logging()

async def worker_loop():
    await init_db()
    r = Redis.from_url(settings.redis_url, decode_responses=False)
    try:
        while True:
            job_id = await dequeue(r)
            async with SessionLocal() as session:
                await run_job(session, job_id, jobs_root=settings.jobs_root)
    finally:
        await r.aclose()

if __name__ == "__main__":
    asyncio.run(worker_loop())
