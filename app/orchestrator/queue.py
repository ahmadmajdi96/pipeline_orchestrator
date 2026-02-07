from redis.asyncio import Redis
from app.settings import settings

async def enqueue(redis: Redis, job_id: str) -> None:
    # LPUSH + BRPOP = simple reliable queue pattern
    await redis.lpush(settings.redis_queue_key, job_id)

async def dequeue(redis: Redis) -> str:
    item = await redis.brpop(settings.redis_queue_key, timeout=0)
    # brpop returns (key, value)
    return item[1].decode("utf-8")
