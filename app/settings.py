from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "pipeline-orchestrator"
    database_url: str = "sqlite+aiosqlite:///./orchestrator.db"
    jobs_root: str = "./jobs"
    log_level: str = "INFO"

    # Redis
    redis_url: str = "redis://redis:6379/0"
    redis_queue_key: str = "pipeline:jobs"

settings = Settings()
