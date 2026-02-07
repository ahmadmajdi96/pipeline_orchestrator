from fastapi import FastAPI
from app.util.logging import configure_logging
from app.storage.db import init_db
from app.api.routes import router

configure_logging()

app = FastAPI(title="Pipeline Orchestrator")
app.include_router(router)

@app.on_event("startup")
async def on_startup():
    await init_db()
