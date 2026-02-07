from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.util.logging import configure_logging
from app.storage.db import init_db
from app.api.routes import router

configure_logging()

app = FastAPI(title="Pipeline Orchestrator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://irpiplines.cortanexai.com",
        "https://id-preview--5520bd70-a5f7-43a3-9f5c-5c721ffbe093.lovable.app",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)

@app.on_event("startup")
async def on_startup():
    await init_db()
