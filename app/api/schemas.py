from pydantic import BaseModel, Field
from app.domain.enums import PipelineType

class SubmitJobRequest(BaseModel):
    pipeline_type: PipelineType
    input_path: str
    config: dict = Field(default_factory=dict)

class SubmitJobResponse(BaseModel):
    job_id: str
    status: str

class JobStatusResponse(BaseModel):
    job_id: str
    pipeline_type: str
    status: str
    stages: list[dict]
