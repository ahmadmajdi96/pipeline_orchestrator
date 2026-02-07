from dataclasses import dataclass
from typing import Any, Protocol
from app.orchestrator.context import PipelineContext

@dataclass(frozen=True)
class StageResult:
    artifacts: dict[str, Any]

class Stage(Protocol):
    name: str
    version: str
    async def run(self, ctx: PipelineContext) -> StageResult: ...
