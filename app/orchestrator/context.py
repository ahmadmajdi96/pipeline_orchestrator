from dataclasses import dataclass
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class PipelineContext:
    job_id: str
    input_path: Path
    workspace: Path
    config: dict[str, Any]

    def module_name(self, key: str) -> str:
        # config.modules.segment / augment / classify / train / etc
        return (self.config.get("modules") or {}).get(key, "")
