import asyncio
from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True)
class ExecResult:
    code: int
    stdout: str
    stderr: str

async def run_cmd(cmd: Sequence[str], *, cwd: str | None = None, timeout_s: int | None = None) -> ExecResult:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        return ExecResult(code=124, stdout="", stderr="Timeout exceeded")

    return ExecResult(
        code=proc.returncode or 0,
        stdout=stdout_b.decode("utf-8", "replace"),
        stderr=stderr_b.decode("utf-8", "replace"),
    )
