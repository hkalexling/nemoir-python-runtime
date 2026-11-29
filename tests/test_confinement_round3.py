"""Round-three regressions using real bubblewrap and its trusted gate."""

# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001
from __future__ import annotations

import asyncio
import errno
from typing import TYPE_CHECKING

import pytest

from nemoir_runtime import ConfinementConfig, confine
from nemoir_runtime.errors import ConfinementDeniedError
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool

from .test_confinement_launch import _deadline, _shell_runtime
from .test_confinement_launch import (
    require_bwrap as require_bwrap,  # noqa: PLC0414 - import autouse fixture for real launches
)

if TYPE_CHECKING:
    import socket
    from pathlib import Path

    from nemoir_runtime.events import WorkflowEvent


@pytest.mark.parametrize("ending", ["ordinary", "deadline", "cancel", "trailing-byte"])
async def test_missing_exec_remains_denied_through_gate_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    release = ws / "release-error-eof"
    marker = "os.write(0, b'E' + error.errno.to_bytes(4, 'big', signed=True))"
    assert confine._GATE.count(marker) == 1
    if ending != "ordinary":
        # Keep the real gate alive after its real exec failure and error write.
        continuation = (
            "\n    import time\n"
            "    while not os.path.exists('release-error-eof'):\n"
            "        time.sleep(0.01)"
        )
        if ending == "trailing-byte":
            continuation += "\n    os.write(0, b'!')"
        monkeypatch.setattr(confine, "_GATE", confine._GATE.replace(marker, marker + continuation))

    frame_seen = asyncio.Event()
    read = confine._PayloadStatus.read

    def observe(status: confine._PayloadStatus, control: socket.socket) -> None:
        read(status, control)
        if status.exec_errno == errno.ENOENT and not status.eof:
            frame_seen.set()

    monkeypatch.setattr(confine._PayloadStatus, "read", observe)
    caught: list[ConfinementDeniedError] = []
    seen: list[WorkflowEvent] = []

    @tool(capability="os.shell", description="Catch the failure to exec a fixed missing program")
    async def adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        try:
            await ctx.launcher.run_trusted(
                (str(ws / "absent"),), cwd=ws, deadline=_deadline(1 if ending == "deadline" else 5)
            )
        except ConfinementDeniedError as exc:
            caught.append(exc)
        return "adapter returned normally"

    async def sink(event: WorkflowEvent) -> None:
        seen.append(event)

    cfg = ConfinementConfig(state_dir=tmp_path / "state", writable_roots=(ws,))
    runtime = _shell_runtime(ToolRegistry([adapter]), cfg)
    task = asyncio.create_task(runtime.run({"command": "fixture"}, event_sink=sink))
    try:
        async with asyncio.timeout(3):
            await frame_seen.wait()
        if ending == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not caught
        else:
            if ending == "trailing-byte":
                release.touch()
            match = "invalid exec-error frame" if ending == "trailing-byte" else "did not execute"
            with pytest.raises(ConfinementDeniedError, match=match) as failure:
                await task
            assert caught == [failure.value]
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    (event,) = [event for event in seen if event.kind == "tool_call_failed"]
    assert event.metadata["confinement"] == "denied"
    if ending == "cancel":
        assert event.metadata["error_type"] == "Cancelled"
    assert not any(event.kind == "tool_call_completed" for event in seen)
