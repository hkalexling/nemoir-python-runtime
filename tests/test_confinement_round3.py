"""Round-three regressions using real bubblewrap and its trusted gate."""

# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001
from __future__ import annotations

import asyncio
import errno
import os
from typing import TYPE_CHECKING

import pytest

from nemoir_runtime import ConfinementConfig, confine
from nemoir_runtime.errors import ConfinementDeniedError, ConfinementUnavailableError
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool

from .test_confinement_launch import _deadline, _shell_runtime, _wait_for_path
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


async def test_lost_output_reader_recovers_while_outer_wait_is_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    cfg = ConfinementConfig(state_dir=tmp_path / "state")
    run = confine.RunConfinement.start(cfg, (ws,))
    launcher = run.launcher(confine.StageConfinementPlan(cfg, (ws,)), confine.CallModeRecord())
    watch_pipe, watch_reap = confine._watch_pipe, confine._watch_reap
    discard, open_init = confine._discard_to_eof, confine._open_init_pidfd
    stdout: asyncio.StreamReader | None = None
    reader_task: asyncio.Task[object] | None = None
    outer: asyncio.subprocess.Process | None = None
    pidfd: int | None = None
    replacement_started = asyncio.Event()

    def observe_init(pid: int, outer_pid: int) -> int:
        nonlocal pidfd
        pidfd = open_init(pid, outer_pid)
        return pidfd

    async def observe_reap(child: asyncio.subprocess.Process, failures: list[Exception]) -> None:
        nonlocal outer
        outer = child
        await watch_reap(child, failures)

    async def observe_pipe(
        output: confine._Output,
        reader: asyncio.StreamReader,
        chunks: list[str],
        failures: list[Exception],
    ) -> None:
        nonlocal stdout, reader_task
        if chunks is output.stdout:
            stdout, reader_task = reader, asyncio.current_task()
        await watch_pipe(output, reader, chunks, failures)

    async def observe_discard(reader: asyncio.StreamReader, failures: list[Exception]) -> None:
        if reader is stdout:
            replacement_started.set()
        await discard(reader, failures)

    monkeypatch.setattr(confine, "_open_init_pidfd", observe_init)
    monkeypatch.setattr(confine, "_watch_reap", observe_reap)
    monkeypatch.setattr(confine, "_watch_pipe", observe_pipe)
    monkeypatch.setattr(confine, "_discard_to_eof", observe_discard)
    payload = """\
import os, time
open('started', 'w').close()
while not os.path.exists('write'):
    time.sleep(0.005)
os.write(1, b'x' * 450000)
"""
    launch = asyncio.create_task(
        launcher.run_trusted(
            ("/usr/bin/python3", "-I", "-S", "-c", payload), cwd=ws, deadline=_deadline(10)
        )
    )
    try:
        await _wait_for_path(ws / "started")
        assert reader_task is not None
        assert stdout is not None
        assert outer is not None
        reader_task.cancel()
        await asyncio.gather(reader_task, return_exceptions=True)
        (ws / "write").touch()
        async with asyncio.timeout(3):
            while not stdout._paused:  # noqa: ASYNC110 - real transport backpressure
                await asyncio.sleep(0.005)
        launch.cancel()
        done, _ = await asyncio.wait((launch,), timeout=3)
        assert done, "outer wait blocked the replacement drain for a paused pipe"
        assert launch.cancelled()
        assert replacement_started.is_set()
        assert stdout.at_eof()
        assert outer.returncode is not None
        assert not run.unsafe
        assert pidfd is not None
        with pytest.raises(OSError) as closed:
            os.fstat(pidfd)
        assert closed.value.errno == errno.EBADF
    finally:
        if not launch.done():
            launch.cancel()
            # If the regression is present, unpause the pipe so the failed
            # assertion can be reported without hanging the test runner.
            if stdout is not None and reader_task is not None and reader_task.cancelled():
                while not replacement_started.is_set() and not launch.done():
                    if stdout._paused:
                        await stdout.read(8192)  # Buffer available; no concurrent reader.
                    await asyncio.sleep(0.005)
        await asyncio.gather(launch, return_exceptions=True)


async def test_preflight_requires_synchronous_exec_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = confine._PREFLIGHT_OK.copy()
    cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", cache)
    read = confine._PayloadStatus.read
    errors_seen: list[int] = []

    def observe_as_child_exit(status: confine._PayloadStatus, control: socket.socket) -> None:
        read(status, control)
        if (value := status.exec_errno) is not None:
            errors_seen.append(value)
            # Simulate what the supervisor would observe on libc that starts
            # a child which exits 127 rather than reporting the exec error.
            status.frame[:] = b"S" + (127).to_bytes(4, "big", signed=True)
            status.denial = None

    monkeypatch.setattr(confine._PayloadStatus, "read", observe_as_child_exit)
    cfg = ConfinementConfig(state_dir=tmp_path / "state")
    selection = confine.BwrapSelection.resolve(cfg)
    with pytest.raises(ConfinementUnavailableError, match="synchronous posix_spawn exec errors"):
        await confine.require_bwrap_available(selection, cfg, ())
    assert errors_seen == [errno.ENOENT]
    assert not cache
