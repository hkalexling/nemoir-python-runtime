"""Round-three regressions using real bubblewrap and its trusted gate."""

# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001
from __future__ import annotations

import asyncio
import errno
import os
from typing import TYPE_CHECKING, Literal

import pytest

from nemoir_runtime import ConfinementConfig, confine
from nemoir_runtime.errors import ConfinementDeniedError, ConfinementUnavailableError
from nemoir_runtime.official_tools import run_shell
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool

from .test_confinement_launch import _deadline, _shell_runtime, _wait_for_path, _warm_preflight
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
    await _warm_preflight(ws)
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
    await _warm_preflight(ws)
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
        assert not replacement_started.is_set()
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


@pytest.mark.parametrize("route", ["direct", "custom-only", "standalone"])
async def test_preflight_requires_synchronous_exec_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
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
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    cfg = ConfinementConfig(state_dir=tmp_path / "state")
    match = "synchronous posix_spawn exec errors"
    if route == "direct":
        selection = confine.BwrapSelection.resolve(cfg)
        with pytest.raises(ConfinementUnavailableError, match=match):
            await confine.require_bwrap_available(selection, cfg, ())
    elif route == "standalone":
        ctx = ToolContext(workflow_id="Standalone", stage_id="Shell", inputs={})
        with pytest.raises(ConfinementDeniedError, match=match):
            await run_shell.handler(command="touch started", ctx=ctx)
    else:
        caught: list[ConfinementDeniedError] = []

        @tool(capability="os.shell", description="Catch denial of a fixed mediated launch")
        async def adapter(*, command: str, ctx: ToolContext) -> str:
            assert ctx.launcher is not None
            try:
                await ctx.launcher.run_trusted(
                    ("/bin/touch", "started"), cwd=ws, deadline=_deadline()
                )
            except ConfinementDeniedError as exc:
                caught.append(exc)
                assert ctx.launcher.observed_mode == "denied"
            return "adapter returned normally"

        runtime = _shell_runtime(ToolRegistry([adapter]), cfg)
        with pytest.raises(ConfinementDeniedError, match=match) as failure:
            await runtime.run({"command": "fixture"})
        assert caught == [failure.value]
    assert not (ws / "started").exists()
    assert errors_seen == [errno.ENOENT]
    assert not cache


@pytest.mark.parametrize("probe_state", ["setup-denial", "waiting-at-ready", "expected-enoent"])
@pytest.mark.parametrize("handled", [False, True], ids=["propagated", "handled"])
async def test_cold_preflight_interruption_preserves_only_known_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe_state: str, *, handled: bool
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    cache = confine._PREFLIGHT_OK.copy()
    cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", cache)
    checkpoint, reaped, release, joined = (asyncio.Event() for _ in range(4))
    processes: list[asyncio.subprocess.Process] = []
    events: list[WorkflowEvent] = []
    interruptions: list[asyncio.CancelledError] = []
    fails = probe_state == "setup-denial"
    reaches_negative_leg = probe_state == "expected-enoent"
    ready, read, watch_reap = confine._wait_ready, confine._PayloadStatus.read, confine._watch_reap
    refusal = "injected probe setup denial after READY"

    async def at_ready(control: socket.socket) -> None:
        await ready(control)
        if fails:
            raise ConfinementDeniedError(refusal)
        if not reaches_negative_leg:
            checkpoint.set()
            await release.wait()

    def at_status(status: confine._PayloadStatus, control: socket.socket) -> None:
        read(status, control)
        if status.exec_errno == errno.ENOENT:
            checkpoint.set()

    async def hold_reap(child: asyncio.subprocess.Process, failures: list[Exception]) -> None:
        processes.append(child)
        await watch_reap(child, failures)
        if reaches_negative_leg and child is processes[0]:
            return  # Finish the successful positive leg normally.
        reaped.set()
        if fails:
            checkpoint.set()  # Setup was refused and teardown is joining us.
        await release.wait()
        joined.set()

    monkeypatch.setattr(confine, "_wait_ready", at_ready)
    monkeypatch.setattr(confine._PayloadStatus, "read", at_status)
    monkeypatch.setattr(confine, "_watch_reap", hold_reap)

    @tool(capability="os.shell", description="Observe interruption during a cold real probe")
    async def adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        try:
            await ctx.launcher.run(command, cwd=ws, deadline=_deadline(10))
        except asyncio.CancelledError as exc:
            assert joined.is_set(), "the launcher propagated cancellation before joining teardown"
            interruptions.append(exc)
            if not handled:
                raise
        return "adapter returned normally"

    async def sink(event: WorkflowEvent) -> None:
        events.append(event)

    cfg = ConfinementConfig(state_dir=tmp_path / "state")
    runtime = _shell_runtime(ToolRegistry([adapter]), cfg)
    task = asyncio.create_task(runtime.run({"command": "touch started"}, event_sink=sink))
    try:
        async with asyncio.timeout(3):
            await checkpoint.wait()
            task.cancel()
            await reaped.wait()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        if not handled:
            with pytest.raises(asyncio.CancelledError):
                await task
        elif fails:
            with pytest.raises(ConfinementDeniedError, match=refusal):
                await task
        else:
            await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert len(interruptions) == 1
    assert len(processes) == (2 if reaches_negative_leg else 1)
    assert all(child.returncode is not None for child in processes)
    assert not cache
    assert not (ws / "started").exists()
    completed = handled and not fails
    (call,) = [e for e in events if e.kind in {"tool_call_failed", "tool_call_completed"}]
    assert call.kind == ("tool_call_completed" if completed else "tool_call_failed")
    assert call.metadata["confinement"] == ("denied" if fails else "host-handler")
    if not handled:
        assert call.metadata["error_type"] == "Cancelled"
    assert any(e.kind == "run_completed" for e in events) == completed


@pytest.mark.parametrize("mode", ["on", "off"])
async def test_unmediated_custom_dispatch_does_not_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: Literal["on", "off"]
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)

    async def unexpected_probe(*_args: object) -> None:
        pytest.fail("bubblewrap preflight ran without a confined launch")

    cache = confine._PREFLIGHT_OK.copy()
    cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", cache)
    monkeypatch.setattr(confine, "_probe_bwrap", unexpected_probe)

    @tool(capability="os.shell", description="Unmediated custom adapter")
    async def adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        if mode == "off":
            result = await ctx.launcher.run_trusted(
                ("/bin/touch", "started"), cwd=ws, deadline=_deadline()
            )
            assert result.exit_code == 0
        else:
            assert ctx.launcher.observed_mode == "host-handler"
        return "ok"

    cfg = ConfinementConfig(mode=mode, state_dir=tmp_path / "state")
    await _shell_runtime(ToolRegistry([adapter]), cfg).run({"command": "fixture"})
    assert (ws / "started").exists() == (mode == "off")
