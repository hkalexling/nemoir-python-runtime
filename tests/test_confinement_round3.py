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
from nemoir_runtime.errors import (
    ConfinementDeniedError,
    ConfinementError,
    ConfinementUnavailableError,
)
from nemoir_runtime.official_tools import run_shell
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool

from .test_confinement_launch import _deadline, _shell_runtime, _wait_for_path, _warm_preflight
from .test_confinement_launch import (
    require_bwrap as require_bwrap,  # noqa: PLC0414 - import autouse fixture for real launches
)

if TYPE_CHECKING:
    import socket
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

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

    async def observe_reap(
        child: asyncio.subprocess.Process, report_failure: Callable[[Exception], None]
    ) -> None:
        nonlocal outer
        outer = child
        await watch_reap(child, report_failure)

    async def observe_pipe(
        output: confine._Output,
        reader: asyncio.StreamReader,
        chunks: list[str],
        report_failure: Callable[[Exception], None],
    ) -> None:
        nonlocal stdout, reader_task
        if chunks is output.stdout:
            stdout, reader_task = reader, asyncio.current_task()
        await watch_pipe(output, reader, chunks, report_failure)

    async def observe_discard(
        reader: asyncio.StreamReader, report_failure: Callable[[Exception], None]
    ) -> None:
        if reader is stdout:
            replacement_started.set()
        await discard(reader, report_failure)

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


@pytest.mark.parametrize(
    "probe_state",
    [
        "setup-denial",
        "waiting-at-ready",
        "expected-enoent",
        "watcher-error",
        "positive-nonzero",
        "positive-empty-eof",
        "negative-status",
        "negative-prefix",
        "negative-read-error",
    ],
)
@pytest.mark.parametrize("handled", [False, True], ids=["propagated", "handled"])
async def test_cold_preflight_interruption_preserves_only_known_denial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe_state: str,
    *,
    handled: bool,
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
    refusal = {
        "setup-denial": "injected probe setup denial after READY",
        "watcher-error": "injected probe stdout processing error",
        "positive-nonzero": "gate probe did not complete successfully",
        "positive-empty-eof": "gate probe did not complete successfully",
        "negative-status": "synchronous posix_spawn exec errors",
        "negative-prefix": "synchronous posix_spawn exec errors",
        "negative-read-error": "injected probe status read error",
    }.get(probe_state)
    fails = refusal is not None
    reaches_negative_leg = probe_state == "expected-enoent" or probe_state.startswith("negative-")
    ready, read, watch_reap = confine._wait_ready, confine._PayloadStatus.read, confine._watch_reap
    drain, watch_pipe = confine._Output.drain, confine._watch_pipe
    witness_error = OSError(refusal) if probe_state == "watcher-error" else None
    read_error = OSError(refusal) if probe_state == "negative-read-error" else None
    status_read_failed = False

    # Drive the production reader with real gate bytes. Keep the gate alive
    # until cancellation so the two ENOENT/S-frame cases really are before EOF.
    if probe_state in {"expected-enoent", "negative-status", "negative-prefix"}:
        marker = "os.write(0, b'E' + error.errno.to_bytes(4, 'big', signed=True))"
        replacement = {
            "expected-enoent": marker,
            "negative-status": "os.write(0, b'S' + (127).to_bytes(4, 'big', signed=True))",
            "negative-prefix": "os.write(0, b'S')",
        }[probe_state]
        assert confine._GATE.count(marker) == 1
        hold = "\n    import time\n    time.sleep(60)"
        monkeypatch.setattr(confine, "_GATE", confine._GATE.replace(marker, replacement + hold))
    elif probe_state in {"positive-nonzero", "positive-empty-eof"}:
        marker = "os.write(0, b'S' + exit_status(status).to_bytes(4, 'big', signed=True))"
        replacement = (
            "os.write(0, b'S' + (127).to_bytes(4, 'big', signed=True))\n"
            "    import time\n    time.sleep(60)"
            if probe_state == "positive-nonzero"
            else "pass"
        )
        assert confine._GATE.count(marker) == 1
        monkeypatch.setattr(confine, "_GATE", confine._GATE.replace(marker, replacement))

    async def at_ready(control: socket.socket) -> None:
        await ready(control)
        if probe_state == "setup-denial":
            assert refusal is not None
            raise ConfinementDeniedError(refusal)
        if probe_state == "waiting-at-ready":
            checkpoint.set()
            await release.wait()

    def at_status(status: confine._PayloadStatus, control: socket.socket) -> None:
        nonlocal status_read_failed
        if read_error is not None and not status_read_failed and status.exec_errno == errno.ENOENT:
            status_read_failed = True
            checkpoint.set()
            raise read_error
        read(status, control)
        if status.complete:
            if probe_state == "positive-empty-eof" and status.eof:
                assert not status.frame
                checkpoint.set()
            return
        if probe_state == "expected-enoent" and status.exec_errno == errno.ENOENT:
            checkpoint.set()
        frame = bytes(status.frame)
        if probe_state in {"negative-status", "positive-nonzero"} and frame == b"S\0\0\0\x7f":
            checkpoint.set()
        if probe_state == "negative-prefix" and frame == b"S":
            checkpoint.set()

    async def hold_reap(
        child: asyncio.subprocess.Process, report_failure: Callable[[Exception], None]
    ) -> None:
        processes.append(child)
        await watch_reap(child, report_failure)
        if reaches_negative_leg and child is processes[0]:
            return  # Finish the successful positive leg normally.
        reaped.set()
        if probe_state == "setup-denial":
            checkpoint.set()  # Setup was refused and teardown is joining us.
        await release.wait()
        joined.set()

    async def fail_at_eof(
        output: confine._Output, reader: asyncio.StreamReader, chunks: list[str]
    ) -> None:
        await drain(output, reader, chunks)
        if witness_error is not None and chunks is output.stdout:
            raise witness_error

    async def observe_watcher(
        output: confine._Output,
        reader: asyncio.StreamReader,
        chunks: list[str],
        report_failure: Callable[[Exception], None],
    ) -> None:
        seen: list[Exception] = []

        def report(exc: Exception) -> None:
            report_failure(exc)
            seen.append(exc)

        await watch_pipe(output, reader, chunks, report)
        if witness_error is not None and chunks is output.stdout:
            assert seen == [witness_error]
            assert reader.at_eof()
            checkpoint.set()

    monkeypatch.setattr(confine, "_wait_ready", at_ready)
    monkeypatch.setattr(confine._PayloadStatus, "read", at_status)
    monkeypatch.setattr(confine, "_watch_reap", hold_reap)
    monkeypatch.setattr(confine._Output, "drain", fail_at_eof)
    monkeypatch.setattr(confine, "_watch_pipe", observe_watcher)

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
            with pytest.raises(
                ConfinementError,
                match="confined launch was interrupted before it produced a result",
            ):
                await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert len(interruptions) == 1
    if read_error is not None:
        assert status_read_failed
    assert len(processes) == (2 if reaches_negative_leg else 1)
    assert all(child.returncode is not None for child in processes)
    assert not cache
    assert not (ws / "started").exists()
    (call,) = [e for e in events if e.kind in {"tool_call_failed", "tool_call_completed"}]
    assert call.kind == "tool_call_failed"
    assert call.metadata["confinement"] == ("denied" if fails else "host-handler")
    if not handled:
        assert call.metadata["error_type"] == "Cancelled"
    assert not any(e.kind == "run_completed" for e in events)


async def test_cancelled_probe_records_a_late_spawn_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = confine._PREFLIGHT_OK.copy()
    cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", cache)
    cfg = ConfinementConfig(state_dir=tmp_path / "state")
    selection = confine.BwrapSelection.resolve(cfg)
    mode = confine.CallModeRecord()
    spawn = asyncio.create_subprocess_exec
    spawning, release = asyncio.Event(), asyncio.Event()
    missing_cwd = tmp_path / "missing-cwd"
    children: list[asyncio.subprocess.Process] = []

    async def fail_negative_spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        if children:
            # The positive leg used real bwrap. The actual negative spawn will
            # fail in the OS, after cancellation has entered the join.
            spawning.set()
            await release.wait()
            kwargs["cwd"] = missing_cwd
            return await spawn(*args, **kwargs)
        child = await spawn(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_negative_spawn)
    task = asyncio.create_task(confine.require_bwrap_available(selection, cfg, (), mode=mode))
    try:
        async with asyncio.timeout(3):
            await spawning.wait()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        assert mode.terminal_error is None
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    (positive,) = children
    assert positive.returncode is not None
    assert mode.mode == "denied"
    assert isinstance(mode.terminal_error, ConfinementDeniedError)
    assert str(missing_cwd) in str(mode.terminal_error)
    assert mode.launches == 0
    assert not cache


async def test_expected_enoent_cannot_mask_negative_leg_witness_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = confine._PREFLIGHT_OK.copy()
    cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", cache)
    cfg = ConfinementConfig(state_dir=tmp_path / "state")
    drain = confine._Output.drain
    stdout_count = 0

    async def fail_negative_stdout(
        output: confine._Output, reader: asyncio.StreamReader, chunks: list[str]
    ) -> None:
        nonlocal stdout_count
        await drain(output, reader, chunks)
        if chunks is output.stdout:
            stdout_count += 1
            if stdout_count == 2:
                msg = "negative probe stdout processing failed"
                raise OSError(msg)

    monkeypatch.setattr(confine._Output, "drain", fail_negative_stdout)
    with pytest.raises(
        ConfinementUnavailableError, match="negative probe stdout processing failed"
    ):
        await confine.require_bwrap_available(confine.BwrapSelection.resolve(cfg), cfg, ())
    assert stdout_count == 2
    assert not cache


async def test_negative_probe_timeout_waiting_for_frame_eof_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = confine._PREFLIGHT_OK.copy()
    cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", cache)
    monkeypatch.setattr(confine, "_PREFLIGHT_TIMEOUT", 1.0)
    cfg = ConfinementConfig(state_dir=tmp_path / "state")
    marker = "os.write(0, b'E' + error.errno.to_bytes(4, 'big', signed=True))"
    hold = "\n    import time\n    time.sleep(60)"
    assert confine._GATE.count(marker) == 1
    monkeypatch.setattr(confine, "_GATE", confine._GATE.replace(marker, marker + hold))
    read = confine._PayloadStatus.read
    frames_before_eof: list[int] = []

    def observe(status: confine._PayloadStatus, control: socket.socket) -> None:
        read(status, control)
        if not status.eof and (code := status.exec_errno) is not None:
            frames_before_eof.append(code)

    monkeypatch.setattr(confine._PayloadStatus, "read", observe)
    with pytest.raises(ConfinementUnavailableError, match="synchronous posix_spawn exec errors"):
        await confine.require_bwrap_available(confine.BwrapSelection.resolve(cfg), cfg, ())
    assert frames_before_eof == [errno.ENOENT]
    assert not cache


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
