"""Interrupted launch accounting and same-task preflight regressions."""

# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001
from __future__ import annotations

import asyncio
import os
import signal
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from nemoir_runtime import ConfinementConfig, confine
from nemoir_runtime.errors import ConfinementError, ConfinementUnavailableError
from nemoir_runtime.official_tools import run_shell
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool

from .test_confinement_launch import _deadline, _shell_runtime
from .test_confinement_launch import require_bwrap as require_bwrap  # noqa: PLC0414

if TYPE_CHECKING:
    import socket
    from collections.abc import Callable

    from nemoir_runtime.events import WorkflowEvent

_INTERRUPTED = "confined launch was interrupted before it produced a result"
_EXEC_ERROR_WRITE = "os.write(0, b'E' + error.errno.to_bytes(4, 'big', signed=True))"


@pytest.fixture
def cold_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, ConfinementConfig]:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    cache = confine._PREFLIGHT_OK.copy()
    cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", cache)
    return ws, ConfinementConfig(state_dir=tmp_path / "state")


@pytest.mark.parametrize(
    "interruption",
    ["deadline-during-probe-join", "init-exited-before-go", "invalid-info", "split-exec-error"],
)
async def test_cold_interrupted_launch_cannot_complete_dispatch(
    cold_shell: tuple[Path, ConfinementConfig],
    monkeypatch: pytest.MonkeyPatch,
    interruption: str,
) -> None:
    ws, cfg = cold_shell
    checkpoint, release_reap, joined = (asyncio.Event() for _ in range(3))
    timer_fired, before_go = asyncio.Event(), asyncio.Event()
    deadline = 0.0
    events: list[WorkflowEvent] = []
    swallowed: list[asyncio.CancelledError] = []

    with ExitStack() as fds:
        if interruption == "deadline-during-probe-join":
            ready, watch_reap = confine._wait_ready, confine._watch_reap

            async def hold_ready(control: socket.socket) -> None:
                await ready(control)
                assert asyncio.get_running_loop().time() < deadline
                try:
                    await asyncio.Future[None]()
                except asyncio.CancelledError:
                    assert asyncio.get_running_loop().time() >= deadline
                    timer_fired.set()
                    raise

            async def hold_reap(
                child: asyncio.subprocess.Process, report: Callable[[Exception], None]
            ) -> None:
                await watch_reap(child, report)
                assert child.returncode is not None
                checkpoint.set()
                await release_reap.wait()
                joined.set()

            monkeypatch.setattr(confine, "_wait_ready", hold_ready)
            monkeypatch.setattr(confine, "_watch_reap", hold_reap)
        elif interruption == "init-exited-before-go":
            # Reuse the reviewer's gate that exits after writing READY, without GO.
            marker = 'os.write(0, b"NEMOIR-READY\\n")'
            assert confine._GATE.count(marker) == 1
            gate = confine._GATE.replace(
                marker, marker + "\nimport time; time.sleep(0.5); raise SystemExit(125)"
            )
            watch_init = confine._watch_init

            async def hold_before_go(*_args: object) -> None:
                before_go.set()
                await asyncio.Future[None]()

            async def observe_init(
                fd: int, report: Callable[[Exception], None], started: asyncio.Event
            ) -> None:
                await watch_init(fd, report, started)
                checkpoint.set()

            monkeypatch.setattr(confine, "_GATE", gate)
            monkeypatch.setattr(confine, "_authorize", hold_before_go)
            monkeypatch.setattr(confine, "_watch_init", observe_init)
        elif interruption == "invalid-info":
            # Read the closed JSON object through the real parser, with EOF held.
            rfd, wfd = os.pipe()
            fds.callback(os.close, rfd)
            fds.callback(os.close, wfd)
            os.set_blocking(rfd, False)
            assert os.write(wfd, b"{}") == 2
            read_info, readable = confine._read_info, confine._readable

            async def substitute_info(_fd: int) -> int:
                return await read_info(rfd)

            async def observe_readable(fd: int) -> None:
                if fd == rfd:
                    checkpoint.set()
                await readable(fd)

            monkeypatch.setattr(confine, "_read_info", substitute_info)
            monkeypatch.setattr(confine, "_readable", observe_readable)
        else:
            # Reuse the split-frame gate, but split only the user launch so both
            # real probe legs still run on this call and complete normally.
            assert confine._GATE.count(_EXEC_ERROR_WRITE) == 1
            split = (
                "if argv[0] == './missing':\n"
                "        os.write(0, b'E')\n"
                "        import time; time.sleep(60)\n"
                "        os.write(0, error.errno.to_bytes(4, 'big', signed=True))\n"
                "    else:\n"
                f"        {_EXEC_ERROR_WRITE}"
            )
            read = confine._PayloadStatus.read

            def observe_status(status: confine._PayloadStatus, control: socket.socket) -> None:
                read(status, control)
                if bytes(status.frame) == b"E" and not status.eof:
                    checkpoint.set()

            monkeypatch.setattr(confine, "_GATE", confine._GATE.replace(_EXEC_ERROR_WRITE, split))
            monkeypatch.setattr(confine._PayloadStatus, "read", observe_status)

        @tool(capability="os.shell", description="Catch the interruption of a real launch")
        async def adapter(*, command: str, ctx: ToolContext) -> str:
            nonlocal deadline
            assert ctx.launcher is not None
            deadline = _deadline(1 if interruption == "deadline-during-probe-join" else 8)
            try:
                if interruption == "split-exec-error":
                    await ctx.launcher.run_trusted(("./missing",), cwd=ws, deadline=deadline)
                else:
                    await ctx.launcher.run(command, cwd=ws, deadline=deadline)
            except asyncio.CancelledError as exc:
                if interruption == "deadline-during-probe-join":
                    assert joined.is_set(), "the launcher propagated before joining teardown"
                swallowed.append(exc)
            return "adapter returned normally"

        async def sink(event: WorkflowEvent) -> None:
            events.append(event)

        runtime = _shell_runtime(ToolRegistry([adapter]), cfg)
        task = asyncio.create_task(runtime.run({"command": "touch started"}, event_sink=sink))
        try:
            async with asyncio.timeout(5):
                if interruption == "init-exited-before-go":
                    await before_go.wait()
                await checkpoint.wait()
            assert not task.done()
            if interruption == "deadline-during-probe-join":
                # The launch's own timer cancelled the positive probe first.
                assert timer_fired.is_set()
            assert len(confine._PREFLIGHT_OK) == (1 if interruption == "split-exec-error" else 0)
            task.cancel()
            await asyncio.sleep(0)
            if interruption == "deadline-during-probe-join":
                assert not task.done()
            release_reap.set()
            with pytest.raises(ConfinementError, match=_INTERRUPTED) as failure:
                await task
            assert type(failure.value) is ConfinementError
        finally:
            release_reap.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert len(swallowed) == 1
    assert not (ws / "started").exists()
    (failed,) = [event for event in events if event.kind == "tool_call_failed"]
    assert failed.metadata["confinement"] == (
        "bwrap" if interruption == "split-exec-error" else "host-handler"
    )
    assert not any(event.kind in {"tool_call_completed", "run_completed"} for event in events)


async def test_successful_retry_does_not_clear_interrupted_launch(
    cold_shell: tuple[Path, ConfinementConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    ws, cfg = cold_shell
    first_ready = asyncio.Event()
    ready = confine._wait_ready
    events: list[WorkflowEvent] = []

    async def hold_first_ready(control: socket.socket) -> None:
        await ready(control)
        if not first_ready.is_set():
            first_ready.set()
            await asyncio.Future[None]()

    monkeypatch.setattr(confine, "_wait_ready", hold_first_ready)

    @tool(capability="os.shell", description="Retry after an interrupted launch")
    async def adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        with pytest.raises(asyncio.CancelledError):
            await ctx.launcher.run(command, cwd=ws, deadline=_deadline())
        result = await ctx.launcher.run_trusted(
            ("/bin/touch", "retried"), cwd=ws, deadline=_deadline()
        )
        assert result.exit_code == 0
        return "adapter returned normally"

    async def sink(event: WorkflowEvent) -> None:
        events.append(event)

    runtime = _shell_runtime(ToolRegistry([adapter]), cfg)
    task = asyncio.create_task(runtime.run({"command": "touch started"}, event_sink=sink))
    try:
        async with asyncio.timeout(3):
            await first_ready.wait()
        task.cancel()
        with pytest.raises(ConfinementError, match=_INTERRUPTED):
            await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert not (ws / "started").exists()
    assert (ws / "retried").is_file()
    (failed,) = [event for event in events if event.kind == "tool_call_failed"]
    assert failed.metadata["confinement"] == "bwrap"
    assert not any(event.kind in {"tool_call_completed", "run_completed"} for event in events)


@pytest.mark.parametrize(
    ("script", "exit_code", "timed_out"),
    [
        ("true", 0, False),
        ("exit 7", 7, False),
        ("exec /bin/sleep 60", None, True),
        ("kill -TERM $$", -signal.SIGTERM, False),
    ],
    ids=["success", "nonzero", "timeout", "signal"],
)
async def test_launch_result_still_completes_dispatch(
    cold_shell: tuple[Path, ConfinementConfig],
    script: str,
    exit_code: int | None,
    *,
    timed_out: bool,
) -> None:
    ws, cfg = cold_shell
    results: list[confine.LaunchResult] = []
    events: list[WorkflowEvent] = []

    @tool(capability="os.shell", description="Return after collecting a payload result")
    async def adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        results.append(
            await ctx.launcher.run(command, cwd=ws, deadline=_deadline(2 if timed_out else 5))
        )
        return "adapter returned normally"

    async def sink(event: WorkflowEvent) -> None:
        events.append(event)

    runtime = _shell_runtime(ToolRegistry([adapter]), cfg)
    await runtime.run({"command": f"printf started; {script}"}, event_sink=sink)
    assert results == [
        confine.LaunchResult(exit_code, "started", "", timed_out=timed_out, truncated=False)
    ]
    (completed,) = [event for event in events if event.kind == "tool_call_completed"]
    assert completed.metadata["confinement"] == "bwrap"
    assert any(event.kind == "run_completed" for event in events)


async def test_healthy_official_probe_inside_failed_runs_except(
    cold_shell: tuple[Path, ConfinementConfig],
) -> None:
    ws, cfg = cold_shell
    bad = _shell_runtime(
        ToolRegistry([run_shell]),
        ConfinementConfig(state_dir=cfg.state_dir, bwrap_path=Path("/usr/bin/false")),
    )
    good = _shell_runtime(ToolRegistry([run_shell]), cfg)
    try:
        await bad.run({"command": "touch bad"})
    except ConfinementUnavailableError as exc:
        assert "/usr/bin/false" in str(exc)  # noqa: PT017 - must await with an active exception
        assert not confine._PREFLIGHT_OK
        # Directly await in the same task while the failed run's exception is active.
        await good.run({"command": "touch healthy"})
    else:
        pytest.fail("the first run should fail preflight")
    assert not (ws / "bad").exists()
    assert (ws / "healthy").is_file()
    assert len(confine._PREFLIGHT_OK) == 1
