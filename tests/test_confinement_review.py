"""Review regressions: real kernel witnesses and injected I/O failures."""

# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001
from __future__ import annotations

import asyncio
import json
import os
import pwd
import shlex
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from nemoir_runtime import ConfinementConfig, confine
from nemoir_runtime import runtime as rt
from nemoir_runtime.errors import ConfinementDeniedError, ConfinementError, ToolInvocationError
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool
from nemoir_runtime.trace import (
    EVENTS_PATH,
    TraceRecorder,
    read_archive_entries,
    write_trace_archive,
)

from .test_confinement_launch import (
    _contract_shell_runtime,
    _deadline,
    _launcher,
    _shell_runtime,
    _wait_for_path,
    _warm_preflight,
    _workspace_layout,
)
from .test_confinement_launch import (
    require_bwrap as require_bwrap,  # noqa: PLC0414 - import autouse fixture for real launches
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from socket import socket

    from nemoir_runtime.events import WorkflowEvent
    from nemoir_runtime.subjects import SubjectProvider


@pytest.mark.parametrize("barrier", ["init-notification", "outer-reap", "stdout-eof", "stderr-eof"])
async def test_confirmation_joins_every_owned_witness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    barrier: str,
) -> None:
    await _warm_preflight(tmp_path)
    noticed = asyncio.Event()
    release = asyncio.Event()
    init_fd: int | None = None
    real_open = confine._open_init_pidfd
    real_readable = confine._readable
    real_reap = confine._watch_reap
    real_pipe = confine._watch_pipe

    def remember_init(pid: int, outer: int) -> int:
        nonlocal init_fd
        init_fd = real_open(pid, outer)
        return init_fd

    async def park() -> None:
        noticed.set()
        await release.wait()

    async def readable(fd: int) -> None:
        await real_readable(fd)
        if fd == init_fd and barrier == "init-notification":
            await park()

    async def reap(
        child: asyncio.subprocess.Process, report_failure: Callable[[Exception], None]
    ) -> None:
        await real_reap(child, report_failure)
        assert child.returncode is not None
        if barrier == "outer-reap":
            await park()

    async def pipe(
        output: confine._Output,
        reader: asyncio.StreamReader,
        chunks: list[str],
        report_failure: Callable[[Exception], None],
    ) -> None:
        await real_pipe(output, reader, chunks, report_failure)
        kind = "stdout-eof" if chunks is output.stdout else "stderr-eof"
        if barrier == kind:
            assert reader.at_eof()
            await park()

    monkeypatch.setattr(confine, "_open_init_pidfd", remember_init)
    monkeypatch.setattr(confine, "_readable", readable)
    monkeypatch.setattr(confine, "_watch_reap", reap)
    monkeypatch.setattr(confine, "_watch_pipe", pipe)
    launch = asyncio.create_task(
        _launcher(tmp_path).run(
            "touch started; printf stdout; printf stderr >&2",
            cwd=tmp_path,
            deadline=_deadline(),
        )
    )
    witness = asyncio.create_task(noticed.wait())
    try:
        await asyncio.wait((launch, witness), timeout=3, return_when=asyncio.FIRST_COMPLETED)
        assert noticed.is_set(), f"launcher did not observe {barrier}"
        done, _ = await asyncio.wait((launch,), timeout=0.08)
        assert not done, f"launcher returned without joining {barrier}"
        for _ in range(3):
            launch.cancel()
            await asyncio.sleep(0)
            assert not launch.done()
    finally:
        release.set()
        witness.cancel()
        await asyncio.gather(witness, launch, return_exceptions=True)
    assert launch.cancelled()
    assert (tmp_path / "started").exists()


@pytest.mark.parametrize("registration", ["before-ready", "during-authorization"])
@pytest.mark.parametrize(
    "cancel", [False, True], ids=["reports-error", "cancel-during-known-denial"]
)
async def test_failed_init_watcher_polls_and_joins_before_reporting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registration: str,
    *,
    cancel: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    await _warm_preflight(tmp_path)
    evidence, release = asyncio.Event(), asyncio.Event()
    init_fd: int | None = None
    real_open, real_readable, real_poll = (
        confine._open_init_pidfd,
        confine._readable,
        confine._poll_init_exit,
    )
    events: list[WorkflowEvent] = []
    handles: list[confine.ConfinedLauncher] = []

    def remember_init(pid: int, outer: int) -> int:
        nonlocal init_fd
        init_fd = real_open(pid, outer)
        return init_fd

    loop = asyncio.get_running_loop()
    add_reader = loop.add_reader

    def inject_registration_failure(fd: int, *args: Any) -> None:
        if fd == init_fd:
            msg = "injected pidfd registration failure"
            raise OSError(msg)
        add_reader(fd, *args)

    async def hold_poll(fd: int) -> None:
        await real_poll(fd)
        assert fd == init_fd
        evidence.set()
        await release.wait()

    if registration == "during-authorization":
        real_watch, real_authorize = confine._watch_init, confine._authorize
        authorizing = asyncio.Event()

        async def delay_registration(
            fd: int, report_failure: Callable[[Exception], None], started: asyncio.Event
        ) -> None:
            started.set()
            await authorizing.wait()
            await real_watch(fd, report_failure, started)

        async def at_authorization(
            control: socket, deadline: float, check_confirmation: Callable[[], None]
        ) -> None:
            # Have the real registration fail in _authorize's last yield before GO.
            authorizing.set()
            await real_authorize(control, deadline, check_confirmation)

        monkeypatch.setattr(confine, "_watch_init", delay_registration)
        monkeypatch.setattr(confine, "_authorize", at_authorization)

    monkeypatch.setattr(confine, "_open_init_pidfd", remember_init)
    monkeypatch.setattr(loop, "add_reader", inject_registration_failure)
    monkeypatch.setattr(confine, "_poll_init_exit", hold_poll)
    assert confine._readable is real_readable  # exercise its actual registration, not a fake waiter

    @tool(capability="os.shell", description="Watch setup denial")
    async def custom(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        handles.append(ctx.launcher)
        return (await ctx.launcher.run(command, cwd=tmp_path, deadline=_deadline())).stdout

    async def sink(event: WorkflowEvent) -> None:
        events.append(event)

    runtime = _shell_runtime(ToolRegistry([custom]))
    recorder = TraceRecorder.create(tmp_path / "watcher.nemotrace")
    task = asyncio.create_task(
        runtime.run(
            {"command": "touch started"},
            event_sink=sink,
            trace_recorder=recorder,
        )
    )
    try:
        async with asyncio.timeout(4):
            await evidence.wait()
        assert init_fd is not None
        os.fstat(init_fd)  # still owned after independent poll found exit
        assert handles[0].observed_mode == "denied"
        if cancel:
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
        assert not any(event.kind == "tool_call_failed" for event in events)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    if cancel:
        assert task.cancelled()
    else:
        failure = task.exception()
        assert isinstance(failure, ConfinementDeniedError)
        assert "required confirmation watcher" in str(failure)
    (event,) = [event for event in events if event.kind == "tool_call_failed"]
    assert event.metadata["confinement"] == "denied"
    archived = _archived_failure(recorder)
    assert archived["confinement"] == "denied"
    if cancel:
        assert event.metadata["error_type"] == archived["error_type"] == "Cancelled"
    assert not (tmp_path / "started").exists()


@pytest.mark.parametrize("cancel", [False, True], ids=["reports-error", "interrupted"])
@pytest.mark.parametrize("broken", ["stdout", "stderr"])
async def test_output_processing_error_discards_to_eof_and_joins_other_pipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broken: str,
    *,
    cancel: bool,
) -> None:
    await _warm_preflight(tmp_path)
    drain, watch_pipe = confine._Output.drain, confine._watch_pipe
    noticed, release, discarded = asyncio.Event(), asyncio.Event(), asyncio.Event()
    failed_reader: asyncio.StreamReader | None = None

    async def fail_or_hold(
        out: confine._Output, reader: asyncio.StreamReader, chunks: list[str]
    ) -> None:
        nonlocal failed_reader
        kind = "stdout" if chunks is out.stdout else "stderr"
        if kind == broken:
            assert await reader.read(1)
            failed_reader = reader
            msg = f"injected {broken} processing error"
            raise OSError(msg)
        await drain(out, reader, chunks)
        noticed.set()
        await release.wait()

    async def observe_discard(
        out: confine._Output,
        reader: asyncio.StreamReader,
        chunks: list[str],
        report_failure: Callable[[Exception], None],
    ) -> None:
        await watch_pipe(out, reader, chunks, report_failure)
        if reader is failed_reader:
            discarded.set()

    monkeypatch.setattr(confine._Output, "drain", fail_or_hold)
    monkeypatch.setattr(confine, "_watch_pipe", observe_discard)
    # More than a pipe/transport buffer on both streams. Without discard, the
    # first write can block and the other stream never reaches EOF.
    payload = "import os; os.write(1, b'a' * 400000); os.write(2, b'b' * 400000)"
    cmd = f"touch started; exec /usr/bin/python3 -c {shlex.quote(payload)}"
    launcher = _launcher(tmp_path)
    task = asyncio.create_task(launcher.run(cmd, cwd=tmp_path, deadline=_deadline()))
    try:
        async with asyncio.timeout(3):
            await noticed.wait()
            await discarded.wait()
        assert failed_reader is not None
        assert failed_reader.at_eof()
        assert not task.done()
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert (tmp_path / "started").exists()
    if cancel:
        assert task.cancelled()
        assert launcher.observed_mode == "bwrap"
        exc = launcher._mode.terminal_error
    else:
        exc = task.exception()
    assert isinstance(exc, ConfinementError)
    assert f"injected {broken} processing error" in str(exc)


@pytest.mark.parametrize(
    "fault",
    ["translated", "sink-failure", "empty-argv", "bad-environment", "bad-bind"],
)
async def test_setup_denial_wins_over_handler_and_observer_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    failures: list[WorkflowEvent] = []
    invalid_setup = fault in {"empty-argv", "bad-environment", "bad-bind"}

    def unexpected_plan(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("malformed trusted arguments reached mount planning")

    if invalid_setup:
        monkeypatch.setattr(confine, "_build_mount_plan", unexpected_plan)

    @tool(capability="os.shell", description="Host error adapter")
    async def custom(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        launch = ctx.launcher
        if invalid_setup:
            with pytest.raises(ConfinementDeniedError):
                await launch.run_trusted(
                    () if fault == "empty-argv" else ("/bin/true",),
                    cwd=tmp_path,
                    deadline=_deadline(),
                    env={"invalid-name": "literal"} if fault == "bad-environment" else None,
                    ro_binds=cast("tuple[Path, ...]", (None,)) if fault == "bad-bind" else (),
                )
            return "unreachable success"
        try:
            await launch.run(command, cwd=tmp_path, deadline=_deadline())
        except ConfinementDeniedError as exc:
            if fault == "translated":
                msg = "handler mapped the failure"
                raise ValueError(msg) from exc
            raise
        return "unreachable success"

    async def sink(event: WorkflowEvent) -> None:
        if event.kind == "tool_call_failed":
            failures.append(event)
            if fault == "sink-failure":
                msg = "observer unavailable"
                raise OSError(msg)

    config = ConfinementConfig(bwrap_path=None if invalid_setup else tmp_path / "absent")
    recorder = TraceRecorder.create(tmp_path / "denial.nemotrace")
    with pytest.raises(ConfinementDeniedError) as denial:
        await _shell_runtime(ToolRegistry([custom]), config).run(
            {"command": "touch started"},
            trace_recorder=recorder,
            event_sink=sink,
        )
    if fault == "translated":
        assert isinstance(denial.value.__cause__, ToolInvocationError)
    if fault == "sink-failure":
        assert any("observer unavailable" in n for n in denial.value.__notes__)
    assert not (tmp_path / "started").exists()
    (event,) = failures
    assert event.metadata["confinement"] == "denied"
    assert _archived_failure(recorder)["error_type"] == "ConfinementDeniedError"


def _archived_failure(recorder: TraceRecorder) -> dict[str, Any]:
    records: list[dict[str, Any]] = [
        json.loads(line)
        for line in read_archive_entries(recorder.config.path)[EVENTS_PATH].splitlines()
    ]
    (error,) = [event for event in records if event["kind"] == "tool_call_failed"]
    return dict(error["metadata"])


async def test_non_cancellation_interruption_keeps_original_and_matches_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    class OperatorInterruptionError(BaseException):
        pass

    interruption = OperatorInterruptionError()
    seen: list[WorkflowEvent] = []

    @tool(capability="os.shell", description="Interrupt from trusted code")
    async def custom(*, command: str, ctx: ToolContext) -> str:
        raise interruption

    async def sink(event: WorkflowEvent) -> None:
        if event.kind == "tool_call_failed":
            seen.append(event)

    recorder = TraceRecorder.create(tmp_path / "interrupted.nemotrace")
    with pytest.raises(OperatorInterruptionError) as raised:
        await _shell_runtime(ToolRegistry([custom])).run(
            {"command": "true"}, trace_recorder=recorder, event_sink=sink
        )
    assert raised.value is interruption
    (event,) = seen
    assert (
        event.metadata["error_type"]
        == _archived_failure(recorder)["error_type"]
        == "OperatorInterruptionError"
    )
    assert event.metadata["confinement"] == "host-handler"


@pytest.mark.parametrize("fault", ["writable", "hard-linked"])
def test_explicit_executable_identity_refused_without_spawn(tmp_path: Path, fault: str) -> None:
    outside = tmp_path / "executable"
    outside.write_text("validation-only data")
    outside.chmod(0o555)
    config = ConfinementConfig(bwrap_path=outside)
    selection = confine.BwrapSelection.resolve(config)
    assert selection.require() == outside
    if fault == "writable":
        outside.chmod(0o755)
    else:
        grant = tmp_path / "grant"
        grant.mkdir()
        alias = grant / "alias"
        alias.hardlink_to(outside)
        assert alias.samefile(outside)
    # Also reject a file that changed since runtime construction.
    with pytest.raises(ConfinementError, match="no longer a trusted executable"):
        selection.checked()
    with pytest.raises(ConfinementError, match="writable, multiply linked"):
        confine.BwrapSelection.resolve(config).require()


async def test_no_shell_without_passwd_entry_or_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)

    def no_passwd(uid: int) -> Any:
        raise KeyError(uid)

    monkeypatch.setattr(pwd, "getpwuid", no_passwd)

    class EmptyStage:
        async def execute(self, ctx: rt.StageContext) -> dict[str, object]:  # noqa: ARG002
            return {}

    manifest = rt.WorkflowManifest(
        workflow_id="NoShell",
        entry_stage_id="Only",
        exit_stage_ids=frozenset({"Only"}),
        inputs=(),
        capabilities=frozenset(),
        policies=(),
        stages=(rt.StageSpec("Only", "", (), (), frozenset(), ()),),
    )
    runtime = rt.WorkflowRuntime(
        manifest=manifest, tools=ToolRegistry([]), stage_executor=EmptyStage()
    )
    assert (await runtime.run({})).output == {}


def test_write_trace_archive_preserves_long_valid_basename(tmp_path: Path) -> None:
    path = tmp_path / ("a" * 220 + ".nemotrace")
    write_trace_archive(path, {"manifest.json": b"{}"})
    assert read_archive_entries(path) == {"manifest.json": b"{}"}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("change", ["missing-pin", "covering-mount", "writable-under-ro"])
def test_validator_rejects_corrupted_final_graph(tmp_path: Path, change: str) -> None:
    ws = tmp_path / "ws"
    parent = ws / "movable"
    dest = parent / "destination"
    child = dest / "child"
    child.mkdir(parents=True)
    cfg = ConfinementConfig()
    plan = confine.StageConfinementPlan(cfg, (ws,), destinations=(dest,))
    graph = confine._build_mount_plan(plan, ws, (), confine._resolve_bwrap(cfg))
    graph.validate()
    assert parent in graph.pins
    if change == "missing-pin":
        mounts = tuple(m for m in graph.mounts if m.target != parent)
        error = "missing a guard or an ancestor pin"
    elif change == "covering-mount":
        mounts = (*graph.mounts, confine._Mount("--bind", ws, ws))
        error = "covers a pin or protection"
    else:
        mounts = (*graph.mounts[:-1], confine._Mount("--bind", child, child), graph.mounts[-1])
        error = "writable mount under protected path"
    with pytest.raises(ConfinementDeniedError, match=error):
        replace(graph, mounts=mounts).validate()


def _fd_path(fd: int) -> Path:
    return Path(f"/proc/self/fd/{fd}").readlink()


async def test_journal_barrier_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Adapted from the independent review. All syscalls are performed on real
    # files; the event recording makes the durability order observable.
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    parent = effect / "out"
    q = parent / "published"
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    temp = state / "placeholders.json.tmp"
    events: list[tuple[str, str]] = []
    fsync, mkdir, rmdir, rename = os.fsync, os.mkdir, os.rmdir, os.replace
    spawn = asyncio.create_subprocess_exec

    def synced(fd: int) -> None:
        fsync(fd)
        path = _fd_path(fd)
        if path == temp:
            data = json.loads(path.read_text())
            events.append(("sync-file", data[0]["state"] if data else "cleared"))
        elif path in (state, parent):
            events.append(("sync-dir", path.name))

    def made(path: Any, *a: Any, **kw: Any) -> None:
        mkdir(path, *a, **kw)
        if path == q.name:
            events.append(("mkdir", path))

    def removed(path: Any, *a: Any, **kw: Any) -> None:
        rmdir(path, *a, **kw)
        if path == q.name:
            events.append(("rmdir", path))

    def renamed(src: Any, dst: Any, **kw: Any) -> None:
        rename(src, dst, **kw)
        if src == temp.name:
            events.append(("replace", dst))

    async def spawned(*a: Any, **kw: Any) -> asyncio.subprocess.Process:
        if str(ws) in a[: a.index("--info-fd")]:
            events.append(("spawn", "payload"))
        return await spawn(*a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", synced)
        patch.setattr(os, "mkdir", made)
        patch.setattr(os, "rmdir", removed)
        patch.setattr(os, "replace", renamed)
        patch.setattr(asyncio, "create_subprocess_exec", spawned)
        await _contract_shell_runtime(ws, effect, config=ConfinementConfig(state_dir=state)).run(
            {"command": "touch started"},
        )

    def persist(value: str) -> list[tuple[str, str]]:
        return [("sync-file", value), ("replace", "placeholders.json"), ("sync-dir", "state")]

    assert events == [
        *persist("pending"),
        ("mkdir", q.name),
        ("sync-dir", "out"),
        *persist("identified"),
        ("spawn", "payload"),
        ("rmdir", q.name),
        ("sync-dir", "out"),
        *persist("cleared"),
    ]
    assert (ws / "started").exists()
    assert not q.exists()


@pytest.mark.parametrize("point", ["write", "replace", "file-fsync", "directory-fsync"])
@pytest.mark.parametrize("phase", ["pending", "identified"])
async def test_journal_failure_prevents_spawn_and_a_second_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    point: str,
    phase: str,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    q = effect / "out" / "published"
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    temp, active = state / "placeholders.json.tmp", state / "placeholders.json"
    fsync, rename, write = os.fsync, os.replace, json.dump
    spawn, digest = asyncio.create_subprocess_exec, rt.live_subject_digest
    seen: list[str] = []

    def has_phase(path: Path) -> bool:
        return json.loads(path.read_text())[0]["state"] == phase

    def fail() -> None:
        seen.append("injected")
        msg = f"injected journal {phase} {point} failure"
        raise OSError(msg)

    def written(data: Any, f: Any, **kw: Any) -> None:
        if point == "write" and _fd_path(f.fileno()) == temp and data[0]["state"] == phase:
            fail()
        write(data, f, **kw)

    def synced(fd: int) -> None:
        path = _fd_path(fd)
        if point == "file-fsync" and path == temp and has_phase(temp):
            fail()
        if point == "directory-fsync" and path == state and active.exists() and has_phase(active):
            fail()
        fsync(fd)

    def renamed(src: Any, dst: Any, **kw: Any) -> None:
        if point == "replace" and src == temp.name and has_phase(temp):
            fail()
        rename(src, dst, **kw)

    def scanning(root: Path, provider: SubjectProvider) -> str:
        seen.append("digest")
        return digest(root, provider)

    async def spawned(*a: Any, **kw: Any) -> asyncio.subprocess.Process:
        if str(ws) in a[: a.index("--info-fd")]:
            seen.append("spawn")
        return await spawn(*a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", written)
        patch.setattr(os, "fsync", synced)
        patch.setattr(os, "replace", renamed)
        patch.setattr(rt, "live_subject_digest", scanning)
        patch.setattr(asyncio, "create_subprocess_exec", spawned)
        with pytest.raises(ConfinementError, match=f"injected journal {phase} {point}"):
            await _contract_shell_runtime(
                ws, effect, config=ConfinementConfig(state_dir=state)
            ).run(
                {"command": "touch started"},
            )
    assert seen == ["digest", "injected"]
    assert q.exists() == (phase == "identified")
    assert not (ws / "started").exists()
    assert not (q / "candidate").exists()


@pytest.mark.parametrize("protect", ["destination", "preserved-prefix"])
async def test_unresolved_cleanup_blocks_caught_and_queued_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    protect: str,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    await _warm_preflight(ws)
    parent = effect / "out" if protect == "destination" else ws / "src"
    parent.mkdir(exist_ok=True)
    q = parent / "published"
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    counted: list[str] = []
    graph, spawn, digest = (
        confine._build_mount_plan,
        asyncio.create_subprocess_exec,
        rt.live_subject_digest,
    )
    starts_acquire = asyncio.Event()
    run_ref: confine.RunConfinement | None = None
    start = confine.RunConfinement.start

    def remember_run(*a: Any, **kw: Any) -> confine.RunConfinement:
        nonlocal run_ref
        run = start(*a, **kw)
        run_ref = run
        acquire = run.lock.acquire

        async def observe_acquire() -> bool:
            if run.lock.locked():
                starts_acquire.set()
            return await acquire()

        monkeypatch.setattr(run.lock, "acquire", observe_acquire)
        return run

    def planning(*a: Any, **kw: Any) -> confine.MountPlan:
        counted.append("plan")
        return graph(*a, **kw)

    async def spawned(*a: Any, **kw: Any) -> asyncio.subprocess.Process:
        counted.append("spawn")
        return await spawn(*a, **kw)

    def scanning(root: Path, provider: SubjectProvider) -> str:
        counted.append("digest")
        return digest(root, provider)

    @tool(
        capability="os.shell", description="Adapter trying a queued retry", returns={"stdout": str}
    )
    async def retry(*, command: str, ctx: ToolContext) -> dict[str, str]:
        assert ctx.launcher is not None
        launch = ctx.launcher
        first = asyncio.create_task(launch.run(command, cwd=ws, deadline=_deadline()))
        second: asyncio.Task[confine.LaunchResult] | None = None
        try:
            await _wait_for_path(ws / "started")
            second = asyncio.create_task(launch.run("touch retry", cwd=ws, deadline=_deadline()))
            async with asyncio.timeout(4):
                await starts_acquire.wait()
        finally:
            (ws / "finish").touch()
        with pytest.raises(ConfinementError, match="unverified NemoIR placeholder"):
            await first
        assert run_ref is not None
        assert run_ref.unsafe
        assert second is not None
        with pytest.raises(ConfinementError, match="prior shell cleanup is unresolved"):
            await second
        with pytest.raises(ConfinementError, match="prior shell cleanup is unresolved"):
            await launch.run("touch retry-again", cwd=ws, deadline=_deadline())
        return {"stdout": "ignored cleanup failure"}

    monkeypatch.setattr(confine.RunConfinement, "start", remember_run)
    monkeypatch.setattr(confine, "_build_mount_plan", planning)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawned)
    monkeypatch.setattr(rt, "live_subject_digest", scanning)
    includes = ("source.txt",) if protect == "destination" else ("src/published/**",)
    paths = ("out/published/candidate",) if protect == "destination" else ()
    runtime = _contract_shell_runtime(
        ws,
        effect,
        shell=retry,
        paths=paths,
        include=includes,
        config=ConfinementConfig(state_dir=state),
    )
    command = (
        f"chmod 500 {shlex.quote(str(parent))}; touch started; "
        "while [ ! -e finish ]; do sleep .01; done"
    )
    try:
        with pytest.raises(ConfinementError, match="unverified NemoIR placeholder"):
            await runtime.run({"command": command})
        assert counted == ["digest", "plan", "spawn"]
        assert (ws / "started").exists()
        assert not (ws / "retry").exists()
        assert not (ws / "retry-again").exists()
        assert not list(q.iterdir())
    finally:
        parent.chmod(0o700)
