"""Required integration tests; asserted isolation is provided by real bwrap."""

# White-box hooks stop the real supervisor at boundaries; probe files use short local I/O.
# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001, ASYNC240
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import select
import shlex
import shutil
import signal
import socket
import subprocess
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from nemoir_runtime import confine
from nemoir_runtime import runtime as runtime_module
from nemoir_runtime.confine import (
    CallModeRecord,
    ConfinedLauncher,
    ConfinementConfig,
    StageConfinementPlan,
)
from nemoir_runtime.errors import (
    ConfinementDeniedError,
    ConfinementError,
    ConfinementUnavailableError,
)
from nemoir_runtime.official_tools import ShellResult, read_file, run_check, run_shell
from nemoir_runtime.publication import PublicationError, scan_publication
from nemoir_runtime.replay import replay_trace
from nemoir_runtime.runtime import (
    ContractHostConfig,
    ContractSpec,
    ContractStageSpec,
    ExprSpec,
    InputSpec,
    PolicySpec,
    PublishSnapshotSpec,
    RefSpec,
    RequiredCapabilitySpec,
    StageContext,
    StageExecutionSpec,
    StageExecutor,
    StageSpec,
    TriggerSpec,
    WorkflowManifest,
    WorkflowRuntime,
    WriteSpec,
)
from nemoir_runtime.snapshots import SnapshotStore, VerifierSession
from nemoir_runtime.subjects import SubjectProvider
from nemoir_runtime.tools import Tool, ToolContext, ToolRegistry, tool
from nemoir_runtime.trace import HostProvenance, TraceError, TraceRecorder, verify_archive

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Mapping

    from nemoir_runtime.events import WorkflowEvent


@pytest.fixture(scope="session", autouse=True)
def require_bwrap(tmp_path_factory: pytest.TempPathFactory) -> None:
    try:
        executable = confine._resolve_bwrap(
            ConfinementConfig(state_dir=tmp_path_factory.mktemp("probe-state")),
        )
        subprocess.run(  # noqa: S603 - fixed capability check with the resolved bwrap
            [
                executable,
                "--unshare-all",
                "--unshare-user",
                "--disable-userns",
                "--ro-bind",
                "/",
                "/",
                "--",
                "/bin/true",
            ],
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (ConfinementUnavailableError, OSError, subprocess.SubprocessError):
        if os.environ.get("NEMOIR_CONFINEMENT_TESTS") == "optional":
            pytest.skip("bubblewrap or unprivileged Linux namespaces are unavailable")
        raise


def _deadline(seconds: float = 5) -> float:
    return asyncio.get_running_loop().time() + seconds


def _launcher(ws: Path, **settings: Any) -> ConfinedLauncher:
    plan = StageConfinementPlan(ConfinementConfig(**settings), (ws,))
    return ConfinedLauncher(plan, CallModeRecord(), asyncio.Lock())


async def _warm_preflight(grant: Path) -> None:
    """Keep payload fault injection from affecting the no-grant probe."""
    config = ConfinementConfig()
    await confine.require_bwrap_available(confine.BwrapSelection.resolve(config), config, (grant,))


async def test_command_argument_quotes_newline_and_leading_dash(tmp_path: Path) -> None:
    result = await _launcher(tmp_path).run(
        "-n\ntouch started\nprintf '%s' 'literal \" / $HOME'",
        cwd=tmp_path,
        deadline=_deadline(),
    )
    assert (tmp_path / "started").exists()
    assert result.exit_code == 0
    assert result.stdout == 'literal " / $HOME'


async def test_authorized_nonzero_is_payload_status(tmp_path: Path) -> None:
    result = await _launcher(tmp_path).run(
        "touch started; exit 1", cwd=tmp_path, deadline=_deadline()
    )
    assert (tmp_path / "started").exists()
    assert result.exit_code == 1
    assert not result.timed_out


@pytest.mark.parametrize("handler", [run_shell, run_check], ids=["shell", "check"])
@pytest.mark.parametrize("signal_exit", [False, True], ids=["exit-143", "sigterm"])
async def test_official_abi_distinguishes_signal_from_number(
    tmp_path: Path,
    handler: Tool,
    *,
    signal_exit: bool,
) -> None:
    ctx = ToolContext(workflow_id="SignalABI", stage_id="Shell", inputs={"cwd": str(tmp_path)})
    ending = 'kill -TERM "$$"' if signal_exit else "exit 143"
    result = await handler.handler(command=f"touch started; {ending}", ctx=ctx)
    assert result.exit_code == (-signal.SIGTERM if signal_exit else 143)
    assert not result.timed_out
    assert (tmp_path / "started").exists()


@pytest.mark.parametrize(
    "writes",
    [
        [],
        [b"NEMOIR-G"],
        [b"wrong\n"],
        [b"NEMOIR-\0GO\n"],
        [b"NEMOIR-GO\n", b"extra"],
        [b"NEMOIR-GO\n"],
        [b"NEMOIR-", b"GO", b"\n"],
    ],
    ids=["eof", "partial-eof", "wrong", "embedded-nul", "trailing-bytes", "delayed-go", "split-go"],
)
async def test_real_gate_token_protocol(tmp_path: Path, writes: list[bytes]) -> None:
    # Drive the channel directly to exercise the actual gate before/after EOF.
    plan = StageConfinementPlan(ConfinementConfig(), (tmp_path,))
    executable = confine._resolve_bwrap(plan.config)
    args = confine._build_mount_plan(plan, tmp_path, (), executable).render(plan.config)
    parent, child = socket.socketpair()
    with parent, child:
        parent.setblocking(False)  # noqa: FBT003 - positional-only socket method
        proc = await asyncio.create_subprocess_exec(
            executable,
            *args,
            "--",
            *confine._gate_argv(
                (*confine._SHELL_EXEC, "touch started; printf 'ran'"), cwd=tmp_path
            ),
            stdin=child.fileno(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        child.close()
        try:
            async with asyncio.timeout(5):
                await confine._wait_ready(parent)
                await asyncio.sleep(0.025)
                assert not (tmp_path / "started").exists()
                for data in writes:
                    await asyncio.get_running_loop().sock_sendall(parent, data)
                    await asyncio.sleep(0.025)
                    assert not (tmp_path / "started").exists()
                parent.shutdown(socket.SHUT_WR)
                stdout, _ = await proc.communicate()
                authorized = b"".join(writes) == confine._GO
                assert proc.returncode == (0 if authorized else 125)
                assert stdout == (b"ran" if authorized else b"")
                assert (tmp_path / "started").exists() == authorized
        finally:
            parent.close()
            if proc.returncode is None:
                proc.kill()
                await proc.communicate()


async def test_missing_bind_never_returns_shell_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    support = tmp_path / "support"
    support.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    await _warm_preflight(ws)
    spawn = asyncio.create_subprocess_exec

    async def remove_source_then_spawn(*a: Any, **kw: Any) -> asyncio.subprocess.Process:
        support.rmdir()
        return await spawn(*a, **kw)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", remove_source_then_spawn)
    launcher = _launcher(ws, ro_paths=(support,))
    with pytest.raises(ConfinementDeniedError):
        await launcher.run("touch started", cwd=ws, deadline=_deadline())
    assert not (ws / "started").exists()
    assert launcher.observed_mode == "denied"


@pytest.mark.parametrize("trusted", [False, True])
@pytest.mark.parametrize("shared", [False, True])
async def test_actual_net_namespace(tmp_path: Path, *, trusted: bool, shared: bool) -> None:
    launcher = _launcher(tmp_path, share_net=shared)
    cmd = "touch started; stat -Lc %i /proc/self/ns/net"
    if trusted:
        result = await launcher.run_trusted(
            ("/bin/sh", "-c", cmd), cwd=tmp_path, deadline=_deadline()
        )
    else:
        result = await launcher.run(cmd, cwd=tmp_path, deadline=_deadline())
    assert result.exit_code == 0
    assert (tmp_path / "started").exists()
    assert (int(result.stdout) == Path("/proc/self/ns/net").stat().st_ino) == shared


_FD_PROBE = """
import json, os
from pathlib import Path
Path("started").touch()
fds = {}
for fd in os.listdir("/proc/self/fd"):
    try:
        fds[fd] = os.readlink("/proc/self/fd/" + fd)
    except FileNotFoundError:
        pass
print(json.dumps(fds))
print(repr(os.read(0, 4)))
"""


@pytest.mark.parametrize("form", ["shell", "direct", "env"])
async def test_descriptor_boundary_and_trusted_argv(tmp_path: Path, form: str) -> None:
    launcher = _launcher(tmp_path)
    script = _FD_PROBE + "print(os.getenv('PYTHON_ADAPTER_TEST'))\n"
    value = "literal; $(touch wrong) \" '\n--"
    argv = ("/usr/bin/python3", "-I", "-c", script)
    if form == "shell":
        result = await launcher.run(shlex.join(argv), cwd=tmp_path, deadline=_deadline())
    else:
        env = {"PYTHON_ADAPTER_TEST": value} if form == "env" else None
        result = await launcher.run_trusted(argv, cwd=tmp_path, deadline=_deadline(), env=env)
    assert result.exit_code == 0, result.stderr
    assert (tmp_path / "started").exists()
    assert not (tmp_path / "wrong").exists()
    records = result.stdout.split("\n", 2)
    fds = json.loads(records[0])
    assert fds.keys() == {"0", "1", "2"}
    assert fds["0"] == "/dev/null"
    assert fds["1"].startswith("pipe:")
    assert fds["2"].startswith("pipe:")
    assert records[1] == "b''"
    assert records[2] == (value if form == "env" else "None") + "\n"


async def test_trusted_support_file_is_read_only(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    support = tmp_path / "support"
    support.write_text("original")
    path = shlex.quote(str(support))
    result = await _launcher(ws).run_trusted(
        ("/bin/sh", "-ec", f"touch started; ! (printf 'changed' >{path}); cat {path}"),
        cwd=ws,
        deadline=_deadline(),
        ro_binds=(support,),
    )
    assert result.exit_code == 0
    assert result.stdout == "original"
    assert (ws / "started").exists()
    assert support.read_text() == "original"


@pytest.mark.parametrize("name", ["LD_PRELOAD", "PYTHONPATH", "BASH_ENV", "ENV"])
async def test_gate_environment_disallows_loader_and_shell_startup_names(
    tmp_path: Path,
    name: str,
) -> None:
    with pytest.raises(ConfinementDeniedError, match="unsafe environment allowlist"):
        await _launcher(tmp_path, env_allowlist=(name,)).run(
            "touch started",
            cwd=tmp_path,
            deadline=_deadline(),
        )
    assert not (tmp_path / "started").exists()


async def test_output_drained_to_eof_with_combined_character_bound(tmp_path: Path) -> None:
    script = "import sys; print('λ'*210000); print('雪'*210000, file=sys.stderr)"
    result = await _launcher(tmp_path).run(
        f"touch started; python3 -c {shlex.quote(script)}",
        cwd=tmp_path,
        deadline=_deadline(),
    )
    assert result.exit_code == 0
    assert (tmp_path / "started").exists()
    assert result.truncated
    assert len(result.stdout) + len(result.stderr) == 200_000
    assert set(result.stdout + result.stderr) <= {"λ", "雪", "\n"}


async def test_adapter_env_not_present_in_real_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture = 'import os\nos.write(1, open("/proc/self/environ", "rb").read() + b"\\n")\n'
    monkeypatch.setattr(confine, "_GATE", capture + confine._GATE)
    result = await _launcher(tmp_path).run_trusted(
        ("/bin/sh", "-c", 'touch started; printf "%s" "$PYTHON_ADAPTER_TEST"'),
        cwd=tmp_path,
        deadline=_deadline(),
        env={"PYTHON_ADAPTER_TEST": "later"},
    )
    gate_env, payload_out = result.stdout.split("\n")
    environment = dict(record.split("=", 1) for record in gate_env.rstrip("\0").split("\0"))
    assert environment.pop("PWD", "/") == "/"  # bwrap starts the gate at its fixed cwd
    assert environment == confine._BASE_ENV
    assert payload_out == "later"
    assert (tmp_path / "started").exists()


async def test_bwrap_exit_before_info_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _warm_preflight(tmp_path)
    spawn = asyncio.create_subprocess_exec

    async def invalid_bwrap_flag(
        executable: Path | str,
        *args: Any,
        **kwargs: Any,
    ) -> asyncio.subprocess.Process:
        return await spawn(executable, "--nemoir-test-invalid-flag", *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", invalid_bwrap_flag)
    with pytest.raises(ConfinementDeniedError, match="info record"):
        await _launcher(tmp_path).run("touch started", cwd=tmp_path, deadline=_deadline())
    assert not (tmp_path / "started").exists()


async def test_real_info_record_may_arrive_in_fragments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _warm_preflight(tmp_path)
    original = confine._read_info
    read = os.read
    calls = 0

    async def fragmented(fd: int) -> int:
        def limited(source: int, length: int) -> bytes:
            nonlocal calls
            if source == fd:
                calls += 1
                return read(source, min(length, 3))
            return read(source, length)

        with monkeypatch.context() as patch:
            patch.setattr(confine.os, "read", limited)
            return await original(fd)

    monkeypatch.setattr(confine, "_read_info", fragmented)
    result = await _launcher(tmp_path).run("touch started", cwd=tmp_path, deadline=_deadline())
    assert result.exit_code == 0
    assert calls > 5
    assert (tmp_path / "started").exists()


async def test_ordinary_payload_environment_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEMOIR_TEST_ALLOWED", "allowed")
    monkeypatch.setenv("NEMOIR_TEST_EXCLUDED", "excluded")
    result = await _launcher(tmp_path, env_allowlist=("NEMOIR_TEST_ALLOWED",)).run(
        'touch started; printf "%s\\n" "$NEMOIR_TEST_ALLOWED" '
        '"${NEMOIR_TEST_EXCLUDED-unset}" "$HOME" "$TMPDIR"',
        cwd=tmp_path,
        deadline=_deadline(),
    )
    assert result.exit_code == 0
    assert result.stdout.splitlines() == ["allowed", "unset", "/tmp", "/tmp"]
    assert (tmp_path / "started").exists()


@pytest.mark.parametrize("point", ["spawn", "setup", "ready"])
async def test_cancel_before_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    await _warm_preflight(tmp_path)
    parked = asyncio.Event()
    resume = asyncio.Event()
    spawn, info, authorize = asyncio.create_subprocess_exec, confine._read_info, confine._authorize

    async def hold_spawn(*a: Any, **kw: Any) -> asyncio.subprocess.Process:
        proc = await spawn(*a, **kw)
        parked.set()
        await resume.wait()
        return proc

    async def hold_setup(fd: int) -> int:
        parked.set()
        await resume.wait()
        return await info(fd)

    async def hold_ready(
        sock: socket.socket, deadline: float, check_confirmation: Callable[[], None]
    ) -> None:
        parked.set()
        await resume.wait()
        await authorize(sock, deadline, check_confirmation)

    if point == "spawn":
        monkeypatch.setattr(asyncio, "create_subprocess_exec", hold_spawn)
    elif point == "setup":
        monkeypatch.setattr(confine, "_read_info", hold_setup)
    else:
        monkeypatch.setattr(confine, "_authorize", hold_ready)
    task = asyncio.create_task(
        _launcher(tmp_path).run("touch started", cwd=tmp_path, deadline=_deadline())
    )
    try:
        async with asyncio.timeout(5):
            await parked.wait()
            task.cancel()
            await asyncio.sleep(0)
            assert not (tmp_path / "started").exists()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not (tmp_path / "started").exists()


@pytest.mark.parametrize("boundary", ["expired-before-timer", "pending-cancel"])
async def test_real_release_checkpoint_refuses_before_any_go(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    await _warm_preflight(tmp_path)
    authorize = confine._authorize
    send = socket.socket.send
    reached = asyncio.Event()
    control_socket: socket.socket | None = None
    sent: list[bytes] = []

    def record_send(sock: socket.socket, data: bytes, flags: int = 0) -> int:
        if sock is control_socket:
            sent.append(bytes(data))
        return send(sock, data, flags)

    async def at_boundary(
        control: socket.socket, deadline: float, check_confirmation: Callable[[], None]
    ) -> None:
        nonlocal control_socket
        control_socket = control
        reached.set()
        if boundary == "expired-before-timer":
            # The outer timeout is still in the future. Only the final check
            # in real _authorize can notice this expired release deadline.
            await authorize(control, asyncio.get_running_loop().time() - 1, check_confirmation)
        else:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert task.cancelling()
            await authorize(control, deadline, check_confirmation)

    monkeypatch.setattr(confine, "_authorize", at_boundary)
    monkeypatch.setattr(socket.socket, "send", record_send)
    launch = _launcher(tmp_path).run("touch started", cwd=tmp_path, deadline=_deadline())
    if boundary == "expired-before-timer":
        with pytest.raises(ConfinementDeniedError, match="setup deadline expired"):
            await launch
    else:
        with pytest.raises(asyncio.CancelledError):
            await launch
    assert reached.is_set()
    assert not sent  # the real peer could not receive authorization
    assert not (tmp_path / "started").exists()


_DETACHED = """
import os, time
from pathlib import Path
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        # Keep stdout/stderr open. Host synchronizes before parent exit.
        Path('pid-tmp').write_text(str(os.getpid()))
        Path('pid-tmp').rename('started')
        time.sleep(30)
        Path('late').touch()
    os._exit(0)
while not Path('finish').exists():
    time.sleep(.005)
"""


async def _wait_for_path(path: Path) -> None:
    async with asyncio.timeout(5):
        while not path.exists():  # noqa: ASYNC110 - process outside the asyncio loop
            await asyncio.sleep(0.005)


@pytest.mark.parametrize("ending", ["normal", "timeout", "cancel"])
async def test_detached_process_confirmed_dead_before_return(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    init: int | None = None
    real_pidfd = confine._open_init_pidfd

    def remember_init(pid: int, outer_pid: int) -> int:
        nonlocal init
        init = pid
        return real_pidfd(pid, outer_pid)

    monkeypatch.setattr(confine, "_open_init_pidfd", remember_init)
    monkeypatch.chdir(tmp_path)
    cmd = shlex.join(("exec", "/usr/bin/python3", "-I", "-c", _DETACHED))
    results: list[ShellResult] = []
    executor = _OfficialShellObservation(
        lambda: cmd, results.append, timeout=1 if ending == "timeout" else 5
    )
    runtime = _shell_runtime(ToolRegistry([run_shell]), executor=executor)
    task = asyncio.create_task(runtime.run({}))
    peer_fd = None
    try:
        await _wait_for_path(tmp_path / "started")
        assert init is not None
        # In the real PID namespace the orphan is reparented to its init.
        # Synchronize with that reparenting, then hold a host pidfd for it.
        namespace_pid = (tmp_path / "started").read_text()
        async with asyncio.timeout(0.5):
            while peer_fd is None:
                children = Path(f"/proc/{init}/task/{init}/children").read_text().split()
                for pid in children:
                    try:
                        status = Path(f"/proc/{pid}/status").read_text()
                    except FileNotFoundError:
                        continue
                    nspid = next(line for line in status.splitlines() if line.startswith("NSpid:"))
                    if nspid.split()[-1] == namespace_pid:
                        peer_fd = os.pidfd_open(int(pid))
                        break
                if peer_fd is None:
                    await asyncio.sleep(0.005)
        if ending == "normal":
            (tmp_path / "finish").touch()
        if ending == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
            (result,) = results
            assert result.timed_out == (ending == "timeout")
            assert result.exit_code == (None if ending == "timeout" else 0)
        assert peer_fd is not None
        assert select.select([peer_fd], [], [], 0)[0] == [peer_fd]
        assert not (tmp_path / "late").exists()
    finally:
        if peer_fd is not None:
            os.close(peer_fd)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_repeated_cancel_waits_for_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _warm_preflight(tmp_path)
    pipes_eof = asyncio.Event()
    allow_finish = asyncio.Event()
    drain = confine._Output.drain

    async def hold_eof(
        out: confine._Output, reader: asyncio.StreamReader, chunks: list[str]
    ) -> None:
        await drain(out, reader, chunks)
        pipes_eof.set()
        await allow_finish.wait()

    monkeypatch.setattr(confine._Output, "drain", hold_eof)
    task = asyncio.create_task(
        _launcher(tmp_path).run(
            "touch started; exec sleep 30",
            cwd=tmp_path,
            deadline=_deadline(),
        )
    )
    try:
        await _wait_for_path(tmp_path / "started")
        task.cancel()
        async with asyncio.timeout(5):
            await pipes_eof.wait()
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
    finally:
        allow_finish.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_base_renders_unmerged_lib64_directory(tmp_path: Path) -> None:
    (tmp_path / "lib64").mkdir()
    (tmp_path / "bin").symlink_to("usr/bin")
    base = {m.target: m.render() for m in confine._base_mounts(tmp_path)}
    assert base[Path("/lib64")] == ["--ro-bind", "/lib64", "/lib64"]
    assert base[Path("/bin")] == ["--symlink", "usr/bin", "/bin"]
    assert Path("/lib32") not in base


class _CallShell:
    async def execute(self, ctx: StageContext) -> dict[str, object]:
        await ctx.call_tool("os.shell", {"command": ctx.inputs["command"]})
        return {}


def _shell_runtime(
    tools: ToolRegistry,
    config: ConfinementConfig | None = None,
    *,
    executor: StageExecutor | None = None,
) -> WorkflowRuntime:
    # Hand-built manifest: capability reachability comes from the stage.
    manifest = WorkflowManifest(
        workflow_id="ShellTest",
        entry_stage_id="Edit",
        exit_stage_ids=frozenset({"Edit"}),
        capabilities=frozenset(),
        policies=(),
        inputs=(InputSpec(name="command", type="string"),),
        stages=(
            StageSpec(
                id="Edit",
                prompt="",
                reads=(),
                writes=(),
                transitions=(),
                requires=frozenset({"os.shell"}),
            ),
        ),
    )
    return WorkflowRuntime(
        manifest=manifest,
        tools=tools,
        stage_executor=executor or _CallShell(),
        confinement=config,
    )


@pytest.mark.parametrize("mode", ["host-handler", "bwrap", "denied"])
async def test_dispatch_observed_mode_and_sticky_denial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    host_ws = tmp_path / "workspace"
    host_ws.mkdir()
    monkeypatch.chdir(host_ws)
    saved: list[ConfinedLauncher] = []
    dispatch_events: list[WorkflowEvent] = []

    @tool(capability="os.shell", description="Test adapter")
    async def shell_adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        saved.append(ctx.launcher)
        if mode == "host-handler":
            (host_ws / "host-started").touch()
            return "from host code"
        result = await ctx.launcher.run(command, cwd=host_ws, deadline=_deadline())
        assert result.exit_code == 0
        if mode == "denied":
            with pytest.raises(ConfinementDeniedError):
                await ctx.launcher.run("touch later", cwd=tmp_path, deadline=_deadline())
            return "attempted to swallow denial"
        return "from bwrap"

    async def sink(event: WorkflowEvent) -> None:
        dispatch_events.append(event)

    runtime = _shell_runtime(ToolRegistry([shell_adapter]))
    if mode == "denied":
        with pytest.raises(ConfinementDeniedError, match="outside writable grants"):
            await runtime.run({"command": "touch started"}, event_sink=sink)
        assert any(e.kind == "tool_call_failed" for e in dispatch_events)
        assert not any(e.kind == "tool_call_completed" for e in dispatch_events)
    else:
        await runtime.run({"command": "touch started"}, event_sink=sink)
        assert any(e.kind == "tool_call_completed" for e in dispatch_events)
    assert (host_ws / ("host-started" if mode == "host-handler" else "started")).is_file()
    assert not (tmp_path / "later").exists()
    (launcher,) = saved
    assert launcher.observed_mode == mode
    with pytest.raises(ConfinementError, match="no longer active"):
        await launcher.run("touch revoked", cwd=host_ws, deadline=_deadline())
    assert not (host_ws / "revoked").exists()


async def test_dispatch_revokes_and_reaps_a_still_active_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    launches: list[asyncio.Task[confine.LaunchResult]] = []

    @tool(capability="os.shell", description="Leave a mediated launch running")
    async def shell_adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        launches.append(
            asyncio.create_task(ctx.launcher.run(command, cwd=tmp_path, deadline=_deadline()))
        )
        await _wait_for_path(tmp_path / "started")
        return "returned without awaiting launcher"

    with pytest.raises(
        ConfinementError,
        match="confined launch was interrupted before it produced a result",
    ):
        await _shell_runtime(ToolRegistry([shell_adapter])).run(
            {"command": "touch started; exec sleep 30"}
        )
    (task,) = launches
    assert task.cancelled()
    assert (tmp_path / "started").exists()


async def test_official_tool_unavailable_identified_at_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runtime = _shell_runtime(
        ToolRegistry([run_shell]), ConfinementConfig(bwrap_path=tmp_path / "missing")
    )
    with pytest.raises(ConfinementUnavailableError, match="no trusted bubblewrap"):
        await runtime.run({"command": "touch started"})
    assert not (tmp_path / "started").exists()


async def test_cancelled_shell_dispatch_records_failure_after_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    events: list[WorkflowEvent] = []
    seen: list[ConfinedLauncher] = []

    @tool(capability="os.shell", description="Cancellable shell")
    async def observing_shell(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        seen.append(ctx.launcher)
        return (await ctx.launcher.run(command, cwd=ws, deadline=_deadline())).stdout

    async def sink(event: WorkflowEvent) -> None:
        if event.kind == "tool_call_failed":
            assert seen[0].observed_mode == "bwrap"
            with pytest.raises(ConfinementError, match="no longer active"):
                await seen[0].run("touch revoked", cwd=ws, deadline=_deadline())
        events.append(event)

    recorder = TraceRecorder.create(tmp_path / "cancel.nemotrace", provenance=HostProvenance())
    runtime = _shell_runtime(ToolRegistry([observing_shell]))
    task = asyncio.create_task(
        runtime.run(
            {"command": "touch started; exec sleep 30"}, trace_recorder=recorder, event_sink=sink
        )
    )
    try:
        await _wait_for_path(ws / "started")
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    (failed,) = [e for e in events if e.kind == "tool_call_failed"]
    assert failed.metadata["error_type"] == "Cancelled"
    assert not (ws / "revoked").exists()
    verify_archive(recorder.config.path)
    with zipfile.ZipFile(recorder.config.path) as archive:
        records: list[dict[str, Any]] = [
            json.loads(line) for line in archive.read("public/events.ndjson").splitlines()
        ]
    (failure,) = [record for record in records if record["kind"] == "tool_call_failed"]
    assert failure["metadata"]["error_type"] == "Cancelled"
    assert failed.metadata["confinement"] == "bwrap"
    assert failure["metadata"]["confinement"] == "bwrap"
    with pytest.raises(PublicationError, match="interrupted runs carry partial evidence"):
        scan_publication(recorder.config.path)


@pytest.mark.parametrize(
    "conflicting_extra", [False, True], ids=["own-session", "live-extra-refused"]
)
async def test_policy_shell_in_verifier_only_sees_own_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    conflicting_extra: bool,
) -> None:
    live = tmp_path / "live"
    live.mkdir()
    (live / "candidate.txt").write_text("captured")
    monkeypatch.chdir(live)
    seen: list[Path] = []

    @tool(capability="os.shell", description="Shell reached only through policy")
    async def policy_shell(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        assert ctx.verifier_root is not None
        assert ctx.verifier_stage
        root = ctx.verifier_root
        seen.append(root)
        # A trusted observer puts siblings/payload markers in the host store.
        (root.parent / "sibling").mkdir()
        (root.parent / "payload.txt").write_text("host store")
        try:
            first = await run_shell.handler(command=command, ctx=ctx)
        except ConfinementDeniedError:
            assert not (root / "started").exists()
            raise
        assert first.exit_code == 0, first.stderr
        assert first.cwd == str(root)
        assert first.stdout.splitlines() == [str(root), root.name]
        assert (root / "started").exists()
        second = await ctx.launcher.run(
            f"test ! -e {shlex.quote(str(live))} && cat cache",
            cwd=live,
            deadline=_deadline(),
        )
        assert second.exit_code == 0, second.stderr
        assert second.stdout == "cache"
        assert (root.parent / "payload.txt").read_text() == "host store"
        assert ctx.launcher.observed_mode == "bwrap"
        return second.stdout

    manifest = WorkflowManifest(
        workflow_id="PolicyVerifier",
        entry_stage_id="Verify",
        exit_stage_ids=frozenset({"Verify"}),
        inputs=(InputSpec("command", "string"),),
        capabilities=frozenset({"fs.read"}),
        policies=(
            PolicySpec(
                id="read-needs-check",
                kind="before",
                trigger=TriggerSpec("fs.read", {}),
                requires=(
                    RequiredCapabilitySpec("os.shell", {"command": RefSpec("input", "command")}),
                ),
            ),
        ),
        stages=(
            StageSpec(
                id="Verify",
                prompt="",
                reads=(),
                transitions=(),
                requires=frozenset({"fs.read"}),
                writes=(WriteSpec("content", "string", optional=False),),
                execution=StageExecutionSpec(
                    kind="tool",
                    capability="fs.read",
                    args={"path": ExprSpec(kind="literal", type="path", value="candidate.txt")},
                ),
            ),
        ),
    )
    contract = ContractSpec(
        ir_sha256="sha256:" + "7" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(SubjectProvider(provider_id="c", root_id="r", include=("**",)),),
        stages=(ContractStageSpec(stage_id="Verify", verifier_for="c"),),
    )
    runtime = WorkflowRuntime(
        manifest=manifest,
        tools=ToolRegistry([policy_shell, read_file]),
        stage_executor=_CallShell(),
        contract=contract,
        host_config=ContractHostConfig(roots={"r": live}),
        confinement=ConfinementConfig(ro_paths=(live,) if conflicting_extra else ()),
    )
    inputs = {"command": "touch started; printf cache >cache; pwd; ls -1A ..", "cwd": str(live)}
    if conflicting_extra:
        with pytest.raises(ConfinementDeniedError, match=r"NIR-EC040.*excluded from the verifier"):
            await runtime.run(inputs)
    else:
        await runtime.run(inputs)
    assert len(seen) == 1
    assert not (live / "started").exists()
    assert not (live / "cache").exists()


def _test_stage(stage_id: str, **options: Any) -> StageSpec:
    return StageSpec(id=stage_id, prompt="", reads=(), transitions=(), **options)


def _verifier_stage() -> StageSpec:
    return _test_stage(
        "Verify",
        writes=(WriteSpec("stdout", "string", optional=False),),
        requires=frozenset({"os.shell"}),
        execution=StageExecutionSpec(
            kind="tool",
            capability="os.shell",
            args={
                "command": ExprSpec(kind="literal", value="touch started; cat source.txt"),
            },
        ),
    )


def _contract_shell_runtime(
    root: Path,
    effect_root: Path,
    *,
    entry: str = "Edit",
    shell: Tool = run_shell,
    executor: StageExecutor | None = None,
    paths: tuple[str, ...] = ("out/published/candidate",),
    config: ConfinementConfig | None = None,
    include: tuple[str, ...] = ("source.txt",),
    exclude: tuple[str, ...] = (),
) -> WorkflowRuntime:
    pub_ids = tuple(f"Publish{i}" for i, _ in enumerate(paths))
    contract = ContractSpec(
        ir_sha256="sha256:" + "8" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="c", root_id="r", include=include, exclude=exclude),
        ),
        stages=(
            ContractStageSpec(stage_id="Edit", preserves=("c",)),
            ContractStageSpec(
                stage_id="Verify", verifier_for="c", verdict="passed" if paths else None
            ),
            *(
                ContractStageSpec(
                    stage_id=stage_id,
                    commit_requires=("c",),
                    commit_binding="snapshot_handle",
                    publish=PublishSnapshotSpec(
                        ExprSpec(kind="literal", type="path", value=path), "c"
                    ),
                )
                for stage_id, path in zip(pub_ids, paths, strict=True)
            ),
        ),
    )
    verify = _verifier_stage()
    if paths:
        verify = _test_stage(
            "Verify",
            writes=(WriteSpec("passed", "bool", optional=False),),
            requires=frozenset({"os.shell"}),
            execution=StageExecutionSpec(
                kind="tool",
                capability="os.shell",
                args={
                    "command": ExprSpec(kind="literal", value="test -f source.txt"),
                },
            ),
        )
    manifest = WorkflowManifest(
        workflow_id="PublicationShell",
        entry_stage_id=entry,
        exit_stage_ids=frozenset({"Edit", "Verify", *pub_ids}),
        inputs=(InputSpec("command", "string"),),
        capabilities=frozenset({"os.shell", "fs.publish_snapshot"} if paths else {"os.shell"}),
        policies=(),
        stages=(
            _test_stage("Edit", writes=(), requires=frozenset({"os.shell"})),
            verify,
            *(_test_stage(pub, writes=(), requires=frozenset()) for pub in pub_ids),
        ),
    )
    tools = ToolRegistry([shell, run_check] if paths else [shell])
    return WorkflowRuntime(
        manifest=manifest,
        tools=tools,
        stage_executor=executor or _CallShell(),
        contract=contract,
        host_config=ContractHostConfig(roots={"r": root}, effect_workspace_root=effect_root),
        confinement=config,
    )


class _OfficialShellObservation:
    def __init__(
        self,
        script: Callable[[], str],
        inspect: Callable[[ShellResult], None],
        *,
        timeout: float = 5,
    ) -> None:
        self._script = script
        self._inspect = inspect
        self._timeout = timeout

    async def execute(self, ctx: StageContext) -> dict[str, object]:
        result = await ctx.call_tool(
            "os.shell", {"command": self._script(), "timeout": self._timeout}
        )
        self._inspect(result)
        return {}


def _workspace_layout(tmp_path: Path, nesting: str) -> tuple[Path, Path]:
    workspace = tmp_path / "subject"
    effect = tmp_path / "effect"
    if nesting == "effect-under-subject":
        effect = workspace / "bridge" / "contained-effect"
    elif nesting == "subject-under-effect":
        workspace = effect / "bridge" / "contained-subject"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "source.txt").write_text("content")
    (effect / "out").mkdir(parents=True, exist_ok=True)
    return workspace, effect


@pytest.mark.parametrize("nesting", ["siblings", "effect-under-subject", "subject-under-effect"])
@pytest.mark.parametrize("existing", [False, True], ids=["missing-D", "existing-D"])
async def test_official_shell_cannot_write_store_or_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nesting: str,
    *,
    existing: bool,
) -> None:
    ws, effect = _workspace_layout(tmp_path, nesting)
    monkeypatch.chdir(ws)
    state_dir = tmp_path / "state"
    inner = ws if nesting == "subject-under-effect" else effect
    bridge = None if nesting == "siblings" else inner.parent
    pinned = inner / "out"
    pinned.mkdir(exist_ok=True)
    q = pinned / "published"
    dest = q / "candidate"
    if existing:
        dest.mkdir(parents=True)
        (dest / "original").write_text("original")
    cfg = ConfinementConfig(state_dir=state_dir)
    stores: list[Path] = []
    original_store_init = SnapshotStore.__init__

    def remember_store(store: SnapshotStore, **kwargs: Any) -> None:
        original_store_init(store, **kwargs)
        stores.append(store.scratch_root)
        (store.scratch_root / "sentinel").write_text("store-original")

    monkeypatch.setattr(SnapshotStore, "__init__", remember_store)

    def script() -> str:
        store = shlex.quote(str(stores[-1]))
        qpath, dpath, ppath = (shlex.quote(str(p)) for p in (q, dest, pinned))
        # Every protected operation must fail, but unrelated writes succeed.
        lines = [
            "set -e",
            "touch started",
            f"test ! -e {store}",
            f"if (printf changed >{store}/sentinel); then exit 21; fi",
            f"if mkdir -p {dpath}/child; then exit 22; fi",
            f"if (printf changed >{dpath}/original); then exit 23; fi",
            f"if mv {qpath} {qpath}.moved; then exit 24; fi",
            f"if mv {ppath} {ppath}.moved; then exit 25; fi",
            f"if rmdir {qpath}; then exit 26; fi",
            f"if (printf changed >{qpath}/new); then exit 27; fi" if not existing else ":",
            f"if umount {(dpath if existing else qpath)}; then exit 29; fi",
            f"printf plain >{ppath}/unrelated",
        ]
        if bridge is not None:
            # Neither the grant mount nor the target guard pins this plain
            # intermediate directory by itself. The outer grant's pin must.
            bpath = shlex.quote(str(bridge))
            lines.append(f"if mv {bpath} {bpath}.moved; then exit 28; fi")
            lines.append(f"printf sibling >{bpath}/allowed-sibling")
        return "\n".join(lines)

    def inspect(result: ShellResult) -> None:
        assert result.exit_code == 0, result.stderr
        assert (stores[-1] / "sentinel").read_text() == "store-original"
        assert sorted(p.name for p in stores[-1].iterdir()) == ["sentinel"]
        assert (pinned / "unrelated").read_text() == "plain"
        assert not (pinned.with_suffix(".moved")).exists()
        assert not q.with_suffix(".moved").exists()
        if bridge is not None:
            assert not bridge.with_suffix(".moved").exists()
            assert (bridge / "allowed-sibling").read_text() == "sibling"
        if existing:
            assert (dest / "original").read_text() == "original"
            assert sorted(p.name for p in dest.iterdir()) == ["original"]
        else:
            assert not q.exists()
            assert json.loads((state_dir / "placeholders.json").read_text()) == []

    runtime = _contract_shell_runtime(
        ws,
        effect,
        executor=_OfficialShellObservation(script, inspect),
        config=cfg,
        paths=(dest.relative_to(effect).as_posix(),),
    )
    await runtime.run({})
    assert (ws / "started").exists()


@pytest.mark.parametrize("shared_missing", [False, True], ids=["overlapping", "shared-placeholder"])
async def test_overlapping_destinations_and_shared_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    shared_missing: bool,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    q = effect / "out" / "published"
    paths = (
        ("out/published/one", "out/published/two")
        if shared_missing
        else (
            "out/published",
            "out/published/one",
        )
    )
    if not shared_missing:
        (q / "one").mkdir(parents=True)
        (q / "one" / "original").write_text("keep")
    state = tmp_path / "state"
    spawn = asyncio.create_subprocess_exec
    seen: list[list[dict[str, object]]] = []

    async def inspect_journal(*a: Any, **kw: Any) -> asyncio.subprocess.Process:
        if str(ws) in a[: a.index("--info-fd")]:  # observe the grant, not the no-grant preflight
            journal = state / "placeholders.json"
            seen.append(json.loads(journal.read_text()) if journal.exists() else [])
        return await spawn(*a, **kw)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", inspect_journal)
    probe = f"touch started; ! mkdir {shlex.quote(str(q / 'two'))}"

    def assert_shell(result: ShellResult) -> None:
        assert result.exit_code == 0, result.stderr

    await _contract_shell_runtime(
        ws,
        effect,
        paths=paths,
        config=ConfinementConfig(state_dir=state),
        executor=_OfficialShellObservation(lambda: probe, assert_shell),
    ).run({})
    assert (ws / "started").exists()
    (entries,) = seen
    if shared_missing:
        (record,) = entries
        assert record["state"] == "identified"
        assert record["path"] == str(q)
        assert not q.exists()
        assert json.loads((state / "placeholders.json").read_text()) == []
    else:
        assert not entries
        assert (q / "one" / "original").read_text() == "keep"
    assert not (q / "two").exists()


@pytest.mark.parametrize("path", ["/proc", "/dev", "/tmp"])
async def test_refuse_grants_replacing_private_system_mounts(tmp_path: Path, path: str) -> None:
    launcher = _launcher(tmp_path, writable_roots=(Path(path),))
    with pytest.raises(ConfinementDeniedError, match="private system mount"):
        await launcher.run("touch started", cwd=tmp_path, deadline=_deadline())
    assert not (tmp_path / "started").exists()


@pytest.mark.parametrize("layout", ["symlink", "hardlink", "store", "journal"])
async def test_refuse_unprovable_protected_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    q = effect / "out" / "published"
    cfg = ConfinementConfig(
        state_dir=ws / "bad-state" if layout == "journal" else tmp_path / "state"
    )
    actual = effect / "actual"
    original = q / "candidate" / "original"
    if layout == "symlink":
        actual.mkdir()
        q.symlink_to(actual, target_is_directory=True)
        message = "symlink component"
    elif layout == "hardlink":
        (q / "candidate").mkdir(parents=True)
        original.write_text("keep")
        os.link(original, ws / "alias")
        message = "multiply linked file"
    elif layout == "store":
        # Force the run-owned store under a grant, not just a fake plan value.
        monkeypatch.setattr("nemoir_runtime.snapshots.tempfile.tempdir", str(ws))
        message = "private runtime path overlaps"
    else:
        message = "journal state directory overlaps"
    with pytest.raises(ConfinementDeniedError, match=message):
        await _contract_shell_runtime(ws, effect, config=cfg).run({"command": "touch started"})
    assert not (ws / "started").exists()
    if layout == "hardlink":
        assert original.read_text() == "keep"
    elif layout == "symlink":
        assert q.is_symlink()
        assert not list(actual.iterdir())
    elif layout == "journal":
        assert not (ws / "bad-state").exists()


def _seed_journal(state: Path, record: Mapping[str, object]) -> Path:
    state.mkdir(mode=0o700)
    result = state / "placeholders.json"
    result.write_text(json.dumps([record]))
    return result


def _identified(path: Path) -> dict[str, object]:
    info = path.stat()
    return {"path": str(path), "state": "identified", "st_dev": info.st_dev, "st_ino": info.st_ino}


@pytest.mark.parametrize("handler", ["official", "custom-only"])
@pytest.mark.parametrize("checkpoint", ["snapshot", "preserves"])
@pytest.mark.parametrize("crash", ["before-mkdir", "before-identify", "identified"])
async def test_run_start_recovery_before_any_subject_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handler: str,
    checkpoint: str,
    crash: str,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    state = tmp_path / "state"
    q = ws / "stale"
    if crash != "before-mkdir":
        q.mkdir()
    record = _identified(q) if crash == "identified" else {"path": str(q), "state": "pending"}
    journal = _seed_journal(state, record)
    if crash == "identified":
        # Crash before rename of a later update: the durable record wins.
        (state / "placeholders.json.tmp").write_text("uncommitted")
    gone_at: list[str] = []
    seen_events: list[WorkflowEvent] = []
    sandbox_payload_started: list[bool] = []
    create_snapshot = SnapshotStore.create_snapshot
    live_digest = runtime_module.live_subject_digest
    close_session = VerifierSession.close

    def watched_capture(store: SnapshotStore, *args: Any, **kw: Any) -> Any:
        assert not q.exists()
        gone_at.append("snapshot")
        return create_snapshot(store, *args, **kw)

    def watched_digest(*args: Any, **kw: Any) -> str:
        assert not q.exists()
        gone_at.append("preserves")
        return live_digest(*args, **kw)

    def watched_close(session: VerifierSession) -> None:
        sandbox_payload_started.append((session.sandbox / "started").exists())
        close_session(session)

    monkeypatch.setattr(SnapshotStore, "create_snapshot", watched_capture)
    monkeypatch.setattr(runtime_module, "live_subject_digest", watched_digest)
    monkeypatch.setattr(VerifierSession, "close", watched_close)

    @tool(
        capability="os.shell",
        description="Custom-only shell; no availability required",
        returns={"stdout": str},
    )
    async def custom(*, command: str, ctx: ToolContext) -> dict[str, str]:
        assert ctx.launcher is not None
        assert ctx.launcher.observed_mode == "host-handler"
        (ws / "custom-started").touch()
        return {"stdout": "host-only"}

    async def sink(event: WorkflowEvent) -> None:
        seen_events.append(event)

    custom_only = handler == "custom-only"
    cfg = ConfinementConfig(
        state_dir=state, bwrap_path=tmp_path / "missing-bwrap" if custom_only else None
    )
    runtime = _contract_shell_runtime(
        ws,
        effect,
        paths=(),
        shell=custom if custom_only else run_shell,
        entry="Verify" if checkpoint == "snapshot" else "Edit",
        config=cfg,
    )
    assert json.loads(journal.read_text()) == [record]  # construction is not recovery
    if crash == "before-identify":
        with pytest.raises(ConfinementError, match=f"inspect {q}: unverified NemoIR placeholder"):
            await runtime.run({"command": "touch started"}, event_sink=sink)
        assert q.is_dir()
        assert json.loads(journal.read_text()) == [record]
        assert not gone_at
        assert not seen_events
        assert not (ws / "started").exists()
        assert not (ws / "custom-started").exists()
    else:
        await runtime.run({"command": "touch started"}, event_sink=sink)
        assert not q.exists()
        assert json.loads(journal.read_text()) == []
        assert not (state / "placeholders.json.tmp").exists()
        assert gone_at == (["snapshot"] if checkpoint == "snapshot" else ["preserves"] * 2)
        assert seen_events[0].kind == "run_started"
        if custom_only:
            assert (ws / "custom-started").exists()
        elif checkpoint == "preserves":
            assert (ws / "started").exists()
        else:
            assert any(sandbox_payload_started)


@pytest.mark.parametrize("mismatch", ["replaced", "nonempty", "not-directory", "symlink", "absent"])
async def test_recovery_never_deletes_unverified_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    q = effect / "out" / "failed-run"
    q.mkdir()
    state = tmp_path / "state"
    record = _identified(q)
    journal = _seed_journal(state, record)
    if mismatch == "nonempty":
        (q / "unrelated").write_text("keep")
    else:
        q.rename(q.with_suffix(".original"))  # retain the old inode, so it cannot be reused
        if mismatch == "replaced":
            q.mkdir()
        elif mismatch == "not-directory":
            q.write_text("keep")
        elif mismatch == "symlink":
            q.symlink_to(q.with_suffix(".original"))
    before = q.lstat() if q.exists() else None
    with pytest.raises(ConfinementError, match=f"inspect {q}: unverified NemoIR placeholder"):
        await _contract_shell_runtime(ws, effect, config=ConfinementConfig(state_dir=state)).run(
            {"command": "touch started"},
        )
    assert json.loads(journal.read_text()) == [record]
    assert not (ws / "started").exists()
    assert (q.lstat() if q.exists() else None) == before
    if mismatch == "nonempty":
        assert (q / "unrelated").read_text() == "keep"


@pytest.mark.parametrize("layout", ["wrong-mode", "symlink", "read-only-exposure"])
async def test_state_dir_validated_before_journal_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    state = tmp_path / "state"
    if layout == "symlink":
        target = tmp_path / "target"
        target.mkdir(mode=0o700)
        state.symlink_to(target)
    else:
        state.mkdir(mode=0o700)
    ro_paths = ()
    if layout == "read-only-exposure":
        ro_paths = (state,)
    elif layout == "wrong-mode":
        state.chmod(0o755)

    def must_not_read(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("journal was read before validating its private directory")

    monkeypatch.setattr(confine.PlaceholderJournal, "_load", must_not_read)
    with pytest.raises(ConfinementError, match="NIR-EC040"):
        await _shell_runtime(
            ToolRegistry([run_shell]), ConfinementConfig(state_dir=state, ro_paths=ro_paths)
        ).run(
            {"command": "touch started"},
        )
    assert not (ws / "started").exists()


async def test_cleanup_failure_keeps_journal_and_stops_before_next_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    state = tmp_path / "state"
    parent = effect / "out"
    q = parent / "published"
    dest = q / "candidate"
    digest = runtime_module.live_subject_digest
    calls: list[Path] = []

    def watch_digest(root: Path, provider: SubjectProvider) -> str:
        calls.append(root)
        assert not q.exists()
        return digest(root, provider)

    monkeypatch.setattr(runtime_module, "live_subject_digest", watch_digest)
    probe = f"touch started; chmod 500 {shlex.quote(str(parent))}; ! mkdir {shlex.quote(str(dest))}"
    try:
        with pytest.raises(ConfinementError, match=f"inspect {q}: unverified NemoIR placeholder"):
            await _contract_shell_runtime(
                ws, effect, config=ConfinementConfig(state_dir=state)
            ).run(
                {"command": probe},
            )
        assert (ws / "started").exists()
        assert not dest.exists()
        assert not list(q.iterdir())
        assert json.loads((state / "placeholders.json").read_text()) == [_identified(q)]
        assert calls == [ws]
    finally:
        parent.chmod(0o700)


async def test_stream_close_before_release_cleans_placeholder_without_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    q = effect / "out" / "published"
    state = tmp_path / "state"
    parked = asyncio.Event()

    async def hold_ready(
        control: socket.socket, deadline: float, check_confirmation: Callable[[], None]
    ) -> None:
        parked.set()
        await asyncio.Future[None]()

    cfg = ConfinementConfig(state_dir=state)
    runtime = _contract_shell_runtime(ws, effect, config=cfg)
    # Do not park the added run-start preflight in this dispatch-only test.
    await confine.require_bwrap_available(confine.BwrapSelection.resolve(cfg), cfg, (ws, effect))
    monkeypatch.setattr(confine, "_authorize", hold_ready)
    stream = cast(
        "AsyncGenerator[WorkflowEvent, None]", runtime.stream({"command": "touch started"})
    )
    try:
        async with asyncio.timeout(5):
            async for event in stream:
                if event.kind == "tool_call_started":
                    break
            await parked.wait()
            assert q.is_dir()
            assert not (ws / "started").exists()
    finally:
        await stream.aclose()
    assert not (ws / "started").exists()
    assert not q.exists()
    assert json.loads((state / "placeholders.json").read_text()) == []


async def test_internal_opt_out_never_touches_state_or_resolves_bwrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    invalid_parent = tmp_path / "not-a-directory"
    invalid_parent.write_text("keep")
    cfg = ConfinementConfig(
        mode="off", bwrap_path=tmp_path / "missing", state_dir=invalid_parent / "state"
    )
    runtime = _shell_runtime(ToolRegistry([run_shell]), cfg)
    started = tmp_path / "started-outside-grant"
    await runtime.run({"command": f"touch {shlex.quote(str(started))}"})
    assert started.exists()
    assert invalid_parent.read_text() == "keep"


@pytest.mark.parametrize("excluded", ["live-root", "existing-destination", "other-subject", "base"])
async def test_verifier_refuses_base_or_extra_overlapping_a_hidden_tree(
    tmp_path: Path,
    excluded: str,
) -> None:
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "host-only").write_text("unchanged")
    store = tmp_path / "store"
    session = store / "session"
    session.mkdir(parents=True)
    plan = StageConfinementPlan(
        config=ConfinementConfig(),
        grants=(),
        verifier_sandbox=session,
        store_root=store,
        is_verifier=True,
        live_roots=(hidden,)
        if excluded == "live-root"
        else ((Path("/usr/bin"),) if excluded == "base" else ()),
        destinations=(hidden,) if excluded == "existing-destination" else (),
        other_subject_roots=(hidden,) if excluded == "other-subject" else (),
    )
    launcher = ConfinedLauncher(plan, CallModeRecord(), asyncio.Lock())
    with pytest.raises(ConfinementDeniedError, match=r"NIR-EC040.*excluded from the verifier"):
        await launcher.run_trusted(
            ("/bin/sh", "-c", "touch started"),
            cwd=session,
            deadline=_deadline(),
            ro_binds=() if excluded == "base" else (hidden,),
        )
    assert not (session / "started").exists()
    assert (hidden / "host-only").read_text() == "unchanged"


async def test_freshness_verifier_uses_ordinary_destination_guard_and_host_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, effect = _workspace_layout(tmp_path, "siblings")
    monkeypatch.chdir(ws)
    q = effect / "out" / "published"
    dest = q / "candidate"
    config = ConfinementConfig()
    run = confine.RunConfinement.start(config, (ws, effect))
    plan = StageConfinementPlan(
        config=config,
        grants=(ws, effect),
        destinations=(dest,),
        is_verifier=True,
        live_roots=(ws, effect),
    )
    launcher = run.launcher(plan, CallModeRecord())
    result = await launcher.run(
        f"touch started; pwd; ! mkdir -p {shlex.quote(str(dest))}",
        cwd=effect,
        deadline=_deadline(),
    )
    assert result.exit_code == 0
    assert result.stdout.strip() == str(ws)
    assert (ws / "started").exists()
    assert not (effect / "started").exists()
    assert not q.exists()


async def test_marker_not_created_in_exposed_archive_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "audit.nemotrace"
    recorder = TraceRecorder.create(output, provenance=HostProvenance())
    result: list[ShellResult] = []
    executor = _OfficialShellObservation(
        lambda: "touch started; test ! -e audit.nemotrace.partial && test ! -e audit.nemotrace",
        result.append,
    )
    runtime = _shell_runtime(ToolRegistry([run_shell]), executor=executor)
    await runtime.run({}, trace_recorder=recorder)
    assert (tmp_path / "started").exists()
    assert result[0].exit_code == 0
    assert not recorder.partial_marker_path.exists()
    verify_archive(output)


async def test_exposed_archive_refuses_symlinked_parent_after_shell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    untouched = tmp_path / "unexposed"
    untouched.mkdir()
    output = ws / "subdir" / "audit.nemotrace"
    recorder = TraceRecorder.create(output, provenance=HostProvenance())
    runtime = _shell_runtime(ToolRegistry([run_shell]))
    with pytest.raises(TraceError, match="symlinked output parent"):
        await runtime.run(
            {"command": f"touch started; ln -s {shlex.quote(str(untouched))} subdir"},
            trace_recorder=recorder,
        )
    assert (ws / "started").exists()
    assert not list(untouched.iterdir())


async def test_explicit_bwrap_must_not_be_inside_a_writable_grant(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    local_bwrap = ws / "bwrap"
    shutil.copy2(confine._resolve_bwrap(ConfinementConfig()), local_bwrap)
    local_bwrap.chmod(0o555)
    with pytest.raises(ConfinementDeniedError, match="trusted executable"):
        await _launcher(ws, bwrap_path=local_bwrap).run(
            "touch started", cwd=ws, deadline=_deadline()
        )
    assert not (ws / "started").exists()


async def test_actual_taped_replay_never_touches_state_or_runs_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    manifest = WorkflowManifest(
        workflow_id="TapeConfinement",
        entry_stage_id="Verify",
        exit_stage_ids=frozenset({"Verify"}),
        inputs=(),
        policies=(),
        capabilities=frozenset({"os.shell"}),
        stages=(_verifier_stage(),),
    )
    (ws / "source.txt").write_text("hello")
    recorder = TraceRecorder.create(
        tmp_path / "tape.nemotrace",
        profile="replay",
        provenance=HostProvenance(),
        vault_passphrase="confinement-test",  # noqa: S106 - ephemeral test archive
    )
    runtime = WorkflowRuntime(
        manifest=manifest, tools=ToolRegistry([run_shell]), stage_executor=_CallShell()
    )
    await runtime.run({}, trace_recorder=recorder)
    started = ws / "started"
    assert started.exists()
    started.unlink()
    invalid_parent = tmp_path / "state-not-a-directory"
    invalid_parent.write_text("keep")
    monkeypatch.setenv("XDG_STATE_HOME", str(invalid_parent))
    monkeypatch.setattr(confine, "_BWRAP_CANDIDATES", (tmp_path / "missing-bwrap",))

    async def unexpected_probe(*_args: object) -> None:
        pytest.fail("bubblewrap preflight ran during taped replay")

    monkeypatch.setattr(confine, "require_bwrap_available", unexpected_probe)
    monkeypatch.setattr(runtime_module, "require_bwrap_available", unexpected_probe)
    report = await replay_trace(recorder.config.path, "confinement-test")
    assert report.matched, report.divergences
    assert not started.exists()
    assert invalid_parent.read_text() == "keep"
