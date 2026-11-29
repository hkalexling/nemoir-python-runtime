"""Required integration tests; asserted isolation is provided by real bwrap."""

from __future__ import annotations

import asyncio
import json
import os
import select
import shlex
import socket
import subprocess
from pathlib import Path

import pytest

from nemoir_runtime import confine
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
from nemoir_runtime.events import WorkflowEvent
from nemoir_runtime.official_tools import read_file, run_shell
from nemoir_runtime.runtime import (
    ContractHostConfig,
    ContractSpec,
    ContractStageSpec,
    ExprSpec,
    InputSpec,
    PolicySpec,
    RefSpec,
    RequiredCapabilitySpec,
    StageContext,
    StageExecutionSpec,
    StageSpec,
    TriggerSpec,
    WorkflowManifest,
    WorkflowRuntime,
    WriteSpec,
)
from nemoir_runtime.subjects import SubjectProvider
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool
from nemoir_runtime.trace import HostProvenance, TraceRecorder, verify_archive


@pytest.fixture(scope="session", autouse=True)
def _require_bwrap() -> None:
    try:
        executable = confine._resolve_bwrap(ConfinementConfig())
        subprocess.run(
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


def _launcher(ws: Path, **settings: object) -> ConfinedLauncher:
    plan = StageConfinementPlan(ConfinementConfig(**settings), (ws,))
    return ConfinedLauncher(plan, CallModeRecord(), asyncio.Lock())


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


@pytest.mark.parametrize(
    "writes",
    [[], [b"NEMOIR-G"], [b"wrong\n"], [b"NEMOIR-", b"GO", b"\n"]],
    ids=["eof", "partial-eof", "wrong", "delayed-split-go"],
)
async def test_real_gate_token_protocol(tmp_path: Path, writes: list[bytes]) -> None:
    # Drive the channel directly to exercise the actual gate before/after EOF.
    plan = StageConfinementPlan(ConfinementConfig(), (tmp_path,))
    executable = confine._resolve_bwrap(plan.config)
    args = confine._build_mount_plan(plan, tmp_path, (), executable).render(plan.config)
    parent, child = socket.socketpair()
    with parent, child:
        parent.setblocking(False)
        proc = await asyncio.create_subprocess_exec(
            executable,
            *args,
            "--",
            "/bin/sh",
            "-c",
            confine._GATE + confine._SHELL_EXEC,
            "nemoir-gate",
            "touch started; printf 'ran'",
            stdin=child.fileno(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        child.close()
        try:
            async with asyncio.timeout(5):
                await confine._wait_ready(parent)
                assert not (tmp_path / "started").exists()
                for data in writes:
                    await asyncio.get_running_loop().sock_sendall(parent, data)
                    await asyncio.sleep(0.025)
                    if not data.endswith(b"\n"):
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
    spawn = asyncio.create_subprocess_exec

    async def remove_source_then_spawn(*a, **kw):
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
async def test_actual_net_namespace(tmp_path: Path, trusted: bool, shared: bool) -> None:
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
    monkeypatch.setattr(confine, "_GATE", 'cat "/proc/$$/environ"; printf "\\n"\n' + confine._GATE)
    result = await _launcher(tmp_path).run_trusted(
        ("/bin/sh", "-c", 'touch started; printf "%s" "$PYTHON_ADAPTER_TEST"'),
        cwd=tmp_path,
        deadline=_deadline(),
        env={"PYTHON_ADAPTER_TEST": "later"},
    )
    gate_env, payload_out = result.stdout.split("\n")
    environment = dict(record.split("=", 1) for record in gate_env.rstrip("\0").split("\0"))
    assert environment.pop("PWD", str(tmp_path)) == str(tmp_path)  # bwrap sets PWD on --chdir
    assert environment == confine._BASE_ENV
    assert payload_out == "later"
    assert (tmp_path / "started").exists()


async def test_bwrap_exit_before_info_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = asyncio.create_subprocess_exec

    async def invalid_bwrap_flag(executable, *args, **kwargs):
        return await spawn(executable, "--nemoir-test-invalid-flag", *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", invalid_bwrap_flag)
    with pytest.raises(ConfinementDeniedError, match="info record"):
        await _launcher(tmp_path).run("touch started", cwd=tmp_path, deadline=_deadline())
    assert not (tmp_path / "started").exists()


@pytest.mark.parametrize("point", ["spawn", "setup", "ready"])
async def test_cancel_before_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    parked = asyncio.Event()
    resume = asyncio.Event()
    spawn, info, authorize = asyncio.create_subprocess_exec, confine._read_info, confine._authorize

    async def hold_spawn(*a, **kw):
        proc = await spawn(*a, **kw)
        parked.set()
        await resume.wait()
        return proc

    async def hold_setup(fd):
        parked.set()
        await resume.wait()
        return await info(fd)

    async def hold_ready(sock, deadline):
        parked.set()
        await resume.wait()
        await authorize(sock, deadline)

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


async def test_setup_deadline_while_parked_at_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parked = asyncio.Event()

    async def hold_ready(*_args):
        parked.set()
        await asyncio.Future()

    monkeypatch.setattr(confine, "_authorize", hold_ready)
    with pytest.raises(ConfinementDeniedError, match="setup deadline expired"):
        await _launcher(tmp_path).run("touch started", cwd=tmp_path, deadline=_deadline(0.3))
    assert parked.is_set()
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
        while not path.exists():
            await asyncio.sleep(0.005)


@pytest.mark.parametrize("ending", ["normal", "timeout", "cancel"])
async def test_detached_process_confirmed_dead_before_return(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    init = None
    real_pidfd = confine._open_init_pidfd

    def remember_init(pid, outer_pid):
        nonlocal init
        init = pid
        return real_pidfd(pid, outer_pid)

    monkeypatch.setattr(confine, "_open_init_pidfd", remember_init)
    launcher = _launcher(tmp_path)
    task = asyncio.create_task(
        launcher.run(
            shlex.join(("exec", "/usr/bin/python3", "-I", "-c", _DETACHED)),
            cwd=tmp_path,
            deadline=_deadline(1 if ending == "timeout" else 5),
        )
    )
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
            result = await task
            assert result.timed_out == (ending == "timeout")
            assert result.exit_code == (None if ending == "timeout" else 0)
        assert select.select([peer_fd], [], [], 0)[0] == [peer_fd]
        assert not (tmp_path / "late").exists()
        assert launcher.observed_mode == "bwrap"
    finally:
        if peer_fd is not None:
            os.close(peer_fd)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_repeated_cancel_waits_for_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipes_eof = asyncio.Event()
    allow_finish = asyncio.Event()
    drain = confine._Output.drain

    async def hold_eof(*args):
        await drain(*args)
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
        stage_executor=_CallShell(),
        _confinement=config,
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

    await _shell_runtime(ToolRegistry([shell_adapter])).run(
        {"command": "touch started; exec sleep 30"}
    )
    (task,) = launches
    assert task.cancelled()
    assert (tmp_path / "started").exists()


async def test_official_tool_unavailable_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runtime = _shell_runtime(
        ToolRegistry([run_shell]), ConfinementConfig(bwrap_path=tmp_path / "missing")
    )
    with pytest.raises(ConfinementDeniedError, match="no trusted bubblewrap"):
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


async def test_policy_shell_in_verifier_only_sees_own_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
        first = await run_shell.handler(command=command, ctx=ctx)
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
    )
    await runtime.run(
        {"command": "touch started; printf cache >cache; pwd; ls -1A ..", "cwd": str(live)}
    )
    assert len(seen) == 1
    assert not (live / "started").exists()
    assert not (live / "cache").exists()
