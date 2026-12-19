"""Round-two regressions, using the real gate and kernel witnesses."""

# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001
from __future__ import annotations

import asyncio
import errno
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from nemoir_runtime import ConfinementConfig, confine
from nemoir_runtime import runtime as rt
from nemoir_runtime.errors import (
    ConfinementDeniedError,
    ConfinementUnavailableError,
    ToolInvocationError,
)
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool

from .test_confinement_launch import (
    _deadline,
    _launcher,
    _shell_runtime,
    _wait_for_path,
    _warm_preflight,
)
from .test_confinement_launch import (
    require_bwrap as require_bwrap,  # noqa: PLC0414 - import autouse fixture for real launches
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from nemoir_runtime.events import WorkflowEvent


@pytest.mark.parametrize("form", ["shell", "trusted", "trusted-with-env"])
@pytest.mark.parametrize("failure", ["not-found", "not-executable"])
async def test_exec_failure_is_sticky_not_a_payload_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    form: str,
    failure: str,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    await _warm_preflight(ws)
    program = ws / "not-a-program"
    if failure == "not-executable":
        program.write_text("plain fixture data")
        program.chmod(0o644)
    handles: list[confine.ConfinedLauncher] = []
    seen: list[WorkflowEvent] = []

    @tool(capability="os.shell", description="Catch a failed exec")
    async def adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        handles.append(ctx.launcher)
        try:
            if form == "shell":
                # Replace argv[0] only. A real gate tries to exec it after GO;
                # this is not a running shell failing to find a subcommand.
                monkeypatch.setattr(confine, "_SHELL_EXEC", (str(program), "-c", "--"))
                await ctx.launcher.run(command, cwd=ws, deadline=_deadline())
            else:
                await ctx.launcher.run_trusted(
                    (str(program),),
                    cwd=ws,
                    deadline=_deadline(),
                    env={"TEST_LITERAL": "set only on payload"}
                    if form == "trusted-with-env"
                    else None,
                )
        except ConfinementDeniedError:
            pass
        return "caught or skipped error"

    async def sink(event: WorkflowEvent) -> None:
        seen.append(event)

    runtime = _shell_runtime(ToolRegistry([adapter]))
    with pytest.raises(ConfinementDeniedError, match="authorized program did not execute"):
        await runtime.run({"command": "touch started"}, event_sink=sink)
    (handle,) = handles
    assert handle.observed_mode == "denied"
    (failed,) = [event for event in seen if event.kind == "tool_call_failed"]
    assert failed.metadata["confinement"] == "denied"
    assert not (ws / "started").exists()


@pytest.mark.parametrize("code", [126, 127])
@pytest.mark.parametrize("form", ["shell", "trusted"])
async def test_running_shell_can_return_126_or_127(tmp_path: Path, code: int, form: str) -> None:
    launcher = _launcher(tmp_path)
    script = f"touch started; exit {code}"
    if form == "shell":
        result = await launcher.run(script, cwd=tmp_path, deadline=_deadline())
    else:
        result = await launcher.run_trusted(
            ("/bin/sh", "-c", script), cwd=tmp_path, deadline=_deadline()
        )
    assert result.exit_code == code
    assert not result.timed_out
    assert (tmp_path / "started").exists()
    assert launcher.observed_mode == "bwrap"


@pytest.mark.parametrize("when", ["before-exit", "after-notification"])
async def test_independently_cancelled_init_witness_still_joins_pipes_and_closes_pidfd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
) -> None:
    await _warm_preflight(tmp_path)
    real_init, real_poll, real_pipe = (
        confine._watch_init,
        confine._poll_init_exit,
        confine._watch_pipe,
    )
    init_finished, polled, eof_parked, release = (asyncio.Event() for _ in range(4))
    witnesses: list[asyncio.Task[None]] = []
    fds: list[int] = []

    async def init(
        fd: int, report_failure: Callable[[Exception], None], started: asyncio.Event
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        witnesses.append(task)
        fds.append(fd)
        await real_init(fd, report_failure, started)
        init_finished.set()
        await release.wait()

    async def poll(fd: int) -> None:
        await real_poll(fd)
        polled.set()

    async def pipe(
        output: confine._Output,
        reader: asyncio.StreamReader,
        chunks: list[str],
        report_failure: Callable[[Exception], None],
    ) -> None:
        await real_pipe(output, reader, chunks, report_failure)
        if chunks is output.stdout:
            assert reader.at_eof()
            eof_parked.set()
            await release.wait()

    monkeypatch.setattr(confine, "_watch_init", init)
    monkeypatch.setattr(confine, "_poll_init_exit", poll)
    monkeypatch.setattr(confine, "_watch_pipe", pipe)
    cfg = ConfinementConfig()
    run = confine.RunConfinement.start(cfg, (tmp_path,))
    launcher = run.launcher(
        confine.StageConfinementPlan(cfg, (tmp_path,)), confine.CallModeRecord()
    )
    cmd = "touch started; while [ ! -e finish ]; do sleep 0.01; done; printf 'finished'"
    launch = asyncio.create_task(launcher.run(cmd, cwd=tmp_path, deadline=_deadline()))
    try:
        await _wait_for_path(tmp_path / "started")
        (init_task,) = witnesses
        (pidfd,) = fds
        if when == "after-notification":
            (tmp_path / "finish").touch()
            async with asyncio.timeout(3):
                await init_finished.wait()
                await eof_parked.wait()
        init_task.cancel()
        await asyncio.gather(init_task, return_exceptions=True)
        (tmp_path / "finish").touch()
        async with asyncio.timeout(3):
            await eof_parked.wait()
            await polled.wait()
        done, _ = await asyncio.wait((launch,), timeout=0.08)
        assert not done, "lost init witness cut off the owned pipe join"
        os.fstat(pidfd)
    finally:
        (tmp_path / "finish").touch()
        release.set()
        await asyncio.gather(launch, return_exceptions=True)
    assert launch.cancelled()
    assert not run.unsafe
    with pytest.raises(OSError) as closed:
        os.fstat(pidfd)
    assert closed.value.errno == errno.EBADF


# Trusted observation, inserted at the READY boundary in the real gate. Do
# not inspect/open a foreign descriptor, ptrace or signal any other process.
_GATE_INSPECTION = """
with open('/proc/self/status') as status_file:
    kernel = dict(line.split(':', 1) for line in status_file if ':' in line)
modules = {name: getattr(module, '__file__', None) for name, module in sys.modules.items()}
import json
print(json.dumps(dict(
    pid=os.getpid(), cwd=os.getcwd(), dumpable=libc.prctl(3,0,0,0,0),
    sigint_default=signal.getsignal(signal.SIGINT) == signal.SIG_DFL,
    sigchld_default=signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL,
    caught=kernel['SigCgt'].strip(), ignored=kernel['SigIgn'].strip(),
    blocked=kernel['SigBlk'].strip(), exe=sys.executable, paths=sys.path,
    imports=modules, env=dict(os.environ),
    flags=[sys.flags.isolated, sys.flags.ignore_environment,
           sys.flags.no_site, sys.flags.safe_path],
)), flush=True)
"""
_CHILD_INSPECTION = """
import json, os
fds = {}
for name in os.listdir('/proc/self/fd'):
    try:
        fds[name] = os.readlink('/proc/self/fd/' + name)
    except FileNotFoundError:
        pass
with open('/proc/self/status') as status_file:
    kernel = dict(line.split(':', 1) for line in status_file if ':' in line)
with open('started', 'w') as started:
    started.write('started')
print(json.dumps(dict(
    pid=os.getpid(), ppid=os.getppid(), cwd=os.getcwd(), fds=fds,
    eff=kernel['CapEff'].strip(), bnd=kernel['CapBnd'].strip(), nnp=kernel['NoNewPrivs'].strip(),
    gate_fd_searchable=os.access('/proc/1/fd', os.X_OK),
    host_value=os.getenv('HOST_VISIBLE'), adapter_value=os.getenv('ADAPTER_VISIBLE'),
)))
"""


def _observe_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    marker = 'os.write(0, b"NEMOIR-READY\\n")'
    assert confine._GATE.count(marker) == 1
    monkeypatch.setattr(confine, "_GATE", confine._GATE.replace(marker, _GATE_INSPECTION + marker))


async def test_real_gate_signal_and_payload_descriptor_capability_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _observe_gate(monkeypatch)
    result = await _launcher(tmp_path).run_trusted(
        ("/usr/bin/python3", "-I", "-S", "-c", _CHILD_INSPECTION),
        cwd=tmp_path,
        deadline=_deadline(),
    )
    assert result.exit_code == 0, result.stderr
    gate, child = (json.loads(line) for line in result.stdout.splitlines())
    assert gate["pid"] == child["ppid"] == 1
    assert child["pid"] != 1
    assert gate["dumpable"] == 0
    assert gate["sigint_default"], "gate installed a payload-deliverable SIGINT handler"
    assert gate["sigchld_default"]
    assert int(gate["caught"], 16) == 0
    assert int(gate["ignored"], 16) == 0
    assert int(gate["blocked"], 16) == 0
    assert child["fds"].keys() == {"0", "1", "2"}
    assert child["fds"]["0"] == "/dev/null"
    assert child["fds"]["1"].startswith("pipe:")
    assert child["fds"]["2"].startswith("pipe:")
    assert not child["gate_fd_searchable"]
    assert int(child["eff"], 16) == int(child["bnd"], 16) == 0
    assert child["nnp"] == "1"
    assert (tmp_path / "started").exists()


async def test_gate_startup_uses_only_trusted_base_not_payload_cwd_or_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _observe_gate(monkeypatch)
    ws = tmp_path / "workspace"
    ws.mkdir()
    # A benign file with an importable name must not be the origin of the
    # gate module. The allowlist also includes a loader/startup-sensitive
    # name that CPython could otherwise consult despite isolated mode.
    (ws / "ctypes.py").write_text("label = 'workspace fixture'\n")
    monkeypatch.setenv("HOST_VISIBLE", "allowlisted")
    monkeypatch.setenv("__PYVENV_LAUNCHER__", "/usr/bin/nemoir-test-label")
    launcher = _launcher(ws, env_allowlist=("HOST_VISIBLE", "__PYVENV_LAUNCHER__"))
    result = await launcher.run_trusted(
        ("/usr/bin/python3", "-I", "-S", "-c", _CHILD_INSPECTION),
        cwd=ws,
        deadline=_deadline(),
        env={"ADAPTER_VISIBLE": "adapter only"},
    )
    assert result.exit_code == 0, result.stderr
    gate, child = (json.loads(line) for line in result.stdout.splitlines())
    assert gate["exe"] == str(confine._GATE_PYTHON)
    assert gate["cwd"] == "/"
    assert gate["flags"] == [1, 1, 1, True]
    env = gate["env"]
    assert env.pop("PWD", "/") == "/"
    assert env == confine._BASE_ENV
    assert gate["paths"]
    assert all(Path(p).is_relative_to("/usr") for p in gate["paths"])
    imports = gate["imports"]
    assert Path(imports["ctypes"]).is_relative_to("/usr")
    assert imports["_signal"] is None
    assert "site" not in imports
    assert "subprocess" not in imports
    assert child["cwd"] == str(ws)
    assert child["host_value"] == "allowlisted"
    assert child["adapter_value"] == "adapter only"
    assert (ws / "started").exists()


async def test_non_shell_failure_preserves_empty_live_metadata(tmp_path: Path) -> None:
    class Executor:
        async def execute(self, ctx: rt.StageContext) -> dict[str, object]:
            await ctx.call_tool("fs.read", {"path": tmp_path / "unused"})
            return {}

    @tool(capability="fs.read", description="Fail without shell")
    async def fail(*, path: Path, ctx: ToolContext) -> str:
        msg = "original host error"
        raise ValueError(msg)

    seen: list[WorkflowEvent] = []

    async def sink(event: WorkflowEvent) -> None:
        if event.kind == "tool_call_failed":
            assert event.metadata.get("confinement") is None
            assert event.metadata == {}
            seen.append(event)

    manifest = rt.WorkflowManifest(
        workflow_id="NoShell",
        entry_stage_id="Only",
        exit_stage_ids=frozenset({"Only"}),
        inputs=(),
        capabilities=frozenset({"fs.read"}),
        policies=(),
        stages=(rt.StageSpec("Only", "", (), (), frozenset({"fs.read"}), ()),),
    )
    runtime = rt.WorkflowRuntime(
        manifest=manifest, stage_executor=Executor(), tools=ToolRegistry([fail])
    )
    with pytest.raises(ToolInvocationError, match="original host error"):
        await runtime.run({}, event_sink=sink)
    assert len(seen) == 1


async def test_preflight_rechecks_gate_even_when_bwrap_is_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Path] = []
    probe = confine._probe_bwrap
    verify_gate = confine._check_trusted_gate
    changed = False

    async def observe(
        path: Path, config: ConfinementConfig, verdict: confine._ProbeVerdict
    ) -> None:
        calls.append(path)
        await probe(path, config, verdict)

    def changing_identity(
        base: tuple[confine._Mount, ...], binds: tuple[Path, ...]
    ) -> tuple[confine._ExecutableIdentity, ...]:
        first, *rest = verify_gate(base, binds)
        path, dev, ino, mtime, ctime = first
        return ((path, dev, ino, mtime + int(changed), ctime), *rest)

    empty_cache = confine._PREFLIGHT_OK.copy()
    empty_cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", empty_cache)
    monkeypatch.setattr(confine, "_probe_bwrap", observe)
    monkeypatch.setattr(confine, "_check_trusted_gate", changing_identity)
    config = ConfinementConfig()
    selection = confine.BwrapSelection.resolve(config)
    for _ in range(2):
        await confine.require_bwrap_available(selection, config, (tmp_path,))
    assert calls == [selection.require()]
    changed = True
    await confine.require_bwrap_available(selection, config, (tmp_path,))
    assert calls == [selection.require()] * 2
    monkeypatch.setattr(confine, "_GATE_PYTHON", Path("/usr/bin/nemoir-test-no-such-python"))
    with pytest.raises(ConfinementUnavailableError, match="nemoir-test-no-such-python"):
        await confine.require_bwrap_available(selection, config, (tmp_path,))
    assert calls == [selection.require()] * 2


async def test_gate_missing_spawn_primitive_denies_before_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _warm_preflight(tmp_path)
    marker = "spawn_exec = os.posix_spawn"
    assert marker in confine._GATE
    monkeypatch.setattr(
        confine, "_GATE", confine._GATE.replace(marker, "del os.posix_spawn\n" + marker)
    )
    launcher = _launcher(tmp_path)
    with pytest.raises(ConfinementDeniedError):
        await launcher.run("touch started", cwd=tmp_path, deadline=_deadline())
    assert not (tmp_path / "started").exists()
    assert launcher.observed_mode == "denied"


async def test_gate_searches_trusted_program_in_payload_path(tmp_path: Path) -> None:
    support = tmp_path / "host-tools"
    support.mkdir()
    script = support / "nemoir-test-helper"
    script.write_text("#!/bin/sh\nprintf 'ran' >started\n")
    script.chmod(0o700)
    result = await _launcher(tmp_path).run_trusted(
        (script.name,),
        cwd=tmp_path,
        deadline=_deadline(),
        env={"PATH": str(support)},
    )
    assert result.exit_code == 0, result.stderr
    assert (tmp_path / "started").read_text() == "ran"


async def test_real_setup_timer_while_gate_parked_before_go(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _warm_preflight(tmp_path)
    ready = confine._wait_ready
    parked = asyncio.Event()

    async def hold(auth: Any) -> None:
        await ready(auth)
        parked.set()
        await asyncio.Future[None]()

    monkeypatch.setattr(confine, "_wait_ready", hold)
    launcher = _launcher(tmp_path)
    with pytest.raises(ConfinementDeniedError, match="setup deadline expired"):
        async with asyncio.timeout(3):
            await launcher.run("touch started", cwd=tmp_path, deadline=_deadline(0.4))
    assert parked.is_set()
    assert launcher.observed_mode == "denied"
    assert not (tmp_path / "started").exists()
