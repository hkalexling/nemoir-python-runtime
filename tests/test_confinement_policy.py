"""Host confinement selection and trace compatibility, using real gate probes."""

# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001
from __future__ import annotations

import asyncio
import json
import os
import shlex
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from nemoir_runtime import ConfinementConfig, confine
from nemoir_runtime.canonical import sha256_tag, to_canonical_bytes
from nemoir_runtime.errors import (
    ConfinementDeniedError,
    ConfinementUnavailableError,
    ToolInvocationError,
)
from nemoir_runtime.official_tools import ShellResult, run_check, run_shell
from nemoir_runtime.publication import PublicationError, scan_publication
from nemoir_runtime.runtime import (
    RunOptions,
    StageContext,
    StageSpec,
    WorkflowManifest,
    WorkflowRuntime,
)
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool
from nemoir_runtime.trace import (
    EVENTS_PATH,
    HostProvenance,
    NoOpTraceRecorder,
    TraceRecorder,
    read_archive_entries,
    verify_archive,
    write_trace_archive,
)

from .test_confinement_launch import (
    _deadline,
    _OfficialShellObservation,
    _shell_runtime,
    _wait_for_path,
)
from .test_confinement_launch import (
    require_bwrap as require_bwrap,  # noqa: PLC0414 - import the autouse fixture
)
from .test_publication import _rebuild_archive

if TYPE_CHECKING:
    from collections.abc import Mapping

    from nemoir_runtime.events import WorkflowEvent
    from nemoir_runtime.tools import Tool

_VECTOR_DIR = Path(__file__).parent / "vectors" / "schema" / "test-vectors" / "confinement"


def _records(entries: Mapping[str, bytes]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in entries[EVENTS_PATH].splitlines()]


@pytest.mark.parametrize("executable", ["missing", "failing"])
@pytest.mark.parametrize("official", [run_shell, run_check], ids=["run-shell", "run-check"])
async def test_preflight_checks_every_registered_official_handler_before_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    executable: str,
    official: Tool,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    monkeypatch.delenv("NEMOIR_SHELL_CONFINEMENT", raising=False)
    # Use an actual executable which exits before providing info/READY.
    candidate = tmp_path / "missing" if executable == "missing" else Path("/usr/bin/false")
    monkeypatch.setattr(confine, "_BWRAP_CANDIDATES", (candidate,))
    calls: list[Path] = []
    probe = confine._probe_bwrap

    async def observe_probe(
        path: Path, config: ConfinementConfig, verdict: confine._ProbeVerdict
    ) -> None:
        calls.append(path)
        await probe(path, config, verdict)

    monkeypatch.setattr(confine, "_probe_bwrap", observe_probe)
    events: list[WorkflowEvent] = []

    async def sink(event: WorkflowEvent) -> None:
        events.append(event)

    @tool(capability="os.shell", description="Custom handler registered before the official tool")
    async def custom(*, command: str, ctx: ToolContext) -> str:
        (ws / "custom-started").touch()
        return "custom"

    state_dir = tmp_path / "state"
    runtime = _shell_runtime(
        ToolRegistry([custom, official]), ConfinementConfig(state_dir=state_dir)
    )
    assert not calls  # resolution and probing are distinct
    error = "no trusted bubblewrap" if executable == "missing" else "bubblewrap preflight failed"
    trace = TraceRecorder.create(tmp_path / "preflight.nemotrace")
    with pytest.raises(ConfinementUnavailableError, match=error):
        await runtime.run({"command": "touch started"}, event_sink=sink, trace_recorder=trace)
    assert calls == ([] if executable == "missing" else [candidate.resolve(strict=True)])
    assert not events
    assert not (ws / "started").exists()
    assert not (ws / "custom-started").exists()
    assert not trace.config.path.exists()
    assert not trace.partial_marker_path.exists()
    assert not state_dir.exists()


async def test_custom_only_call_can_choose_to_launch_but_cannot_hide_denial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(confine, "_BWRAP_CANDIDATES", (tmp_path / "missing",))
    seen: list[WorkflowEvent] = []

    async def sink(event: WorkflowEvent) -> None:
        seen.append(event)

    @tool(capability="os.shell", description="Custom-only adapter")
    async def custom(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        with pytest.raises(ConfinementDeniedError, match="no trusted bubblewrap"):
            await ctx.launcher.run(command, cwd=tmp_path, deadline=_deadline())
        return "swallowed error"

    runtime = _shell_runtime(ToolRegistry([custom]))
    trace = TraceRecorder.create(tmp_path / "refused.nemotrace")
    with pytest.raises(ConfinementDeniedError, match="no trusted bubblewrap"):
        await runtime.run({"command": "touch started"}, trace_recorder=trace, event_sink=sink)
    assert seen[0].kind == "run_started"
    assert seen[0].metadata["confinement"] == "bwrap"
    (failed,) = [event for event in seen if event.kind == "tool_call_failed"]
    assert failed.metadata["confinement"] == "denied"
    assert not (tmp_path / "started").exists()
    (archived,) = [
        r
        for r in _records(read_archive_entries(trace.config.path))
        if r["kind"] == "tool_call_failed"
    ]
    assert archived["metadata"]["confinement"] == "denied"
    assert verify_archive(trace.config.path).ok


@pytest.mark.parametrize("recorder_kind", ["archive", "no-op", "none"])
async def test_off_bypasses_resolution_probe_and_state_and_reports_opt_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    recorder_kind: str,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    invalid_parent = tmp_path / "not-directory"
    invalid_parent.write_text("sentinel")
    monkeypatch.setenv("NEMOIR_SHELL_CONFINEMENT", "off")
    monkeypatch.setenv("XDG_STATE_HOME", str(invalid_parent))

    def unexpected_resolution(*_args: Any) -> Path:
        pytest.fail("resolution ran in host opt-out mode")

    async def unexpected_probe(*_args: Any) -> None:
        pytest.fail("preflight ran in host opt-out mode")

    monkeypatch.setattr(confine, "_resolve_bwrap", unexpected_resolution)
    monkeypatch.setattr(confine, "_probe_bwrap", unexpected_probe)
    recorder: TraceRecorder | NoOpTraceRecorder | None = None
    if recorder_kind == "archive":
        recorder = TraceRecorder.create(tmp_path / "off.nemotrace")
    elif recorder_kind == "no-op":
        recorder = NoOpTraceRecorder()
    events: list[WorkflowEvent] = []

    async def sink(event: WorkflowEvent) -> None:
        events.append(event)

    runtime = _shell_runtime(ToolRegistry([run_shell]))
    marker = tmp_path / "started-outside"
    await runtime.run(
        {"command": f"touch {shlex.quote(str(marker))}"}, event_sink=sink, trace_recorder=recorder
    )
    assert marker.exists()
    assert invalid_parent.read_text() == "sentinel"
    started = events[0]
    assert started.kind == "run_started"
    assert started.metadata["confinement"] == "off"
    (call,) = [event for event in events if event.kind == "tool_call_completed"]
    assert call.metadata["confinement"] == "unconfined"
    stderr = capsys.readouterr().err
    if isinstance(recorder, TraceRecorder):
        assert stderr == ""
        labels = [
            r["metadata"]["confinement"]
            for r in _records(read_archive_entries(recorder.config.path))
            if "confinement" in r.get("metadata", {})
        ]
        assert labels == ["off", "unconfined"]
    else:
        message = f"nemoir: shell confinement is OFF for workflow ShellTest run {started.run_id}"
        assert stderr == message + " (host opt-out)\n"


async def test_opt_out_honors_explicit_cwd_when_ambient_cwd_was_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    transient = tmp_path / "transient"
    transient.mkdir()
    monkeypatch.setenv("NEMOIR_SHELL_CONFINEMENT", "off")

    class CheckCwd:
        async def execute(self, ctx: StageContext) -> dict[str, object]:
            result = await ctx.call_tool("os.shell", {"command": "pwd"})
            assert isinstance(result, ShellResult)
            assert result.exit_code == 0
            assert result.stdout.strip() == str(workspace)
            return {}

    monkeypatch.chdir(transient)
    transient.rmdir()
    try:
        runtime = _shell_runtime(ToolRegistry([run_shell]), executor=CheckCwd())
        await runtime.run({"cwd": str(workspace)})
    finally:
        os.chdir(workspace)


async def test_one_warning_per_run_and_environment_is_latched_at_construction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEMOIR_SHELL_CONFINEMENT", "off")
    runtime = _shell_runtime(ToolRegistry([run_shell]))
    monkeypatch.delenv("NEMOIR_SHELL_CONFINEMENT")
    ids: list[str] = []

    async def sink(event: WorkflowEvent) -> None:
        if event.kind == "run_started":
            assert event.metadata["confinement"] == "off"
            ids.append(event.run_id)

    for i in range(2):
        await runtime.run({"command": f"touch started-{i}"}, event_sink=sink)
        assert (tmp_path / f"started-{i}").exists()
    assert len(set(ids)) == 2
    assert capsys.readouterr().err.splitlines() == [
        f"nemoir: shell confinement is OFF for workflow ShellTest run {run_id} (host opt-out)"
        for run_id in ids
    ]


@pytest.mark.parametrize(
    "explicit", [True, False], ids=["constructor-overrides-env", "env-latched-on"]
)
async def test_workflow_arguments_cannot_opt_out_of_enabled_confinement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    explicit: bool,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    if explicit:
        monkeypatch.setenv("NEMOIR_SHELL_CONFINEMENT", "off")
    else:
        monkeypatch.delenv("NEMOIR_SHELL_CONFINEMENT", raising=False)
    events: list[WorkflowEvent] = []
    outside = tmp_path / "unexposed"
    outside.mkdir()
    protected = outside / "unchanged"
    protected.write_text("before")
    script = f"touch started; if (printf bad >{shlex.quote(str(protected))}); then exit 7; fi"
    observed: list[ShellResult] = []
    executor = _OfficialShellObservation(lambda: script, observed.append)
    runtime = _shell_runtime(
        ToolRegistry([run_shell]), ConfinementConfig() if explicit else None, executor=executor
    )
    monkeypatch.setenv("NEMOIR_SHELL_CONFINEMENT", "off")

    async def sink(event: WorkflowEvent) -> None:
        events.append(event)

    await runtime.run(
        {"confinement": "off"}, options=RunOptions(metadata={"confinement": "off"}), event_sink=sink
    )
    assert observed[0].exit_code == 0
    assert (ws / "started").exists()
    assert protected.read_text() == "before"
    assert events[0].metadata["confinement"] == "bwrap"
    (done,) = [event for event in events if event.kind == "tool_call_completed"]
    assert done.metadata["confinement"] == "bwrap"
    assert capsys.readouterr().err == ""


async def test_tool_arguments_cannot_supply_host_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    seen: list[WorkflowEvent] = []

    class ExtraArg:
        async def execute(self, ctx: StageContext) -> dict[str, object]:
            await ctx.call_tool("os.shell", {"command": "touch started", "confinement": "off"})
            return {}

    async def sink(event: WorkflowEvent) -> None:
        seen.append(event)

    runtime = _shell_runtime(ToolRegistry([run_shell]), executor=ExtraArg())
    with pytest.raises(ToolInvocationError, match="confinement"):
        await runtime.run({}, event_sink=sink)
    assert seen[0].metadata["confinement"] == "bwrap"
    assert not (tmp_path / "started").exists()


async def test_non_shell_run_has_no_confinement_label_or_notice(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEMOIR_SHELL_CONFINEMENT", "off")

    class Empty:
        async def execute(self, ctx: StageContext) -> dict[str, object]:  # noqa: ARG002
            return {}

    seen: list[WorkflowEvent] = []

    async def sink(event: WorkflowEvent) -> None:
        seen.append(event)

    manifest = WorkflowManifest(
        workflow_id="NoShell",
        entry_stage_id="Only",
        exit_stage_ids=frozenset({"Only"}),
        inputs=(),
        capabilities=frozenset(),
        policies=(),
        stages=(StageSpec("Only", "", (), (), frozenset(), ()),),
    )
    await WorkflowRuntime(manifest=manifest, tools=ToolRegistry([]), stage_executor=Empty()).run(
        {},
        event_sink=sink,
        options=RunOptions(metadata={"confinement": "off"}),
    )
    assert seen[0].kind == "run_started"
    assert "confinement" not in seen[0].metadata
    assert capsys.readouterr().err == ""


async def test_real_successful_preflight_caches_executable_identity_and_namespace_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    # Use the installed binary. A copy in a temporary directory does not
    # necessarily have the system executable's namespace permissions.
    exe = confine._resolve_bwrap(ConfinementConfig())
    cache = confine._PREFLIGHT_OK.copy()
    cache.clear()
    monkeypatch.setattr(confine, "_PREFLIGHT_OK", cache)
    probe = confine._probe_bwrap
    profiles: list[bool] = []

    async def count(path: Path, config: ConfinementConfig, verdict: confine._ProbeVerdict) -> None:
        assert path == exe
        profiles.append(config.share_net)
        await probe(path, config, verdict)

    monkeypatch.setattr(confine, "_probe_bwrap", count)
    config = ConfinementConfig(bwrap_path=exe)
    runtime = _shell_runtime(ToolRegistry([run_shell]), config)
    await runtime.run({"command": "touch first"})
    await _shell_runtime(ToolRegistry([run_shell]), config).run({"command": "touch second"})
    assert profiles == [False]
    # Simulate an older cached identity without modifying the system binary.
    ((path, dev, ino, mtime, share_net, gate),) = cache
    assert path == exe
    assert mtime == exe.stat().st_mtime_ns
    cache.clear()
    cache.add((path, dev, ino, mtime - 1_000_000_000, share_net, gate))
    await runtime.run({"command": "touch changed"})
    assert profiles == [False, False]
    await _shell_runtime(ToolRegistry([run_shell]), replace(config, share_net=True)).run(
        {"command": "touch shared"},
    )
    assert profiles == [False, False, True]
    assert sorted(p.name for p in workspace.iterdir()) == ["changed", "first", "second", "shared"]


async def test_host_environment_configures_read_only_extras_and_allowlisted_env_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    support = tmp_path / "read-only"
    support.write_text("unchanged")
    monkeypatch.setenv("NEMOIR_SHELL_RO_PATHS", str(support))
    monkeypatch.setenv("NEMOIR_SHELL_ENV_ALLOW", "EXAMPLE_PUBLIC, OTHER_PUBLIC")
    monkeypatch.setenv("EXAMPLE_PUBLIC", "public")
    monkeypatch.setenv("EXAMPLE_PRIVATE", "private")
    target = shlex.quote(str(support))
    script = (
        f"touch started; if (printf bad >{target}); then exit 7; fi; cat {target}; "
        'printf ";%s;%s" "$EXAMPLE_PUBLIC" "${EXAMPLE_PRIVATE-unset}"'
    )
    results: list[ShellResult] = []
    runtime = _shell_runtime(
        ToolRegistry([run_shell]),
        executor=_OfficialShellObservation(lambda: script, results.append),
    )
    monkeypatch.delenv("NEMOIR_SHELL_RO_PATHS")
    monkeypatch.delenv("NEMOIR_SHELL_ENV_ALLOW")
    await runtime.run({})
    (result,) = results
    assert result.exit_code == 0
    assert result.stdout == "unchanged;public;unset"
    assert support.read_text() == "unchanged"
    assert (ws / "started").exists()


# The fixture is a group of three archives: the per-run mode cannot vary
# within one archive, and publication must keep rejecting interrupted runs.
# Here a trusted executor cancels one tool task and the shared-net run
# completes normally, so its cancelled-call event is eligible for projection.
_FIXTURE_EXPECTED = {
    "bwrap": [
        ("run_started", "bwrap", None),
        ("tool_call_completed", "host-handler", None),
        ("tool_call_completed", "bwrap", None),
        ("tool_call_failed", "denied", "ConfinementDeniedError"),
    ],
    "shared-net": [
        ("run_started", "bwrap-shared-net", None),
        ("tool_call_failed", "bwrap", "Cancelled"),
    ],
    "off": [("run_started", "off", None), ("tool_call_completed", "unconfined", None)],
}


def _labels(entries: Mapping[str, bytes]) -> list[tuple[str, str, str | None]]:
    marked: list[tuple[str, str, str | None]] = []
    for record in _records(entries):
        metadata = record.get("metadata", {})
        if "confinement" in metadata:
            marked.append((record["kind"], metadata["confinement"], metadata.get("error_type")))
    return marked


async def _record_audit_fixture(folder: Path, ws: Path, mode: str) -> Path:
    trace_path = folder / f"{mode}.nemotrace"
    trace = TraceRecorder.create(
        trace_path,
        trace_id={"bwrap": "10" * 16, "shared-net": "20" * 16, "off": "30" * 16}[mode],
        clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        provenance=HostProvenance(
            frontend="fixture",
            target="python",
            compiler_version="fixture",
            ir_sha256="sha256:" + "a1" * 32,
        ),
    )

    @tool(capability="os.shell", description="Host attribution control")
    async def adapter(*, command: str, ctx: ToolContext) -> str:
        if command == "observe":
            return "host"
        assert ctx.launcher is not None
        await ctx.launcher.run(command, cwd=ws.parent, deadline=_deadline())
        return "unreachable"

    class FixtureExecutor:
        async def execute(self, ctx: StageContext) -> dict[str, object]:
            if mode == "bwrap":
                await ctx.call_tool("os.shell", {"command": "observe"}, tool_name=adapter.name)
            if mode == "shared-net":
                task = asyncio.ensure_future(
                    ctx.call_tool(
                        "os.shell",
                        {"command": "touch started; exec sleep 30"},
                        tool_name=run_shell.name,
                    )
                )
                try:
                    await _wait_for_path(ws / "started")
                finally:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                assert (ws / "started").exists()
                return {}
            result = await ctx.call_tool(
                "os.shell", {"command": "touch started"}, tool_name=run_shell.name
            )
            assert result.exit_code == 0
            if mode == "bwrap":
                await ctx.call_tool(
                    "os.shell", {"command": "touch refused"}, tool_name=adapter.name
                )
            return {}

    config = ConfinementConfig(
        mode="off" if mode == "off" else "on",
        share_net=mode == "shared-net",
        state_dir=folder / "state",
    )
    runtime = _shell_runtime(ToolRegistry([adapter, run_shell]), config, executor=FixtureExecutor())
    if mode == "bwrap":
        with pytest.raises(ConfinementDeniedError):
            await runtime.run({}, trace_recorder=trace)
        assert not (ws.parent / "refused").exists()
    else:
        await runtime.run({}, trace_recorder=trace)
    assert (ws / "started").exists()
    return trace_path


@pytest.mark.parametrize("mode", ["bwrap", "shared-net", "off"])
async def test_live_audit_labels_match_the_frozen_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    output = await _record_audit_fixture(tmp_path, ws, mode)
    frozen = read_archive_entries(_VECTOR_DIR / output.name)
    assert read_archive_entries(output)[EVENTS_PATH] == frozen[EVENTS_PATH]


@pytest.mark.parametrize("mode", ["bwrap", "shared-net", "off"])
def test_frozen_confinement_fixture_verifies_and_projects(mode: str, tmp_path: Path) -> None:
    source = _VECTOR_DIR / f"{mode}.nemotrace"
    verification = verify_archive(source)
    assert verification.ok, verification.errors
    projection = scan_publication(source)
    assert not projection.findings
    assert (
        _labels(read_archive_entries(source))
        == _labels(projection.entries)
        == _FIXTURE_EXPECTED[mode]
    )
    projected = tmp_path / "projected.nemotrace"
    write_trace_archive(projected, projection.entries)
    assert verify_archive(projected).ok


@pytest.mark.parametrize("wrong", ["arbitrary-value", "denied", None])
def test_closed_confinement_metadata_rejects_reindexed_invalid_labels(
    tmp_path: Path,
    wrong: str | None,
) -> None:
    source = _VECTOR_DIR / "bwrap.nemotrace"

    def mutate(document: dict[str, Any]) -> None:
        events = document["events"]
        events[0]["metadata"]["confinement"] = wrong
        data = b"".join(to_canonical_bytes(r) + b"\n" for r in events)
        document["summary"]["events_sha256"] = sha256_tag(data)

    forged = _rebuild_archive(source, tmp_path / "invalid.nemotrace", mutate)
    invalid = verify_archive(forged)
    assert not invalid.ok
    assert invalid.errors == ("public/events.ndjson:1 invalid confinement label",)
    with pytest.raises(PublicationError, match="invalid confinement label"):
        scan_publication(forged)
