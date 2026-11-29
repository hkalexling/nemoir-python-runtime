"""Read-only preserved subjects, tested against the real Linux mount graph."""

from __future__ import annotations

# Reuse the established confinement test harness without turning it into a runtime API.
# pyright: reportPrivateUsage=false
# ruff: noqa: SLF001
import shlex
import stat
from typing import TYPE_CHECKING, Any

import pytest

from nemoir_runtime import confine, subjects
from nemoir_runtime import runtime as runtime_module
from nemoir_runtime.confine import CallModeRecord, ConfinementConfig, StageConfinementPlan
from nemoir_runtime.errors import ConfinementDeniedError
from nemoir_runtime.official_tools import ShellResult, run_shell
from nemoir_runtime.runtime import (
    ContractHostConfig,
    ContractSpec,
    ContractStageSpec,
    ExprSpec,
    StageContext,
    StageExecutionSpec,
    WorkflowManifest,
    WorkflowRuntime,
    WriteSpec,
)
from nemoir_runtime.subjects import SubjectProvider
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool

from .test_confinement_launch import (
    _CallShell,
    _contract_shell_runtime,
    _deadline,
    _OfficialShellObservation,
    _test_stage,
)
from .test_confinement_launch import (
    require_bwrap as require_bwrap,  # noqa: PLC0414 - import the autouse fixture
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "layout", ["directory", "literal-file", "prefix-file", "root", "missing", "missing-root"]
)
async def test_preserved_mount_and_digest_with_real_shell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    subject = ws / "uncreated-root" if layout == "missing-root" else ws
    source, include = {
        "directory": (subject / "src" / "app.py", "src/**"),
        "literal-file": (subject / "src" / "app.py", "src/app.py"),
        "prefix-file": (subject / "src", "src/**"),
        "root": (subject / "src" / "app.py", "**/*.py"),
        "missing": (subject / "src" / "missing" / "nested" / "app.py", "src/missing/nested/**"),
        "missing-root": (subject / "app.py", "**"),
    }[layout]
    missing = layout in {"missing", "missing-root"}
    if layout == "missing":
        (ws / "src").mkdir()
    elif not missing:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"original")
    monkeypatch.chdir(ws)
    writable = (
        tmp_path / "effect"
        if layout == "root"
        else source.parent
        if layout == "literal-file"
        else ws
    )
    effect = writable if layout == "root" else ws
    effect.mkdir(exist_ok=True)
    ordinary = writable / "allowed"
    q = ws / "src" / "missing" if layout == "missing" else subject
    state_dir = tmp_path / "state"
    digests: list[str] = []
    digest = runtime_module.live_subject_digest

    def record_digest(root: Path, provider: SubjectProvider) -> str:
        if missing:
            assert not q.exists()
        observed = digest(root, provider)
        digests.append(observed)
        return observed

    monkeypatch.setattr(runtime_module, "live_subject_digest", record_digest)
    protected = shlex.quote(str(source))
    add_file = shlex.quote(str(source.parent / "new.py"))
    allowed = shlex.quote(str(ordinary))
    script = [f"printf started >{allowed}", f"if (printf changed >{protected}); then exit 11; fi"]
    if layout == "directory":
        script += [f"if touch {add_file}; then exit 12; fi", "if mv src moved; then exit 13; fi"]
    if missing:
        guard = shlex.quote(str(q))
        script += [f"test -d {guard} || exit 14", f"if touch {guard}/new; then exit 15; fi"]
    assert_cmd = "\n".join([*script, "printf refused"])
    results: list[ShellResult] = []
    executor = _OfficialShellObservation(lambda: assert_cmd, results.append)
    runtime = _contract_shell_runtime(
        subject,
        effect,
        paths=(),
        include=(include,),
        executor=executor,
        config=ConfinementConfig(state_dir=state_dir),
    )
    await runtime.run({})
    (result,) = results
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "refused"
    assert ordinary.read_text() == "started"
    assert len(digests) == 2
    assert digests[0] == digests[1]
    if missing:
        assert not q.exists()
        assert (state_dir / "placeholders.json").read_text() == "[]"
    else:
        assert source.read_bytes() == b"original"
    if layout == "directory":
        assert not (source.parent / "new.py").exists()
        assert not (ws / "moved").exists()


async def test_link_gate_rechecks_selected_files_each_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    (ws / "src").mkdir()
    selected = ws / "src" / "app.py"
    selected.write_bytes(b"keep")
    link = ws / "alias"
    digest = runtime_module.live_subject_digest
    reads = 0
    walk_count = 0
    walking = False
    metadata_walk = confine.walk_tree_metadata
    read_regular = subjects._read_regular_file_at

    def wrap_digest(root: Path, provider: SubjectProvider) -> str:
        nonlocal reads
        reads += 1
        return digest(root, provider)

    def no_payload_reads(*args: Any, **kwargs: Any) -> tuple[bytes, int]:
        assert not walking, "the metadata gate must not open any file contents"
        return read_regular(*args, **kwargs)

    def watch_walk(*args: Any, **kwargs: Any) -> None:
        nonlocal walk_count, walking
        walk_count += 1
        walking = True
        try:
            metadata_walk(*args, **kwargs)
        finally:
            walking = False

    monkeypatch.setattr(runtime_module, "live_subject_digest", wrap_digest)
    monkeypatch.setattr(subjects, "_read_regular_file_at", no_payload_reads)
    monkeypatch.setattr(confine, "walk_tree_metadata", watch_walk)

    class Attempts:
        async def execute(self, ctx: StageContext) -> dict[str, object]:
            result: ShellResult = await ctx.call_tool(
                "os.shell", {"command": "touch first-started"}
            )
            assert result.exit_code == 0
            # Trusted host observation simulates a link appearing between calls.
            link.hardlink_to(selected)
            await ctx.call_tool("os.shell", {"command": "touch second-started"})
            return {}

    runtime = _contract_shell_runtime(ws, ws, include=("src/**",), paths=(), executor=Attempts())
    with pytest.raises(ConfinementDeniedError, match=r"NIR-EC040.*multiply linked file.*app\.py"):
        await runtime.run({})
    assert (ws / "first-started").exists()
    assert not (ws / "second-started").exists()
    assert walk_count == 2
    assert reads == 2
    assert selected.read_bytes() == b"keep"
    assert link.read_bytes() == b"keep"


async def test_second_launch_same_dispatch_rechecks_nm1_link_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Adapted from the review oracle. Both launches use one dispatch and the
    # *same* launcher. A hard link at an unselected path does not change nm1.
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    subject = ws / "source.txt"
    subject.write_text("unchanged")
    alias = ws / "another-name"
    handles: list[confine.ConfinedLauncher] = []
    seen_digests: list[str] = []
    digest = runtime_module.live_subject_digest

    def record_digest(root: Path, provider: SubjectProvider) -> str:
        value = digest(root, provider)
        seen_digests.append(value)
        return value

    monkeypatch.setattr(runtime_module, "live_subject_digest", record_digest)

    @tool(capability="os.shell", description="Two mediated launches", returns={"stdout": str})
    async def adapter(*, command: str, ctx: ToolContext) -> dict[str, str]:
        assert ctx.launcher is not None
        handles.append(ctx.launcher)
        result = await ctx.launcher.run("touch first", cwd=ws, deadline=_deadline())
        assert result.exit_code == 0
        alias.hardlink_to(subject)
        await ctx.launcher.run("touch second", cwd=ws, deadline=_deadline())
        return {"stdout": "both ran"}

    with pytest.raises(ConfinementDeniedError, match="multiply linked"):
        await _contract_shell_runtime(ws, ws, shell=adapter, paths=()).run({"command": "unused"})
    (launcher,) = handles
    assert launcher.observed_mode == "denied"
    assert (ws / "first").exists()
    assert not (ws / "second").exists()
    assert subject.read_text() == "unchanged"
    assert alias.samefile(subject)
    assert len(seen_digests) == 2
    assert seen_digests[0] == seen_digests[1]


async def test_excludes_affect_link_gate_but_not_readonly_overapproximation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    selected, excluded = src / "app.py", src / "excluded.py"
    for f in (selected, excluded):
        f.write_text("original")
    (tmp_path / "alias").hardlink_to(excluded)
    cmd = """touch started
if (printf bad >src/app.py) || (printf bad >src/excluded.py); then exit 9; fi
printf refused"""
    results: list[ShellResult] = []
    await _contract_shell_runtime(
        tmp_path,
        tmp_path,
        include=("src/**",),
        exclude=("src/excluded.py",),
        paths=(),
        executor=_OfficialShellObservation(lambda: cmd, results.append),
    ).run({})
    (result,) = results
    assert result.exit_code == 0, result.stderr
    assert result.stdout == "refused"
    assert (tmp_path / "started").exists()
    assert selected.read_text() == excluded.read_text() == "original"
    assert stat.S_ISREG(excluded.stat().st_mode)


async def test_freshness_verifier_plan_enforces_preserves_when_provider_is_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Current artifact validation prohibits providers on freshness-only
    # contracts. Exercise the actual no-session layout with declared inputs
    # directly; do not weaken the existing contract shape rules for this test.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "source.txt").write_bytes(b"source")
    monkeypatch.chdir(ws)
    config = ConfinementConfig()
    provider = SubjectProvider(provider_id="other", root_id="r", include=("source.txt",))
    plan = StageConfinementPlan(config, (ws,), is_verifier=True, preserved=((provider, ws),))
    run = confine.RunConfinement.start(config, (ws,))
    result = await run.launcher(plan, CallModeRecord()).run(
        "touch started; if (printf bad >source.txt); then exit 9; fi; pwd",
        cwd=tmp_path,
        deadline=_deadline(),
    )
    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip() == str(ws)
    assert (ws / "started").exists()
    assert (ws / "source.txt").read_bytes() == b"source"


async def test_snapshot_verifier_preserving_other_class_does_not_mount_it(
    tmp_path: Path,
) -> None:
    root, other = tmp_path / "candidate", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    (root / "candidate.txt").write_text("candidate")
    other_file = other / "other.txt"
    other_file.write_text("other")
    # The other class isn't in view, so its host link count doesn't affect
    # this verifier. Its live digest still runs unchanged at stage boundaries.
    (tmp_path / "other-alias").hardlink_to(other_file)
    seen: list[Path] = []
    arg = shlex.quote(str(other_file))
    cmd = f"touch started; test ! -e {arg} || exit 7; cat candidate.txt"

    @tool(capability="os.shell", description="Verify visibility", returns={"stdout": str})
    async def shell(*, command: str, ctx: ToolContext) -> dict[str, str]:
        result: ShellResult = await run_shell.handler(command=command, ctx=ctx)
        assert ctx.verifier_root is not None
        assert (ctx.verifier_root / "started").exists()
        seen.append(ctx.verifier_root)
        assert result.exit_code == 0, result.stderr
        return {"stdout": result.stdout}

    def make_stage(name: str) -> runtime_module.StageSpec:
        return _test_stage(
            name,
            writes=(WriteSpec("stdout", "string", optional=False),),
            requires=frozenset({"os.shell"}),
            execution=StageExecutionSpec(
                kind="tool",
                capability="os.shell",
                args={
                    "command": ExprSpec(kind="literal", value=cmd),
                },
            ),
        )

    manifest = WorkflowManifest(
        workflow_id="SnapshotPreserves",
        entry_stage_id="Verify",
        exit_stage_ids=frozenset({"Verify"}),
        capabilities=frozenset({"os.shell"}),
        inputs=(),
        policies=(),
        stages=(make_stage("Verify"), make_stage("VerifyOther")),
    )
    contract = ContractSpec(
        ir_sha256="sha256:" + "9" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="c", root_id="r", include=("candidate.txt",)),
            SubjectProvider(provider_id="other", root_id="o", include=("other.txt",)),
        ),
        stages=(
            ContractStageSpec(stage_id="Verify", verifier_for="c", preserves=("other",)),
            ContractStageSpec(stage_id="VerifyOther", verifier_for="other"),
        ),
    )
    runtime = WorkflowRuntime(
        manifest=manifest,
        contract=contract,
        host_config=ContractHostConfig(roots={"r": root, "o": other}),
        tools=ToolRegistry([shell]),
        stage_executor=_CallShell(),
    )
    result = await runtime.run({})
    assert result.output["stdout"] == "candidate"
    (session,) = seen
    assert not session.exists()
    assert not (root / "started").exists()
    assert other_file.read_text() == "other"
