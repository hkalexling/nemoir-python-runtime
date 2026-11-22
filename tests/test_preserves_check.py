"""Run-time check of `preserves:` (assumption A6), version-bound artifacts.

A stage that asserts ``preserves: c`` in a ``version_bound_subjects/v1``
artifact has c's live subject digested immediately before its body and again
after the body (with every tool call it made) has returned. A change clears
c's current evidence (an ``invalidation`` ledger record attributed to the
stage) and stops the run with ``NIR-EC030`` before any outgoing edge; equal
digests leave the evidence as it was. Freshness-only artifacts have no subject
to digest, so there the assertion stays trusted (behaviour unchanged).

Every test in this file except the freshness-only control and the explicit
limit tests fails on the frozen runtime/compiler (``nemo-frozen``,
``94090c82…``): there the false assertion is admitted.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from pathlib import Path as PathT
from typing import Any

import pytest  # type: ignore[import-untyped]

from nemoir_runtime import (
    ContractDeniedError,
    ContractEnforcement,
    ContractHostConfig,
    ContractSpec,
    ContractStageSpec,
    ContractTrace,
    Tool,
    ToolContext,
    ToolRegistry,
    WorkflowValidationError,
)
from nemoir_runtime.models import ModelResponse, ModelToolCall
from nemoir_runtime.subjects import (
    SubjectProvider,
    live_subject_digest,
    scan_source_tree,
    select_entries,
    subject_version,
)

from .test_review2_fixes import _edit_manifest  # type: ignore[reportPrivateUsage]
from .test_w2_generated_contract import (
    NEMO_BIN,
    _compile_nemo,  # type: ignore[reportPrivateUsage]
    _load_package,  # type: ignore[reportPrivateUsage]
    _write_tree,  # type: ignore[reportPrivateUsage]
)

pytestmark: Any = pytest.mark.skipif(  # type: ignore[reportUnknownMemberType,reportUnknownVariableType]
    not NEMO_BIN.exists(), reason="requires built `nemo` binary"
)

GOOD = b"good\n"
EVIL = b"evil\n"


def _source(name: str, *, binding: str = "snapshot_handle", tamper_extra: str = "") -> str:
    commit = 'exec: fs.publish_snapshot(path: "dist/candidate", subject: candidate)'
    return f"""\
workflow {name} {{
  contract {{ subject candidate = source_tree(root: workspace, include: ["src/**"]) }}

  stage @entry Edit {{
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }}

  stage @verifier(candidate) Evaluate {{
    exec: os.shell(command: "check")
    output: {{ passed: bool }}
    transition if Evaluate.passed => Tamper
    transition else => Reject
  }}

  stage Tamper {{
    exec: os.shell(command: "tamper")
    preserves: candidate
{tamper_extra}    transition if Evaluate.passed => Accept
    transition else => Reject
  }}

  stage @exit @commit(candidate) Accept {{
    binding: {binding}
    {commit}
  }}

  stage @exit Reject {{ prompt: "Reject." }}
}}
"""


LOOP_SOURCE = """\
workflow pc_loop {
  contract { subject candidate = source_tree(root: workspace, include: ["src/**"]) }

  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "check")
    output: { passed: bool }
    transition if Evaluate.passed => Tamper
    transition else => Reject
  }

  stage Tamper {
    exec: os.shell(command: "tamper")
    preserves: candidate
    output: { more: bool }
    transition if Tamper.more => Evaluate
    transition else => Route
  }

  stage Route {
    exec: os.shell(command: "route")
    preserves: candidate
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    binding: snapshot_handle
    exec: fs.publish_snapshot(path: "dist/candidate", subject: candidate)
  }

  stage @exit Reject { prompt: "Reject." }
}
"""

TWO_CLASS_SOURCE = """\
workflow pc_two {
  contract {
    subject a = source_tree(root: ra, include: ["**"])
    subject b = source_tree(root: rb, include: ["**"])
  }

  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => CheckA
  }

  stage @verifier(a) CheckA {
    exec: os.shell(command: "check-a")
    output: { passed: bool }
    transition if CheckA.passed => CheckB
    transition else => Reject
  }

  stage @verifier(b) CheckB {
    exec: os.shell(command: "check-b")
    preserves: a
    output: { ok: bool }
    transition if CheckB.ok => Tamper
    transition else => Reject
  }

  stage Tamper {
    exec: os.shell(command: "tamper")
    preserves: a, b
    transition if CheckA.passed and CheckB.ok => Accept
    transition else => Reject
  }

  stage @exit @commit(a, b) Accept {
    binding: snapshot_handle
    exec: fs.publish_snapshot(path: "dist/a", subject: a)
  }

  stage @exit Reject { prompt: "Reject." }
}
"""

FRESHNESS_SOURCE = """\
workflow pc_fo {
  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "check")
    output: { passed: bool }
    transition if Evaluate.passed => Tamper
    transition else => Reject
  }

  stage Tamper {
    exec: os.shell(command: "tamper")
    preserves: candidate
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept { prompt: "ship" }

  stage @exit Reject { prompt: "Reject." }
}
"""


class _Model:
    def __init__(self, on_stage: Callable[[str], None] | None = None) -> None:
        self._on_stage = on_stage

    async def complete(self, request: Any) -> ModelResponse:
        if self._on_stage is not None:
            self._on_stage(request.stage_id)
        return ModelResponse(content="{}")


ShellScript = dict[str, list[Callable[[ToolContext], dict[str, Any]]]]


def _shell(script: ShellScript, schema: dict[str, type]) -> Tool:
    visits: dict[str, int] = {}

    async def handler(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command
        i = visits.get(ctx.stage_id, 0)
        visits[ctx.stage_id] = i + 1
        steps = script.get(ctx.stage_id, [])
        return steps[min(i, len(steps) - 1)](ctx) if steps else {}

    return Tool(
        name="shell",
        capability="os.shell",
        description="scripted",
        input_schema={"command": str},
        handler=handler,
        output_schema=schema,
    )


def _write_file_tool() -> Tool:
    async def handler(*, path: Path, content: str, ctx: ToolContext) -> dict[str, Any]:
        del path, content, ctx
        return {}

    return Tool(
        name="write_file",
        capability="fs.write",
        description="unused",
        input_schema={"path": PathT, "content": str},
        handler=handler,
        output_schema={},
    )


def _ret(**values: Any) -> Callable[[ToolContext], dict[str, Any]]:
    return lambda _ctx: dict(values)


def _write_then(path: Path, data: bytes, **values: Any) -> Callable[[ToolContext], dict[str, Any]]:
    def step(_ctx: ToolContext) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return dict(values)

    return step


class _Run:
    def __init__(self) -> None:
        self.ledgers: list[ContractTrace] = []

    ir: str | None = None

    def factory(self, run_id: str) -> ContractTrace:
        assert self.ir is not None
        trace = ContractTrace(run_id=run_id, ir_sha256=self.ir)
        self.ledgers.append(trace)
        return trace

    def records(self, kind: str) -> list[dict[str, Any]]:
        records = [dict(r) for r in self.ledgers[-1].records if r["kind"] == kind]
        if kind == "invalidation":
            # The entry stage ``Edit`` invalidates by inference on every run;
            # only the invalidations the preserves check records matter here.
            # Likewise ``CheckA`` (a shell verifier) invalidates ``b``.
            records = [r for r in records if r.get("stage_id") not in ("Edit", "CheckA")]
        return records


def _agent(
    tmp_path: Path,
    source: str,
    name: str,
    script: ShellScript,
    schema: dict[str, type],
    roots: dict[str, Path],
    run: _Run,
) -> tuple[Any, Any, Path]:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(source, out_dir, name)
    package = _load_package(out_dir, name)
    run.ir = package.CONTRACT.ir_sha256
    publish_root = tmp_path / "publish"
    publish_root.mkdir()
    agent = package.Agent(
        model=_Model(),
        tools=ToolRegistry([_shell(script, schema), _write_file_tool()]),
        host_config=ContractHostConfig(roots=roots, effect_workspace_root=publish_root),
        contract_trace_factory=run.factory,
    )
    return package, agent, publish_root


def _run(agent: Any, package: Any) -> Any:
    return asyncio.run(agent.run(package.AgentInput()))


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    _write_tree(ws, {"src/a.py": GOOD, "notes.txt": b"n\n"})
    return ws


# ---------------------------------------------------------------------------
# Equal / differ, both bindings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("binding", ["snapshot_handle", "live_admission"])
def test_equal_subject_keeps_the_evidence(tmp_path: Path, binding: str) -> None:
    ws = _ws(tmp_path)
    run = _Run()
    package, agent, publish = _agent(
        tmp_path,
        _source("pc_eq", binding=binding),
        "pc_eq",
        {"Evaluate": [_ret(passed=True)], "Tamper": [_ret()]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    result = _run(agent, package)
    assert result.commit_result.status == "admitted"
    assert (publish / "dist/candidate/src/a.py").read_bytes() == GOOD
    assert run.records("invalidation") == []


@pytest.mark.parametrize("binding", ["snapshot_handle", "live_admission"])
def test_changed_subject_stops_the_run_with_ec030(tmp_path: Path, binding: str) -> None:
    ws = _ws(tmp_path)
    run = _Run()
    package, agent, publish = _agent(
        tmp_path,
        _source("pc_ne", binding=binding),
        "pc_ne",
        {"Evaluate": [_ret(passed=True)], "Tamper": [_write_then(ws / "src/a.py", EVIL)]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(ContractDeniedError) as info:
        _run(agent, package)
    assert info.value.diagnostic == "NIR-EC030"
    assert info.value.class_id == "candidate"
    assert info.value.expected_subject_version != info.value.observed
    cr: Any = info.value.commit_result
    assert cr is not None
    assert cr.status == "denied"
    assert cr.diagnostic == "NIR-EC030"
    # Nothing was published and no commit decision was reached.
    assert not (publish / "dist").exists()
    assert run.records("commit_decision") == []
    inv = run.records("invalidation")
    assert [(r["class_id"], r["stage_id"]) for r in inv] == [("candidate", "Tamper")]
    assert inv[0]["prior_subject_version"] is not None


def test_new_file_inside_the_subject_is_a_change(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    run = _Run()
    package, agent, _ = _agent(
        tmp_path,
        _source("pc_new"),
        "pc_new",
        {"Evaluate": [_ret(passed=True)], "Tamper": [_write_then(ws / "src/b.py", GOOD)]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(ContractDeniedError, match="NIR-EC030"):
        _run(agent, package)


def test_unreadable_subject_after_the_stage_fails_closed(tmp_path: Path) -> None:
    ws = _ws(tmp_path)

    def plant_symlink(_ctx: ToolContext) -> dict[str, Any]:
        (ws / "src/link.py").symlink_to(ws / "notes.txt")
        return {}

    run = _Run()
    package, agent, _ = _agent(
        tmp_path,
        _source("pc_sym"),
        "pc_sym",
        {"Evaluate": [_ret(passed=True)], "Tamper": [plant_symlink]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(ContractDeniedError, match=r"NIR-EC030 .*cannot be digested after"):
        _run(agent, package)
    assert [r["stage_id"] for r in run.records("invalidation")] == ["Tamper"]


# ---------------------------------------------------------------------------
# Honest limits (documented in DESIGN.md §5.2, A6): these are NOT caught
# ---------------------------------------------------------------------------


def test_limit_write_outside_the_declared_subject_is_not_seen(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    run = _Run()
    package, agent, _ = _agent(
        tmp_path,
        _source("pc_out"),
        "pc_out",
        {"Evaluate": [_ret(passed=True)], "Tamper": [_write_then(ws / "notes.txt", EVIL)]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    assert _run(agent, package).commit_result.status == "admitted"


def test_limit_write_reverted_within_the_stage_is_not_seen(tmp_path: Path) -> None:
    ws = _ws(tmp_path)

    def write_and_revert(_ctx: ToolContext) -> dict[str, Any]:
        (ws / "src/a.py").write_bytes(EVIL)
        (ws / "src/a.py").write_bytes(GOOD)
        return {}

    run = _Run()
    package, agent, _ = _agent(
        tmp_path,
        _source("pc_rev"),
        "pc_rev",
        {"Evaluate": [_ret(passed=True)], "Tamper": [write_and_revert]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    assert _run(agent, package).commit_result.status == "admitted"


# ---------------------------------------------------------------------------
# Verifier stages with `preserves:` and multiple classes
# ---------------------------------------------------------------------------


def _two(
    tmp_path: Path,
    check_b: Callable[[ToolContext], dict[str, Any]],
    tamper: Callable[[ToolContext], dict[str, Any]],
) -> tuple[Any, Any, _Run, Path, Path]:
    ra, rb = tmp_path / "ra", tmp_path / "rb"
    _write_tree(ra, {"x": GOOD})
    _write_tree(rb, {"y": GOOD})
    run = _Run()
    package, agent, _ = _agent(
        tmp_path,
        TWO_CLASS_SOURCE,
        "pc_two",
        {"CheckA": [_ret(passed=True)], "CheckB": [check_b], "Tamper": [tamper]},
        {"passed": bool, "ok": bool},
        {"ra": ra, "rb": rb},
        run,
    )
    return package, agent, run, ra, rb


def test_verifier_preserves_equal_admits(tmp_path: Path) -> None:
    package, agent, run, _, _ = _two(tmp_path, _ret(ok=True), _ret())
    assert _run(agent, package).commit_result.status == "admitted"
    assert run.records("invalidation") == []


def test_verifier_that_changes_a_preserved_class_is_stopped(tmp_path: Path) -> None:
    ra = tmp_path / "ra"
    package, agent, run, _, _ = _two(tmp_path, _write_then(ra / "x", EVIL, ok=True), _ret())
    with pytest.raises(ContractDeniedError) as info:
        _run(agent, package)
    assert info.value.diagnostic == "NIR-EC030"
    assert info.value.class_id == "a"
    assert [(r["class_id"], r["stage_id"]) for r in run.records("invalidation")] == [
        ("a", "CheckB")
    ]
    # CheckB's own evidence was never recorded: the stop precedes completion.
    assert [r["class_id"] for r in run.records("verifier_evidence")] == ["a"]


def test_multiple_classes_only_the_changed_one_is_cleared(tmp_path: Path) -> None:
    rb = tmp_path / "rb"
    package, agent, run, _, _ = _two(tmp_path, _ret(ok=True), _write_then(rb / "y", EVIL))
    with pytest.raises(ContractDeniedError, match=r"NIR-EC030 .*'b' changed") as info:
        _run(agent, package)
    assert info.value.class_id == "b"
    assert [(r["class_id"], r["stage_id"]) for r in run.records("invalidation")] == [
        ("b", "Tamper")
    ]


def test_multiple_classes_both_changed_both_cleared(tmp_path: Path) -> None:
    ra, rb = tmp_path / "ra", tmp_path / "rb"

    def both(_ctx: ToolContext) -> dict[str, Any]:
        (ra / "x").write_bytes(EVIL)
        (rb / "y").write_bytes(EVIL)
        return {}

    package, agent, run, _, _ = _two(tmp_path, _ret(ok=True), both)
    with pytest.raises(ContractDeniedError, match="NIR-EC030"):
        _run(agent, package)
    assert sorted(r["class_id"] for r in run.records("invalidation")) == ["a", "b"]


# ---------------------------------------------------------------------------
# Stage failure mid-body
# ---------------------------------------------------------------------------


class _BodyError(RuntimeError):
    pass


_CRASH = "tool crashed"


def test_failure_mid_body_after_a_write_still_clears_and_records(tmp_path: Path) -> None:
    ws = _ws(tmp_path)

    def write_then_fail(_ctx: ToolContext) -> dict[str, Any]:
        (ws / "src/a.py").write_bytes(EVIL)
        raise _BodyError(_CRASH)

    run = _Run()
    package, agent, publish = _agent(
        tmp_path,
        _source("pc_fail"),
        "pc_fail",
        {"Evaluate": [_ret(passed=True)], "Tamper": [write_then_fail]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(Exception, match="tool crashed") as info:
        _run(agent, package)
    notes = "\n".join(getattr(info.value, "__notes__", []))
    assert "preserves check: NIR-EC030" in notes
    assert [r["stage_id"] for r in run.records("invalidation")] == ["Tamper"]
    assert not (publish / "dist").exists()


def test_failure_mid_body_without_a_write_is_the_body_error_only(tmp_path: Path) -> None:
    ws = _ws(tmp_path)

    def fail(_ctx: ToolContext) -> dict[str, Any]:
        raise _BodyError(_CRASH)

    run = _Run()
    package, agent, _ = _agent(
        tmp_path,
        _source("pc_fail2"),
        "pc_fail2",
        {"Evaluate": [_ret(passed=True)], "Tamper": [fail]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(Exception, match="tool crashed") as info:
        _run(agent, package)
    assert "preserves check" not in "\n".join(getattr(info.value, "__notes__", []))
    assert run.records("invalidation") == []


# ---------------------------------------------------------------------------
# Loops revisiting the asserting stage
# ---------------------------------------------------------------------------


def test_loop_revisit_each_visit_has_its_own_baseline(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    run = _Run()
    package, agent, publish = _agent(
        tmp_path,
        LOOP_SOURCE,
        "pc_loop",
        {
            "Evaluate": [_ret(passed=True)],
            "Tamper": [_ret(more=True), _ret(more=True), _ret(more=False)],
            "Route": [_ret()],
        },
        {"passed": bool, "more": bool},
        {"workspace": ws},
        run,
    )
    assert _run(agent, package).commit_result.status == "admitted"
    assert (publish / "dist/candidate/src/a.py").read_bytes() == GOOD
    assert len(run.records("verifier_evidence")) == 3


def test_loop_revisit_change_on_a_later_visit_is_stopped(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    run = _Run()
    package, agent, publish = _agent(
        tmp_path,
        LOOP_SOURCE.replace("workflow pc_loop", "workflow pc_loop2"),
        "pc_loop2",
        {
            "Evaluate": [_ret(passed=True)],
            "Tamper": [_ret(more=True), _write_then(ws / "src/a.py", EVIL, more=False)],
            "Route": [_ret()],
        },
        {"passed": bool, "more": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(ContractDeniedError, match="NIR-EC030"):
        _run(agent, package)
    assert len(run.records("verifier_evidence")) == 2
    assert [r["stage_id"] for r in run.records("invalidation")] == ["Tamper"]
    assert not (publish / "dist").exists()


# ---------------------------------------------------------------------------
# Freshness-only: unchanged, trusted
# ---------------------------------------------------------------------------


def test_freshness_only_preserves_stays_trusted(tmp_path: Path) -> None:
    ws = _ws(tmp_path)
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_SOURCE, out_dir, "pc_fo")
    package = _load_package(out_dir, "pc_fo")
    assert package.CONTRACT.stages  # roles present
    tamper = next(s for s in package.CONTRACT.stages if s.stage_id == "Tamper")
    assert tamper.preserves == ("candidate",)
    agent = package.Agent(
        model=_Model(),
        tools=ToolRegistry(
            [
                _shell(
                    {
                        "Evaluate": [_ret(passed=True)],
                        "Tamper": [_write_then(ws / "src/a.py", EVIL)],
                    },
                    {"passed": bool},
                ),
                _write_file_tool(),
            ]
        ),
    )
    # A false assertion is admitted, exactly as before (A6, trusted).
    assert _run(agent, package).commit_result.status == "admitted"


# ---------------------------------------------------------------------------
# The check cannot be dropped silently: loader and boundary
# ---------------------------------------------------------------------------


def test_generated_contract_carries_preserves(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(TWO_CLASS_SOURCE, out_dir, "pc_two")
    package = _load_package(out_dir, "pc_two")
    by_id = {s.stage_id: s for s in package.CONTRACT.stages}
    assert by_id["CheckB"].preserves == ("a",)
    assert by_id["Tamper"].preserves == ("a", "b")
    assert by_id["Tamper"].invalidates == ()


@pytest.mark.parametrize(
    ("label", "pattern", "replacement"),
    [
        ("stripped", r", preserves=\(\"candidate\",\)", ""),
        ("renamed", r"preserves=\(\"candidate\",\)", 'preserves=("other",)'),
    ],
)
def test_loader_refuses_a_manifest_with_the_check_stripped(
    tmp_path: Path, label: str, pattern: str, replacement: str
) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(_source("pc_strip"), out_dir, "pc_strip")
    package = _edit_manifest(
        out_dir, "pc_strip", lambda t: re.sub(pattern, replacement, t, count=1)
    )
    with pytest.raises(WorkflowValidationError, match=r"stage 'Tamper'"):
        package._agent._load_contract()  # noqa: SLF001
    del label


def test_loader_refuses_a_manifest_with_a_check_added(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(_source("pc_add"), out_dir, "pc_add")
    package = _edit_manifest(
        out_dir,
        "pc_add",
        lambda t: t.replace(
            'ContractStageSpec(stage_id="Edit", invalidates=("candidate",))',
            'ContractStageSpec(stage_id="Edit", invalidates=("candidate",), preserves=("zz",))',
        ),
    )
    with pytest.raises(WorkflowValidationError, match=r"stage 'Edit'"):
        package._agent._load_contract()  # noqa: SLF001


def _hand_contract(preserves: tuple[str, ...], *, verifier: bool = False) -> ContractSpec:
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("src/**",))
    return ContractSpec(
        ir_sha256="sha256:" + "0" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(provider,),
        stages=(
            ContractStageSpec(
                stage_id="V",
                verifier_for="candidate",
                verdict="passed",
                preserves=preserves if verifier else (),
            ),
            ContractStageSpec(stage_id="T", preserves=() if verifier else preserves),
        ),
    )


@pytest.mark.parametrize(
    ("preserves", "verifier", "match"),
    [
        (("candidate", "candidate"), False, "sorted and unique"),
        (("candidate",), True, "preserves its own class"),
        (("",), False, "malformed class id"),
    ],
)
def test_boundary_refuses_malformed_preserves(
    tmp_path: Path,
    preserves: tuple[str, ...],
    verifier: bool,  # noqa: FBT001
    match: str,
) -> None:
    with pytest.raises(WorkflowValidationError, match=match):
        ContractEnforcement(
            contract=_hand_contract(preserves, verifier=verifier),
            host_config=ContractHostConfig(roots={"workspace": tmp_path}),
            run_id="r",
            trace=None,
        )


def test_finish_without_begin_is_refused(tmp_path: Path) -> None:
    _write_tree(tmp_path, {"src/a.py": GOOD})
    enforcement = ContractEnforcement(
        contract=_hand_contract(("candidate",)),
        host_config=ContractHostConfig(roots={"workspace": tmp_path}),
        run_id="r",
        trace=None,
    )
    try:
        assert enforcement.preserves_checked("T")
        assert not enforcement.preserves_checked("V")
        with pytest.raises(ContractDeniedError, match="never begun"):
            enforcement.finish_preserves_check("T")
        enforcement.begin_preserves_check("T")
        enforcement.finish_preserves_check("T")  # equal: no error
        # A baseline is consumed by its finish: a second finish without a new
        # begin (for example a later visit) cannot reuse a stale baseline.
        with pytest.raises(ContractDeniedError, match="never begun"):
            enforcement.finish_preserves_check("T")
    finally:
        enforcement.close()


# ---------------------------------------------------------------------------
# The digest
# ---------------------------------------------------------------------------


def test_live_digest_equals_subject_version_and_marks_missing_and_empty(tmp_path: Path) -> None:
    provider = SubjectProvider(provider_id="c", root_id="r", include=("src/**",))
    root = tmp_path / "root"
    missing = live_subject_digest(root, provider)
    root.mkdir()
    empty = live_subject_digest(root, provider)
    # Files that the provider does not select are an empty selection too.
    _write_tree(root, {"unselected.txt": b"x"})
    assert live_subject_digest(root, provider) == empty
    (root / "unselected.txt").unlink()
    _write_tree(root, {"src/a.py": GOOD, "other": b"x"})
    full = live_subject_digest(root, provider)
    expected = subject_version(provider, select_entries(provider, scan_source_tree(root, provider)))
    assert full == expected
    assert len({missing, empty, full}) == 3
    (root / "other").write_bytes(b"changed")
    assert live_subject_digest(root, provider) == full
    (root / "src/a.py").write_bytes(EVIL)
    assert live_subject_digest(root, provider) != full


# ---------------------------------------------------------------------------
# Review follow-up (preserves-review-code): stage kinds and shapes no test
# above covered, one test per surviving mutant V03-V09, plus F1, F3 and F5
# ---------------------------------------------------------------------------


class _ScriptedModel:
    """Per-stage list of responses; a stage with no script answers ``{}``."""

    def __init__(self, script: dict[str, list[ModelResponse]]) -> None:
        self._script = script
        self._visits: dict[str, int] = {}

    async def complete(self, request: Any) -> ModelResponse:
        steps = self._script.get(request.stage_id)
        if not steps:
            return ModelResponse(content="{}")
        i = self._visits.get(request.stage_id, 0)
        self._visits[request.stage_id] = i + 1
        return steps[min(i, len(steps) - 1)]


def test_model_driven_asserting_stage_whose_tool_call_writes_is_stopped(tmp_path: Path) -> None:
    # Mutant V06 (check skipped for model-driven stages). The write happens
    # inside a tool call the model makes during the stage body.
    source = _source("pc_model").replace(
        '    exec: os.shell(command: "tamper")\n    preserves: candidate\n',
        '    prompt: "Route."\n    requires: os.shell\n    preserves: candidate\n',
    )
    assert 'prompt: "Route."' in source
    ws = _ws(tmp_path)
    run = _Run()
    package, _, publish = _agent(
        tmp_path,
        source,
        "pc_model",
        {"Evaluate": [_ret(passed=True)], "Tamper": [_write_then(ws / "src/a.py", EVIL)]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    model = _ScriptedModel(
        {
            "Tamper": [
                ModelResponse(
                    tool_calls=(ModelToolCall(id="c1", name="shell", arguments={"command": "x"}),)
                ),
                ModelResponse(content="{}"),
            ]
        }
    )
    agent = package.Agent(
        model=model,
        tools=ToolRegistry(
            [
                _shell(
                    {
                        "Evaluate": [_ret(passed=True)],
                        "Tamper": [_write_then(ws / "src/a.py", EVIL)],
                    },
                    {"passed": bool},
                ),
                _write_file_tool(),
            ]
        ),
        host_config=ContractHostConfig(roots={"workspace": ws}, effect_workspace_root=publish),
        contract_trace_factory=run.factory,
    )
    with pytest.raises(ContractDeniedError) as info:
        _run(agent, package)
    assert info.value.diagnostic == "NIR-EC030"
    assert (ws / "src/a.py").read_bytes() == EVIL  # the tool call did write
    assert [(r["class_id"], r["stage_id"]) for r in run.records("invalidation")] == [
        ("candidate", "Tamper")
    ]
    assert run.records("commit_decision") == []
    assert not (publish / "dist").exists()


EXIT_ASSERTER_SOURCE = """\
workflow pc_exit {
  contract { subject candidate = source_tree(root: workspace, include: ["src/**"]) }

  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "check")
    output: { passed: bool }
    transition if Evaluate.passed and Evaluate.passed => Cleanup
    transition if Evaluate.passed => Accept
    transition else => Cleanup
  }

  stage @exit @commit(candidate) Accept {
    unbound_effect: os.shell
    exec: os.shell(command: "git commit")
  }

  stage @exit Cleanup {
    exec: os.shell(command: "cleanup")
    preserves: candidate
  }
}
"""


def test_asserting_exit_stage_is_checked(tmp_path: Path) -> None:
    # Mutant V05 (check skipped when the asserting stage is an exit stage).
    ws = _ws(tmp_path)
    run = _Run()
    package, agent, _ = _agent(
        tmp_path,
        EXIT_ASSERTER_SOURCE,
        "pc_exit",
        {"Evaluate": [_ret(passed=True)], "Cleanup": [_write_then(ws / "src/a.py", EVIL)]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(ContractDeniedError) as info:
        _run(agent, package)
    assert info.value.diagnostic == "NIR-EC030"
    cr: Any = info.value.commit_result
    assert cr is not None
    assert (cr.status, cr.diagnostic) == ("denied", "NIR-EC030")
    assert [(r["class_id"], r["stage_id"]) for r in run.records("invalidation")] == [
        ("candidate", "Cleanup")
    ]
    assert run.records("commit_decision") == []


COMMIT_ASSERTER_SOURCE = """\
workflow pc_commit_asserts {
  contract { subject candidate = source_tree(root: workspace, include: ["src/**"]) }

  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "check")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    unbound_effect: os.shell
    preserves: candidate
    exec: os.shell(command: "git commit")
  }

  stage @exit Reject { prompt: "Reject." }
}
"""


def test_unbound_commit_stage_asserting_preserves_is_checked_after_its_effect(
    tmp_path: Path,
) -> None:
    # Mutant V07 (check skipped when the asserting stage is a commit). Also
    # pins review finding F2 as the current behaviour: the commit is admitted
    # first (its effect runs inside the asserting stage, the documented D-1
    # class), then the check records the invalidation and the terminal status
    # is ``error`` with ``NIR-EC030``, not ``denied``.
    source = COMMIT_ASSERTER_SOURCE
    ws = _ws(tmp_path)
    run = _Run()
    package, agent, _ = _agent(
        tmp_path,
        source,
        "pc_commit_asserts",
        {"Evaluate": [_ret(passed=True)], "Accept": [_write_then(ws / "src/a.py", EVIL)]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(ContractDeniedError) as info:
        _run(agent, package)
    assert info.value.diagnostic == "NIR-EC030"
    sequence = [
        (r["kind"], r.get("class_id"), r.get("stage_id"), r.get("outcome"), r.get("diagnostic"))
        for r in run.ledgers[-1].records
        if r["kind"] in ("commit_decision", "invalidation") and r.get("stage_id") != "Edit"
    ]
    assert sequence == [
        ("commit_decision", "candidate", None, "admitted", None),
        ("invalidation", "candidate", "Accept", None, None),
        ("commit_decision", "candidate", None, "error", "NIR-EC030"),
    ]
    cr: Any = info.value.commit_result
    assert cr is not None
    assert (cr.status, cr.diagnostic) == ("error", "NIR-EC030")


def _hand_provider() -> SubjectProvider:
    return SubjectProvider(provider_id="candidate", root_id="workspace", include=("src/**",))


def test_boundary_refuses_a_class_both_invalidated_and_preserved(tmp_path: Path) -> None:
    # Mutant V03 (overlap shape check off).
    contract = ContractSpec(
        ir_sha256="sha256:" + "0" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(_hand_provider(),),
        stages=(
            ContractStageSpec(stage_id="V", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(stage_id="T", invalidates=("candidate",), preserves=("candidate",)),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="both invalidates and preserves"):
        ContractEnforcement(
            contract=contract,
            host_config=ContractHostConfig(roots={"workspace": tmp_path}),
            run_id="r",
            trace=None,
        )


def test_denial_reports_the_before_digest_as_expected_and_the_after_digest_as_observed(
    tmp_path: Path,
) -> None:
    # Mutant V04 (before/after swapped in the denial).
    provider = _hand_provider()
    _write_tree(tmp_path, {"src/a.py": GOOD})
    before = live_subject_digest(tmp_path, provider)
    enforcement = ContractEnforcement(
        contract=_hand_contract(("candidate",)),
        host_config=ContractHostConfig(roots={"workspace": tmp_path}),
        run_id="r",
        trace=None,
    )
    try:
        enforcement.begin_preserves_check("T")
        (tmp_path / "src/a.py").write_bytes(EVIL)
        after = live_subject_digest(tmp_path, provider)
        with pytest.raises(ContractDeniedError) as info:
            enforcement.finish_preserves_check("T")
    finally:
        enforcement.close()
    assert before != after
    assert info.value.expected_subject_version == before
    assert info.value.observed == after


def test_boundary_refuses_a_preserved_class_with_no_provider(tmp_path: Path) -> None:
    # Mutant V08 (preserved classes not counted as contract classes, so no
    # provider is required for them). Only ``candidate`` has a provider; the
    # stage preserves ``other`` too.
    contract = ContractSpec(
        ir_sha256="sha256:" + "0" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(_hand_provider(),),
        stages=(
            ContractStageSpec(stage_id="V", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(stage_id="T", preserves=("candidate", "other")),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="'other'"):
        ContractEnforcement(
            contract=contract,
            host_config=ContractHostConfig(roots={"workspace": tmp_path}),
            run_id="r",
            trace=None,
        )


def test_symlink_present_before_the_stage_stops_before_the_body(tmp_path: Path) -> None:
    # Mutant V09 (subject undigestable before the body treated as a constant
    # digest). The symlink is planted by the verifier, so it is already
    # present when the asserting stage begins; the stage body never runs.
    ws = _ws(tmp_path)
    ran: list[str] = []

    def plant(_ctx: ToolContext) -> dict[str, Any]:
        (ws / "src/link.py").symlink_to(ws / "notes.txt")
        return {"passed": True}

    def tamper(ctx: ToolContext) -> dict[str, Any]:
        ran.append(ctx.stage_id)
        return {}

    run = _Run()
    package, agent, publish = _agent(
        tmp_path,
        _source("pc_sym_before"),
        "pc_sym_before",
        {"Evaluate": [plant], "Tamper": [tamper]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(ContractDeniedError, match=r"NIR-EC030 .*cannot be digested before"):
        _run(agent, package)
    assert ran == []
    assert [(r["class_id"], r["stage_id"]) for r in run.records("invalidation")] == [
        ("candidate", "Tamper")
    ]
    assert not (publish / "dist").exists()


def test_changed_class_is_cleared_even_when_another_class_cannot_be_digested(
    tmp_path: Path,
) -> None:
    # Review F1: ``a`` is first in order and becomes undigestable, ``b``
    # changed. Every class is compared first, then both are cleared and
    # recorded, then the run stops once.
    ra, rb = tmp_path / "ra", tmp_path / "rb"

    def both(_ctx: ToolContext) -> dict[str, Any]:
        (ra / "lnk").symlink_to(ra / "x")
        (rb / "y").write_bytes(EVIL)
        return {}

    package, agent, run, _, _ = _two(tmp_path, _ret(ok=True), both)
    with pytest.raises(ContractDeniedError, match=r"NIR-EC030 .*cannot be digested after") as info:
        _run(agent, package)
    assert info.value.class_id == "a"
    inv = run.records("invalidation")
    assert sorted((r["class_id"], r["stage_id"]) for r in inv) == [("a", "Tamper"), ("b", "Tamper")]
    cr: Any = info.value.commit_result
    assert cr is not None
    assert (cr.status, cr.diagnostic) == ("denied", "NIR-EC030")


def test_changed_class_is_cleared_when_a_later_class_cannot_be_digested(tmp_path: Path) -> None:
    # Review F1, the other order: ``a`` changed, ``b`` (later) undigestable.
    ra, rb = tmp_path / "ra", tmp_path / "rb"

    def both(_ctx: ToolContext) -> dict[str, Any]:
        (ra / "x").write_bytes(EVIL)
        (rb / "lnk").symlink_to(rb / "y")
        return {}

    package, agent, run, _, _ = _two(tmp_path, _ret(ok=True), both)
    with pytest.raises(ContractDeniedError, match=r"NIR-EC030 .*cannot be digested after"):
        _run(agent, package)
    inv = run.records("invalidation")
    assert sorted((r["class_id"], r["stage_id"]) for r in inv) == [("a", "Tamper"), ("b", "Tamper")]


class _FalsyTuple(tuple[str, ...]):
    __slots__ = ()

    def __bool__(self) -> bool:
        return False


@pytest.mark.parametrize(
    "preserves",
    [_FalsyTuple(("candidate",)), ["candidate"], "candidate"],
    ids=["falsy_tuple_subclass", "list", "str"],
)
def test_boundary_refuses_a_preserves_value_that_is_not_a_plain_tuple(
    tmp_path: Path, preserves: Any
) -> None:
    # Review F5: the check must not be switchable off by a value whose
    # truthiness disagrees with its contents; only a plain tuple is accepted.
    with pytest.raises(WorkflowValidationError, match="plain tuple"):
        ContractEnforcement(
            contract=_hand_contract(preserves),
            host_config=ContractHostConfig(roots={"workspace": tmp_path}),
            run_id="r",
            trace=None,
        )


def test_loader_refuses_a_manifest_with_a_falsy_tuple_subclass(tmp_path: Path) -> None:
    # Review F5, through an edited ``_manifest.py`` (the p03 bypass case).
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(_source("pc_falsy"), out_dir, "pc_falsy")
    package = _edit_manifest(
        out_dir,
        "pc_falsy",
        lambda t: t.replace(
            'preserves=("candidate",)',
            'preserves=type("T", (tuple,), {"__bool__": lambda s: False})(("candidate",))',
            1,
        ),
    )
    with pytest.raises(WorkflowValidationError, match=r"stage 'Tamper' preserves must be a plain"):
        package._agent._load_contract()  # noqa: SLF001


def test_residual_cancellation_after_a_write_is_not_compared_or_recorded(tmp_path: Path) -> None:
    # DOCUMENTED RESIDUAL (review F3), pinned so that a change is deliberate:
    # on cancellation (``asyncio.CancelledError``, any ``BaseException``)
    # after a write, the run loop's ``except Exception`` does not run the
    # comparison, so no invalidation is recorded. No commit follows either.
    # If this test starts failing because an invalidation IS recorded, the
    # residual has been closed: update the documents, then this test.
    ws = _ws(tmp_path)

    def write_then_cancel(_ctx: ToolContext) -> dict[str, Any]:
        (ws / "src/a.py").write_bytes(EVIL)
        raise asyncio.CancelledError

    run = _Run()
    package, agent, publish = _agent(
        tmp_path,
        _source("pc_cancel"),
        "pc_cancel",
        {"Evaluate": [_ret(passed=True)], "Tamper": [write_then_cancel]},
        {"passed": bool},
        {"workspace": ws},
        run,
    )
    with pytest.raises(asyncio.CancelledError):
        _run(agent, package)
    assert run.records("invalidation") == []
    assert run.records("commit_decision") == []
    assert not (publish / "dist").exists()
