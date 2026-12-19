"""Compiler/runtime review 1 fixes at the runtime (fix pass 2).

- G2: ``WorkflowRuntime.run`` drives a commit whose verifier completed with a
  false designated verdict through an ``always`` edge (the static guard is
  bypassed by a hand-built manifest), and admission is the only defence:
  ``NIR-EC027`` before the commit body, under ``snapshot_handle``,
  ``live_admission``, a publishing commit, and a two-class commit.
- O1: the generated contract is bound to the hashed ``workflow.json`` field by
  field (``verify_contract_matches_ir``), and a contract without
  ``obligation_verdicts/v1`` is refused.
- O3/G5: the official ``run_check`` tool maps exit status to a required bool
  verdict, and a compiled workflow whose verifier is ``run_check`` admits (and
  publishes) only when the check passes.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest  # type: ignore[import-untyped]

from nemoir_runtime import (
    CommitResult,
    ContractHostConfig,
    ContractSpec,
    ContractStageSpec,
    ExprSpec,
    GuardSpec,
    StageExecutionSpec,
    StageSpec,
    SubjectProvider,
    Tool,
    ToolContext,
    ToolRegistry,
    TransitionSpec,
    WorkflowManifest,
    WorkflowRuntime,
    WriteSpec,
    verify_contract_matches_ir,
)
from nemoir_runtime.errors import ContractDeniedError, WorkflowValidationError
from nemoir_runtime.official_tools import CheckResult, run_check, write_file
from nemoir_runtime.runtime import RUNTIME_SUPPORTED_FEATURES, PublishSnapshotSpec

from .test_w2_generated_contract import (
    NEMO_BIN,
    _compile_nemo,  # type: ignore[reportPrivateUsage]
    _contract_of,  # type: ignore[reportPrivateUsage]
    _load_package,  # type: ignore[reportPrivateUsage]
    _write_tree,  # type: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from pathlib import Path

IR = "sha256:" + "7" * 64

# ---------------------------------------------------------------------------
# G2: run-loop NIR-EC027 with a bypassed guard
# ---------------------------------------------------------------------------


def _tool_stage(sid: str, field: str, to: str) -> StageSpec:
    return StageSpec(
        id=sid,
        prompt="",
        reads=(),
        writes=(WriteSpec(name=field, type="bool", optional=False),),
        requires=frozenset({"os.shell"}),
        transitions=(
            TransitionSpec(to=to, priority=0, reason="t", guard=GuardSpec(kind="always")),
        ),
        execution=StageExecutionSpec(
            kind="tool",
            capability="os.shell",
            args={"command": ExprSpec(kind="literal", type="string", value=sid)},
        ),
    )


def _manifest(*, two: bool, publish: bool) -> WorkflowManifest:
    stages = [_tool_stage("Evaluate", "passed", "EvaluateB" if two else "Accept")]
    if two:
        stages.append(_tool_stage("EvaluateB", "passed_b", "Accept"))
    stages.append(
        StageSpec(
            id="Accept", prompt="ship", reads=(), writes=(), requires=frozenset(), transitions=()
        )
    )
    caps = {"os.shell", "fs.publish_snapshot"} if publish else {"os.shell"}
    return WorkflowManifest(
        workflow_id="w",
        entry_stage_id="Evaluate",
        exit_stage_ids=frozenset({"Accept"}),
        inputs=(),
        capabilities=frozenset(caps),
        policies=(),
        stages=tuple(stages),
    )


def _contract(binding: str, *, two: bool, publish: bool) -> ContractSpec:
    providers = [SubjectProvider(provider_id="candidate", root_id="workspace", include=("src/**",))]
    stages = [ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed")]
    requires = ["candidate"]
    if two:
        providers.append(
            SubjectProvider(provider_id="docs", root_id="workspace", include=("notes/**",))
        )
        stages.append(
            ContractStageSpec(stage_id="EvaluateB", verifier_for="docs", verdict="passed_b")
        )
        requires.append("docs")
    publication = (
        PublishSnapshotSpec(
            path=ExprSpec(kind="literal", type="path", value="dist/c"), subject="candidate"
        )
        if publish
        else None
    )
    stages.append(
        ContractStageSpec(
            stage_id="Accept",
            commit_requires=tuple(requires),
            commit_binding=binding,  # type: ignore[arg-type]
            publish=publication,
        )
    )
    return ContractSpec(
        ir_sha256=IR,
        required_features=(
            "obligation_freshness/v1",
            "obligation_verdicts/v1",
            "version_bound_subjects/v1",
        ),
        subject_providers=tuple(providers),
        stages=tuple(stages),
    )


def _tools(values: dict[str, bool]) -> ToolRegistry:
    async def a(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        return {"passed": values["passed"]}

    async def b(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        return {"passed_b": values["passed_b"]}

    return ToolRegistry(
        [
            Tool(
                name="a",
                capability="os.shell",
                description="d",
                input_schema={"command": str},
                handler=a,
                output_schema={"passed": bool},
            ),
            Tool(
                name="b",
                capability="os.shell",
                description="d",
                input_schema={"command": str},
                handler=b,
                output_schema={"passed_b": bool},
            ),
        ]
    )


class _RecordingExecutor:
    def __init__(self) -> None:
        self.ran: list[str] = []

    async def execute(self, ctx: Any) -> dict[str, Any]:
        self.ran.append(ctx.stage.id)
        return {}


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    _write_tree(ws, {"src/a.py": b"good\n", "notes/n.txt": b"n\n"})
    return ws


@pytest.mark.parametrize("binding", ["snapshot_handle", "live_admission"])
@pytest.mark.parametrize("publish", [False, True])
def test_run_loop_denies_a_false_verdict_before_the_commit_body(
    tmp_path: Path,
    binding: str,
    publish: bool,  # noqa: FBT001
) -> None:
    ws = _workspace(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    executor = _RecordingExecutor()
    runtime = WorkflowRuntime(
        manifest=_manifest(two=False, publish=publish),
        tools=_tools({"passed": False}),
        stage_executor=executor,
        contract=_contract(binding, two=False, publish=publish),
        host_config=ContractHostConfig(
            roots={"workspace": ws}, effect_workspace_root=out if publish else None
        ),
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({}))
    assert denied.value.diagnostic == "NIR-EC027"
    result = denied.value.commit_result
    assert isinstance(result, CommitResult)
    assert result.status == "denied"
    assert dict(result.classes) == {}
    assert executor.ran == []  # the commit body never ran
    assert not (out / "dist").exists()  # nothing was published


@pytest.mark.parametrize("binding", ["snapshot_handle", "live_admission"])
@pytest.mark.parametrize("publish", [False, True])
def test_run_loop_admits_a_true_verdict_control(
    tmp_path: Path,
    binding: str,
    publish: bool,  # noqa: FBT001
) -> None:
    ws = _workspace(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    runtime = WorkflowRuntime(
        manifest=_manifest(two=False, publish=publish),
        tools=_tools({"passed": True}),
        stage_executor=_RecordingExecutor(),
        contract=_contract(binding, two=False, publish=publish),
        host_config=ContractHostConfig(
            roots={"workspace": ws}, effect_workspace_root=out if publish else None
        ),
    )
    result = asyncio.run(runtime.run({}))
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert set(result.commit_result.classes) == {"candidate"}
    if publish:
        assert (out / "dist" / "c" / "src" / "a.py").read_bytes() == b"good\n"


@pytest.mark.parametrize(("pa", "pb"), [(True, False), (False, True), (False, False)])
def test_run_loop_two_class_commit_with_one_false_verdict_admits_nothing(
    tmp_path: Path,
    pa: bool,  # noqa: FBT001
    pb: bool,  # noqa: FBT001
) -> None:
    ws = _workspace(tmp_path)
    executor = _RecordingExecutor()
    runtime = WorkflowRuntime(
        manifest=_manifest(two=True, publish=False),
        tools=_tools({"passed": pa, "passed_b": pb}),
        stage_executor=executor,
        contract=_contract("snapshot_handle", two=True, publish=False),
        host_config=ContractHostConfig(roots={"workspace": ws}),
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({}))
    assert denied.value.diagnostic == "NIR-EC027"
    result = denied.value.commit_result
    assert isinstance(result, CommitResult)
    assert dict(result.classes) == {}
    assert executor.ran == []


def test_run_loop_two_class_commit_with_both_true_admits_both(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    runtime = WorkflowRuntime(
        manifest=_manifest(two=True, publish=False),
        tools=_tools({"passed": True, "passed_b": True}),
        stage_executor=_RecordingExecutor(),
        contract=_contract("snapshot_handle", two=True, publish=False),
        host_config=ContractHostConfig(roots={"workspace": ws}),
    )
    result = asyncio.run(runtime.run({}))
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert set(result.commit_result.classes) == {"candidate", "docs"}


# ---------------------------------------------------------------------------
# O1: feature and manifest <-> hashed IR binding
# ---------------------------------------------------------------------------


def test_runtime_supports_the_verdict_feature() -> None:
    assert "obligation_verdicts/v1" in RUNTIME_SUPPORTED_FEATURES


def _ir_json(*, edit_invalidates: list[str], verdict: str | None = "passed") -> str:
    evaluate: dict[str, Any] = {
        "id": "Evaluate",
        "invalidates": [],
        "verifier_for": "candidate",
        "commit_requires": [],
        "commit_binding": None,
    }
    if verdict is not None:
        evaluate["verdict"] = verdict
    return json.dumps(
        {
            "required_features": ["obligation_freshness/v1", "obligation_verdicts/v1"],
            "nodes": [
                {
                    "id": "Edit",
                    "invalidates": edit_invalidates,
                    "verifier_for": None,
                    "commit_requires": [],
                    "commit_binding": None,
                },
                evaluate,
                {
                    "id": "Accept",
                    "invalidates": [],
                    "verifier_for": None,
                    "commit_requires": ["candidate"],
                    "commit_binding": None,
                },
            ],
        }
    )


def _freshness_contract() -> ContractSpec:
    return ContractSpec(
        ir_sha256=IR,
        required_features=("obligation_freshness/v1", "obligation_verdicts/v1"),
        stages=(
            ContractStageSpec(stage_id="Edit", invalidates=("candidate",)),
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(stage_id="Accept", commit_requires=("candidate",)),
        ),
    )


def test_contract_matching_the_hashed_ir_is_accepted() -> None:
    verify_contract_matches_ir(_freshness_contract(), _ir_json(edit_invalidates=["candidate"]))


def test_stripped_inferred_invalidation_is_refused() -> None:
    """Reviewer probe H2: removing the inferred ``Edit`` entry is now caught."""
    contract = _freshness_contract()
    stripped = replace(contract, stages=tuple(s for s in contract.stages if s.stage_id != "Edit"))
    with pytest.raises(WorkflowValidationError, match="stage 'Edit'"):
        verify_contract_matches_ir(stripped, _ir_json(edit_invalidates=["candidate"]))


def test_contract_with_a_different_verdict_is_refused() -> None:
    with pytest.raises(WorkflowValidationError, match="stage 'Evaluate'"):
        verify_contract_matches_ir(
            _freshness_contract(), _ir_json(edit_invalidates=["candidate"], verdict="other")
        )


def test_contract_wider_than_the_hashed_ir_is_refused() -> None:
    with pytest.raises(WorkflowValidationError, match="stage 'Edit'"):
        verify_contract_matches_ir(_freshness_contract(), _ir_json(edit_invalidates=[]))


def test_hashed_ir_without_the_verdict_feature_is_refused() -> None:
    old = json.loads(_ir_json(edit_invalidates=["candidate"]))
    old["required_features"] = ["obligation_freshness/v1"]
    contract = replace(_freshness_contract(), required_features=("obligation_freshness/v1",))
    with pytest.raises(WorkflowValidationError, match="NIR-EC011"):
        verify_contract_matches_ir(contract, json.dumps(old))


def test_feature_mismatch_between_contract_and_ir_is_refused() -> None:
    contract = replace(_freshness_contract(), required_features=("obligation_freshness/v1",))
    with pytest.raises(WorkflowValidationError, match="required_features"):
        verify_contract_matches_ir(contract, _ir_json(edit_invalidates=["candidate"]))


# ---------------------------------------------------------------------------
# O3 / G5: the official check tool
# ---------------------------------------------------------------------------


def _ctx(root: Path) -> ToolContext:
    return ToolContext(workflow_id="w", stage_id="Evaluate", inputs={}, verifier_root=root)


@pytest.mark.parametrize(
    ("command", "passed", "code"),
    [("true", True, 0), ("false", False, 1), ("exit 3", False, 3), ("test -f a.txt", True, 0)],
)
def test_run_check_maps_exit_status_to_the_verdict(
    tmp_path: Path,
    command: str,
    passed: bool,  # noqa: FBT001
    code: int,
) -> None:
    (tmp_path / "a.txt").write_text("x")
    result = asyncio.run(run_check.handler(command=command, ctx=_ctx(tmp_path)))
    assert result == CheckResult(passed=passed, exit_code=code, timed_out=False)


def test_run_check_timeout_is_never_a_pass(tmp_path: Path) -> None:
    result = asyncio.run(run_check.handler(command="sleep 5", ctx=_ctx(tmp_path), timeout=0.2))
    assert result == CheckResult(passed=False, exit_code=-1, timed_out=True)


def test_run_check_runs_in_the_verifier_root(tmp_path: Path) -> None:
    (tmp_path / "marker").write_text("x")
    result = asyncio.run(run_check.handler(command="test -f marker", ctx=_ctx(tmp_path)))
    assert result.passed is True


def test_run_check_declares_a_required_bool_verdict() -> None:
    assert run_check.capability == "os.shell"
    assert run_check.output_schema is not None
    assert run_check.output_schema["passed"] is bool
    assert run_check.output_schema["exit_code"] is int


pytestmark_generated = pytest.mark.skipif(  # type: ignore[reportUnknownMemberType]
    not NEMO_BIN.exists(), reason="requires built `nemo` binary"
)

OFFICIAL_CHECK_SOURCE = """\
workflow p_official_check {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["src/**"])
  }

  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    requires: os.shell
    exec: os.shell(command: "grep -q good src/a.py")
    output: { passed: bool exit_code: number }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    exec: fs.publish_snapshot(path: "dist/candidate", subject: candidate)
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""


class _EmptyModel:
    async def complete(self, request: Any) -> Any:
        from nemoir_runtime.models import ModelResponse  # noqa: PLC0415

        del request
        return ModelResponse(content="{}")


@pytestmark_generated
@pytest.mark.parametrize(("content", "status"), [(b"good\n", "admitted"), (b"bad\n", "exited")])
def test_official_check_verifier_reaches_an_admitted_publishing_commit(
    tmp_path: Path, content: bytes, status: str
) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(OFFICIAL_CHECK_SOURCE, out_dir, "p_official_check")
    package = _load_package(out_dir, "p_official_check")
    contract = _contract_of(package)
    evaluate = next(s for s in contract.stages if s.stage_id == "Evaluate")
    assert evaluate.verdict == "passed"
    ws = tmp_path / "ws"
    _write_tree(ws, {"src/a.py": content})
    publish_root = tmp_path / "publish"
    publish_root.mkdir()
    agent = package.Agent(
        model=_EmptyModel(),
        tools=ToolRegistry([run_check, write_file]),
        host_config=ContractHostConfig(roots={"workspace": ws}, effect_workspace_root=publish_root),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))
    assert result.commit_result is not None
    assert result.commit_result.status == status
    published = publish_root / "dist" / "candidate" / "src" / "a.py"
    if status == "admitted":
        assert published.read_bytes() == content
    else:
        assert not published.exists()
