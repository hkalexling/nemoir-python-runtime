"""Revision Change A/B at the runtime admission boundary.

Change A: admission requires the current evidence record's designated verdict
to be literally ``True`` (``NIR-EC027``). A completed verifier with a false
verdict, a non-boolean truthy value, and a hand-built contract that omits the
verdict designation are all refused before the commit body runs.

Change B: the generated contract carries capability-inferred invalidations,
so a stage that holds ``fs.write``/``os.shell`` and declares no
``invalidates:`` still moves the class to ``dirty`` at run time.

The generated-path cases compile real ``.nemo`` sources with the checked-in
compiler binary (skipped, like the rest of the generated suite, when
``compiler/target/debug/nemo`` is absent).
"""

from __future__ import annotations

import asyncio
import subprocess
from typing import TYPE_CHECKING, Any

import pytest  # type: ignore[import-untyped]

from nemoir_runtime import (
    ContractEnforcement,
    ContractHostConfig,
    ContractSpec,
    ContractStageSpec,
    StageExecutionSpec,
    StageSpec,
    SubjectProvider,
    ToolContext,
    ToolRegistry,
    TransitionSpec,
    WorkflowManifest,
    WorkflowRuntime,
    WriteSpec,
)
from nemoir_runtime.contract_trace import KIND_COMMIT_DECISION, ContractTrace
from nemoir_runtime.errors import ContractDeniedError, WorkflowValidationError
from nemoir_runtime.official_tools import write_file

from .test_w2_generated_contract import (
    NEMO_BIN,
    TREE_A,
    _contract_of,  # type: ignore[reportPrivateUsage]
    _load_package,  # type: ignore[reportPrivateUsage]
    _manifest_of,  # type: ignore[reportPrivateUsage]
    _shell_tool,  # type: ignore[reportPrivateUsage]
    _write_tree,  # type: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from pathlib import Path

IR = "sha256:" + "7" * 64


def _freshness_contract(*, verdict: str | None = "passed") -> ContractSpec:
    return ContractSpec(
        ir_sha256=IR,
        required_features=("obligation_freshness/v1",),
        stages=(
            ContractStageSpec(stage_id="Apply", invalidates=("candidate",)),
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict=verdict),
            ContractStageSpec(stage_id="Accept", commit_requires=("candidate",)),
        ),
    )


def _versioned_contract() -> ContractSpec:
    return ContractSpec(
        ir_sha256=IR,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",)),
        ),
        stages=(
            ContractStageSpec(stage_id="Apply", invalidates=("candidate",)),
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding="snapshot_handle",
            ),
        ),
    )


def _complete(enforcement: ContractEnforcement, value: object) -> None:
    session = enforcement.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    try:
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=session,
            outputs={"passed": value},
            declared_outputs=("passed",),
        )
    finally:
        if session is not None:
            session.close()


# ---------------------------------------------------------------------------
# Direct admission boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [False, None, 1, "true", "True", 0])
def test_freshness_only_admission_refuses_a_non_true_verdict(value: object) -> None:
    """Reviewer counterexample 3: the verifier completed, but did not pass."""
    ledger = ContractTrace(run_id="run-v", ir_sha256=IR)
    enforcement = ContractEnforcement(
        contract=_freshness_contract(), host_config=None, run_id="run-v", trace=ledger
    )
    _complete(enforcement, value)
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(commit_stage="Accept", predecessor="Evaluate", binding=None)
    assert denied.value.diagnostic == "NIR-EC027"
    assert "not true" in str(denied.value)
    decisions = [r for r in ledger.records if r["kind"] == KIND_COMMIT_DECISION]
    assert [(d["outcome"], d["diagnostic"]) for d in decisions] == [("denied", "NIR-EC027")]
    assert dict(enforcement.result(status="admitted").classes) == {}


def test_freshness_only_admission_accepts_a_literal_true_verdict() -> None:
    enforcement = ContractEnforcement(
        contract=_freshness_contract(), host_config=None, run_id="run-ok", trace=None
    )
    _complete(enforcement, True)  # noqa: FBT003 - the verdict value under test
    admitted = enforcement.admit_batch(commit_stage="Accept", predecessor="Evaluate", binding=None)
    assert set(admitted) == {"candidate"}


def test_reverification_with_a_failing_verdict_replaces_a_passing_one() -> None:
    """The *current* evidence decides: an earlier pass does not carry over."""
    enforcement = ContractEnforcement(
        contract=_freshness_contract(), host_config=None, run_id="run-re", trace=None
    )
    _complete(enforcement, True)  # noqa: FBT003
    enforcement.invalidate(["candidate"], stage_id="Apply")
    _complete(enforcement, False)  # noqa: FBT003
    with pytest.raises(ContractDeniedError, match=r"not true"):
        enforcement.admit_batch(commit_stage="Accept", predecessor="Evaluate", binding=None)


def test_version_bound_admission_reads_the_snapshot_bound_evidence(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    _write_tree(root, TREE_A)
    enforcement = ContractEnforcement(
        contract=_versioned_contract(),
        host_config=ContractHostConfig(roots={"workspace": root}),
        run_id="run-vb",
        trace=None,
    )
    _complete(enforcement, False)  # noqa: FBT003
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Accept", predecessor="Evaluate", binding="snapshot_handle"
        )
    assert denied.value.diagnostic == "NIR-EC027"
    enforcement.close()

    passing = ContractEnforcement(
        contract=_versioned_contract(),
        host_config=ContractHostConfig(roots={"workspace": root}),
        run_id="run-vb2",
        trace=None,
    )
    _complete(passing, True)  # noqa: FBT003
    admitted = passing.admit_batch(
        commit_stage="Accept", predecessor="Evaluate", binding="snapshot_handle"
    )
    assert admitted["candidate"].subject_version is not None
    passing.close()


def test_hand_built_committed_verifier_without_a_verdict_is_refused() -> None:
    with pytest.raises(WorkflowValidationError, match="NIR-EC024"):
        ContractEnforcement(
            contract=_freshness_contract(verdict=None),
            host_config=None,
            run_id="run-none",
            trace=None,
        )


def test_verdict_on_a_non_verifier_is_refused() -> None:
    contract = ContractSpec(
        ir_sha256=IR,
        required_features=("obligation_freshness/v1",),
        stages=(
            ContractStageSpec(stage_id="Apply", verdict="passed"),
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(stage_id="Accept", commit_requires=("candidate",)),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="verifies no class"):
        ContractEnforcement(contract=contract, host_config=None, run_id="r", trace=None)


def _manifest(verdict_type: str, *, optional: bool = False) -> WorkflowManifest:
    def stage(
        sid: str, *, writes: tuple[WriteSpec, ...] = (), to: str | None = None, tool: bool = False
    ) -> StageSpec:
        return StageSpec(
            id=sid,
            prompt="",
            reads=(),
            writes=writes,
            requires=frozenset({"os.shell"}) if tool else frozenset(),
            transitions=(
                (TransitionSpec(to=to, priority=0, reason="t", guard=_always()),) if to else ()
            ),
            execution=(
                StageExecutionSpec(kind="tool", capability="os.shell", args={})
                if tool
                else StageExecutionSpec()
            ),
        )

    return WorkflowManifest(
        workflow_id="w",
        entry_stage_id="Apply",
        exit_stage_ids=frozenset({"Accept"}),
        inputs=(),
        capabilities=frozenset({"os.shell"}),
        policies=(),
        stages=(
            stage("Apply", to="Evaluate"),
            stage(
                "Evaluate",
                writes=(WriteSpec(name="passed", type=verdict_type, optional=optional),),
                to="Accept",
                tool=True,
            ),
            stage("Accept"),
        ),
    )


def _always() -> Any:
    from nemoir_runtime import GuardSpec  # noqa: PLC0415

    return GuardSpec(kind="always")


@pytest.mark.parametrize(("ty", "optional"), [("string", False), ("bool", True)])
def test_runtime_refuses_a_verdict_that_is_not_a_required_bool_write(
    ty: str,
    optional: bool,  # noqa: FBT001
) -> None:
    with pytest.raises(WorkflowValidationError, match="not a required bool output"):
        WorkflowRuntime(
            manifest=_manifest(ty, optional=optional),
            tools=ToolRegistry([_shell_tool(_never)]),
            stage_executor=_NoExec(),
            contract=_freshness_contract(),
        )


_NOT_REACHED = "not reached"


async def _never(*, command: str, ctx: ToolContext) -> dict[str, Any]:
    raise AssertionError(_NOT_REACHED)


class _NoExec:
    async def execute(self, ctx: Any) -> dict[str, Any]:  # noqa: ARG002
        raise AssertionError(_NOT_REACHED)


# ---------------------------------------------------------------------------
# Generated path (compiled with the checked-in compiler)
# ---------------------------------------------------------------------------

pytestmark_generated = pytest.mark.skipif(  # type: ignore[reportUnknownMemberType]
    not NEMO_BIN.exists(), reason="requires built `nemo` binary"
)

# A static guard that requires the verdict (accepted by the compiler); the
# runtime check is then exercised by a tool that *lies* about routing: it is
# the generated runtime, not the guard, that must refuse a false verdict if
# the guard is bypassed. To reach admission with a false verdict despite a
# correct guard we use a direct boundary call on the generated contract.
GENERATED_SOURCE = """\
workflow rev_runtime {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./run-tests")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    prompt: "Accept."
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""


def _compile(tmp_path: Path, source: str, name: str) -> Any:
    src = tmp_path / f"{name}.nemo"
    src.write_text(source, encoding="utf-8")
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    subprocess.run(  # noqa: S603 - controlled test binary
        [str(NEMO_BIN), "compile", str(src), "--target", "python", "-o", str(out_dir)],
        check=True,
        capture_output=True,
    )
    return _load_package(out_dir, name)


@pytestmark_generated
def test_generated_contract_carries_inferred_invalidation_and_verdict(tmp_path: Path) -> None:
    package = _compile(tmp_path, GENERATED_SOURCE, "rev_runtime")
    contract = _contract_of(package)
    stages = {stage.stage_id: stage for stage in contract.stages}
    # Change B: `Edit` declared no `invalidates:`, but holds `fs.write`.
    assert stages["Edit"].invalidates == ("candidate",)
    # Change A: the unique required bool output is the designated verdict.
    assert stages["Evaluate"].verdict == "passed"


@pytestmark_generated
def test_generated_run_with_failing_verdict_never_commits(tmp_path: Path) -> None:
    package = _compile(tmp_path, GENERATED_SOURCE, "rev_runtime")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    stages: list[str] = []

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        return {"passed": False}

    class _Exec:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            stages.append(ctx.stage.id)
            return {}

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn), write_file]),
        stage_executor=_Exec(),
        contract=_contract_of(package),
        host_config=ContractHostConfig(roots={"workspace": tree}),
    )
    result = asyncio.run(runtime.run({"task": "t"}))
    assert result.commit_result is not None
    assert result.commit_result.status == "exited"
    assert stages == ["Edit", "Reject"]


@pytestmark_generated
def test_generated_boundary_refuses_false_verdict_even_if_routed(tmp_path: Path) -> None:
    """Defense in depth: admission refuses even if a guard were bypassed."""
    package = _compile(tmp_path, GENERATED_SOURCE, "rev_runtime")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    enforcement = ContractEnforcement(
        contract=_contract_of(package),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        run_id="run-gen",
        trace=None,
    )
    _complete(enforcement, False)  # noqa: FBT003
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Accept", predecessor="Evaluate", binding="snapshot_handle"
        )
    assert denied.value.diagnostic == "NIR-EC027"
    enforcement.close()


@pytestmark_generated
def test_generated_inferred_invalidation_makes_the_class_dirty(tmp_path: Path) -> None:
    package = _compile(tmp_path, GENERATED_SOURCE, "rev_runtime")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    enforcement = ContractEnforcement(
        contract=_contract_of(package),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        run_id="run-dirty",
        trace=None,
    )
    _complete(enforcement, True)  # noqa: FBT003
    edit = next(s for s in _contract_of(package).stages if s.stage_id == "Edit")
    enforcement.invalidate(edit.invalidates, stage_id="Edit")
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Accept", predecessor="Edit", binding="snapshot_handle"
        )
    assert denied.value.diagnostic == "NIR-EC014"
    enforcement.close()
