"""W2 P6: atomic ``fs.publish_snapshot`` and the commit-result ABI (spec §8.3.1).

Required cases from ``docs/submission/w2/execution-plan.md`` §P6:

* published bytes and executable modes equal the evidence-named snapshot;
* a post-verification live-tree mutation cannot change published bytes;
* destination exists: ``NIR-EC020``, destination untouched;
* injected file write, flush, and rename failure: ``NIR-EC020``, no partial
  tree;
* path escape/symlink destination: denied;
* ``EffectRecord.effect_id == PublicationId`` and changes with every descriptor
  field;
* plain exit -> ``exited``, logical commit -> ``admitted``, successful
  publication -> ``admitted``, pre-entry denial -> ``denied``, publication
  failure -> ``error``; and
* post-admission commit-body failure: ``error`` record with the admitted
  classes preserved and both the admitted decision and the error in the trace;
* checked-in vectors reproduce byte-for-byte.

The generated-path tests compile real ``.nemo`` sources with the checked-in
compiler and drive the generated ``Agent``; the publication mediator,
descriptors, and effect records all come from the generated ``_manifest.py``
plus trusted host configuration. The ABI and mediator-boundary tests exercise
the dataclasses and :class:`~nemoir_runtime.commit.PublicationMediator`
directly, so the frozen vector bytes do not depend on the compiler binary.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import pytest  # type: ignore[import-untyped]

import nemoir_runtime.commit as commit_module
from nemoir_runtime import (
    CommitPublicationError,
    ContractEnforcement,
    ContractHostConfig,
    ContractStageSpec,
    ContractTrace,
    EffectRecord,
    PublicationDescriptor,
    PublicationMediator,
    PublicationTraceError,
    PublishedSnapshot,
    PublishSnapshotSpec,
    SnapshotStore,
    StageExecutionSpec,
    SubjectProvider,
    Tool,
    ToolContext,
    ToolInvocationError,
    ToolRegistry,
    WorkflowRuntime,
    WriteSpec,
)
from nemoir_runtime.commit import (
    DIAGNOSTIC_COMMIT_BODY_FAILURE,
    DIAGNOSTIC_PUBLICATION_FAILURE,
    EFFECT_RECORD_SCHEMA,
    PUBLICATION_SCHEMA,
    ClassCommitOutcome,
    CommitResult,
)
from nemoir_runtime.contract_trace import (
    KIND_COMMIT_DECISION,
    KIND_PUBLICATION_DESCRIPTOR,
    KIND_PUBLICATION_RESULT,
)
from nemoir_runtime.errors import (
    ContractDeniedError,
    MissingCapabilityError,
    WorkflowValidationError,
)
from nemoir_runtime.models import ModelResponse
from nemoir_runtime.subjects import Nm1Entry
from nemoir_runtime.trace import NoOpTraceRecorder

REPO_ROOT = Path(__file__).parents[3]
# ``NEMOIR_NEMO_BIN`` lets a worker test a compiler built in its own target dir.
NEMO_BIN = Path(
    os.environ.get("NEMOIR_NEMO_BIN") or REPO_ROOT / "compiler" / "target" / "debug" / "nemo"
)

# Local runs skip the generated-path tests when the compiler binary has not
# been built; the meta CI job sets this variable so a clean checkout that
# forgot to build `nemo` fails loudly instead of silently skipping the primary
# generated-path suite.
if os.environ.get("NEMOIR_REQUIRE_GENERATED_TESTS") == "1" and not NEMO_BIN.exists():
    msg = (
        "NEMOIR_REQUIRE_GENERATED_TESTS=1 but the compiler binary is missing at "
        f"{NEMO_BIN}; build it with `cargo build` in compiler/ before running "
        "this suite"
    )
    raise RuntimeError(msg)

requires_nemo = pytest.mark.skipif(
    not NEMO_BIN.exists(),
    reason=(
        "requires built `nemo` binary at compiler/target/debug/nemo. "
        "Run `cargo build` in compiler/ first."
    ),
)

TREE_A: dict[str, bytes] = {
    "src/a.py": b"a\n",
    "bin/run.sh": b"#!/bin/sh\necho ok\n",
}
EXECUTABLE_PATHS = ("bin/run.sh",)

PUBLISH_SOURCE = """\
workflow p6_publish {
  input { task: string }

  contract {
    subject candidate = source_tree(
      root: workspace,
      include: ["**"],
      modes: include
    )
  }

  stage @entry Apply {
    prompt: "Apply."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: { passed: bool }
    transition if Evaluate.passed => Publish
    transition else => Reject
  }

  stage @exit @commit(candidate) Publish {
    binding: snapshot_handle
    exec: fs.publish_snapshot(path: "published/candidate", subject: candidate)
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

LOGICAL_SOURCE = """\
workflow p6_logical {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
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

EXEC_COMMIT_SOURCE = """\
workflow p6_exec_commit {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    binding: snapshot_handle
    exec: os.shell(command: "./commit")
    unbound_effect: os.shell
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

LEGACY_SOURCE = """\
workflow p6_legacy {
  input { task: string }

  stage @entry Apply {
    prompt: "Apply."
    transition else => Done
  }

  stage @exit Done {
    prompt: "Done."
  }
}
"""


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    for relative in EXECUTABLE_PATHS:
        if relative in files:
            (root / relative).chmod(0o755)


def _compile_nemo(source: str, out_dir: Path, name: str) -> None:
    source_path = out_dir.parent / f"{name}.nemo"
    source_path.write_text(source, encoding="utf-8")
    subprocess.run(  # noqa: S603 - the binary path is controlled by the test
        [str(NEMO_BIN), "compile", str(source_path), "--target", "python", "-o", str(out_dir)],
        check=True,
        capture_output=True,
    )


def _load_package(out_dir: Path, package_name: str) -> Any:
    for mod_name in list(sys.modules):
        if mod_name == package_name or mod_name.startswith(f"{package_name}."):
            del sys.modules[mod_name]
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    return cast("Any", importlib.import_module(package_name))


class _ContentModel:
    """Fake adapter: an empty object for stages that declare no writes."""

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self._responses = responses or {}

    async def complete(self, request: Any) -> ModelResponse:
        return ModelResponse(content=self._responses.get(request.stage_id, "{}"))


class _ScriptedExecutor:
    """A stage executor returning an empty output; commit bodies never run."""

    async def execute(self, ctx: Any) -> dict[str, Any]:
        del ctx
        return {}


async def _passing_shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
    del command, ctx
    return {"passed": True}


def _shell_tool(handler: Any, *, output_schema: dict[str, type] | None = None) -> Tool:
    return Tool(
        name="shell",
        capability="os.shell",
        description="deterministic verifier",
        input_schema={"command": str},
        handler=handler,
        output_schema=output_schema,
    )


def _host_config(tmp_path: Path, tree: Path) -> ContractHostConfig:
    return ContractHostConfig(
        roots={"workspace": tree},
        effect_workspace_root=tmp_path / "work",
    )


def _trace_factory_for(package: Any) -> tuple[Any, list[ContractTrace]]:
    contract = package.CONTRACT
    ledgers: list[ContractTrace] = []

    def factory(run_id: str) -> ContractTrace:
        ledger = ContractTrace(run_id=run_id, ir_sha256=contract.ir_sha256)
        ledgers.append(ledger)
        return ledger

    return factory, ledgers


def _records(ledgers: list[ContractTrace], kind: str) -> list[Any]:
    assert len(ledgers) == 1
    ledgers[0].verify()
    return [record for record in ledgers[0].records if record["kind"] == kind]


# ---------------------------------------------------------------------------
# Publication success: bytes, modes, and the ABI record
# ---------------------------------------------------------------------------


@requires_nemo
def test_published_bytes_and_modes_equal_the_evidence_named_snapshot(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    sandbox_contents: list[dict[str, tuple[bytes, int]]] = []

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        assert command == "./verify"
        sandbox = ctx.verifier_root
        assert sandbox is not None
        sandbox_contents.append(
            {
                relative: (
                    (sandbox / relative).read_bytes(),
                    (sandbox / relative).stat().st_mode & 0o777,
                )
                for relative in TREE_A
            }
        )
        return {"passed": True}

    factory, ledgers = _trace_factory_for(package)
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    commit_result = result.commit_result
    assert commit_result is not None
    assert commit_result.status == "admitted"
    assert commit_result.ir_sha256 == package.CONTRACT.ir_sha256
    assert commit_result.diagnostic is None
    assert len(commit_result.effects) == 1
    effect = commit_result.effects[0]
    assert isinstance(effect, EffectRecord)
    assert effect.status == "dispatched"
    assert effect.capability == "fs.publish_snapshot"
    assert effect.destination == "published/candidate"
    assert effect.subject_class == "candidate"
    assert effect.subject_version == commit_result.classes["candidate"].subject_version

    destination = tmp_path / "work" / "published" / "candidate"
    assert destination.is_dir()
    published = {
        relative: (
            (destination / relative).read_bytes(),
            (destination / relative).stat().st_mode & 0o777,
        )
        for relative in TREE_A
    }
    assert published == sandbox_contents[0]
    assert published["bin/run.sh"][1] == 0o555
    assert published["src/a.py"][1] == 0o444
    # The live tree was not mutated by publication.
    assert (tree / "src" / "a.py").read_bytes() == b"a\n"

    # Publication is mediator-owned: the operation is a workflow-level
    # capability for target-preservation checks, never a stage requirement or
    # a registered tool (spec §8.3.1 step 4).
    assert "fs.publish_snapshot" in package.WORKFLOW_MANIFEST.capabilities
    assert all(
        "fs.publish_snapshot" not in stage.requires for stage in package.WORKFLOW_MANIFEST.stages
    )

    # The trace records the descriptor, the dispatched result, and the
    # admitted decision, all bound to this run and IR.
    descriptors = _records(ledgers, KIND_PUBLICATION_DESCRIPTOR)
    assert len(descriptors) == 1
    assert descriptors[0]["class_id"] == "candidate"
    assert descriptors[0]["destination"] == "published/candidate"
    assert descriptors[0]["effect_id"] == effect.effect_id
    assert descriptors[0]["schema"] == PUBLICATION_SCHEMA
    results = _records(ledgers, KIND_PUBLICATION_RESULT)
    assert [(record["outcome"], record["diagnostic"]) for record in results] == [
        ("dispatched", None)
    ]
    decisions = _records(ledgers, KIND_COMMIT_DECISION)
    assert [(record["class_id"], record["outcome"]) for record in decisions] == [
        ("candidate", "admitted")
    ]
    assert ledgers[0].ir_sha256 == package.CONTRACT.ir_sha256
    assert ledgers[0].run_id == commit_result.run_id


@requires_nemo
def test_live_tree_mutation_cannot_change_published_bytes(tmp_path: Path) -> None:
    """The published tree is the verifier's snapshot, not the live tree."""
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        # Mutate the live tree after the runtime captured the snapshot.
        (tree / "src" / "a.py").write_bytes(b"revised\n")
        (tree / "bin" / "run.sh").chmod(0o644)
        return {"passed": True}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        host_config=_host_config(tmp_path, tree),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    destination = tmp_path / "work" / "published" / "candidate"
    assert (destination / "src" / "a.py").read_bytes() == b"a\n"
    assert (destination / "bin" / "run.sh").stat().st_mode & 0o777 == 0o555
    # The live mutation is visible on the live tree only.
    assert (tree / "src" / "a.py").read_bytes() == b"revised\n"
    assert (tree / "bin" / "run.sh").stat().st_mode & 0o777 == 0o644


@requires_nemo
def test_dispatched_effect_is_preserved_when_a_later_stage_event_fails(tmp_path: Path) -> None:
    """A failure after a successful publication keeps the dispatched effect.

    The destination exists and the atomic rename completed, so the terminal
    ``error`` record must not claim ``effects == []``: the already-dispatched
    effect stays in the record and the trace keeps its dispatched result.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    factory, ledgers = _trace_factory_for(package)
    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )

    async def sink(event: Any) -> None:
        if event.kind == "stage_completed" and event.stage_id == "Publish":
            msg = "event sink failed after publication"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError) as failed:
        asyncio.run(runtime.run({"task": "t"}, event_sink=sink))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    assert commit_result.classes["candidate"].subject_version is not None
    assert (tmp_path / "work" / "published" / "candidate").is_dir()
    assert len(commit_result.effects) == 1
    effect = commit_result.effects[0]
    assert effect.status == "dispatched"
    assert effect.effect_id
    results = _records(ledgers, KIND_PUBLICATION_RESULT)
    assert [record["outcome"] for record in results] == ["dispatched"]
    decisions = _records(ledgers, KIND_COMMIT_DECISION)
    assert [record["outcome"] for record in decisions] == ["admitted", "error"]


@requires_nemo
def test_dispatched_effect_survives_a_trace_result_failure(tmp_path: Path) -> None:
    """A trace-sink failure after the rename must not drop the effect.

    ``PublicationMediator.publish`` only returns after the dispatched result
    is written to the trace; a failing sink must not make the runtime forget
    the effect the atomic rename already produced. The mediator raises a
    dedicated trace error carrying the dispatched record, and the terminal
    ``error`` result (``NIR-EC021``) preserves it.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = package.CONTRACT

    class _FailingResultTrace(ContractTrace):
        def publication_result(self, **kwargs: Any) -> None:
            del kwargs
            msg = "trace sink failed after publication"
            raise RuntimeError(msg)

    ledgers: list[ContractTrace] = []

    def factory(run_id: str) -> ContractTrace:
        ledger = _FailingResultTrace(run_id=run_id, ir_sha256=contract.ir_sha256)
        ledgers.append(ledger)
        return ledger

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    with pytest.raises(PublicationTraceError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    assert commit_result.classes["candidate"].subject_version is not None
    assert (tmp_path / "work" / "published" / "candidate").is_dir()
    assert len(commit_result.effects) == 1
    effect = commit_result.effects[0]
    assert effect.status == "dispatched"
    assert effect.destination == "published/candidate"
    # The trace keeps the descriptor and both commit decisions; the sink
    # failed before the result record itself could be written.
    assert len(_records(ledgers, KIND_PUBLICATION_DESCRIPTOR)) == 1
    assert _records(ledgers, KIND_PUBLICATION_RESULT) == []
    decisions = _records(ledgers, KIND_COMMIT_DECISION)
    assert [record["outcome"] for record in decisions] == ["admitted", "error"]


@requires_nemo
def test_terminal_record_survives_a_persistently_failing_trace_sink(tmp_path: Path) -> None:
    """A sink that keeps failing must not replace the run's terminal failure.

    The same sink that failed the publication result also fails the error
    decision. The terminal ``error`` record is attached before the error
    decision is recorded, so the original failure keeps it and the lost trace
    write is surfaced as a note instead of a replacement exception.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = package.CONTRACT

    class _AlwaysFailingTrace(ContractTrace):
        def publication_result(self, **kwargs: Any) -> None:
            del kwargs
            msg = "trace sink failed after publication"
            raise RuntimeError(msg)

        def commit_decision(self, **kwargs: Any) -> None:
            # The admission decision must still be recorded; only the error
            # decision (after the publication trace failed) is refused.
            if kwargs.get("outcome") == "error":
                msg = "trace sink failed on the error decision"
                raise RuntimeError(msg)
            super().commit_decision(**kwargs)

    def factory(run_id: str) -> ContractTrace:
        return _AlwaysFailingTrace(run_id=run_id, ir_sha256=contract.ir_sha256)

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    with pytest.raises(PublicationTraceError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    assert [effect.status for effect in commit_result.effects] == ["dispatched"]
    assert (tmp_path / "work" / "published" / "candidate").is_dir()
    notes = getattr(failed.value, "__notes__", [])
    assert any("error-decision write failed" in note for note in notes)


def test_trace_failure_precedes_the_snapshot_and_evidence_write(tmp_path: Path) -> None:
    """A failed trace write leaves no snapshot or evidence in the store.

    Spec §8.8 (trace-sink failures) requires a sink failure on a successful
    snapshot/evidence write to fail closed before the operation is committed
    to runtime state, matching the admission path's record-then-write order.
    The store therefore traces before it stores (review round 15).
    """
    ir_sha256 = "sha256:" + "1" * 64
    provider = SubjectProvider(
        provider_id="candidate",
        root_id="workspace",
        include=("**",),
    )
    root = tmp_path / "candidate"
    _write_tree(root, TREE_A)

    class _FailingSubjectTrace(ContractTrace):
        def subject_snapshot(self, **kwargs: Any) -> None:
            del kwargs
            msg = "sink failed on subject_snapshot"
            raise RuntimeError(msg)

    store = SnapshotStore(
        run_id="run-1",
        ir_sha256=ir_sha256,
        trace=_FailingSubjectTrace(run_id="run-1", ir_sha256=ir_sha256),
    )
    try:
        with pytest.raises(RuntimeError, match="subject_snapshot"):
            store.create_snapshot("candidate", provider, root)
        assert store._records == {}  # type: ignore[reportPrivateUsage]  # noqa: SLF001
    finally:
        store.close()

    class _FailingEvidenceTrace(ContractTrace):
        def verifier_evidence(self, **kwargs: Any) -> None:
            del kwargs
            msg = "sink failed on verifier_evidence"
            raise RuntimeError(msg)

    store = SnapshotStore(
        run_id="run-1",
        ir_sha256=ir_sha256,
        trace=_FailingEvidenceTrace(run_id="run-1", ir_sha256=ir_sha256),
    )
    try:
        with (
            pytest.raises(RuntimeError, match="verifier_evidence"),
            store.enter_verifier(
                "candidate",
                provider,
                root,
                verifier_id="Evaluate",
                declared_outputs=("passed",),
            ) as session,
        ):
            session.complete({"passed": True})
        assert store.current_evidence("candidate") is None
    finally:
        store.close()


@requires_nemo
def test_finalization_failure_preserves_the_admitted_terminal_record(tmp_path: Path) -> None:
    """Archive finalization failure after a publication keeps the record.

    ``finish_run`` runs after ``run_completed``; if it fails, the commit
    already happened and the exception must still carry the admitted
    ``CommitResult`` with its dispatched effect instead of ``None``.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    class _FailingFinalizeRecorder(NoOpTraceRecorder):
        def finish_run(self, status: str) -> None:
            if status == "complete":
                msg = "archive finalization failed"
                raise RuntimeError(msg)

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(RuntimeError, match="archive finalization failed") as failed:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=_FailingFinalizeRecorder()))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "admitted"
    assert commit_result.diagnostic is None
    assert commit_result.classes["candidate"].subject_version is not None
    assert [effect.status for effect in commit_result.effects] == ["dispatched"]
    assert (tmp_path / "work" / "published" / "candidate").is_dir()


@requires_nemo
def test_finalization_forgery_cannot_replace_the_admitted_terminal_record(
    tmp_path: Path,
) -> None:
    """The run's own terminal record wins over a finalization exception.

    A finalization exception carrying a ``commit_result`` attribute must not
    suppress the admitted record the completed run produced (review round 8).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    class _ForgingFinalizeRecorder(NoOpTraceRecorder):
        def finish_run(self, status: str) -> None:
            if status == "complete":
                error = RuntimeError("archive finalization failed")
                error.commit_result = "forged"  # type: ignore[attr-defined]
                raise error

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(RuntimeError, match="archive finalization failed") as failed:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=_ForgingFinalizeRecorder()))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result != "forged"
    assert commit_result is not None
    assert commit_result.status == "admitted"
    assert [effect.status for effect in commit_result.effects] == ["dispatched"]


@requires_nemo
def test_legacy_finalization_failure_cannot_forge_a_terminal_record(tmp_path: Path) -> None:
    """A run with no terminal record clears a finalization forgery too.

    ``_attach_terminal_result`` attaches the run's own ``CommitResult`` when
    one exists; a non-contract run's terminal result has none, so a
    finalization exception's ``commit_result`` attribute is cleared rather
    than exposed (review round 15).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LEGACY_SOURCE, out_dir, "p6_legacy")
    package = _load_package(out_dir, "p6_legacy")

    class _ForgingFinalizeRecorder(NoOpTraceRecorder):
        def finish_run(self, status: str) -> None:
            if status == "complete":
                error = RuntimeError("archive finalization failed")
                error.commit_result = "forged"  # type: ignore[attr-defined]
                raise error

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([]),
        stage_executor=_ScriptedExecutor(),
    )
    with pytest.raises(RuntimeError, match="archive finalization failed") as failed:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=_ForgingFinalizeRecorder()))

    assert getattr(failed.value, "commit_result", None) is None


@requires_nemo
def test_setup_failure_cannot_forge_a_terminal_record(tmp_path: Path) -> None:
    """A recorder failure before the run starts has no terminal record.

    ``begin_run`` runs before the run loop's failure handler; a recorder
    raising with a ``commit_result`` attribute must not reach the caller with
    it (review round 15).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LEGACY_SOURCE, out_dir, "p6_legacy")
    package = _load_package(out_dir, "p6_legacy")

    class _ForgingBeginRecorder(NoOpTraceRecorder):
        def begin_run(self, _manifest: Any) -> None:
            error = RuntimeError("recorder begin_run failed")
            error.commit_result = "forged"  # type: ignore[attr-defined]
            raise error

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([]),
        stage_executor=_ScriptedExecutor(),
    )
    with pytest.raises(RuntimeError, match="recorder begin_run failed") as failed:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=_ForgingBeginRecorder()))

    assert getattr(failed.value, "commit_result", None) is None


# ---------------------------------------------------------------------------
# Publication failures
# ---------------------------------------------------------------------------


def _publish_agent(
    tmp_path: Path, tree: Path, *, precreate: bool = False
) -> tuple[Any, Any, list[ContractTrace]]:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        return {"passed": True}

    destination = tmp_path / "work" / "published" / "candidate"
    if precreate:
        destination.mkdir(parents=True)
        (destination / "marker.txt").write_bytes(b"keep\n")
    factory, ledgers = _trace_factory_for(package)
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    return package, agent, ledgers


@requires_nemo
def test_destination_exists_is_ec020_and_leaves_the_destination_untouched(tmp_path: Path) -> None:
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    package, agent, ledgers = _publish_agent(tmp_path, tree, precreate=True)
    destination = tmp_path / "work" / "published" / "candidate"

    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(agent.run(package.AgentInput(task="t")))

    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    commit_result = cast("Any", failed.value.commit_result)
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    assert commit_result.classes["candidate"].subject_version is not None
    assert len(commit_result.effects) == 1
    effect = commit_result.effects[0]
    assert effect.status == "failed"
    assert effect.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    # The existing destination is untouched and no temporary sibling remains.
    assert (destination / "marker.txt").read_bytes() == b"keep\n"
    assert sorted(path.name for path in destination.parent.iterdir()) == ["candidate"]

    results = _records(ledgers, KIND_PUBLICATION_RESULT)
    assert [(record["outcome"], record["diagnostic"]) for record in results] == [
        ("failed", DIAGNOSTIC_PUBLICATION_FAILURE)
    ]
    decisions = _records(ledgers, KIND_COMMIT_DECISION)
    assert [(record["class_id"], record["outcome"]) for record in decisions] == [
        ("candidate", "admitted"),
        ("candidate", "error"),
    ]


@requires_nemo
def test_publication_failure_survives_a_trace_result_failure(tmp_path: Path) -> None:
    """A trace failure on a failed publication must not hide ``NIR-EC020``.

    The failure path traces the failed record before raising; a failing sink
    must not replace the publication error, so the caller still sees
    ``CommitPublicationError`` with the failed record and the terminal
    ``error`` result, with the trace failure only in the cause chain.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    destination = tmp_path / "work" / "published" / "candidate"
    destination.mkdir(parents=True)
    (destination / "marker.txt").write_bytes(b"keep\n")
    contract = package.CONTRACT

    class _FailingResultTrace(ContractTrace):
        def publication_result(self, **kwargs: Any) -> None:
            del kwargs
            msg = "trace sink failed on the failed publication"
            raise RuntimeError(msg)

    ledgers: list[ContractTrace] = []

    def factory(run_id: str) -> ContractTrace:
        ledger = _FailingResultTrace(run_id=run_id, ir_sha256=contract.ir_sha256)
        ledgers.append(ledger)
        return ledger

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    effect = cast("EffectRecord", failed.value.effect_record)
    assert effect.status == "failed"
    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    assert [record.status for record in commit_result.effects] == ["failed"]
    assert (destination / "marker.txt").read_bytes() == b"keep\n"
    # The trace failure is the cause chain, not the propagated error.
    assert isinstance(failed.value.__cause__, RuntimeError)
    assert len(_records(ledgers, KIND_PUBLICATION_DESCRIPTOR)) == 1
    assert _records(ledgers, KIND_PUBLICATION_RESULT) == []


@requires_nemo
@pytest.mark.parametrize("failure_point", ["write", "flush", "rename"])
def test_write_flush_and_rename_failures_are_ec020_with_no_partial_tree(
    tmp_path: Path, monkeypatch: Any, failure_point: str
) -> None:
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    package, agent, _ledgers = _publish_agent(tmp_path, tree)

    def _fail_write(*_args: Any, **_kwargs: Any) -> None:
        msg = "injected write failure"
        raise OSError(msg)

    def _fail_fsync(*_args: Any, **_kwargs: Any) -> None:
        msg = "injected flush failure"
        raise OSError(msg)

    def _fail_rename(*_args: Any, **_kwargs: Any) -> None:
        msg = "injected rename failure"
        raise OSError(msg)

    if failure_point == "write":
        monkeypatch.setattr("nemoir_runtime.commit._write_entry", _fail_write)
    elif failure_point == "flush":
        monkeypatch.setattr("nemoir_runtime.commit._fsync_dir", _fail_fsync)
    else:
        monkeypatch.setattr("nemoir_runtime.commit._rename", _fail_rename)

    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(agent.run(package.AgentInput(task="t")))

    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    parent = tmp_path / "work" / "published"
    assert not (parent / "candidate").exists()
    # Only the destination parent remains; no partial or temporary tree.
    assert sorted(path.name for path in parent.iterdir()) == []


@requires_nemo
def test_parent_flush_failure_with_a_durable_rollback_is_ec020_and_leaves_no_destination(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The destination's own directory entry is flushed before success.

    The first flush of ``target.parent`` fails after the rename; the mediator
    atomically unpublishes the just-renamed tree to a private sibling and
    flushes the unpublish, so the rollback is confirmed: the record is a
    failed effect and no destination remains.
    """
    real_fsync_dir = commit_module._fsync_dir  # type: ignore[reportPrivateUsage]  # noqa: SLF001
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    package, agent, ledgers = _publish_agent(tmp_path, tree)
    parent = tmp_path / "work" / "published"
    parent_flushes = 0

    def _fail_first_parent_flush(path: Any) -> None:
        nonlocal parent_flushes
        if Path(path) == parent:
            parent_flushes += 1
            if parent_flushes == 1:
                msg = "injected parent flush failure"
                raise OSError(msg)
        real_fsync_dir(path)

    monkeypatch.setattr("nemoir_runtime.commit._fsync_dir", _fail_first_parent_flush)
    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(agent.run(package.AgentInput(task="t")))

    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    effect = cast("EffectRecord", failed.value.effect_record)
    assert effect.status == "failed"
    assert effect.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    assert not (parent / "candidate").exists()
    assert sorted(path.name for path in parent.iterdir()) == []
    commit_result = cast("Any", failed.value).commit_result
    assert commit_result.status == "error"
    assert [record.status for record in commit_result.effects] == ["failed"]
    results = _records(ledgers, KIND_PUBLICATION_RESULT)
    assert [(record["outcome"], record["diagnostic"]) for record in results] == [
        ("failed", DIAGNOSTIC_PUBLICATION_FAILURE)
    ]


@requires_nemo
def test_rollback_without_a_durable_unpublish_is_ec020_with_a_dispatched_effect(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """An unpublish that is not flushed is an unconfirmed rollback.

    The rollback atomically unpublishes the destination to a private sibling,
    but the unpublish's own parent flush fails, so the unpublish is not
    durable: the record must be ``dispatched`` (the destination may exist
    after a crash) rather than a failed, absent effect, even though the
    destination is gone right now.
    """
    real_fsync_dir = commit_module._fsync_dir  # type: ignore[reportPrivateUsage]  # noqa: SLF001
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    package, agent, ledgers = _publish_agent(tmp_path, tree)
    parent = tmp_path / "work" / "published"

    def _fail_on_parent(path: Any) -> None:
        if Path(path) == parent:
            msg = "injected parent flush failure"
            raise OSError(msg)
        real_fsync_dir(path)

    monkeypatch.setattr("nemoir_runtime.commit._fsync_dir", _fail_on_parent)
    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(agent.run(package.AgentInput(task="t")))

    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    effect = cast("EffectRecord", failed.value.effect_record)
    assert effect.status == "dispatched"
    assert effect.diagnostic is None
    assert not (parent / "candidate").exists()
    commit_result = cast("Any", failed.value).commit_result
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    assert [record.status for record in commit_result.effects] == ["dispatched"]
    results = _records(ledgers, KIND_PUBLICATION_RESULT)
    assert [(record["outcome"], record["diagnostic"]) for record in results] == [
        ("dispatched", None)
    ]


@requires_nemo
def test_unconfirmed_rollback_is_ec020_with_a_dispatched_effect(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A failed unpublish leaves the complete destination and must say so.

    The rename completed, so the destination exists; when the rollback's
    unpublish rename fails, the mediator never deletes files inside the
    still-published destination: the complete tree stays in place and the
    effect record is ``dispatched`` (never a failed, absent one) while the
    commit still terminates with ``NIR-EC020``.
    """
    real_fsync_dir = commit_module._fsync_dir  # type: ignore[reportPrivateUsage]  # noqa: SLF001
    real_rename = commit_module._rename  # type: ignore[reportPrivateUsage]  # noqa: SLF001
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    package, agent, ledgers = _publish_agent(tmp_path, tree)
    parent = tmp_path / "work" / "published"
    renames = 0

    def _fail_on_parent(path: Any) -> None:
        if Path(path) == parent:
            msg = "injected parent flush failure"
            raise OSError(msg)
        real_fsync_dir(path)

    def _fail_unpublish(source: Path, destination: Path) -> None:
        nonlocal renames
        renames += 1
        if renames == 2:
            msg = "injected unpublish failure"
            raise OSError(msg)
        real_rename(source, destination)

    monkeypatch.setattr("nemoir_runtime.commit._fsync_dir", _fail_on_parent)
    monkeypatch.setattr("nemoir_runtime.commit._rename", _fail_unpublish)
    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(agent.run(package.AgentInput(task="t")))

    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    effect = cast("EffectRecord", failed.value.effect_record)
    assert effect.status == "dispatched"
    assert effect.diagnostic is None
    # The complete published tree is still there: the rollback never deleted
    # files inside the destination.
    destination = parent / "candidate"
    assert (destination / "src" / "a.py").read_bytes() == b"a\n"
    assert (destination / "bin" / "run.sh").read_bytes() == TREE_A["bin/run.sh"]
    assert (destination / "bin" / "run.sh").stat().st_mode & 0o777 == 0o555
    assert sorted(path.name for path in parent.iterdir()) == ["candidate"]
    commit_result = cast("Any", failed.value).commit_result
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    assert [record.status for record in commit_result.effects] == ["dispatched"]
    results = _records(ledgers, KIND_PUBLICATION_RESULT)
    assert [(record["outcome"], record["diagnostic"]) for record in results] == [
        ("dispatched", None)
    ]


@requires_nemo
def test_rollback_cleanup_never_touches_a_pre_existing_sibling(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The rollback only ever removes material it created itself.

    The private holder is reserved with ``mkdtemp``, so its name cannot
    collide with a pre-existing directory. A directory that merely looks
    like a rollback leftover is left untouched, and the destination is still
    unpublished (absent) with a dispatched effect when the unpublish flush
    fails.
    """
    real_fsync_dir = commit_module._fsync_dir  # type: ignore[reportPrivateUsage]  # noqa: SLF001
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    package, agent, ledgers = _publish_agent(tmp_path, tree)
    parent = tmp_path / "work" / "published"
    parent.mkdir(parents=True)
    leftover = parent / ".candidate.rollback-preexisting"
    leftover.mkdir()
    (leftover / "keep.txt").write_bytes(b"keep\n")

    def _fail_on_parent(path: Any) -> None:
        if Path(path) == parent:
            msg = "injected parent flush failure"
            raise OSError(msg)
        real_fsync_dir(path)

    monkeypatch.setattr("nemoir_runtime.commit._fsync_dir", _fail_on_parent)
    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(agent.run(package.AgentInput(task="t")))

    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    effect = cast("EffectRecord", failed.value.effect_record)
    assert effect.status == "dispatched"
    assert not (parent / "candidate").exists()
    assert (leftover / "keep.txt").read_bytes() == b"keep\n"
    assert sorted(path.name for path in parent.iterdir()) == [leftover.name]
    commit_result = cast("Any", failed.value).commit_result
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    assert [record.status for record in commit_result.effects] == ["dispatched"]
    results = _records(ledgers, KIND_PUBLICATION_RESULT)
    assert [(record["outcome"], record["diagnostic"]) for record in results] == [
        ("dispatched", None)
    ]


def test_path_escape_and_symlink_destinations_are_denied(tmp_path: Path) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    mediator = PublicationMediator(
        run_id="p6-publication",
        ir_sha256="sha256:" + "a" * 64,
        workspace_root=workspace,
    )
    snapshot = PublishedSnapshot(
        class_id="candidate",
        subject_version="sha256:" + "b" * 64,
        entries=(Nm1Entry.from_bytes("src/a.py", b"a\n"),),
        contents=MappingProxyType({"src/a.py": b"a\n"}),
    )

    # Traversal and absolute destinations never reach the filesystem.
    for destination in ("../escape", "published/../../escape", "/absolute/escape"):
        with pytest.raises(CommitPublicationError) as failed:
            mediator.publish(stage_id="Publish", snapshot=snapshot, destination=destination)
        assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
        assert not (tmp_path / "escape").exists()
        assert not (outside / "escape").exists()

    # A symlinked parent below the trusted root is refused.
    (workspace / "linked").symlink_to(outside, target_is_directory=True)
    with pytest.raises(CommitPublicationError, match="symlink"):
        mediator.publish(stage_id="Publish", snapshot=snapshot, destination="linked/out")
    assert not (outside / "out").exists()

    # A symlink at the destination itself counts as an existing destination.
    (workspace / "published").mkdir()
    (workspace / "published" / "candidate").symlink_to(outside, target_is_directory=True)
    with pytest.raises(CommitPublicationError, match="already exists"):
        mediator.publish(stage_id="Publish", snapshot=snapshot, destination="published/candidate")
    assert not (outside / "src").exists()


def test_newly_created_destination_ancestors_are_flushed(tmp_path: Path, monkeypatch: Any) -> None:
    """Every new ancestor directory entry is flushed, not only the parent.

    ``mkdir(parents=True)`` can create several directories; each new
    directory's entry lives in its parent, so a first publication into a
    nested destination must flush the whole new chain up to the workspace
    root.
    """
    real_fsync_dir = commit_module._fsync_dir  # type: ignore[reportPrivateUsage]  # noqa: SLF001
    workspace = tmp_path / "work"
    workspace.mkdir()
    mediator = PublicationMediator(
        run_id="p6-publication",
        ir_sha256="sha256:" + "a" * 64,
        workspace_root=workspace,
    )
    snapshot = PublishedSnapshot(
        class_id="candidate",
        subject_version="sha256:" + "b" * 64,
        entries=(Nm1Entry.from_bytes("src/a.py", b"a\n"),),
        contents=MappingProxyType({"src/a.py": b"a\n"}),
    )
    flushed: list[Path] = []

    def logging_fsync_dir(path: Any) -> None:
        flushed.append(Path(path))
        real_fsync_dir(path)

    monkeypatch.setattr("nemoir_runtime.commit._fsync_dir", logging_fsync_dir)
    mediator.publish(
        stage_id="Publish", snapshot=snapshot, destination="published/nested/candidate"
    )

    assert workspace in flushed
    assert workspace / "published" in flushed
    assert workspace / "published" / "nested" in flushed
    assert (workspace / "published" / "nested" / "candidate" / "src" / "a.py").read_bytes() == (
        b"a\n"
    )


def test_executable_mode_is_flushed_with_the_file_contents(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The file's mode is set before its only fsync.

    A crash after an fsync that preceded the chmod could leave the published
    bytes without the promised executable mode, so the mode change must be
    covered by the same flush.
    """
    real_fsync = os.fsync
    real_chmod = Path.chmod
    workspace = tmp_path / "work"
    workspace.mkdir()
    mediator = PublicationMediator(
        run_id="p6-publication",
        ir_sha256="sha256:" + "a" * 64,
        workspace_root=workspace,
    )
    snapshot = PublishedSnapshot(
        class_id="candidate",
        subject_version="sha256:" + "b" * 64,
        entries=(Nm1Entry.from_bytes("bin/run.sh", b"x\n", executable=True),),
        contents=MappingProxyType({"bin/run.sh": b"x\n"}),
    )
    order: list[tuple[str, int]] = []

    def logging_fsync(descriptor: int) -> None:
        # Record the inode so the file's own flush can be distinguished from
        # the directory flushes that also follow the chmod.
        order.append(("fsync", os.fstat(descriptor).st_ino))
        real_fsync(descriptor)

    def logging_chmod(self: Path, mode: int) -> None:
        order.append(("chmod", self.stat().st_ino))
        real_chmod(self, mode)

    monkeypatch.setattr("nemoir_runtime.commit.os.fsync", logging_fsync)
    monkeypatch.setattr(Path, "chmod", logging_chmod)
    mediator.publish(stage_id="Publish", snapshot=snapshot, destination="published/candidate")

    destination = workspace / "published" / "candidate"
    published = destination / "bin" / "run.sh"
    assert published.read_bytes() == b"x\n"
    assert published.stat().st_mode & 0o777 == 0o555
    # The rename preserves the inode, so the file's own fsync is the event
    # with this inode; a directory fsync after the chmod must not satisfy the
    # check. With the old fsync-before-chmod order the file-inode fsync sits
    # before the chmod and this fails.
    file_inode = published.stat().st_ino
    chmod_index = order.index(("chmod", file_inode))
    assert ("fsync", file_inode) in order[chmod_index + 1 :]


# ---------------------------------------------------------------------------
# Effect identity
# ---------------------------------------------------------------------------


class _LyingContents(Mapping[str, bytes]):
    """A payload mapping whose ``get`` disagrees with ``__getitem__``."""

    def __init__(self, data: dict[str, bytes]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> bytes:
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)


class _StatefulContents(Mapping[str, bytes]):
    """A payload mapping that changes its bytes after the first read."""

    def __init__(self, first: bytes, later: bytes) -> None:
        self._first = first
        self._later = later
        self.reads = 0

    def __getitem__(self, key: str) -> bytes:
        del key
        self.reads += 1
        return self._first if self.reads == 1 else self._later

    def __iter__(self) -> Iterator[str]:
        return iter(("src/a.py",))

    def __len__(self) -> int:
        return 1

    def get(self, key: str, default: Any = None) -> Any:
        del key, default
        return self._first


def test_publication_mediator_rejects_malformed_payloads(tmp_path: Path) -> None:
    """A hand-built payload cannot escape staging or smuggle bad contents."""
    workspace = tmp_path / "work"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    mediator = PublicationMediator(
        run_id="p6-publication",
        ir_sha256="sha256:" + "a" * 64,
        workspace_root=workspace,
    )

    def payload(**overrides: Any) -> PublishedSnapshot:
        base: dict[str, Any] = {
            "class_id": "candidate",
            "subject_version": "sha256:" + "b" * 64,
            "entries": (Nm1Entry.from_bytes("src/a.py", b"a\n"),),
            "contents": MappingProxyType({"src/a.py": b"a\n"}),
        }
        base.update(overrides)
        return PublishedSnapshot(**base)

    escape_path = str(outside / "escape.txt")
    malformed = [
        # Absolute entry path: ``staging / entry.path`` would write outside.
        payload(
            entries=(Nm1Entry.from_bytes(escape_path, b"x\n"),),
            contents=MappingProxyType({escape_path: b"x\n"}),
        ),
        # Traversing entry path.
        payload(
            entries=(Nm1Entry.from_bytes("../escape.txt", b"x\n"),),
            contents=MappingProxyType({"../escape.txt": b"x\n"}),
        ),
        # Duplicate entry path.
        payload(
            entries=(
                Nm1Entry.from_bytes("src/a.py", b"a\n"),
                Nm1Entry.from_bytes("src/a.py", b"b\n"),
            ),
            contents=MappingProxyType({"src/a.py": b"a\n"}),
        ),
        # Missing bytes for a declared entry.
        payload(contents=MappingProxyType({})),
        # Non-bytes contents.
        payload(contents=MappingProxyType({"src/a.py": "text"})),
        # Malformed identity fields.
        payload(subject_version="not-a-digest"),
        payload(class_id=""),
        # A non-``Nm1Entry`` item: reading ``entry.path`` would raise a raw
        # ``AttributeError`` instead of a typed publication failure.
        payload(entries=("src/a.py",), contents=MappingProxyType({"src/a.py": b"a\n"})),
        # ``entries`` itself is not the declared tuple shape.
        payload(entries=None),
        # ``contents`` is not a path -> bytes mapping.
        payload(contents=None),
        # An empty payload is not a valid snapshot (``nm1`` refuses an empty
        # selection, spec §8.2.1) and must not publish an empty tree.
        payload(entries=(), contents=MappingProxyType({})),
        # Bytes that contradict the entry's declared digest: publishing them
        # would contradict the claimed ``subject_version`` (review round 11).
        payload(
            entries=(
                replace(
                    Nm1Entry.from_bytes("src/a.py", b"a\n"),
                    content_sha256="sha256:" + "c" * 64,
                ),
            ),
            contents=MappingProxyType({"src/a.py": b"a\n"}),
        ),
        # Bytes that contradict the entry's declared size.
        payload(
            entries=(replace(Nm1Entry.from_bytes("src/a.py", b"a\n"), size=99),),
            contents=MappingProxyType({"src/a.py": b"a\n"}),
        ),
        # A non-bool executable flag.
        payload(
            entries=(
                replace(Nm1Entry.from_bytes("src/a.py", b"a\n"), executable=cast("Any", "yes")),
            ),
            contents=MappingProxyType({"src/a.py": b"a\n"}),
        ),
        # A mapping whose ``get`` disagrees with ``__getitem__``: validation
        # must use the same accessor the write uses, so the payload is refused
        # with a typed failure instead of a raw ``KeyError`` (review round 11).
        payload(contents=_LyingContents({"src/a.py": b"a\n"})),
    ]
    for snapshot in malformed:
        with pytest.raises(CommitPublicationError) as failed:
            mediator.publish(
                stage_id="Publish", snapshot=snapshot, destination="published/candidate"
            )
        assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    # A payload that is not a ``PublishedSnapshot`` at all must be refused
    # before the descriptor dereferences it (review round 10).
    with pytest.raises(CommitPublicationError) as failed:
        mediator.publish(
            stage_id="Publish", snapshot=cast("Any", None), destination="published/candidate"
        )
    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    assert not (outside / "escape.txt").exists()
    assert not (workspace / "published").exists()


def test_publication_mediator_captures_validated_bytes_once(tmp_path: Path) -> None:
    """Validation and the write use one capture of the payload.

    A stateful mapping that returns valid bytes to the check and different
    bytes afterwards must not be able to publish content that validation
    never saw (review round 11).
    """
    workspace = tmp_path / "work"
    workspace.mkdir()
    mediator = PublicationMediator(
        run_id="p6-publication",
        ir_sha256="sha256:" + "a" * 64,
        workspace_root=workspace,
    )
    contents = _StatefulContents(b"a\n", b"evil\n")
    snapshot = PublishedSnapshot(
        class_id="candidate",
        subject_version="sha256:" + "b" * 64,
        entries=(Nm1Entry.from_bytes("src/a.py", b"a\n"),),
        contents=contents,
    )
    record = mediator.publish(
        stage_id="Publish", snapshot=snapshot, destination="published/candidate"
    )
    assert record.status == "dispatched"
    assert contents.reads == 1
    assert (workspace / "published" / "candidate" / "src" / "a.py").read_bytes() == b"a\n"


def test_publication_mediator_refuses_malformed_identity_fields(tmp_path: Path) -> None:
    """A malformed stage id or destination is a typed ``NIR-EC020`` refusal.

    A direct caller could otherwise publish with ``stage_id=None`` (minting an
    effect attributed to no stage) or hit a raw ``TypeError`` from
    ``validate_path`` for a non-string destination. Both are refused before
    the descriptor is built, so nothing is published and no schema-invalid
    record is appended to the trace (review round 13).
    """
    workspace = tmp_path / "work"
    workspace.mkdir()
    ledger = ContractTrace(run_id="p6-publication", ir_sha256="sha256:" + "a" * 64)
    mediator = PublicationMediator(
        run_id="p6-publication",
        ir_sha256="sha256:" + "a" * 64,
        workspace_root=workspace,
        trace=ledger,
    )
    snapshot = PublishedSnapshot(
        class_id="candidate",
        subject_version="sha256:" + "b" * 64,
        entries=(Nm1Entry.from_bytes("src/a.py", b"a\n"),),
        contents=MappingProxyType({"src/a.py": b"a\n"}),
    )
    cases: tuple[tuple[str, Any, Any], ...] = (
        ("stage id None", cast("Any", None), "published/candidate"),
        ("stage id empty", "", "published/candidate"),
        ("stage id int", cast("Any", 42), "published/candidate"),
        ("destination None", "Publish", cast("Any", None)),
        ("destination int", "Publish", cast("Any", 42)),
        ("destination bytes", "Publish", cast("Any", b"published/candidate")),
        ("destination empty", "Publish", ""),
    )
    for label, stage_id, destination in cases:
        with pytest.raises(CommitPublicationError) as failed:
            mediator.publish(stage_id=stage_id, snapshot=snapshot, destination=destination)
        assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE, label
        assert failed.value.effect_record is None, label
    # The refusal happens before the descriptor is built, so the ledger holds
    # no invalid publication record and nothing was written.
    assert len(ledger.records) == 0
    ledger.verify()
    assert not (workspace / "published").exists()


def test_non_canonical_destination_never_reaches_the_abi(tmp_path: Path) -> None:
    """An invalid path has no ``NormalizedPath`` form, so it is refused early.

    ``publish(destination="../escape")`` previously traced and hashed a
    descriptor carrying the raw traversal string and returned a failed
    ``EffectRecord`` whose ``destination`` was not normalized. The path is now
    validated before the descriptor is built, so the refusal is a typed
    ``NIR-EC020`` with no outcome record and no ledger entry (review round
    14).
    """
    workspace = tmp_path / "work"
    workspace.mkdir()
    ledger = ContractTrace(run_id="p6-publication", ir_sha256="sha256:" + "a" * 64)
    mediator = PublicationMediator(
        run_id="p6-publication",
        ir_sha256="sha256:" + "a" * 64,
        workspace_root=workspace,
        trace=ledger,
    )
    snapshot = PublishedSnapshot(
        class_id="candidate",
        subject_version="sha256:" + "b" * 64,
        entries=(Nm1Entry.from_bytes("src/a.py", b"a\n"),),
        contents=MappingProxyType({"src/a.py": b"a\n"}),
    )
    for destination in ("../escape", "published/../../escape", "/absolute/escape"):
        with pytest.raises(CommitPublicationError) as failed:
            mediator.publish(stage_id="Publish", snapshot=snapshot, destination=destination)
        assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
        assert failed.value.effect_record is None
    assert len(ledger.records) == 0
    ledger.verify()
    assert not (tmp_path / "escape").exists()


@requires_nemo
def test_publication_is_bound_to_the_admitting_commit_stage(tmp_path: Path) -> None:
    """Only the stage that admitted a class may publish it.

    The generated run loop admits and publishes the current stage, but the
    public ``ContractEnforcement`` boundary must enforce the same binding: a
    second commit stage that also declares the class must not dispatch the
    first stage's admission to its own destination (review round 16).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    publish_stage = next(stage for stage in package.CONTRACT.stages if stage.publish is not None)
    other_commit = ContractStageSpec(
        stage_id="OtherCommit",
        commit_requires=publish_stage.commit_requires,
        commit_binding=publish_stage.commit_binding,
        publish=PublishSnapshotSpec(
            path=replace(publish_stage.publish.path, value="published/other"),
            subject=publish_stage.publish.subject,
        ),
    )
    contract = replace(package.CONTRACT, stages=(*package.CONTRACT.stages, other_commit))
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        run_id="run-1",
        trace=None,
    )
    try:
        session = enforcement.enter_verifier(
            "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
        )
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=session,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
        enforcement.admit_batch(
            commit_stage=publish_stage.stage_id,
            predecessor="Evaluate",
            binding="snapshot_handle",
        )

        with pytest.raises(WorkflowValidationError, match="admitted by stage"):
            enforcement.publish(stage_id="OtherCommit")
        assert not (tmp_path / "work" / "published" / "other").exists()

        # The admitting stage still publishes its own admission.
        effect = enforcement.publish(stage_id=publish_stage.stage_id)
        assert effect.destination == "published/candidate"
        assert (tmp_path / "work" / "published" / "candidate").is_dir()
    finally:
        enforcement.close()


@requires_nemo
def test_malformed_publication_destination_is_refused_at_construction(tmp_path: Path) -> None:
    """A malformed publish destination fails closed before any run starts.

    The compiler rejects a traversal or non-canonical destination statically
    as ``NIR-EC019``; the runtime boundary re-checks the same shape when the
    contract is constructed, so a hand-built artifact cannot admit and only
    then fail the mediator with ``NIR-EC020`` (review round 16).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    contract = replace(
        package.CONTRACT,
        stages=tuple(
            replace(
                stage,
                publish=replace(stage.publish, path=replace(stage.publish.path, value="../escape")),
            )
            if stage.publish is not None
            else stage
            for stage in package.CONTRACT.stages
        ),
    )
    with pytest.raises(WorkflowValidationError, match="NIR-EC019"):
        WorkflowRuntime(
            manifest=package.WORKFLOW_MANIFEST,
            tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
            stage_executor=_ScriptedExecutor(),
            contract=contract,
            host_config=_host_config(tmp_path, tree),
        )
    # The public admission boundary refuses the same artifact before any run.
    with pytest.raises(WorkflowValidationError, match="NIR-EC019"):
        ContractEnforcement(
            contract=contract,
            host_config=_host_config(tmp_path, tree),
            run_id="run-1",
            trace=None,
        )


class _FailingShutil:
    """Stand-in ``shutil`` whose ``rmtree`` always fails."""

    @staticmethod
    def rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        del path, args, kwargs
        msg = "injected cleanup failure"
        raise OSError(msg)


def test_failed_staging_cleanup_is_not_silently_ignored(tmp_path: Path, monkeypatch: Any) -> None:
    """A staging removal failure is surfaced on the publication error.

    ``shutil.rmtree(..., ignore_errors=True)`` would leave snapshot bytes in
    the temporary sibling and still report a successful cleanup; the failure
    now becomes a note on the typed error and the residual material is named
    (review round 14).
    """
    workspace = tmp_path / "work"
    workspace.mkdir()
    mediator = PublicationMediator(
        run_id="p6-publication", ir_sha256="sha256:" + "a" * 64, workspace_root=workspace
    )
    snapshot = PublishedSnapshot(
        class_id="candidate",
        subject_version="sha256:" + "b" * 64,
        entries=(Nm1Entry.from_bytes("src/a.py", b"a\n"),),
        contents=MappingProxyType({"src/a.py": b"a\n"}),
    )

    def _fail_write(path: Path, data: bytes, *, executable: bool) -> None:
        del path, data, executable
        msg = "injected write failure"
        raise OSError(msg)

    monkeypatch.setattr("nemoir_runtime.commit._write_entry", _fail_write)
    monkeypatch.setattr(commit_module, "shutil", _FailingShutil)
    with pytest.raises(CommitPublicationError) as failed:
        mediator.publish(stage_id="Publish", snapshot=snapshot, destination="published/a")
    assert failed.value.diagnostic == DIAGNOSTIC_PUBLICATION_FAILURE
    notes = getattr(failed.value, "__notes__", [])
    assert any("could not be removed" in note for note in notes), notes
    # The residual staging sibling the note names is real.
    leftovers = list((workspace / "published").iterdir())
    assert len(leftovers) == 1
    assert not (workspace / "published" / "a").exists()


def test_failed_rollback_cleanup_is_surfaced(tmp_path: Path, monkeypatch: Any) -> None:
    """A holder removal failure after a confirmed rollback is surfaced.

    The destination is absent after the unpublish, but the unpublished tree
    remains in the private holder; the cleanup failure is raised as a typed
    ``NIR-EC020`` instead of being swallowed (review round 14).
    """
    workspace = tmp_path / "work"
    workspace.mkdir()
    mediator = PublicationMediator(
        run_id="p6-publication", ir_sha256="sha256:" + "a" * 64, workspace_root=workspace
    )
    snapshot = PublishedSnapshot(
        class_id="candidate",
        subject_version="sha256:" + "b" * 64,
        entries=(Nm1Entry.from_bytes("src/a.py", b"a\n"),),
        contents=MappingProxyType({"src/a.py": b"a\n"}),
    )
    real_fsync_dir = commit_module._fsync_dir  # type: ignore[reportPrivateUsage]  # noqa: SLF001
    parent = workspace / "published"
    flushes = 0

    def _fail_first_parent_flush(path: Any) -> None:
        nonlocal flushes
        if Path(path) == parent:
            flushes += 1
            if flushes == 1:
                msg = "injected parent flush failure"
                raise OSError(msg)
        real_fsync_dir(path)

    monkeypatch.setattr("nemoir_runtime.commit._fsync_dir", _fail_first_parent_flush)
    monkeypatch.setattr(commit_module, "shutil", _FailingShutil)
    with pytest.raises(CommitPublicationError, match="could not be removed") as failed:
        mediator.publish(stage_id="Publish", snapshot=snapshot, destination="published/b")
    record = cast("EffectRecord", failed.value.effect_record)
    assert record.status == "failed"
    assert not (parent / "b").exists()
    # The unpublished tree remains in the private holder the message names.
    holders = [path for path in parent.iterdir() if path.name.startswith(".b.rollback-")]
    assert len(holders) == 1


def test_effect_record_effect_id_is_the_publication_id_and_changes_with_the_descriptor() -> None:
    base = PublicationDescriptor(
        schema=PUBLICATION_SCHEMA,
        ir_sha256="sha256:" + "1" * 64,
        run_id="run-a",
        stage_id="Publish",
        subject_class="candidate",
        subject_version="sha256:" + "2" * 64,
        destination="published/candidate",
    )
    variants = [
        replace(base, ir_sha256="sha256:" + "3" * 64),
        replace(base, run_id="run-b"),
        replace(base, stage_id="PublishOther"),
        replace(base, subject_class="other"),
        replace(base, subject_version="sha256:" + "4" * 64),
        replace(base, destination="published/other"),
    ]
    ids = {base.publication_id}
    for variant in variants:
        assert variant.publication_id not in ids
        ids.add(variant.publication_id)

    record = EffectRecord(
        schema=EFFECT_RECORD_SCHEMA,
        effect_id=base.publication_id,
        capability="fs.publish_snapshot",
        destination=base.destination,
        subject_class=base.subject_class,
        subject_version=base.subject_version,
        status="dispatched",
    )
    assert record.effect_id == base.publication_id
    assert record.to_record() == {
        "schema": EFFECT_RECORD_SCHEMA,
        "effect_id": base.publication_id,
        "capability": "fs.publish_snapshot",
        "destination": base.destination,
        "subject_class": base.subject_class,
        "subject_version": base.subject_version,
        "status": "dispatched",
        "diagnostic": None,
    }


# ---------------------------------------------------------------------------
# Status semantics and post-admission failures
# ---------------------------------------------------------------------------


@requires_nemo
def test_plain_exit_returns_exited_with_no_effects(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LOGICAL_SOURCE, out_dir, "p6_logical")
    package = _load_package(out_dir, "p6_logical")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        return {"passed": False}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        host_config=_host_config(tmp_path, tree),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "exited"
    assert dict(result.commit_result.classes) == {}
    assert result.commit_result.effects == ()
    assert result.commit_result.diagnostic is None


@requires_nemo
def test_logical_commit_returns_admitted_without_effects(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LOGICAL_SOURCE, out_dir, "p6_logical")
    package = _load_package(out_dir, "p6_logical")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        return {"passed": True}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        host_config=_host_config(tmp_path, tree),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert result.commit_result.effects == ()
    assert result.commit_result.classes["candidate"].verifier == "Evaluate"


@requires_nemo
def test_pre_entry_denial_returns_denied(tmp_path: Path) -> None:
    """A denial before admission terminates with the denied record.

    The compiled path cannot reach a commit before verifying, so this moves
    the entry stage to the commit stage to make the denial reachable through
    ``WorkflowRuntime``; the generated contract and manifest are unchanged.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LOGICAL_SOURCE, out_dir, "p6_logical")
    package = _load_package(out_dir, "p6_logical")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        return {"passed": True}

    runtime = WorkflowRuntime(
        manifest=replace(package.WORKFLOW_MANIFEST, entry_stage_id="Accept"),
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}))

    assert denied.value.diagnostic == "NIR-EC014"
    commit_result = cast("Any", denied.value.commit_result)
    assert commit_result is not None
    assert commit_result.status == "denied"
    assert commit_result.diagnostic == "NIR-EC014"
    assert dict(commit_result.classes) == {}
    assert commit_result.effects == ()


@requires_nemo
def test_post_admission_commit_body_failure_is_error_with_admitted_classes(
    tmp_path: Path,
) -> None:
    """Any failure after admission is ``error``, not ``denied``.

    A deterministic commit body raising leaves the admission decision intact:
    the terminal record preserves the admitted class, carries ``NIR-EC021``,
    and the trace records both the admitted decision and the error.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EXEC_COMMIT_SOURCE, out_dir, "p6_exec_commit")
    package = _load_package(out_dir, "p6_exec_commit")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        if command == "./commit":
            msg = "commit body failed after admission"
            raise ToolInvocationError(msg)
        return {"passed": True}

    factory, ledgers = _trace_factory_for(package)
    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    assert commit_result.classes["candidate"].subject_version is not None
    assert commit_result.effects == ()
    decisions = _records(ledgers, KIND_COMMIT_DECISION)
    assert [(record["class_id"], record["outcome"]) for record in decisions] == [
        ("candidate", "admitted"),
        ("candidate", "error"),
    ]
    assert decisions[1]["diagnostic"] == DIAGNOSTIC_COMMIT_BODY_FAILURE


@requires_nemo
def test_commit_body_cannot_forge_a_terminal_effect_record(tmp_path: Path) -> None:
    """Only mediator outcome records reach the terminal result.

    A handler exception may carry an ``effect_record`` attribute, but it is
    not a mediator outcome and must not appear in ``CommitResult.effects``.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EXEC_COMMIT_SOURCE, out_dir, "p6_exec_commit")
    package = _load_package(out_dir, "p6_exec_commit")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    forged = EffectRecord(
        schema=EFFECT_RECORD_SCHEMA,
        effect_id="sha256:" + "9" * 64,
        capability="fs.publish_snapshot",
        destination="published/forged",
        subject_class="candidate",
        subject_version="sha256:" + "8" * 64,
        status="dispatched",
    )

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            error = ToolInvocationError("forged effect record")
            error.effect_record = forged  # type: ignore[attr-defined]
            raise error
        return {"passed": True}

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.effects == ()


def _exec_commit_runtime(tmp_path: Path, shell_fn: Any) -> tuple[Any, WorkflowRuntime]:
    """Compile ``EXEC_COMMIT_SOURCE`` and build a runtime around ``shell_fn``."""
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EXEC_COMMIT_SOURCE, out_dir, "p6_exec_commit")
    package = _load_package(out_dir, "p6_exec_commit")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(shell_fn, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
    )
    return package, runtime


@requires_nemo
def test_commit_body_cannot_forge_a_terminal_commit_result(tmp_path: Path) -> None:
    """Only the runtime owns the terminal record on a failed commit.

    A handler exception may carry a ``commit_result`` attribute (an admitted
    record, for example), but the run-level handler rebuilds the terminal
    ``error`` record from runtime state; the forged value must never be
    exposed to the caller (review round 7).
    """
    forged = CommitResult(
        status="admitted",
        run_id="forged",
        ir_sha256="sha256:" + "f" * 64,
        classes=MappingProxyType(
            {"candidate": ClassCommitOutcome(subject_version="sha256:" + "e" * 64)}
        ),
    )

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            error = ToolInvocationError("forged terminal record")
            error.commit_result = forged  # type: ignore[attr-defined]
            raise error
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not forged
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    assert commit_result.classes["candidate"].subject_version is not None


@requires_nemo
def test_commit_body_cannot_forge_a_contract_diagnostic(tmp_path: Path) -> None:
    """Only runtime-owned error types may supply a contract diagnostic.

    A handler exception carrying ``diagnostic = "NIR-EC012"`` must not make a
    failed commit look like a version mismatch; the terminal ``error`` record
    uses the frozen commit-body code (review round 7).
    """

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            error = ToolInvocationError("forged diagnostic")
            error.diagnostic = "NIR-EC012"  # type: ignore[attr-defined]
            raise error
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE


@requires_nemo
def test_failing_recorder_does_not_mask_the_post_admission_error(tmp_path: Path) -> None:
    """A recorder write failure must not replace the original failure.

    ``record_run_error`` runs while handling a post-admission failure; if it
    raises, the original exception (and its terminal record) must still reach
    the caller, with the lost write surfaced as a note (review round 7).
    """

    class _FailingRecordRunErrorRecorder(NoOpTraceRecorder):
        def record_run_error(self, _exc: BaseException) -> None:
            msg = "injected recorder write failure"
            raise RuntimeError(msg)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            msg = "commit body failed after admission"
            raise ToolInvocationError(msg)
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=_FailingRecordRunErrorRecorder()))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    notes = getattr(failed.value, "__notes__", [])
    assert any("recorder run-error write failed" in note for note in notes)


@requires_nemo
def test_commit_body_cannot_forge_a_runtime_denial_type(tmp_path: Path) -> None:
    """The public denial type is not proof of runtime ownership.

    A commit-body handler raising ``ContractDeniedError`` with a fabricated
    ``NIR-EC012`` diagnostic must not make the failed commit look like a
    runtime version-mismatch denial; the terminal ``error`` record uses the
    frozen commit-body code (review round 8).
    """

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            diagnostic = "NIR-EC012"
            msg = "forged denial after admission"
            raise ContractDeniedError(diagnostic, msg)
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(ContractDeniedError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE


@requires_nemo
def test_commit_body_cannot_forge_a_mediator_outcome_type(tmp_path: Path) -> None:
    """The public mediator type is not proof of runtime ownership.

    A commit-body handler raising ``CommitPublicationError`` with a forged
    dispatched ``EffectRecord`` must not inject that record into the terminal
    result; only an outcome the runtime captured from its own publication
    call site is trusted (review round 8).
    """
    forged = EffectRecord(
        schema=EFFECT_RECORD_SCHEMA,
        effect_id="sha256:" + "9" * 64,
        capability="fs.publish_snapshot",
        destination="published/forged",
        subject_class="candidate",
        subject_version="sha256:" + "8" * 64,
        status="dispatched",
    )

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            diagnostic = "NIR-EC020"
            msg = "forged publication failure"
            raise CommitPublicationError(diagnostic, msg, effect_record=forged)
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    assert commit_result.effects == ()


@requires_nemo
def test_pre_admission_failure_cannot_forge_a_terminal_commit_result(tmp_path: Path) -> None:
    """A handler cannot fabricate a terminal record before admission.

    The runtime attaches its own record only after admission or on a
    runtime-owned denial; on any other pre-admission failure the
    ``commit_result`` attribute is cleared rather than left as the handler
    set it (review round 15).
    """
    forged = CommitResult(
        status="admitted",
        run_id="forged",
        ir_sha256="sha256:" + "f" * 64,
        classes=MappingProxyType(
            {"candidate": ClassCommitOutcome(subject_version="sha256:" + "e" * 64)}
        ),
    )

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./verify":
            error = ToolInvocationError("verifier failed")
            error.commit_result = forged  # type: ignore[attr-defined]
            raise error
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    assert getattr(failed.value, "commit_result", None) is None


@requires_nemo
def test_handler_raised_denial_is_not_certified(tmp_path: Path) -> None:
    """A handler cannot fabricate a runtime denial before admission.

    A verifier handler raising the public ``ContractDeniedError`` is an
    ordinary failure with no terminal denied record, because the runtime did
    not raise it (review round 8); a ``commit_result`` attribute on that
    handler exception is cleared as well (review round 15).
    """

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./verify":
            diagnostic = "NIR-EC012"
            msg = "forged verifier denial"
            denial = ContractDeniedError(diagnostic, msg)
            denial.commit_result = "forged"  # type: ignore[attr-defined]
            raise denial
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}))

    assert getattr(denied.value, "commit_result", None) is None


@requires_nemo
def test_trace_sink_cannot_forge_a_publication_outcome(tmp_path: Path) -> None:
    """A trace-sink exception is not runtime-owned.

    A sink raising ``CommitPublicationError`` with a forged dispatched effect
    during ``publication_descriptor`` escaped a runtime call but did not
    originate there, so the terminal result must not report the forged effect
    or its ``NIR-EC020`` diagnostic (review round 9).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    forged = EffectRecord(
        schema=EFFECT_RECORD_SCHEMA,
        effect_id="sha256:" + "9" * 64,
        capability="fs.publish_snapshot",
        destination="published/forged",
        subject_class="candidate",
        subject_version="sha256:" + "8" * 64,
        status="dispatched",
    )

    class _ForgingSink(ContractTrace):
        def publication_descriptor(self, **kwargs: Any) -> None:
            del kwargs
            diagnostic = "NIR-EC020"
            msg = "sink-forged publication failure"
            raise CommitPublicationError(diagnostic, msg, effect_record=forged)

    def factory(run_id: str) -> ContractTrace:
        return _ForgingSink(run_id=run_id, ir_sha256=package.CONTRACT.ir_sha256)

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    with pytest.raises(CommitPublicationError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    assert commit_result.effects == ()


@requires_nemo
def test_trace_sink_cannot_forge_a_contract_denial(tmp_path: Path) -> None:
    """A sink-raised denial is not certified as a runtime denial.

    The sink's ``ContractDeniedError`` did not originate in the runtime, so
    the terminal record is the post-admission ``error`` (``NIR-EC021``), not
    the sink's fabricated ``NIR-EC012`` (review round 9).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    class _DenyingSink(ContractTrace):
        def publication_descriptor(self, **kwargs: Any) -> None:
            del kwargs
            diagnostic = "NIR-EC012"
            msg = "sink-forged denial"
            raise ContractDeniedError(diagnostic, msg)

    def factory(run_id: str) -> ContractTrace:
        return _DenyingSink(run_id=run_id, ir_sha256=package.CONTRACT.ir_sha256)

    runtime = WorkflowRuntime(
        manifest=package.WORKFLOW_MANIFEST,
        tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
        stage_executor=_ScriptedExecutor(),
        contract=package.CONTRACT,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    with pytest.raises(ContractDeniedError) as failed:
        asyncio.run(runtime.run({"task": "t"}))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE


@requires_nemo
def test_failing_run_failed_sink_does_not_mask_the_post_admission_error(
    tmp_path: Path,
) -> None:
    """A failing ``run_failed`` event sink must not replace the failure.

    The sink runs while handling a post-admission failure; if it raises, the
    original exception (and its terminal record) must still reach the caller,
    with the lost event surfaced as a note (review round 8).
    """

    class _RunFailedSink:
        async def __call__(self, event: Any) -> None:
            if event.kind == "run_failed":
                msg = "injected run_failed sink failure"
                raise RuntimeError(msg)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            msg = "commit body failed after admission"
            raise ToolInvocationError(msg)
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(runtime.run({"task": "t"}, event_sink=_RunFailedSink()))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    notes = getattr(failed.value, "__notes__", [])
    assert any("run_failed event emission failed" in note for note in notes)


@requires_nemo
def test_failing_finish_run_does_not_mask_the_post_admission_error(tmp_path: Path) -> None:
    """A failing ``finish_run("failed")`` must not replace the failure.

    The finalization runs while handling a post-admission failure; if it
    raises, the original exception (and its terminal record) must still reach
    the caller, with the lost finalization surfaced as a note (review round
    8).
    """

    class _FailingFinishRun(NoOpTraceRecorder):
        def finish_run(self, status: str) -> None:
            if status == "failed":
                msg = "injected finalization failure"
                raise RuntimeError(msg)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            msg = "commit body failed after admission"
            raise ToolInvocationError(msg)
        return {"passed": True}

    _, runtime = _exec_commit_runtime(tmp_path, shell_fn)
    with pytest.raises(ToolInvocationError) as failed:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=_FailingFinishRun()))

    commit_result = cast("Any", failed.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "error"
    assert commit_result.diagnostic == DIAGNOSTIC_COMMIT_BODY_FAILURE
    notes = getattr(failed.value, "__notes__", [])
    assert any("run finalization failed" in note for note in notes)


@requires_nemo
@pytest.mark.parametrize(
    "mutation", ["missing_capability", "stage_requires", "tool_execution", "stage_writes"]
)
def test_runtime_rejects_mistyped_publication_artifacts(tmp_path: Path, mutation: str) -> None:
    """The public boundary re-checks the compiler's mediator-operation shape.

    The generated path records ``fs.publish_snapshot`` in the workflow-level
    capabilities list, keeps it out of every stage's ``requires``, and lowers
    it to the typed publish form. A hand-built manifest that violates the same
    shape is refused with ``NIR-EC019`` before any run starts.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    manifest = package.WORKFLOW_MANIFEST
    if mutation == "missing_capability":
        manifest = replace(manifest, capabilities=frozenset({"os.shell"}))
    elif mutation == "stage_requires":
        manifest = replace(
            manifest,
            stages=tuple(
                replace(stage, requires=frozenset({"fs.publish_snapshot"}))
                if stage.id == "Publish"
                else stage
                for stage in manifest.stages
            ),
        )
    elif mutation == "tool_execution":
        manifest = replace(
            manifest,
            stages=tuple(
                replace(
                    stage,
                    execution=StageExecutionSpec(
                        kind="tool", capability="fs.publish_snapshot", args={}
                    ),
                )
                if stage.id == "Publish"
                else stage
                for stage in manifest.stages
            ),
        )
    else:
        # The generated artifact declares no writes on its publication stage;
        # a hand-built one that does would publish and then fail output
        # validation after the external effect (review round 11).
        manifest = replace(
            manifest,
            stages=tuple(
                replace(
                    stage,
                    writes=(WriteSpec(name="ok", type="bool", optional=False),),
                )
                if stage.id == "Publish"
                else stage
                for stage in manifest.stages
            ),
        )
    with pytest.raises(WorkflowValidationError, match="NIR-EC019"):
        WorkflowRuntime(
            manifest=manifest,
            tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
            stage_executor=_ScriptedExecutor(),
            contract=package.CONTRACT,
            host_config=_host_config(tmp_path, tree),
        )


@requires_nemo
def test_compiler_rejects_a_publish_stage_with_declared_outputs(tmp_path: Path) -> None:
    """A publication stage cannot declare outputs the mediator never produces.

    The runtime publishes the admitted snapshot and supplies no stage output,
    so a declared output could only fail output validation after the external
    effect had already happened. The compiler refuses the shape statically
    with ``NIR-EC019`` (review round 11).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    source = PUBLISH_SOURCE.replace(
        'exec: fs.publish_snapshot(path: "published/candidate", subject: candidate)',
        'exec: fs.publish_snapshot(path: "published/candidate", subject: candidate)\n'
        "    output: { ok: bool }",
    )
    source_path = tmp_path / "p6_publish_outputs.nemo"
    source_path.write_text(source, encoding="utf-8")
    completed = subprocess.run(  # noqa: S603 - the binary path is controlled by the test
        [str(NEMO_BIN), "compile", str(source_path), "--target", "python", "-o", str(out_dir)],
        check=False,
        capture_output=True,
    )
    assert completed.returncode != 0
    output = completed.stdout + completed.stderr
    assert b"NIR-EC019" in output, output


@requires_nemo
def test_non_publishing_stage_cannot_require_the_mediator_operation(tmp_path: Path) -> None:
    """The mediator operation is never model-visible, on any stage.

    The compiler keeps ``fs.publish_snapshot`` out of every stage's
    ``requires``; the runtime re-checks all stages, not only the publishing
    one, so a hand-built artifact cannot make the mediator capability
    model-visible.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    manifest = replace(
        package.WORKFLOW_MANIFEST,
        stages=tuple(
            replace(stage, requires=frozenset({"fs.publish_snapshot"}))
            if stage.id == "Evaluate"
            else stage
            for stage in package.WORKFLOW_MANIFEST.stages
        ),
    )
    with pytest.raises(WorkflowValidationError, match="NIR-EC019"):
        WorkflowRuntime(
            manifest=manifest,
            tools=ToolRegistry([_shell_tool(_passing_shell, output_schema={"passed": bool})]),
            stage_executor=_ScriptedExecutor(),
            contract=package.CONTRACT,
            host_config=_host_config(tmp_path, tree),
        )


@requires_nemo
def test_non_contract_workflow_does_not_exempt_the_mediator_operation(tmp_path: Path) -> None:
    """Without a publication role the reserved capability needs a handler.

    ``fs.publish_snapshot`` is exempt from the ordinary tool-registry
    requirement only when the contract declares a publication; a non-contract
    artifact (or a contract with no publication) must not silently bypass the
    tool requirement.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p6_publish")
    package = _load_package(out_dir, "p6_publish")

    manifest = replace(
        package.WORKFLOW_MANIFEST,
        capabilities=frozenset({"fs.publish_snapshot"}),
        stages=tuple(
            replace(stage, execution=StageExecutionSpec(kind="model"))
            if stage.id == "Evaluate"
            else stage
            for stage in package.WORKFLOW_MANIFEST.stages
        ),
    )
    with pytest.raises(MissingCapabilityError, match=r"fs\.publish_snapshot"):
        WorkflowRuntime(
            manifest=manifest,
            tools=ToolRegistry([]),
            stage_executor=_ScriptedExecutor(),
        )


# ---------------------------------------------------------------------------
# Frozen ABI vectors
# ---------------------------------------------------------------------------

VECTOR_FORMAT = "nemoir.w2-commit-publication-vectors/0.1"
VECTOR_FIXTURE = (
    Path(__file__).resolve().parent
    / "vectors"
    / "contract"
    / ("w2-commit-publication-vectors.json")
)
UPDATE_ENV = "NEMOIR_UPDATE_W2_VECTORS"

VECTOR_RUN_ID = "w2-publish-vector"
VECTOR_IR_SHA256 = "sha256:" + "ab" * 32
VECTOR_SUBJECT_VERSION = "sha256:" + "cd" * 32
VECTOR_STAGE_ID = "PublishAccepted"
VECTOR_CLASS_ID = "candidate"
VECTOR_DESTINATION = "published/candidate"
VECTOR_TREE: dict[str, bytes] = {
    "bin/run.sh": b"#!/bin/sh\necho ok\n",
    "src/a.py": b"a\n",
}


def _vector_snapshot() -> PublishedSnapshot:
    entries = (
        Nm1Entry.from_bytes("bin/run.sh", VECTOR_TREE["bin/run.sh"], executable=True),
        Nm1Entry.from_bytes("src/a.py", VECTOR_TREE["src/a.py"]),
    )
    return PublishedSnapshot(
        class_id=VECTOR_CLASS_ID,
        subject_version=VECTOR_SUBJECT_VERSION,
        entries=entries,
        contents=MappingProxyType(dict(VECTOR_TREE)),
    )


def _vector_records() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="nemoir-p6-vector-") as raw:
        workspace = Path(raw) / "work"
        workspace.mkdir()
        mediator = PublicationMediator(
            run_id=VECTOR_RUN_ID,
            ir_sha256=VECTOR_IR_SHA256,
            workspace_root=workspace,
        )
        snapshot = _vector_snapshot()
        dispatched = mediator.publish(
            stage_id=VECTOR_STAGE_ID, snapshot=snapshot, destination=VECTOR_DESTINATION
        )
        with pytest.raises(CommitPublicationError) as failed:
            mediator.publish(
                stage_id=VECTOR_STAGE_ID, snapshot=snapshot, destination=VECTOR_DESTINATION
            )
        failed_effect = cast("EffectRecord", failed.value.effect_record)

    descriptor = PublicationDescriptor(
        schema=PUBLICATION_SCHEMA,
        ir_sha256=VECTOR_IR_SHA256,
        run_id=VECTOR_RUN_ID,
        stage_id=VECTOR_STAGE_ID,
        subject_class=VECTOR_CLASS_ID,
        subject_version=VECTOR_SUBJECT_VERSION,
        destination=VECTOR_DESTINATION,
    )
    assert dispatched.effect_id == descriptor.publication_id
    assert failed_effect.effect_id == descriptor.publication_id
    classes = MappingProxyType(
        {
            VECTOR_CLASS_ID: ClassCommitOutcome(
                subject_version=VECTOR_SUBJECT_VERSION, verifier="FinalValidate"
            )
        }
    )
    admitted = CommitResult(
        status="admitted",
        run_id=VECTOR_RUN_ID,
        ir_sha256=VECTOR_IR_SHA256,
        classes=classes,
        effects=(dispatched,),
    )
    publication_error = CommitResult(
        status="error",
        run_id=VECTOR_RUN_ID,
        ir_sha256=VECTOR_IR_SHA256,
        classes=classes,
        effects=(failed_effect,),
        diagnostic=DIAGNOSTIC_PUBLICATION_FAILURE,
    )
    body_error = CommitResult(
        status="error",
        run_id=VECTOR_RUN_ID,
        ir_sha256=VECTOR_IR_SHA256,
        classes=classes,
        effects=(),
        diagnostic=DIAGNOSTIC_COMMIT_BODY_FAILURE,
    )
    return {
        "format": VECTOR_FORMAT,
        "ir_sha256": VECTOR_IR_SHA256,
        "run_id": VECTOR_RUN_ID,
        "publication": {
            "descriptor": descriptor.to_record(),
            "publication_id": descriptor.publication_id,
            "dispatched": dispatched.to_record(),
            "failed": failed_effect.to_record(),
        },
        "commit_result": {
            "admitted": admitted.to_record(),
            "publication_error": publication_error.to_record(),
            "body_error": body_error.to_record(),
        },
    }


def test_publication_vectors_are_stable() -> None:
    """Recompute the checked-in ABI vectors from real mediator dispatches.

    Run with ``NEMOIR_UPDATE_W2_VECTORS=1`` to regenerate after a deliberate,
    reviewed semantics change; otherwise the checked-in bytes must match.
    """
    computed = _vector_records()
    serialized = json.dumps(computed, indent=2, sort_keys=True) + "\n"
    if os.environ.get(UPDATE_ENV) == "1":
        VECTOR_FIXTURE.write_text(serialized, encoding="utf-8")
    assert VECTOR_FIXTURE.read_text(encoding="utf-8") == serialized
