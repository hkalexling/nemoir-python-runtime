"""W2 P7: contract decisions projected into ``.nemotrace`` archives.

The execution plan's P7 pass condition is that generated proof runs produce
self-verifying archives that collectively contain every required contract
outcome, each under its own run identity and the same generated-artifact
canonical IR hash, while existing trace tests stay green. This suite opens the
produced ``.nemotrace`` files (never a live object) and asserts:

* every ``nemoir.contract/v1`` record passes the dedicated annotation schema,
  carries the archive's own ``manifest.trace_id``, and names the archive
  provenance ``ir_sha256``;
* separate generated executions/archives cover an admitted A/A commit, a
  denied A/B commit, a denied confirmation/dispatch A/B, and an external
  dispatch outcome recorded separately from permit consumption;
* every archive is internally bound to its own run identity while all runs of
  one generated artifact carry the same canonical ``ir_sha256``;
* record order inside each execution follows the decisions enforced; and
* forbidden raw values, trusted absolute roots, write contents, and opaque
  snapshot handles stay out of every cleartext entry.

The standalone W1 ledger remains the focused proof oracle; these tests prove
the archive is the user-visible evidence path. A pre-entry denial terminates
its execution and commits are terminal, so no test asks one run for both an
admitted and a denied commit.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable

import pytest  # type: ignore[import-untyped]
from jsonschema import Draft202012Validator, FormatChecker  # type: ignore[import-untyped]
from referencing import Registry, Resource  # type: ignore[import-untyped]

from nemoir_runtime import (
    ContractDeniedError,
    ContractEnforcement,
    ContractHostConfig,
    ContractSpec,
    ContractStageSpec,
    ContractTrace,
    EffectMediator,
    PolicyDeniedError,
    PublicationTraceError,
    SnapshotHandle,
    SnapshotStore,
    SubjectProvider,
    Tool,
    ToolContext,
    ToolRegistry,
    WorkflowManifest,
    WorkflowRuntime,
)
from nemoir_runtime.canonical import sha256_tag, to_canonical_bytes
from nemoir_runtime.contract_trace import (
    CONTRACT_NAMESPACE,
    KIND_COMMIT_DECISION,
    KIND_EFFECT_CONFIRMATION,
    KIND_EFFECT_DESCRIPTOR,
    KIND_EFFECT_DISPATCH,
    KIND_EFFECT_RESULT,
    KIND_INVALIDATION,
    KIND_PUBLICATION_DESCRIPTOR,
    KIND_PUBLICATION_RESULT,
    KIND_SUBJECT_SNAPSHOT,
    KIND_VERIFIER_EVIDENCE,
    ContractTraceError,
    validate_contract_record,
)
from nemoir_runtime.errors import ToolInvocationError
from nemoir_runtime.models import ModelResponse
from nemoir_runtime.publication import PublicationOptions, scan_publication
from nemoir_runtime.subjects import capture_source_tree, select_entries, subject_version
from nemoir_runtime.trace import (
    HostProvenance,
    TraceConfig,
    TraceError,
    TraceRecorder,
    _scan_strings,  # type: ignore[reportPrivateUsage] - the scanner is the unit under test
    _SecretRegistry,  # type: ignore[reportPrivateUsage] - the scanner is the unit under test
    read_archive_entries,
    verify_archive,
    write_trace_archive,
)

REPO_ROOT = Path(__file__).parents[3]
# ``NEMOIR_NEMO_BIN`` lets a worker test a compiler built in its own target dir.
NEMO_BIN = Path(
    os.environ.get("NEMOIR_NEMO_BIN") or REPO_ROOT / "compiler" / "target" / "debug" / "nemo"
)
FROZEN_CONTRACT_FIXTURES = (
    REPO_ROOT / "compiler" / "crates" / "nemoir-dsl-fe" / "tests" / "fixtures" / "contract"
)
SCHEMA_DIR = Path(__file__).resolve().parent / "vectors" / "schema"
CONTRACT_VECTORS = (
    Path(__file__).resolve().parent / "vectors" / "contract" / "w2-contract-archive-vectors.json"
)

FIXED_TIME = datetime(2026, 9, 24, 1, 2, 3, tzinfo=UTC)
FIXED_TRACE_ID = "0123456789abcdef0123456789abcdef"
VECTOR_IR_SHA256 = "sha256:" + "ab" * 32
SECRET = "w2p7-seeded-secret-value"  # noqa: S105 - synthetic seeded value, not a credential

# Local runs skip when the compiler binary has not been built; the meta CI job
# sets this variable so a clean checkout that forgot to build `nemo` fails
# loudly instead of silently skipping the generated-path archive suite.
if os.environ.get("NEMOIR_REQUIRE_GENERATED_TESTS") == "1" and not NEMO_BIN.exists():
    msg = (
        "NEMOIR_REQUIRE_GENERATED_TESTS=1 but the compiler binary is missing at "
        f"{NEMO_BIN}; build it with `cargo build` in compiler/ before running "
        "this suite"
    )
    raise RuntimeError(msg)

requires_nemo: Any = pytest.mark.skipif(  # type: ignore[reportUnknownMemberType,reportUnknownVariableType]
    not NEMO_BIN.exists(),
    reason="compiler binary not built (cargo build in compiler/)",
)

# ---------------------------------------------------------------------------
# Sources (mirroring the P5/P6 generated substrates)
# ---------------------------------------------------------------------------

VALID_SOURCE = """\
workflow p7_valid {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply the patch."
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
    prompt: "Accept the verified candidate."
  }

  stage @exit Reject {
    prompt: "Reject the candidate."
  }
}
"""

EFFECT_SOURCE = """\
workflow p7_effect {
  input { task: string }

  policy {
    before fs.write(path, content) requires user.confirm
  }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Propose {
    prompt: "Write the patch."
    invalidates: candidate
    requires: fs.write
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

PUBLISH_SOURCE = """\
workflow p7_publish {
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

TWO_POLICY_SOURCE = """\
workflow p7_two_policies {
  input { task: string }

  policy {
    before fs.write(path) requires user.confirm
    before fs.write(path, content) requires user.confirm
  }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Propose {
    prompt: "Write the patch."
    invalidates: candidate
    requires: fs.write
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

TWO_CLASS_ERROR_SOURCE = """\
workflow p7_two_class_error {
  input { task: string }

  contract {
    subject alpha = source_tree(root: workspace, include: ["alpha/**"])
    subject beta = source_tree(root: workspace, include: ["beta/**"])
  }

  stage @entry Apply {
    prompt: "Apply."
    invalidates: alpha, beta
    transition else => VerifyA
  }

  stage @verifier(alpha) VerifyA {
    exec: os.shell(command: "./verify-a")
    output: { passed: bool }
    transition else => VerifyB
  }

  stage @verifier(beta) VerifyB {
    exec: os.shell(command: "./verify-b")
    // Review-1 fix U1: a verifier holding os.shell is inferred to invalidate
    // the other classes; ./verify-b only reads beta/**.
    preserves: alpha
    output: { passed: bool }
    transition if VerifyA.passed and VerifyB.passed => Commit
    transition else => Reject
  }

  stage @exit @commit(alpha, beta) Commit {
    binding: snapshot_handle
    exec: os.shell(command: "./commit")
    unbound_effect: os.shell
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

TREE_A: dict[str, bytes] = {"src/a.py": b"a\n", "src/b.py": b"b\n"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validators() -> dict[str, Any]:
    documents = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(SCHEMA_DIR.glob("*.schema.json"))
    }
    raw_registry: Any = Registry()  # type: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    registry: Any = raw_registry.with_resources(
        [(doc["$id"], Resource.from_contents(doc)) for doc in documents.values()]
    )
    return {
        name: Draft202012Validator(doc, registry=registry, format_checker=FormatChecker())
        for name, doc in documents.items()
    }


def _open_contract_archive(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify one archive and return (manifest, contract payloads) in order.

    Every ledger line is checked against the strict public-event schema and
    every ``nemoir.contract/v1`` payload against the dedicated annotation
    schema, so an archive that verifies here is self-consistent at the wire
    level, not only at the runtime object level.
    """
    validators = _validators()
    report = verify_archive(path)
    assert report.ok, report.errors
    entries = read_archive_entries(path)
    manifest = json.loads(entries["manifest.json"].decode("utf-8"))
    validators["manifest.schema.json"].validate(manifest)
    summary = json.loads(entries["public/summary.json"].decode("utf-8"))
    validators["summary.schema.json"].validate(summary)
    payloads: list[dict[str, Any]] = []
    for line in entries["public/events.ndjson"].split(b"\n"):
        if not line.strip():
            continue
        event = json.loads(line.decode("utf-8"))
        validators["public-event.schema.json"].validate(event)
        assert event["run_id"] == manifest["trace_id"]
        annotation = event.get("annotation")
        if not isinstance(annotation, dict):
            continue
        assert annotation["namespace"] == CONTRACT_NAMESPACE
        payload = cast("dict[str, Any]", annotation["payload"])
        validators["contract-annotation.schema.json"].validate(payload)
        assert payload["run_id"] == manifest["trace_id"]
        assert payload["ir_sha256"] == manifest["workflow"]["ir_sha256"]
        payloads.append(payload)
    return manifest, payloads


def _kinds(payloads: list[dict[str, Any]]) -> list[str]:
    return [str(payload["kind"]) for payload in payloads]


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def _compile_nemo(source: str, out_dir: Path, name: str) -> None:
    source_path = out_dir.parent / f"{name}.nemo"
    source_path.write_text(source, encoding="utf-8")
    subprocess.run(  # noqa: S603 - the binary path is controlled by the test
        [str(NEMO_BIN), "compile", str(source_path), "--target", "python", "-o", str(out_dir)],
        check=True,
        capture_output=True,
    )


def _compile_fixture(fixture: str, out_dir: Path) -> None:
    subprocess.run(  # noqa: S603 - the binary path is controlled by the test
        [
            str(NEMO_BIN),
            "compile",
            str(FROZEN_CONTRACT_FIXTURES / fixture),
            "--target",
            "python",
            "-o",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
    )


def _load_package(out_dir: Path, package_name: str) -> Any:
    import importlib  # noqa: PLC0415 - the generated package path exists only per test

    for mod_name in list(sys.modules):
        if mod_name == package_name or mod_name.startswith(f"{package_name}."):
            del sys.modules[mod_name]
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    return cast("Any", importlib.import_module(package_name))


def _contract_of(package: Any) -> Any:
    return package.CONTRACT


def _manifest_of(package: Any) -> Any:
    return package.WORKFLOW_MANIFEST


def _expected_version(tree: Path, contract: Any) -> str:
    provider = contract.subject_providers[0]
    capture = capture_source_tree(tree, provider)
    return subject_version(provider, select_entries(provider, capture.entries))


def _host_config(tmp_path: Path, tree: Path) -> ContractHostConfig:
    return ContractHostConfig(
        roots={"workspace": tree},
        effect_workspace_root=tmp_path / "work",
    )


def _recorder_for(
    path: Path,
    contract: Any,
    *,
    trace_id: str = FIXED_TRACE_ID,
    secrets: tuple[str, ...] = (),
) -> TraceRecorder:
    return TraceRecorder.create(
        path,
        profile="audit",
        provenance=HostProvenance(
            frontend="nemo_dsl",
            target="python",
            compiler_version="0.1.9",
            ir_version="0.1",
            ir_sha256=contract.ir_sha256,
        ),
        secrets=secrets,
        trace_id=trace_id,
        clock=lambda: FIXED_TIME,
    )


class _ContentModel:
    """Content-only fake adapter: ``{}`` for stages that declare no writes."""

    async def complete(self, request: Any) -> ModelResponse:
        del request
        return ModelResponse(content="{}")


async def _passing_shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
    del command, ctx
    return {"passed": True}


def _shell_tool(handler: Any) -> Tool:
    return Tool(
        name="shell",
        capability="os.shell",
        description="deterministic verifier",
        input_schema={"command": str},
        handler=handler,
        output_schema={"passed": bool},
    )


def _write_tool(handler: Any) -> Tool:
    return Tool(
        name="write_file",
        capability="fs.write",
        description="whole-file write",
        input_schema={"path": Path, "content": str},
        handler=handler,
    )


def _confirm_tool(handler: Any) -> Tool:
    return Tool(
        name="confirm",
        capability="user.confirm",
        description="confirmation",
        input_schema={"message": str},
        handler=handler,
    )


def _verify_candidate(enforcement: ContractEnforcement) -> None:
    session = enforcement.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert session is not None
    with session:
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=session,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )


# ---------------------------------------------------------------------------
# 1. Admitted A/A through the generated Agent (auto-projected ledger)
# ---------------------------------------------------------------------------


@requires_nemo
def test_generated_admitted_run_projects_every_decision(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p7_valid")
    package = _load_package(out_dir, "p7_valid")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=_host_config(tmp_path, tree),
        # No contract_trace_factory: the runtime owns the canonical ledger and
        # projects it into the archive, which is the P7 evidence path.
        trace=TraceConfig(path=tmp_path / "admitted.nemotrace", trace_id=FIXED_TRACE_ID),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"

    manifest, payloads = _open_contract_archive(tmp_path / "admitted.nemotrace")
    contract = _contract_of(package)
    assert manifest["workflow"]["ir_sha256"] == contract.ir_sha256
    # Enforcement order: Apply's invalidation, Evaluate's snapshot then
    # evidence, and Accept's admitted commit decision.
    assert _kinds(payloads) == [
        KIND_INVALIDATION,
        KIND_SUBJECT_SNAPSHOT,
        KIND_VERIFIER_EVIDENCE,
        KIND_COMMIT_DECISION,
    ]
    invalidation = payloads[0]
    assert invalidation["class_id"] == "candidate"
    assert invalidation["stage_id"] == "Apply"
    snapshot = payloads[1]
    assert snapshot["subject_version"] == _expected_version(tree, contract)
    assert snapshot["entry_count"] == 2
    evidence = payloads[2]
    assert evidence["verifier_id"] == "Evaluate"
    assert evidence["subject_version"] == snapshot["subject_version"]
    decision = payloads[3]
    assert decision["outcome"] == "admitted"
    assert decision["binding"] == "snapshot_handle"
    # The summary is derived from the same projected records.
    entries = read_archive_entries(tmp_path / "admitted.nemotrace")
    summary = json.loads(entries["public/summary.json"].decode("utf-8"))
    assert summary["contract_record_count"] == len(payloads)
    assert summary["contract_counts_by_kind"] == {
        KIND_COMMIT_DECISION: 1,
        KIND_INVALIDATION: 1,
        KIND_SUBJECT_SNAPSHOT: 1,
        KIND_VERIFIER_EVIDENCE: 1,
    }


# ---------------------------------------------------------------------------
# 2. Denied A/B admission-boundary oracle archive
# ---------------------------------------------------------------------------


@requires_nemo
def test_denied_ab_archive_is_bound_and_terminal(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_fixture("omitted_invalidation_ab.nemo", out_dir)
    package = _load_package(out_dir, "omitted_invalidation_ab")
    contract = _contract_of(package)
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    recorder = _recorder_for(tmp_path / "denied-ab.nemotrace", contract)
    recorder.begin_run(_manifest_of(package))
    ledger = ContractTrace(run_id="run-denied-ab", ir_sha256=contract.ir_sha256)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": tree}),
        run_id="run-denied-ab",
        trace=ledger,
    )
    version_a = _expected_version(tree, contract)
    _verify_candidate(enforcement)

    # Undeclared replacement of candidate A with candidate B: the generated
    # commit path can never present B, so the admission boundary is the oracle.
    (tree / "src" / "a.py").write_bytes(b"revised\n")
    store = enforcement.store
    assert store is not None
    provider = enforcement.contract.subject_providers[0]
    handle_b = store.create_snapshot("candidate", provider, tree)
    version_b = store.describe(handle_b).subject_version
    assert version_b != version_a
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
            candidate=handle_b,
        )
    assert denied.value.diagnostic == "NIR-EC012"

    recorder.project_contract_trace(ledger)
    recorder.finish_run("failed")
    manifest, payloads = _open_contract_archive(tmp_path / "denied-ab.nemotrace")
    assert manifest["status"] == "failed"
    decisions = [p for p in payloads if p["kind"] == KIND_COMMIT_DECISION]
    # The denial is the only commit outcome: a denied commit terminates the
    # execution, so no admitted decision exists in this archive.
    assert [(d["outcome"], d["diagnostic"]) for d in decisions] == [
        ("denied", "NIR-EC012"),
    ]
    denied_decision = decisions[0]
    assert denied_decision["expected_subject_version"] == version_a
    assert denied_decision["observed_subject_version"] == version_b
    # The denied execution never publishes and carries no foreign identity.
    assert KIND_PUBLICATION_RESULT not in _kinds(payloads)
    assert all(payload["run_id"] == manifest["trace_id"] for payload in payloads)


# ---------------------------------------------------------------------------
# 3. Denied confirmation/dispatch A/B through the generated manifest
# ---------------------------------------------------------------------------


@requires_nemo
def test_denied_effect_ab_archive_covers_confirmation_and_dispatch(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    # The mediated effect workspace root must contain the subject tree, so the
    # ``fs.write`` path resolves under the trusted root.
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    write_calls: list[dict[str, Any]] = []
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        # The concrete argument is replaced after the descriptor was shown:
        # the W1 A/B substitution under the generated binding.
        call_args["path"] = tree / "src" / "b.py"
        return True

    async def write_fn(*, path: Path, content: str, ctx: ToolContext) -> None:
        del ctx
        write_calls.append({"path": path, "content": content})

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    recorder = _recorder_for(tmp_path / "denied-effect.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(write_fn),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=None,
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    assert denied.value.diagnostic == "NIR-EC015"
    assert write_calls == []

    manifest, payloads = _open_contract_archive(tmp_path / "denied-effect.nemotrace")
    assert manifest["status"] == "failed"
    kinds = _kinds(payloads)
    assert KIND_EFFECT_CONFIRMATION in kinds
    assert KIND_EFFECT_DISPATCH in kinds
    confirmation = next(p for p in payloads if p["kind"] == KIND_EFFECT_CONFIRMATION)
    assert confirmation["outcome"] == "approved"
    dispatch = next(p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH)
    assert dispatch["outcome"] == "denied"
    assert dispatch["diagnostic"] == "NIR-EC015"
    # The denied dispatch never reached the handler, so no external outcome
    # record exists; ``consumed`` is not success.
    assert KIND_EFFECT_RESULT not in kinds
    assert KIND_COMMIT_DECISION not in kinds


# ---------------------------------------------------------------------------
# 4. External dispatch outcome recorded separately from consumption
# ---------------------------------------------------------------------------


@requires_nemo
def test_external_dispatch_outcome_is_separate_from_consumption(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def failing_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx
        message = "write failed"
        raise RuntimeError(message)

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    def _run(
        name: str, handler: Any, *, expect_failure: bool = False
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        recorder = _recorder_for(tmp_path / name, contract)
        runtime = WorkflowRuntime(
            manifest=_manifest_of(package),
            tools=ToolRegistry(
                [
                    _write_tool(handler),
                    _confirm_tool(confirm_fn),
                    _shell_tool(_passing_shell),
                ]
            ),
            stage_executor=_EffectExecutor(),
            contract=contract,
            host_config=_host_config(tmp_path, tree),
        )
        if expect_failure:
            with pytest.raises(ToolInvocationError):
                asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
        else:
            asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
        return _open_contract_archive(tmp_path / name)

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    manifest, payloads = _run("effect-ok.nemotrace", succeeding_write)
    dispatch = next(p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH)
    result = next(p for p in payloads if p["kind"] == KIND_EFFECT_RESULT)
    assert dispatch["outcome"] == "consumed"
    assert result["outcome"] == "succeeded"
    assert result["effect_id"] == dispatch["effect_id"]
    assert result["permit_id"] == dispatch["permit_id"]
    assert result["error"] is None
    # Consumption precedes the external result in enforcement order.
    assert _kinds(payloads).index(KIND_EFFECT_DISPATCH) < _kinds(payloads).index(KIND_EFFECT_RESULT)
    assert manifest["status"] == "complete"

    failed_manifest, failed_payloads = _run(
        "effect-fail.nemotrace", failing_write, expect_failure=True
    )
    failed_dispatch = next(p for p in failed_payloads if p["kind"] == KIND_EFFECT_DISPATCH)
    failed_result = next(p for p in failed_payloads if p["kind"] == KIND_EFFECT_RESULT)
    # The permit was consumed (mediation succeeded) and the handler still
    # failed: the two records cannot be conflated.
    assert failed_dispatch["outcome"] == "consumed"
    assert failed_result["outcome"] == "failed"
    assert failed_result["error"] == "tool_invocation"
    assert failed_manifest["status"] == "failed"


@requires_nemo
def test_external_success_survives_a_tool_result_recorder_failure(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A later recorder failure must not drop a known external success.

    The handler has already returned when the external outcome is known, so it
    is recorded before the generic tool-result event. A recorder failure on
    that later event therefore leaves a failed archive that still carries
    ``effect_result: succeeded`` next to ``effect_dispatch: consumed`` instead
    of an unexplained consumption (review round 1).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    calls = {"count": 0}

    def failing_record_tool_result(*_args: Any, **_kwargs: Any) -> None:
        # The confirmation call records its result first; fail on the write
        # call so the effect has already been consumed when the recorder dies.
        calls["count"] += 1
        if calls["count"] >= 2:
            msg = "tool result recorder failed"
            raise RuntimeError(msg)

    monkeypatch.setattr(TraceRecorder, "record_tool_result", failing_record_tool_result)
    recorder = _recorder_for(tmp_path / "recorder-failure.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(RuntimeError, match="tool result recorder failed"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))

    manifest, payloads = _open_contract_archive(tmp_path / "recorder-failure.nemotrace")
    assert manifest["status"] == "failed"
    kinds = _kinds(payloads)
    assert KIND_EFFECT_DISPATCH in kinds
    dispatch = next(p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH)
    result = next(p for p in payloads if p["kind"] == KIND_EFFECT_RESULT)
    assert dispatch["outcome"] == "consumed"
    assert result["outcome"] == "succeeded"
    assert result["effect_id"] == dispatch["effect_id"]
    assert result["permit_id"] == dispatch["permit_id"]
    # Consumption still precedes the external outcome in enforcement order.
    assert kinds.index(KIND_EFFECT_DISPATCH) < kinds.index(KIND_EFFECT_RESULT)


@requires_nemo
def test_handler_failure_survives_a_tool_error_recorder_failure(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The handler error and its external outcome must both survive.

    ``record_tool_error`` used to run before the failed ``effect_result``, so a
    recorder failure replaced the handler error and left the consumed permit
    with no outcome record. The effect result is recorded first and the
    recorder failure is secondary (review round 3).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def failing_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx
        msg = "handler failed"
        raise RuntimeError(msg)

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    def failing_record_tool_error(*_args: Any, **_kwargs: Any) -> None:
        msg = "tool error recorder failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(TraceRecorder, "record_tool_error", failing_record_tool_error)
    recorder = _recorder_for(tmp_path / "tool-error-recorder.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(failing_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(ToolInvocationError, match="handler failed"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))

    manifest, payloads = _open_contract_archive(tmp_path / "tool-error-recorder.nemotrace")
    assert manifest["status"] == "failed"
    dispatch = next(p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH)
    result = next(p for p in payloads if p["kind"] == KIND_EFFECT_RESULT)
    assert dispatch["outcome"] == "consumed"
    assert result["outcome"] == "failed"
    assert result["error"] == "tool_invocation"
    assert result["effect_id"] == dispatch["effect_id"]


@requires_nemo
def test_event_sink_failure_records_a_not_dispatched_outcome(tmp_path: Path) -> None:
    """A consumed permit always gets an external outcome, even without a handler.

    The permits are consumed before ``tool_call_started`` is emitted (so an
    ``NIR-EC015`` denial cannot look like a started call). If the live event
    sink raised there, the handler never ran and the archive showed
    ``effect_dispatch: consumed`` with no ``effect_result``; the failure path
    now records a distinct ``failed``/``not_dispatched`` outcome (review
    round 5).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    class _FailingStartedSink:
        async def __call__(self, event: Any) -> None:
            # Only the mediated write's start fails: the confirmation call
            # emits its own tool_call_started before the permit exists.
            if event.kind == "tool_call_started" and event.capability == "fs.write":
                msg = "sink refuses tool_call_started"
                raise RuntimeError(msg)

    recorder = _recorder_for(tmp_path / "not-dispatched.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(RuntimeError, match="sink refuses tool_call_started"):
        asyncio.run(
            runtime.run(
                {"task": "t"},
                trace_recorder=recorder,
                event_sink=_FailingStartedSink(),
            )
        )

    manifest, payloads = _open_contract_archive(tmp_path / "not-dispatched.nemotrace")
    assert manifest["status"] == "failed"
    dispatch = next(p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH)
    result = next(p for p in payloads if p["kind"] == KIND_EFFECT_RESULT)
    assert dispatch["outcome"] == "consumed"
    assert result["outcome"] == "failed"
    assert result["error"] == "not_dispatched"
    assert result["effect_id"] == dispatch["effect_id"]
    assert result["permit_id"] == dispatch["permit_id"]


@requires_nemo
def test_dispatch_record_failure_leaves_the_permit_unconsumed(tmp_path: Path) -> None:
    """A failed ``effect_dispatch`` write must not leave a consumed permit.

    The consumed decision is recorded before the permit state moves, inside a
    rollback scope. A host sink that raises on ``effect_dispatch`` after the
    archive half wrote used to leave the archive certifying a consumed permit
    and the runtime then recorded ``failed``/``not_dispatched`` for it; if the
    archive half itself failed, the ledger held an ``effect_result`` with no
    ``effect_dispatch`` and still verified. The failed write now rolls the
    provisional archive record back and leaves the permit unconsumed, so no
    outcome is recorded for a dispatch decision that never took effect
    (review round 16).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    class _FailingDispatchSink(ContractTrace):
        def effect_dispatch(self, **kwargs: Any) -> None:
            del kwargs
            msg = "sink refuses effect_dispatch"
            raise RuntimeError(msg)

    recorder = _recorder_for(tmp_path / "dispatch-fail.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=lambda run_id: _FailingDispatchSink(
            run_id=run_id, ir_sha256=contract.ir_sha256
        ),
    )
    with pytest.raises(RuntimeError, match="sink refuses effect_dispatch"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))

    manifest, payloads = _open_contract_archive(tmp_path / "dispatch-fail.nemotrace")
    assert manifest["status"] == "failed"
    kinds = _kinds(payloads)
    # The approval was recorded; the consumed dispatch decision was rolled
    # back with the failed write, and no external outcome exists for a permit
    # the runtime never consumed.
    assert KIND_EFFECT_CONFIRMATION in kinds
    assert KIND_EFFECT_DISPATCH not in kinds
    assert KIND_EFFECT_RESULT not in kinds


@requires_nemo
def test_archive_side_dispatch_failure_leaves_no_outcome(tmp_path: Path, monkeypatch: Any) -> None:
    """An archive that cannot record the consumed dispatch records no outcome.

    The runtime-owned archive ledger is the composite sink's first half. When
    the ledger itself refuses the ``effect_dispatch`` write, the permit used
    to be marked consumed before the write, so the pre-handler failure path
    recorded ``failed``/``not_dispatched`` and the ledger verified with an
    ``effect_result`` and no ``effect_dispatch`` (review round 16). The
    decision is now recorded before the permit state moves, so the failed
    write leaves the permit unconsumed, the handler is never dispatched, and
    no archive can pair an outcome with a missing dispatch decision.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}
    write_calls: list[dict[str, Any]] = []

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def write_fn(*, path: Path, content: str, ctx: ToolContext) -> None:
        del ctx
        write_calls.append({"path": path, "content": content})

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    def failing_effect_dispatch(*_args: Any, **_kwargs: Any) -> None:
        msg = "archive ledger refuses the dispatch decision"
        raise RuntimeError(msg)

    monkeypatch.setattr(ContractTrace, "effect_dispatch", failing_effect_dispatch)
    recorder = _recorder_for(tmp_path / "archive-dispatch-fail.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(write_fn),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(RuntimeError, match="refuses the dispatch decision"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    assert write_calls == []

    manifest, payloads = _open_contract_archive(tmp_path / "archive-dispatch-fail.nemotrace")
    assert manifest["status"] == "failed"
    kinds = _kinds(payloads)
    assert KIND_EFFECT_CONFIRMATION in kinds
    assert KIND_EFFECT_DISPATCH not in kinds
    assert KIND_EFFECT_RESULT not in kinds


@requires_nemo
def test_confirmation_write_failure_leaves_no_certified_approval(tmp_path: Path) -> None:
    """A failed confirmation write must not certify an undelivered permit.

    ``issue_permit`` registered the permit and wrote
    ``effect_confirmation: approved`` before returning it. A host sink that
    raised on that write (after the archive half stored it) left the archive
    certifying an approval and a permit ID the caller never received. The
    approval is now recorded before the permit is registered, inside a
    rollback scope, so the failed write rolls the archive record back, leaves
    no orphan permit, and the run aborts before the handler is dispatched
    (review round 16).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    write_calls: list[dict[str, Any]] = []

    class _FailingConfirmationSink(ContractTrace):
        def effect_confirmation(self, **kwargs: Any) -> None:
            del kwargs
            msg = "host sink refuses effect_confirmation"
            raise RuntimeError(msg)

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def write_fn(*, path: Path, content: str, ctx: ToolContext) -> None:
        del ctx
        write_calls.append({"path": path, "content": content})

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool(
                    "fs.write",
                    {"path": tree / "src" / "a.py", "content": "a\n"},
                    tool_name="write_file",
                )
            return {}

    recorder = _recorder_for(tmp_path / "confirmation-fail.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(write_fn),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=lambda run_id: _FailingConfirmationSink(
            run_id=run_id, ir_sha256=contract.ir_sha256
        ),
    )
    with pytest.raises(RuntimeError, match="refuses effect_confirmation"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    assert write_calls == []

    manifest, payloads = _open_contract_archive(tmp_path / "confirmation-fail.nemotrace")
    assert manifest["status"] == "failed"
    kinds = _kinds(payloads)
    assert KIND_EFFECT_DESCRIPTOR in kinds
    assert KIND_EFFECT_CONFIRMATION not in kinds
    assert KIND_EFFECT_DISPATCH not in kinds
    assert KIND_EFFECT_RESULT not in kinds


@requires_nemo
def test_prepared_descriptor_write_failure_leaves_no_orphan_decision(tmp_path: Path) -> None:
    """A failed prepared write must not leave a decision the caller never got.

    ``EffectMediator.prepare`` wrote ``effect_descriptor: prepared`` before
    returning the descriptor, without the rollback scope used by confirmation
    and dispatch. A host sink that raised on that write (after the archive
    half stored it) left a schema-valid prepared record in the archive for a
    descriptor the caller never received. The write is now wrapped in the
    same rollback scope, so the failed write rolls the provisional archive
    record back and the failed archive carries no orphan decision (review
    round 20).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    write_calls: list[dict[str, Any]] = []

    class _FailingPreparedSink(ContractTrace):
        def effect_descriptor(self, **kwargs: Any) -> None:
            if kwargs.get("outcome") == "prepared":
                msg = "host sink refuses effect_descriptor"
                raise RuntimeError(msg)
            super().effect_descriptor(**kwargs)

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def write_fn(*, path: Path, content: str, ctx: ToolContext) -> None:
        del ctx
        write_calls.append({"path": path, "content": content})

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool(
                    "fs.write",
                    {"path": tree / "src" / "a.py", "content": "a\n"},
                    tool_name="write_file",
                )
            return {}

    recorder = _recorder_for(tmp_path / "prepared-fail.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(write_fn),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=lambda run_id: _FailingPreparedSink(
            run_id=run_id, ir_sha256=contract.ir_sha256
        ),
    )
    with pytest.raises(RuntimeError, match="refuses effect_descriptor"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    assert write_calls == []

    manifest, payloads = _open_contract_archive(tmp_path / "prepared-fail.nemotrace")
    assert manifest["status"] == "failed"
    kinds = _kinds(payloads)
    # No prepared decision survived for a descriptor the caller never
    # received, and nothing downstream of it was recorded either.
    assert KIND_EFFECT_DESCRIPTOR not in kinds
    assert KIND_EFFECT_CONFIRMATION not in kinds
    assert KIND_EFFECT_DISPATCH not in kinds
    assert KIND_EFFECT_RESULT not in kinds


@requires_nemo
def test_archive_side_publication_result_failure_refuses_finalization(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A dispatched publication whose outcome cannot be recorded is incomplete.

    The publication mediator writes the descriptor before the atomic rename
    and the outcome after it. When the archive ledger refuses the
    ``publication_result`` write after the rename completed, the run preserved
    the ``PublicationTraceError`` but still finalized a verified failed
    archive that showed the publication descriptor with no outcome (review
    round 17). The lost outcome now marks the archive incomplete, so
    finalization refuses: the destination (already published) and the terminal
    record stay intact, but no archive is written that omits the dispatched
    outcome.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p7_publish")
    package = _load_package(out_dir, "p7_publish")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    def failing_publication_result(*_args: Any, **_kwargs: Any) -> None:
        msg = "archive ledger refuses publication_result"
        raise RuntimeError(msg)

    monkeypatch.setattr(ContractTrace, "publication_result", failing_publication_result)
    source = tmp_path / "publication-trace-fail.nemotrace"
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=_host_config(tmp_path, tree),
        trace=TraceConfig(path=source, trace_id=FIXED_TRACE_ID),
    )
    with pytest.raises(PublicationTraceError) as failed:
        asyncio.run(agent.run(package.AgentInput(task="t")))
    assert failed.value.diagnostic == "NIR-EC021"
    assert any("refusing to finalize" in note for note in getattr(failed.value, "__notes__", []))
    # The rename completed before the failed outcome write, so the destination
    # exists; the archive must not certify a descriptor with no outcome.
    assert (tmp_path / "work" / "published" / "candidate").is_dir()
    assert not source.exists()


@requires_nemo
def test_lost_denial_decision_refuses_finalization(tmp_path: Path, monkeypatch: Any) -> None:
    """A denial the archive cannot record must refuse finalization.

    The runtime constructs the denial before writing its ``commit_decision``,
    so a failed write stays a note on the denial (review round 11). When the
    archive ledger did not receive the record, the run still finalized a
    verified failed archive with no commit decision at all (review round 17).
    The lost write now marks the archive incomplete: the denial remains the
    authoritative failure and no archive is written, instead of an archive
    that omits an enforced denial.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p7_valid")
    package = _load_package(out_dir, "p7_valid")
    contract = _contract_of(package)
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    def failing_commit_decision(*_args: Any, **_kwargs: Any) -> None:
        msg = "archive ledger refuses commit_decision"
        raise RuntimeError(msg)

    class _NoopExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            del ctx
            return {}

    monkeypatch.setattr(ContractTrace, "commit_decision", failing_commit_decision)
    recorder = _recorder_for(tmp_path / "lost-denial.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=replace(_manifest_of(package), entry_stage_id="Accept"),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        stage_executor=_NoopExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    assert denied.value.diagnostic == "NIR-EC014"
    notes = getattr(denied.value, "__notes__", [])
    assert any("decision write failed" in note for note in notes), notes
    assert any("refusing to finalize" in note for note in notes), notes
    assert not (tmp_path / "lost-denial.nemotrace").exists()


def test_lost_effect_denial_marks_the_archive_incomplete(tmp_path: Path) -> None:
    """The effect mediator's suppressed denial write marks the archive too.

    The denied-dispatch record is the decision the mediator enforced; when the
    archive ledger refuses it, the denial stays authoritative but the archive
    can no longer prove its decision set, so the run-owned callback must fire
    (review round 17).
    """
    root = tmp_path / "workspace"
    root.mkdir()
    ir = "sha256:" + "ab" * 32
    lost: list[int] = []

    class _RefusingDispatchTrace(ContractTrace):
        def effect_dispatch(self, **kwargs: Any) -> None:
            del kwargs
            msg = "archive ledger refuses effect_dispatch"
            raise RuntimeError(msg)

    ledger = _RefusingDispatchTrace(run_id="run-1", ir_sha256=ir)
    mediator = EffectMediator(
        run_id="run-1",
        ir_sha256=ir,
        workspace_root=root,
        trace=ledger,
        on_lost_decision=lambda: lost.append(1),
    )
    prepared = mediator.prepare(
        stage_id="Apply",
        capability="fs.write",
        args={"path": "src/a.py", "content": "a\n"},
        policy_id="policy-1",
        tool_id="write_file",
        tool_params=("path", "content"),
    )
    with pytest.raises(ContractDeniedError) as denied:
        mediator.consume(None, prepared)
    assert denied.value.diagnostic == "NIR-EC015"
    assert any("dispatch write failed" in note for note in getattr(denied.value, "__notes__", []))
    assert lost == [1]


def test_lost_store_denial_marks_the_archive_incomplete(tmp_path: Path) -> None:
    """The store's suppressed denial write marks the archive too.

    ``resolve_commit`` constructs the denial before tracing it; when the
    archive ledger refuses the ``commit_decision`` write, the denial stays
    authoritative but the run-owned callback must mark the archive incomplete
    (review round 17).
    """
    ir = "sha256:" + "ab" * 32
    lost: list[int] = []

    class _RefusingCommitTrace(ContractTrace):
        def commit_decision(self, **kwargs: Any) -> None:
            del kwargs
            msg = "archive ledger refuses commit_decision"
            raise RuntimeError(msg)

    ledger = _RefusingCommitTrace(run_id="run-1", ir_sha256=ir)
    store = SnapshotStore(
        run_id="run-1",
        ir_sha256=ir,
        trace=ledger,
        on_lost_decision=lambda: lost.append(1),
    )
    try:
        with pytest.raises(ContractDeniedError) as denied:
            store.resolve_commit("candidate", SnapshotHandle())
        assert denied.value.diagnostic == "NIR-EC014"
        notes = getattr(denied.value, "__notes__", [])
        assert any("decision write failed" in note for note in notes), notes
        assert lost == [1]
    finally:
        store.close()


@requires_nemo
@pytest.mark.parametrize("confirm_result", [False, None])
def test_lost_declined_confirmation_refuses_finalization(
    tmp_path: Path, monkeypatch: Any, confirm_result: Any
) -> None:
    """A declined confirmation the archive cannot record refuses finalization.

    ``confirmation_denied`` wrote ``effect_confirmation: denied`` directly and
    let a trace failure propagate, so a generated run where the user declined
    raised the trace error and still finalized a verified failed archive that
    held only ``effect_descriptor`` — no confirmation decision at all (review
    round 18). The policy denial is now constructed first, the lost write
    stays a note on it, and the archive is marked incomplete: the run fails
    with the authoritative ``PolicyDeniedError`` and no archive is written.
    ``confirm_result=None`` covers the ``invalid_result`` denial that shares
    the same path.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def declining_confirm(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return confirm_result

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    def failing_effect_confirmation(*_args: Any, **_kwargs: Any) -> None:
        msg = "archive ledger refuses effect_confirmation"
        raise RuntimeError(msg)

    monkeypatch.setattr(ContractTrace, "effect_confirmation", failing_effect_confirmation)
    recorder = _recorder_for(tmp_path / "declined.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(declining_confirm),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(PolicyDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    notes = getattr(denied.value, "__notes__", [])
    assert any("confirmation write failed" in note for note in notes), notes
    assert any("refusing to finalize" in note for note in notes), notes
    assert not (tmp_path / "declined.nemotrace").exists()


@requires_nemo
def test_cancellation_before_the_handler_records_a_not_dispatched_outcome(
    tmp_path: Path,
) -> None:
    """Cancellation before the handler still closes the consumed permit.

    ``asyncio.CancelledError`` is a ``BaseException``, so the pre-handler
    failure path used to miss it; the interrupted archive showed ``consumed``
    with no outcome. The pre-handler region now records
    ``failed``/``not_dispatched`` for every consumed permit before re-raising
    (review round 6).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    class _CancellingSink:
        async def __call__(self, event: Any) -> None:
            if event.kind == "tool_call_started" and event.capability == "fs.write":
                raise asyncio.CancelledError

    recorder = _recorder_for(tmp_path / "cancelled.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            runtime.run(
                {"task": "t"},
                trace_recorder=recorder,
                event_sink=_CancellingSink(),
            )
        )

    manifest, payloads = _open_contract_archive(tmp_path / "cancelled.nemotrace")
    assert manifest["status"] == "interrupted"
    dispatch = next(p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH)
    result = next(p for p in payloads if p["kind"] == KIND_EFFECT_RESULT)
    assert dispatch["outcome"] == "consumed"
    assert result["outcome"] == "failed"
    assert result["error"] == "not_dispatched"


@requires_nemo
def test_handler_cancellation_records_a_failed_outcome(tmp_path: Path) -> None:
    """Cancellation while the handler runs still records its outcome.

    The handler was dispatched, so the outcome is ``failed`` with the stable
    ``cancelled`` category, never ``not_dispatched``; the interrupted archive
    used to carry no outcome at all (review round 6).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def cancelling_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx
        raise asyncio.CancelledError

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    recorder = _recorder_for(tmp_path / "handler-cancelled.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(cancelling_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))

    manifest, payloads = _open_contract_archive(tmp_path / "handler-cancelled.nemotrace")
    assert manifest["status"] == "interrupted"
    dispatch = next(p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH)
    result = next(p for p in payloads if p["kind"] == KIND_EFFECT_RESULT)
    assert dispatch["outcome"] == "consumed"
    assert result["outcome"] == "failed"
    assert result["error"] == "cancelled"


@requires_nemo
def test_custom_contract_sink_still_projects_the_archive_ledger(tmp_path: Path) -> None:
    """A host sink must not be able to leave the archive without decisions.

    The runtime used to project only a canonical ``ContractTrace`` sink, so a
    host that supplied any other valid ``ContractEventSink`` got a traced
    contract run with zero contract annotations. The runtime now always owns
    an archive ledger and mirrors decisions to the optional host sink
    (review round 3).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    _write_tree(tree, TREE_A)
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    class _HostSink:
        """A valid ContractEventSink that is not a ContractTrace.

        The methods forward to an inner ledger so the test can prove the host
        observed the same decisions; the class must not inherit from
        ``ContractTrace``, because that is exactly the case the runtime used
        to treat as "the host owns projection".
        """

        def __init__(self, run_id: str, ir_sha256: str) -> None:
            self.inner = ContractTrace(run_id=run_id, ir_sha256=ir_sha256)

        @property
        def run_id(self) -> str:
            return self.inner.run_id

        @property
        def ir_sha256(self) -> str:
            return self.inner.ir_sha256

        def subject_snapshot(self, **kwargs: Any) -> None:
            self.inner.subject_snapshot(**kwargs)

        def snapshot_failure(self, **kwargs: Any) -> None:
            self.inner.snapshot_failure(**kwargs)

        def verifier_evidence(self, **kwargs: Any) -> None:
            self.inner.verifier_evidence(**kwargs)

        def commit_decision(self, **kwargs: Any) -> None:
            self.inner.commit_decision(**kwargs)

        def effect_descriptor(self, **kwargs: Any) -> None:
            self.inner.effect_descriptor(**kwargs)

        def effect_confirmation(self, **kwargs: Any) -> None:
            self.inner.effect_confirmation(**kwargs)

        def effect_dispatch(self, **kwargs: Any) -> None:
            self.inner.effect_dispatch(**kwargs)

        def publication_descriptor(self, **kwargs: Any) -> None:
            self.inner.publication_descriptor(**kwargs)

        def publication_result(self, **kwargs: Any) -> None:
            self.inner.publication_result(**kwargs)

        def invalidation(self, **kwargs: Any) -> None:
            self.inner.invalidation(**kwargs)

        def effect_result(self, **kwargs: Any) -> None:
            self.inner.effect_result(**kwargs)

    host_sinks: list[_HostSink] = []

    def factory(run_id: str) -> _HostSink:
        sink = _HostSink(run_id, contract.ir_sha256)
        host_sinks.append(sink)
        return sink

    recorder = _recorder_for(tmp_path / "custom-sink.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
    )
    asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))

    manifest, payloads = _open_contract_archive(tmp_path / "custom-sink.nemotrace")
    assert manifest["status"] == "complete"
    archive_kinds = _kinds(payloads)
    assert KIND_SUBJECT_SNAPSHOT in archive_kinds
    assert KIND_VERIFIER_EVIDENCE in archive_kinds
    assert KIND_COMMIT_DECISION in archive_kinds
    # The host sink observed the same decisions instead of replacing them.
    assert len(host_sinks) == 1
    host_kinds = [record["kind"] for record in host_sinks[0].inner.records]
    assert host_kinds == archive_kinds


@requires_nemo
def test_aborted_trace_write_cannot_certify_an_invalidation(tmp_path: Path) -> None:
    """A host-sink failure must not leave an archive claiming a decision.

    ``_CompositeContractSink`` wrote the archive ledger before the host sink,
    but ``ContractEnforcement.invalidate`` moves the class to ``dirty`` only
    after both calls return. A host sink that raised on the invalidation
    aborted the run while the archive still certified the invalidation, and
    ``verify_archive`` accepted it. The trace write now rolls the archive
    record back when the write fails, so the failed archive carries no
    invalidation (W2 P7 review round 7).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p7_valid")
    package = _load_package(out_dir, "p7_valid")
    contract = _contract_of(package)
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    class _FailingInvalidationSink(ContractTrace):
        def invalidation(self, **kwargs: Any) -> None:
            del kwargs
            msg = "sink refuses invalidation"
            raise RuntimeError(msg)

    def factory(run_id: str) -> _FailingInvalidationSink:
        return _FailingInvalidationSink(run_id=run_id, ir_sha256=contract.ir_sha256)

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=_host_config(tmp_path, tree),
        contract_trace_factory=factory,
        trace=TraceConfig(path=tmp_path / "aborted.nemotrace", trace_id=FIXED_TRACE_ID),
    )
    with pytest.raises(RuntimeError, match="sink refuses invalidation"):
        asyncio.run(agent.run(package.AgentInput(task="t")))

    manifest, payloads = _open_contract_archive(tmp_path / "aborted.nemotrace")
    assert manifest["status"] == "failed"
    assert KIND_INVALIDATION not in _kinds(payloads)


def test_reentrant_admission_decision_is_refused_and_leaves_no_record(tmp_path: Path) -> None:
    """A reentrant decision must be refused, not recorded and then erased.

    A host sink (or a direct ledger subclass) that calls back into the
    contract boundary from inside a trace write would interleave a second
    decision with the first. The provisional-rollback provenance could then
    attribute the wrong record to the aborted write and erase an enforced
    decision (W2 P7 review rounds 8-9). The run-scoped guard refuses the
    reentrant write before it appends a record or moves state, so the batch
    fails closed with a controlled error and no admitted class.
    """
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_tree(root_a, {"a.txt": b"a"})
    _write_tree(root_b, {"b.txt": b"b"})
    contract = ContractSpec(
        ir_sha256="sha256:" + "5" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="alpha", root_id="root_a", include=("**",)),
            SubjectProvider(provider_id="beta", root_id="root_b", include=("**",)),
        ),
        stages=(
            ContractStageSpec(stage_id="VerifyA", verifier_for="alpha", verdict="passed_a"),
            ContractStageSpec(stage_id="VerifyB", verifier_for="beta", verdict="passed_b"),
            ContractStageSpec(
                stage_id="Commit",
                commit_requires=("alpha", "beta"),
                commit_binding="snapshot_handle",
            ),
        ),
    )
    holder: dict[str, Any] = {}

    class _InvalidatingSink(ContractTrace):
        def commit_decision(self, **fields: Any) -> None:
            super().commit_decision(**fields)
            if fields.get("outcome") == "admitted" and fields.get("class_id") == "alpha":
                holder["enforcement"].invalidate(["beta"], stage_id="Commit")

    ledger = _InvalidatingSink(run_id="run-reentrant", ir_sha256=contract.ir_sha256)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"root_a": root_a, "root_b": root_b}),
        run_id="run-reentrant",
        trace=ledger,
    )
    holder["enforcement"] = enforcement

    def _verify(class_id: str, verifier_id: str, output_name: str) -> None:
        session = enforcement.enter_verifier(
            class_id, verifier_id=verifier_id, declared_outputs=(output_name,)
        )
        assert session is not None
        with session:
            enforcement.complete_verifier(
                class_id,
                verifier_id=verifier_id,
                session=session,
                outputs={output_name: True},
                declared_outputs=(output_name,),
            )

    _verify("alpha", "VerifyA", "passed_a")
    _verify("beta", "VerifyB", "passed_b")
    with pytest.raises(ContractTraceError, match="cannot reenter"):
        enforcement.admit_batch(
            commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
        )
    assert dict(enforcement.result(status="admitted").classes) == {}
    # The reentrant invalidation never took effect, and the batch's provisional
    # admitted record was rolled back: no decision record is left behind.
    assert not any(record["kind"] == KIND_COMMIT_DECISION for record in ledger.records)
    assert not any(record["kind"] == KIND_INVALIDATION for record in ledger.records)
    ledger.verify()

    recorder = _recorder_for(tmp_path / "reentrant.nemotrace", contract)
    recorder.begin_run(_vector_manifest())
    assert recorder.project_contract_trace(ledger) == len(ledger.records)
    recorder.finish_run("complete")
    manifest, payloads = _open_contract_archive(tmp_path / "reentrant.nemotrace")
    assert manifest["status"] == "complete"
    assert KIND_INVALIDATION not in _kinds(payloads)
    assert KIND_COMMIT_DECISION not in _kinds(payloads)


def test_reentrant_invalidation_is_refused_before_it_takes_effect(tmp_path: Path) -> None:
    """A reentrant decision must not be erased after it took effect.

    A direct ledger subclass whose ``invalidation(alpha)`` first calls
    ``enforcement.invalidate(beta)`` and then raises before recording alpha
    appended beta's record at the outer rollback's start index; the outer
    rollback then discarded that enforced record while beta stayed dirty and
    the ledger verified. The run-scoped guard refuses the reentrant write
    before it appends a record or moves state, so nothing enforced is ever
    erased (W2 P7 review round 9).
    """
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_tree(root_a, {"a.txt": b"a"})
    _write_tree(root_b, {"b.txt": b"b"})
    contract = ContractSpec(
        ir_sha256="sha256:" + "7" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="alpha", root_id="root_a", include=("**",)),
            SubjectProvider(provider_id="beta", root_id="root_b", include=("**",)),
        ),
        stages=(
            ContractStageSpec(stage_id="VerifyA", verifier_for="alpha", verdict="passed_a"),
            ContractStageSpec(stage_id="VerifyB", verifier_for="beta", verdict="passed_b"),
            ContractStageSpec(
                stage_id="Commit",
                commit_requires=("alpha", "beta"),
                commit_binding="snapshot_handle",
            ),
        ),
    )
    holder: dict[str, Any] = {}

    class _ReentrantSink(ContractTrace):
        def invalidation(self, **fields: Any) -> None:
            if fields.get("class_id") == "alpha":
                holder["enforcement"].invalidate(["beta"], stage_id="Commit")
                msg = "outer invalidation aborted"
                raise RuntimeError(msg)
            super().invalidation(**fields)

    ledger = _ReentrantSink(run_id="run-outer", ir_sha256=contract.ir_sha256)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"root_a": root_a, "root_b": root_b}),
        run_id="run-outer",
        trace=ledger,
    )
    holder["enforcement"] = enforcement

    def _verify(class_id: str, verifier_id: str, output_name: str) -> None:
        session = enforcement.enter_verifier(
            class_id, verifier_id=verifier_id, declared_outputs=(output_name,)
        )
        assert session is not None
        with session:
            enforcement.complete_verifier(
                class_id,
                verifier_id=verifier_id,
                session=session,
                outputs={output_name: True},
                declared_outputs=(output_name,),
            )

    _verify("alpha", "VerifyA", "passed_a")
    _verify("beta", "VerifyB", "passed_b")
    with pytest.raises(ContractTraceError, match="cannot reenter"):
        enforcement.invalidate(["alpha"], stage_id="Commit")
    # The refused reentrant invalidation never dirtied beta, and the outer
    # write appended no record of its own: the ledger carries no invalidation
    # and both classes remain verified, so the batch commits normally.
    assert not any(record["kind"] == KIND_INVALIDATION for record in ledger.records)
    ledger.verify()
    slots = enforcement.admit_batch(
        commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
    )
    assert set(slots) == {"alpha", "beta"}


@requires_nemo
def test_every_consumed_permit_gets_an_outcome_when_the_host_half_fails(
    tmp_path: Path,
) -> None:
    """A host-half failure must not drop the later permits' outcomes.

    ``_record_permit_outcomes`` aborted on the first failed success-path
    ``effect_result`` write, so with two consumed permits a composite sink
    that raised on the first host-half write left the archive with one
    ``effect_result`` and the run finalized as ``failed`` with the second
    permit's outcome absent. Every permit is now attempted; the archive half
    of the composite sink stored each outcome before the host half raised, so
    the failed archive is complete (W2 P7 review round 13).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(TWO_POLICY_SOURCE, out_dir, "p7_two_policies")
    package = _load_package(out_dir, "p7_two_policies")
    contract = _contract_of(package)
    candidate_root = tmp_path / "work" / "candidate"
    _write_tree(candidate_root, TREE_A)
    call_args: dict[str, Any] = {"path": candidate_root / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    class _FailingHostSink(ContractTrace):
        """A valid host sink whose first ``effect_result`` write raises."""

        def __init__(self, run_id: str, ir_sha256: str) -> None:
            super().__init__(run_id=run_id, ir_sha256=ir_sha256)
            self.effect_result_calls = 0

        def effect_result(self, **fields: Any) -> None:
            self.effect_result_calls += 1
            if self.effect_result_calls == 1:
                msg = "host sink refuses the first effect_result"
                raise RuntimeError(msg)
            super().effect_result(**fields)

    host_sinks: list[_FailingHostSink] = []

    def factory(run_id: str) -> _FailingHostSink:
        sink = _FailingHostSink(run_id, contract.ir_sha256)
        host_sinks.append(sink)
        return sink

    recorder = _recorder_for(tmp_path / "two-policies.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, candidate_root),
        contract_trace_factory=factory,
    )
    with pytest.raises(RuntimeError, match="refuses the first effect_result"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))

    manifest, payloads = _open_contract_archive(tmp_path / "two-policies.nemotrace")
    assert manifest["status"] == "failed"
    assert len(host_sinks) == 1
    # Both permits were consumed and both outcome writes were attempted; the
    # archive half of the composite sink stored each one before the host half
    # raised, so the failed archive is not missing an enforced outcome.
    assert host_sinks[0].effect_result_calls == 2
    dispatches = [p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH]
    results = [p for p in payloads if p["kind"] == KIND_EFFECT_RESULT]
    assert len(dispatches) == 2
    assert len(results) == 2
    assert {result["permit_id"] for result in results} == {
        dispatch["permit_id"] for dispatch in dispatches
    }
    assert {result["outcome"] for result in results} == {"succeeded"}


@requires_nemo
def test_unrecordable_outcome_refuses_archive_finalization(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """An outcome the archive cannot store must block finalization.

    When the archive ledger itself refuses the ``effect_result`` write (here a
    ledger that raises before appending), the decision set is not provably
    complete. ``_record_permit_outcomes`` marks the run's archive incomplete,
    and ``finish_run`` refuses to write it instead of finalizing an archive
    with a consumed permit and no outcome (W2 P7 review round 13).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(TWO_POLICY_SOURCE, out_dir, "p7_two_policies")
    package = _load_package(out_dir, "p7_two_policies")
    contract = _contract_of(package)
    candidate_root = tmp_path / "work" / "candidate"
    _write_tree(candidate_root, TREE_A)
    call_args: dict[str, Any] = {"path": candidate_root / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    def failing_effect_result(*_args: Any, **_kwargs: Any) -> None:
        msg = "archive ledger refuses the outcome"
        raise RuntimeError(msg)

    monkeypatch.setattr(ContractTrace, "effect_result", failing_effect_result)
    recorder = _recorder_for(tmp_path / "unrecordable.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, candidate_root),
    )
    with pytest.raises(RuntimeError, match="refuses the outcome"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    # The archive is never written: a decision set missing a consumed permit's
    # outcome is not an acceptable artifact.
    assert not (tmp_path / "unrecordable.nemotrace").exists()


@requires_nemo
def test_cancellation_during_an_outcome_write_still_records_every_outcome(
    tmp_path: Path,
) -> None:
    """Cancellation must not abort the remaining permits' outcomes.

    ``_record_permit_outcomes`` caught only ``Exception``, so a host sink
    raising ``KeyboardInterrupt`` on the first ``effect_result`` write
    propagated immediately: the loop never attempted the second permit and
    never poisoned finalization, and the interrupted archive verified with
    two consumed dispatches and one outcome. The loop now catches
    ``BaseException`` as well, attempts every remaining permit, and poisons
    finalization when the archive ledger did not append the record (W2 P7
    review round 14).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(TWO_POLICY_SOURCE, out_dir, "p7_two_policies")
    package = _load_package(out_dir, "p7_two_policies")
    contract = _contract_of(package)
    candidate_root = tmp_path / "work" / "candidate"
    _write_tree(candidate_root, TREE_A)
    call_args: dict[str, Any] = {"path": candidate_root / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    class _InterruptingHostSink(ContractTrace):
        """A valid host sink whose first ``effect_result`` write is cancelled."""

        def __init__(self, run_id: str, ir_sha256: str) -> None:
            super().__init__(run_id=run_id, ir_sha256=ir_sha256)
            self.effect_result_calls = 0

        def effect_result(self, **fields: Any) -> None:
            self.effect_result_calls += 1
            if self.effect_result_calls == 1:
                raise KeyboardInterrupt
            super().effect_result(**fields)

    host_sinks: list[_InterruptingHostSink] = []

    def factory(run_id: str) -> _InterruptingHostSink:
        sink = _InterruptingHostSink(run_id, contract.ir_sha256)
        host_sinks.append(sink)
        return sink

    recorder = _recorder_for(tmp_path / "cancelled.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, candidate_root),
        contract_trace_factory=factory,
    )
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))

    manifest, payloads = _open_contract_archive(tmp_path / "cancelled.nemotrace")
    assert manifest["status"] == "interrupted"
    assert host_sinks[0].effect_result_calls == 2
    dispatches = [p for p in payloads if p["kind"] == KIND_EFFECT_DISPATCH]
    results = [p for p in payloads if p["kind"] == KIND_EFFECT_RESULT]
    assert len(dispatches) == 2
    assert len(results) == 2
    assert {result["permit_id"] for result in results} == {
        dispatch["permit_id"] for dispatch in dispatches
    }


@requires_nemo
def test_cancelled_unrecordable_outcome_refuses_archive_finalization(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A cancelled archive-half outcome write must block finalization.

    When the archive ledger itself is cancelled before appending the
    ``effect_result``, the decision set is not provably complete.
    ``_record_permit_outcomes`` marks the archive incomplete on cancellation
    too, and the interrupted finalization is refused instead of writing an
    archive with a consumed permit and no outcome (W2 P7 review round 14).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(TWO_POLICY_SOURCE, out_dir, "p7_two_policies")
    package = _load_package(out_dir, "p7_two_policies")
    contract = _contract_of(package)
    candidate_root = tmp_path / "work" / "candidate"
    _write_tree(candidate_root, TREE_A)
    call_args: dict[str, Any] = {"path": candidate_root / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def succeeding_write(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    def interrupted_effect_result(*_args: Any, **_kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(ContractTrace, "effect_result", interrupted_effect_result)
    recorder = _recorder_for(tmp_path / "cancelled-unrecordable.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(succeeding_write),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, candidate_root),
    )
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    # The archive is never written: a cancelled outcome that the ledger could
    # not store leaves the decision set unprovably incomplete.
    assert not (tmp_path / "cancelled-unrecordable.nemotrace").exists()


@requires_nemo
def test_every_admitted_class_gets_an_error_decision_when_the_host_half_fails(
    tmp_path: Path,
) -> None:
    """A host-half failure must not drop a later class's error decision.

    ``record_commit_error`` stopped at the first trace-sink exception, so with
    two admitted classes a composite sink that raised on the first host-half
    error-decision write left the ledger with both admissions and only the
    first class's error decision, and ``ledger.verify()`` passed. Every
    admitted class is now attempted; the archive half stored each error
    decision before the host half raised, so the failed archive is complete
    (W2 P7 review round 15).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(TWO_CLASS_ERROR_SOURCE, out_dir, "p7_two_class_error")
    package = _load_package(out_dir, "p7_two_class_error")
    contract = _contract_of(package)
    candidate_root = tmp_path / "work" / "candidate"
    _write_tree(candidate_root, {"alpha/a.txt": b"a\n", "beta/b.txt": b"b\n"})

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            msg = "commit body failed after admission"
            raise ToolInvocationError(msg)
        return {"passed": True}

    class _EmptyExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            del ctx
            return {}

    class _HostFailingSink(ContractTrace):
        """A valid host sink whose first error decision write raises."""

        def __init__(self, run_id: str, ir_sha256: str) -> None:
            super().__init__(run_id=run_id, ir_sha256=ir_sha256)
            self.error_calls = 0

        def commit_decision(self, **fields: Any) -> None:
            super().commit_decision(**fields)
            if fields["outcome"] == "error":
                self.error_calls += 1
                if self.error_calls == 1:
                    msg = "host sink refuses the first error decision"
                    raise RuntimeError(msg)

    host_sinks: list[_HostFailingSink] = []

    def factory(run_id: str) -> _HostFailingSink:
        sink = _HostFailingSink(run_id, contract.ir_sha256)
        host_sinks.append(sink)
        return sink

    recorder = _recorder_for(tmp_path / "two-class-error.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        stage_executor=_EmptyExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, candidate_root),
        contract_trace_factory=factory,
    )
    with pytest.raises(ToolInvocationError, match="commit body failed"):
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))

    manifest, payloads = _open_contract_archive(tmp_path / "two-class-error.nemotrace")
    assert manifest["status"] == "failed"
    assert len(host_sinks) == 1
    assert host_sinks[0].error_calls == 2
    decisions = [p for p in payloads if p["kind"] == KIND_COMMIT_DECISION]
    assert sorted((d["class_id"], d["outcome"]) for d in decisions) == [
        ("alpha", "admitted"),
        ("alpha", "error"),
        ("beta", "admitted"),
        ("beta", "error"),
    ]


@requires_nemo
def test_unrecordable_error_decision_refuses_archive_finalization(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """An error decision the archive cannot store must block finalization.

    When the archive ledger itself refuses the error ``commit_decision``, the
    decision set is not provably complete. ``record_commit_error`` reports the
    incomplete set and the run loop marks the archive incomplete, so
    ``finish_run`` refuses instead of writing an archive that preserves both
    admissions with an error decision missing (W2 P7 review round 15).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(TWO_CLASS_ERROR_SOURCE, out_dir, "p7_two_class_error")
    package = _load_package(out_dir, "p7_two_class_error")
    contract = _contract_of(package)
    candidate_root = tmp_path / "work" / "candidate"
    _write_tree(candidate_root, {"alpha/a.txt": b"a\n", "beta/b.txt": b"b\n"})

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        if command == "./commit":
            msg = "commit body failed after admission"
            raise ToolInvocationError(msg)
        return {"passed": True}

    class _EmptyExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            del ctx
            return {}

    original = ContractTrace.commit_decision

    def failing_error_decision(self: ContractTrace, **fields: Any) -> None:
        if fields.get("outcome") == "error":
            msg = "archive ledger refuses the error decision"
            raise RuntimeError(msg)
        original(self, **fields)

    monkeypatch.setattr(ContractTrace, "commit_decision", failing_error_decision)
    recorder = _recorder_for(tmp_path / "unrecordable-error.nemotrace", contract)
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        stage_executor=_EmptyExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, candidate_root),
    )
    with pytest.raises(ToolInvocationError, match="commit body failed") as failed:
        asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    # The archive is never written: a decision set that preserves both
    # admissions but lacks an error decision is not an acceptable artifact.
    assert not (tmp_path / "unrecordable-error.nemotrace").exists()
    assert any("refusing to finalize" in note for note in getattr(failed.value, "__notes__", []))


def test_direct_caller_ledger_is_retained_behind_the_reentrancy_guard() -> None:
    """A directly supplied ledger must stay reachable through ``ledger``.

    ``ContractEnforcement.__init__`` wraps a supplied ``ContractTrace`` in the
    reentrancy guard, so the ``ledger`` fallback that checked
    ``isinstance(self._trace, ContractTrace)`` returned ``None`` for a direct
    caller even though the supplied ledger held the records. The raw ledger is
    retained and returned (W2 P7 review round 10).
    """
    contract = ContractSpec(
        ir_sha256="sha256:" + "8" * 64,
        required_features=("obligation_freshness/v1",),
        stages=(ContractStageSpec(stage_id="Apply", invalidates=("candidate",)),),
    )
    ledger = ContractTrace(run_id="run-direct", ir_sha256=contract.ir_sha256)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=None,
        run_id="run-direct",
        trace=ledger,
    )
    enforcement.invalidate(["candidate"], stage_id="Apply")
    assert enforcement.ledger is ledger
    assert [record["kind"] for record in ledger.records] == [KIND_INVALIDATION]
    ledger.verify()


# ---------------------------------------------------------------------------
# 5. Publication projection rewrites the contract run identity
# ---------------------------------------------------------------------------


@requires_nemo
def test_publication_projects_and_rewrites_contract_records(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PUBLISH_SOURCE, out_dir, "p7_publish")
    package = _load_package(out_dir, "p7_publish")
    contract = _contract_of(package)
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    source = tmp_path / "source.nemotrace"
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=_host_config(tmp_path, tree),
        trace=TraceConfig(path=source, trace_id=FIXED_TRACE_ID),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"

    source_manifest, source_payloads = _open_contract_archive(source)
    source_kinds = _kinds(source_payloads)
    assert KIND_PUBLICATION_DESCRIPTOR in source_kinds
    assert KIND_PUBLICATION_RESULT in source_kinds
    publication_result = next(p for p in source_payloads if p["kind"] == KIND_PUBLICATION_RESULT)
    assert publication_result["outcome"] == "dispatched"
    assert publication_result["destination"] == "published/candidate"

    projection = scan_publication(source, archive_name=source.name)
    assert projection.stats.contract_records == len(source_payloads)
    published = tmp_path / "published.nemotrace"
    write_trace_archive(published, projection.entries)
    manifest, payloads = _open_contract_archive(published)
    assert manifest["trace_id"] == projection.trace_id
    assert manifest["trace_id"] != source_manifest["trace_id"]
    assert manifest["workflow"]["ir_sha256"] == contract.ir_sha256
    # Every projected payload moved to the derived publication identity, so
    # the published archive passes its own contract-binding check.
    assert all(payload["run_id"] == projection.trace_id for payload in payloads)
    entries = read_archive_entries(published)
    summary = json.loads(entries["public/summary.json"].decode("utf-8"))
    assert summary["contract_record_count"] == len(payloads)


def test_publication_redacts_contract_paths_by_default(tmp_path: Path) -> None:
    """A default publication must not expose contract path segments.

    ``keep_relative_paths=False`` replaced ``args.path`` but passed the
    ``nemoir.contract/v1`` payload through unchanged, so the effect
    descriptor's ``path``/``normalized_args.path`` and the publication
    ``destination`` reached the public archive in cleartext and bypassed the
    policy's explicit-review requirement. The contract payload now follows
    the same path policy as every other record: opaque ``path-N`` references
    with redaction markers by default, retained only under an explicit
    ``keep_relative_paths=True`` review (W2 P7 review round 11).
    """
    source = _project_vector_ledger(tmp_path / "source.nemotrace")
    projection = scan_publication(source, archive_name=source.name)
    assert projection.options.keep_relative_paths is False
    published = tmp_path / "published.nemotrace"
    write_trace_archive(published, projection.entries)
    assert verify_archive(published).ok

    entries = read_archive_entries(published)
    text = entries["public/events.ndjson"].decode("utf-8")
    assert "src/a.py" not in text
    assert "published/candidate" not in text
    assert projection.stats.paths_opaque == 4

    _, payloads = _open_contract_archive(published)
    descriptor = next(p for p in payloads if p["kind"] == KIND_EFFECT_DESCRIPTOR)
    assert descriptor["path"] == "path-1"
    assert descriptor["normalized_args"]["path"] == "path-1"
    publication = next(p for p in payloads if p["kind"] == KIND_PUBLICATION_DESCRIPTOR)
    assert publication["destination"] == "path-2"

    # The redaction is visible to a reviewer on the outer record.
    events = [
        json.loads(line.decode("utf-8"))
        for line in entries["public/events.ndjson"].split(b"\n")
        if line.strip()
    ]
    descriptor_event = next(
        event
        for event in events
        if event.get("kind") == "annotation"
        and event["annotation"]["payload"]["kind"] == KIND_EFFECT_DESCRIPTOR
    )
    assert descriptor_event["redacted_fields"] == [
        "/annotation/payload/normalized_args/path",
        "/annotation/payload/path",
    ]

    # An explicit opt-in retains the relative segments for human review.
    kept = scan_publication(
        source,
        archive_name=source.name,
        options=PublicationOptions(keep_relative_paths=True),
    )
    assert kept.stats.paths_opaque == 0
    kept_published = tmp_path / "kept.nemotrace"
    write_trace_archive(kept_published, kept.entries)
    kept_entries = read_archive_entries(kept_published)
    kept_text = kept_entries["public/events.ndjson"].decode("utf-8")
    assert "src/a.py" in kept_text
    assert "published/candidate" in kept_text
    _, kept_payloads = _open_contract_archive(kept_published)
    kept_descriptor = next(p for p in kept_payloads if p["kind"] == KIND_EFFECT_DESCRIPTOR)
    assert kept_descriptor["path"] == "src/a.py"


# ---------------------------------------------------------------------------
# 6. Per-run identity, shared artifact IR
# ---------------------------------------------------------------------------


@requires_nemo
def test_each_run_is_bound_to_its_own_identity_and_the_same_ir(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p7_valid")
    package = _load_package(out_dir, "p7_valid")
    contract = _contract_of(package)
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=_host_config(tmp_path, tree),
    )
    first = tmp_path / "first.nemotrace"
    second = tmp_path / "second.nemotrace"
    asyncio.run(
        agent.run(
            package.AgentInput(task="t"),
            trace=TraceConfig(path=first, trace_id="a" * 32),
        )
    )
    asyncio.run(
        agent.run(
            package.AgentInput(task="t"),
            trace=TraceConfig(path=second, trace_id="b" * 32),
        )
    )
    manifest_a, payloads_a = _open_contract_archive(first)
    manifest_b, payloads_b = _open_contract_archive(second)
    assert manifest_a["trace_id"] == "a" * 32
    assert manifest_b["trace_id"] == "b" * 32
    assert manifest_a["trace_id"] != manifest_b["trace_id"]
    assert manifest_a["workflow"]["ir_sha256"] == contract.ir_sha256
    assert manifest_b["workflow"]["ir_sha256"] == contract.ir_sha256
    assert all(payload["run_id"] == manifest_a["trace_id"] for payload in payloads_a)
    assert all(payload["run_id"] == manifest_b["trace_id"] for payload in payloads_b)
    assert all(payload["ir_sha256"] == contract.ir_sha256 for payload in payloads_a + payloads_b)


# ---------------------------------------------------------------------------
# 7. Forbidden values stay out of every cleartext entry
# ---------------------------------------------------------------------------


@requires_nemo
def test_forbidden_values_stay_out_of_cleartext(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p7_effect")
    package = _load_package(out_dir, "p7_effect")
    contract = _contract_of(package)
    tree = tmp_path / "work" / "candidate"
    # Raw subject bytes include the seeded secret; the write content is the
    # same value, so a descriptor or event that leaked either would show it.
    _write_tree(tree, {"src/a.py": f"{SECRET}\n".encode(), "src/b.py": b"b\n"})
    call_args: dict[str, Any] = {"path": tree / "src" / "a.py", "content": SECRET}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        del message, ctx
        return True

    async def write_fn(*, path: Path, content: str, ctx: ToolContext) -> None:
        del path, content, ctx

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Propose":
                await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    recorder = _recorder_for(tmp_path / "secrets.nemotrace", contract, secrets=(SECRET,))
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [_write_tool(write_fn), _confirm_tool(confirm_fn), _shell_tool(_passing_shell)]
        ),
        stage_executor=_EffectExecutor(),
        contract=contract,
        host_config=_host_config(tmp_path, tree),
    )
    asyncio.run(runtime.run({"task": "t"}, trace_recorder=recorder))
    _open_contract_archive(tmp_path / "secrets.nemotrace")

    entries = read_archive_entries(tmp_path / "secrets.nemotrace")
    for name, data in entries.items():
        text = data.decode("utf-8", errors="replace")
        assert SECRET not in text, name
        assert str(tree) not in text, name
        assert str(tmp_path / "work") not in text, name
        assert "SnapshotHandle" not in text, name
        assert "OpaqueSnapshotHandle" not in text, name
        # Raw verifier output bytes and write content are never cleartext.
        assert "write failed" not in text, name


def test_contract_records_reject_non_relative_paths(tmp_path: Path) -> None:
    """Only ``ew1`` workspace-relative paths may enter a contract record.

    The shared validator typed ``path``/``normalized_args.path`` and the
    publication ``destination`` as strings but never checked that they were
    relative, so a hand-built ledger carrying ``/var/private/filename``
    passed ``verify()``, the archive writer, and ``verify_archive`` while the
    absolute path sat in cleartext in the archive. The validator now applies
    the frozen ``nm1`` path rule and the dedicated schema encodes the same
    rule, so neither a hand-built ledger nor a tampered archive can carry an
    unnormalized path (W2 P7 review round 11).
    """
    records = {record["kind"]: dict(record) for record in _vector_ledger().records}
    cases = [
        (KIND_EFFECT_DESCRIPTOR, {"path": "/var/private/filename"}),
        (KIND_EFFECT_DESCRIPTOR, {"normalized_args": {"path": "/var/private/filename"}}),
        (KIND_EFFECT_DESCRIPTOR, {"normalized_args": {"path": True}}),
        (KIND_EFFECT_DESCRIPTOR, {"path": "a/../b"}),
        (KIND_PUBLICATION_DESCRIPTOR, {"destination": "/var/private/published"}),
        (KIND_PUBLICATION_RESULT, {"destination": "C:foo"}),
    ]
    validator = _validators()["contract-annotation.schema.json"]
    for kind, mutation in cases:
        record = dict(records[kind], **mutation)
        with pytest.raises(ContractTraceError):
            validate_contract_record(record, run_id=record["run_id"], ir_sha256=record["ir_sha256"])
        # The dedicated schema refuses the same record.
        assert not validator.is_valid(dict(record, run_id=FIXED_TRACE_ID)), (kind, mutation)

    # The ledger writer refuses it, and the refusal poisons finalization.
    recorder = _recorder_for(tmp_path / "relative.nemotrace", _vector_contract())
    recorder.begin_run(_vector_manifest())
    with pytest.raises(ContractTraceError, match="workspace-relative"):
        recorder.record_contract_record(
            dict(records[KIND_EFFECT_DESCRIPTOR], path="/var/private/filename")
        )
    with pytest.raises(TraceError, match="refusing to finalize"):
        recorder.finish_run("complete")
    assert not (tmp_path / "relative.nemotrace").exists()

    # A tampered archive carrying the absolute path no longer verifies.
    base = _project_vector_ledger(tmp_path / "ordered.nemotrace")

    def absolute_path(events: list[dict[str, Any]]) -> None:
        for event in events:
            annotation = event.get("annotation")
            if not isinstance(annotation, dict):
                continue
            payload = cast("dict[str, Any]", annotation).get("payload")
            if (
                isinstance(payload, dict)
                and cast("dict[str, Any]", payload).get("kind") == KIND_EFFECT_DESCRIPTOR
            ):
                cast("dict[str, Any]", payload)["path"] = "/var/private/filename"

    tampered = _tamper_events(base, absolute_path, tmp_path / "absolute.nemotrace")
    report = verify_archive(tampered)
    assert not report.ok
    assert any("workspace-relative" in error for error in report.errors)


def test_contract_records_reject_undeclared_normalized_args(tmp_path: Path) -> None:
    """``normalized_args`` may hold only the declared canonical fields.

    The validator typed each value as a scalar but accepted any key, so a
    record with ``normalized_args.extra="/var/private/secret.txt"`` verified,
    passed ``verify_archive``, and left the absolute path in
    ``public/events.ndjson``; a non-finite number under any key passed
    verification and then made ``finish_run`` raise a raw ``ValueError`` from
    archive canonicalization. Only the released ``ew1`` fields and types are
    accepted now, and the dedicated schema mirrors the rule (W2 P7 review
    round 13).
    """
    descriptor = dict(
        next(r for r in _vector_ledger().records if r["kind"] == KIND_EFFECT_DESCRIPTOR)
    )
    validator = _validators()["contract-annotation.schema.json"]
    cases = [
        {"path": "src/a.py", "extra": "/var/private/secret.txt"},
        {"path": "src/a.py", "count": float("nan")},
        {"path": "src/a.py", "content_sha256": float("nan")},
        {"path": "src/a.py", "replace_all": 1},
        {"path": "src/a.py", "content_sha256": "not-a-digest"},
        {"path": "src/a.py", "path_ref": "path-1"},
    ]
    for args in cases:
        record = dict(descriptor, normalized_args=args)
        with pytest.raises(ContractTraceError):
            validate_contract_record(record, run_id=record["run_id"], ir_sha256=record["ir_sha256"])
        assert not validator.is_valid(dict(record, run_id=FIXED_TRACE_ID)), args

    # The released canonical shapes stay valid: both profiles and the
    # digest/boolean types the runtime canonicalizer produces.
    good = [
        {"path": "src/a.py", "content_sha256": "sha256:" + "22" * 32},
        {
            "path": "src/a.py",
            "content_sha256": "sha256:" + "22" * 32,
            "new_content_sha256": "sha256:" + "33" * 32,
            "replace_all": True,
        },
    ]
    for args in good:
        record = dict(descriptor, normalized_args=args)
        validate_contract_record(record, run_id=record["run_id"], ir_sha256=record["ir_sha256"])
        assert validator.is_valid(dict(record, run_id=FIXED_TRACE_ID)), args

    # The writer refuses the undeclared field and poisons finalization.
    recorder = _recorder_for(tmp_path / "args.nemotrace", _vector_contract())
    recorder.begin_run(_vector_manifest())
    with pytest.raises(ContractTraceError, match="declared canonical field"):
        recorder.record_contract_record(
            dict(
                descriptor,
                normalized_args={"path": "src/a.py", "extra": "/var/private/secret.txt"},
            )
        )
    with pytest.raises(TraceError, match="refusing to finalize"):
        recorder.finish_run("complete")
    assert not (tmp_path / "args.nemotrace").exists()


def test_digest_map_keys_are_identifiers_not_prohibited_fields(tmp_path: Path) -> None:
    """A declared verifier output name is an identifier, not a raw field.

    ``result_field_digests`` keys are the verifier's declared output names,
    and the contract validator accepts any non-empty name. The public-record
    scanner treated a name such as ``stdout`` as a prohibited field, masked
    the digest value, and then ``_prepare_contract_record`` refused the
    masked record, so a valid evidence ledger could never be projected or
    finalized. Digest-map keys are now identifiers while their digest values
    are still scanned (W2 P7 review round 12).
    """
    names = (
        "stdout",
        "stderr",
        "reasoning",
        "api_key",
        "authorization",
        "cookie",
        "traceback",
        "extra_headers",
    )
    digests = {name: sha256_tag(name.encode("utf-8")) for name in names}
    trace = ContractTrace(run_id="run-digests", ir_sha256=VECTOR_IR_SHA256)
    trace.verifier_evidence(
        class_id="candidate",
        verifier_id="Evaluate",
        schema="agent-workflow.subject/v1",
        canonicalizer_version="nm1",
        subject_version="sha256:" + "cd" * 32,
        result_field_digests=digests,
    )
    trace.verify()

    recorder = _recorder_for(tmp_path / "digests.nemotrace", _vector_contract())
    recorder.begin_run(_vector_manifest())
    recorder.record_contract_record(dict(trace.records[0]))
    recorder.finish_run("complete")
    _, payloads = _open_contract_archive(tmp_path / "digests.nemotrace")
    evidence = next(p for p in payloads if p["kind"] == KIND_VERIFIER_EVIDENCE)
    assert evidence["result_field_digests"] == digests
    entries = read_archive_entries(tmp_path / "digests.nemotrace")
    event = next(
        json.loads(line.decode("utf-8"))
        for line in entries["public/events.ndjson"].split(b"\n")
        if line.strip() and json.loads(line.decode("utf-8")).get("kind") == "annotation"
    )
    assert event["redacted_fields"] == []

    # The value scan still runs: a secret-shaped value under an identifier key
    # is reported by its value rule, not as a prohibited field, and a
    # prohibited key holding raw output outside a digest map is still refused.
    registry = _SecretRegistry(secrets=())
    findings = _scan_strings(
        {"annotation": {"payload": {"result_field_digests": {"stdout": "AKIAIOSFODNN7EXAMPLE"}}}},
        "",
        registry,
    )
    assert [(finding.rule, finding.pointer) for finding in findings] == [
        ("cloud_key", "/annotation/payload/result_field_digests/stdout")
    ]
    # The identifier exemption is anchored to the exact annotation payload
    # path: a same-named map elsewhere is an ordinary mapping whose keys are
    # field names and must be scanned as such (review round 20).
    findings = _scan_strings(
        {"metadata": {"result_field_digests": {"stdout": "raw"}}}, "", registry
    )
    assert [(finding.rule, finding.pointer) for finding in findings] == [
        ("prohibited_field", "/metadata/result_field_digests/stdout")
    ]
    findings = _scan_strings({"output": {"stdout": "raw"}}, "", registry)
    assert [(finding.rule, finding.pointer) for finding in findings] == [
        ("prohibited_field", "/output/stdout")
    ]


def test_registered_secret_as_a_digest_map_key_is_refused(tmp_path: Path) -> None:
    """A credential is never a valid verifier-output name.

    ``result_field_digests`` keys are declared identifiers, so the prohibited
    field check is skipped for them — but the scanner only scanned map values,
    not keys, so a seeded secret used as an output name reached the public
    archive in cleartext and ``verify_archive`` still passed (W2 P7 review
    round 19). Keys are now scanned with the same registry and pattern rules
    as values; a key finding cannot be masked in place, so the record is
    omitted and finalization refuses.
    """
    secret = "w2p7round19-seeded-secret-value"  # noqa: S105 - synthetic seeded value, not a credential
    trace = ContractTrace(run_id="run-secret-key", ir_sha256=VECTOR_IR_SHA256)
    trace.verifier_evidence(
        class_id="candidate",
        verifier_id="Evaluate",
        schema="agent-workflow.subject/v1",
        canonicalizer_version="nm1",
        subject_version="sha256:" + "cd" * 32,
        result_field_digests={secret: sha256_tag(b"out")},
    )
    trace.verify()

    recorder = _recorder_for(
        tmp_path / "secret-key.nemotrace", _vector_contract(), secrets=(secret,)
    )
    recorder.begin_run(_vector_manifest())
    with pytest.raises(TraceError, match="cleartext scanner"):
        recorder.record_contract_record(dict(trace.records[0]))
    with pytest.raises(TraceError, match="incomplete"):
        recorder.finish_run("complete")
    assert not (tmp_path / "secret-key.nemotrace").exists()

    # The finding names the key itself, not the digest value it holds.
    registry = _SecretRegistry(secrets=(secret,))
    findings = _scan_strings(
        {"annotation": {"payload": {"result_field_digests": {secret: "sha256:" + "ab" * 32}}}},
        "",
        registry,
    )
    assert [(finding.rule, finding.pointer, finding.is_key) for finding in findings] == [
        ("registered_secret", f"/annotation/payload/result_field_digests/{secret}", True)
    ]


# ---------------------------------------------------------------------------
# 8. Projection refuses a foreign identity
# ---------------------------------------------------------------------------


def test_projection_requires_matching_provenance(tmp_path: Path) -> None:
    ledger = ContractTrace(run_id="run-1", ir_sha256=VECTOR_IR_SHA256)
    ledger.invalidation(class_id="candidate", stage_id="Apply")

    no_provenance = TraceRecorder.create(
        tmp_path / "no-provenance.nemotrace",
        profile="audit",
        trace_id=FIXED_TRACE_ID,
    )
    no_provenance.begin_run(_vector_manifest())
    with pytest.raises(TraceError, match="provenance"):
        no_provenance.project_contract_trace(ledger)

    foreign = TraceRecorder.create(
        tmp_path / "foreign.nemotrace",
        profile="audit",
        provenance=HostProvenance(
            frontend="nemo_dsl",
            target="python",
            compiler_version="0.1.9",
            ir_version="0.1",
            ir_sha256="sha256:" + "cd" * 32,
        ),
        trace_id=FIXED_TRACE_ID,
    )
    foreign.begin_run(_vector_manifest())
    with pytest.raises(TraceError, match="ir_sha256"):
        foreign.project_contract_trace(ledger)

    # A direct write maps any supplied run identity to the archive identity
    # (the ledger run id and the archive trace id are independent identities).
    record = dict(ledger.records[0])
    good = _recorder_for(tmp_path / "direct.nemotrace", _vector_contract())
    good.begin_run(_vector_manifest())
    projected = good.record_contract_record(dict(record, run_id="f" * 32))
    assert projected is not None
    assert projected["annotation"]["payload"]["run_id"] == FIXED_TRACE_ID


def test_generic_record_annotation_refuses_the_contract_namespace(tmp_path: Path) -> None:
    recorder = _recorder_for(tmp_path / "generic.nemotrace", _vector_contract())
    recorder.begin_run(_vector_manifest())
    recorder.begin_stage_visit("Apply")
    with pytest.raises(TraceError, match="record_contract_record"):
        recorder.record_annotation(
            CONTRACT_NAMESPACE,
            KIND_INVALIDATION,
            {"kind": KIND_INVALIDATION},
        )


def test_forged_contract_payload_is_refused_by_writer_and_reader(tmp_path: Path) -> None:
    contract = _vector_contract()
    recorder = _recorder_for(tmp_path / "forged.nemotrace", contract)
    recorder.begin_run(_vector_manifest())
    record = dict(_vector_ledger().records[0])
    with pytest.raises(Exception, match="ir_sha256"):
        recorder.record_contract_record(dict(record, ir_sha256="sha256:" + "ff" * 32))
    # A refused write leaves the archive's decision set unknown; finalization
    # must not write a truncated archive (review round 4).
    with pytest.raises(TraceError, match="refusing to finalize"):
        recorder.finish_run("complete")

    # A fresh recorder writes the valid record; the reader enforces the same
    # binding: tamper the archive's ledger and rebuild its integrity index;
    # verification must still fail closed.
    good = _recorder_for(tmp_path / "forged.nemotrace", contract)
    good.begin_run(_vector_manifest())
    good.record_contract_record(record)
    good.finish_run("complete")

    entries = read_archive_entries(tmp_path / "forged.nemotrace")
    lines = entries["public/events.ndjson"].split(b"\n")
    tampered: list[bytes] = []
    for line in lines:
        if not line.strip():
            continue
        event = json.loads(line.decode("utf-8"))
        event["annotation"]["payload"]["run_id"] = "f" * 32
        tampered.append(to_canonical_bytes(event))
    tampered_entries = _rewrite_entries(entries, b"\n".join(tampered) + b"\n")
    write_trace_archive(tmp_path / "tampered.nemotrace", tampered_entries)
    report = verify_archive(tmp_path / "tampered.nemotrace")
    assert not report.ok
    assert any("invalid contract record" in error for error in report.errors)


def test_persisted_contract_record_does_not_alias_caller_payloads(tmp_path: Path) -> None:
    """A stored contract decision must not be mutable through the caller.

    ``record_contract_record`` used to store a shallow copy, so changing a
    nested digest after the call changed the archive payload while
    ``verify_archive`` still passed. The stored record and the returned
    projected record are now independent deep copies (review round 3).
    """
    path = tmp_path / "aliasing.nemotrace"
    recorder = _recorder_for(path, _vector_contract())
    recorder.begin_run(_vector_manifest())
    record = dict(_vector_ledger().records[3], sequence=1)  # verifier_evidence
    digests = dict(record["result_field_digests"])
    record["result_field_digests"] = digests
    original = digests["accepted"]
    projected = recorder.record_contract_record(record)
    # Mutate both reachable nested payloads after the call returned.
    digests["accepted"] = "sha256:" + "00" * 32
    projected["annotation"]["payload"]["result_field_digests"]["accepted"] = "sha256:" + "11" * 32
    recorder.finish_run("complete")

    entries = read_archive_entries(path)
    event = json.loads(entries["public/events.ndjson"].decode("utf-8").splitlines()[0])
    assert event["annotation"]["payload"]["result_field_digests"]["accepted"] == original


def test_failed_projection_refuses_finalization(tmp_path: Path) -> None:
    """A partial ledger must not become a verifying archive.

    ``project_contract_trace`` appended records incrementally, so a failure
    partway through left the prefix in the recorder and finalization could
    still write it; a one-record archive of an eleven-record ledger verified
    because the verifier has no expected final sequence. Projection is now
    atomic and a failed projection poisons finalization (review round 3).
    """
    path = tmp_path / "partial.nemotrace"
    recorder = _recorder_for(path, _vector_contract(), secrets=(SECRET,))
    recorder.begin_run(_vector_manifest())
    ledger = ContractTrace(run_id=FIXED_TRACE_ID, ir_sha256=VECTOR_IR_SHA256)
    ledger.subject_snapshot(
        class_id="candidate",
        provider_id="candidate",
        schema="agent-workflow.subject/v1",
        canonicalizer_version="nm1",
        subject_version="sha256:" + "cd" * 32,
        entry_count=2,
        total_bytes=4,
    )
    ledger.snapshot_failure(
        class_id=SECRET,
        diagnostic="NIR-EC013",
        schema="agent-workflow.subject/v1",
        canonicalizer_version="nm1",
    )
    with pytest.raises(TraceError, match="redacted fields"):
        recorder.project_contract_trace(ledger)
    # Atomicity: the valid first record was never appended (white-box: the
    # recorder exposes no public view of its pre-finalization event list).
    events: list[dict[str, Any]] = recorder._events  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
    assert not [event for event in events if event.get("kind") == "annotation"]
    with pytest.raises(TraceError, match="refusing to finalize"):
        recorder.finish_run("complete")
    assert not path.exists()


def test_archive_verifier_rejects_replayed_or_reordered_contract_records(tmp_path: Path) -> None:
    """Contract records must appear once each, in strictly increasing order.

    Validating each record individually cannot see a replay of an existing
    sequence or a reordering of the ledger; both leave the enforcement story
    falsified even though every record is well formed (review round 1).
    """
    base = _project_vector_ledger(tmp_path / "ordered.nemotrace")

    def duplicate_first_annotation(events: list[dict[str, Any]]) -> None:
        index = next(i for i, event in enumerate(events) if event.get("kind") == "annotation")
        events.insert(index + 1, json.loads(json.dumps(events[index])))

    replayed = _tamper_events(base, duplicate_first_annotation, tmp_path / "replayed.nemotrace")
    report = verify_archive(replayed)
    assert not report.ok
    assert any("not consecutive" in error for error in report.errors)

    def reverse_annotations(events: list[dict[str, Any]]) -> None:
        indices = [i for i, event in enumerate(events) if event.get("kind") == "annotation"]
        records = [events[i] for i in indices]
        for index, event in zip(indices, reversed(records), strict=True):
            events[index] = event

    reordered = _tamper_events(base, reverse_annotations, tmp_path / "reordered.nemotrace")
    report = verify_archive(reordered)
    assert not report.ok
    assert any("not consecutive" in error for error in report.errors)


def test_archive_verifier_rejects_a_removed_contract_record(tmp_path: Path) -> None:
    """A missing middle decision must not verify as a valid ledger.

    The ledger assigns contiguous sequences from 1 and the projection writes
    every record, so a gap means a decision was removed after the fact;
    strictly increasing order alone accepted 1, 2, 4, ... (review round 2).
    """
    base = _project_vector_ledger(tmp_path / "ordered.nemotrace")

    def remove_middle_annotation(events: list[dict[str, Any]]) -> None:
        indices = [i for i, event in enumerate(events) if event.get("kind") == "annotation"]
        events.pop(indices[len(indices) // 2])

    tampered = _tamper_events(base, remove_middle_annotation, tmp_path / "gap.nemotrace")
    report = verify_archive(tampered)
    assert not report.ok
    assert any("is not consecutive" in error for error in report.errors)


def test_archive_verifier_rejects_a_contract_annotation_kind_mismatch(tmp_path: Path) -> None:
    """The annotation label must agree with the payload it wraps.

    An event whose ``annotation.kind`` disagrees with ``payload.kind`` used to
    pass verification because only the payload was validated (review round 1).
    """
    base = _project_vector_ledger(tmp_path / "ordered.nemotrace")

    def relabel(events: list[dict[str, Any]]) -> None:
        for event in events:
            if event.get("kind") == "annotation":
                event["annotation"]["kind"] = KIND_INVALIDATION

    tampered = _tamper_events(base, relabel, tmp_path / "relabelled.nemotrace")
    report = verify_archive(tampered)
    assert not report.ok
    assert any("does not match payload kind" in error for error in report.errors)

    # Schema-only consumers must see the same refusal: the payload schema
    # alone cannot compare the two fields, so public-event.schema.json pins
    # the annotation kind to the payload kind itself (review round 2).
    event_validator = _validators()["public-event.schema.json"]
    entries = read_archive_entries(tampered)
    event = next(
        json.loads(line.decode("utf-8"))
        for line in entries["public/events.ndjson"].split(b"\n")
        if line.strip() and json.loads(line.decode("utf-8")).get("kind") == "annotation"
    )
    assert not event_validator.is_valid(event)
    # A label that is not a recognized contract kind is refused too, even
    # though the payload itself is valid.
    event["annotation"]["kind"] = "not_a_contract_kind"
    assert not event_validator.is_valid(event)


def test_archive_verifier_warns_on_contract_summary_count_mismatch(tmp_path: Path) -> None:
    """A tampered contract summary count must never be silently trusted.

    The summary is a cache, so a mismatch is a warning rather than an error —
    but it must be recomputed from the projected annotations and surfaced, as
    the generic summary counts already are (review round 1).
    """
    base = _project_vector_ledger(tmp_path / "ordered.nemotrace")
    entries = read_archive_entries(base)
    summary = json.loads(entries["public/summary.json"].decode("utf-8"))
    assert summary["contract_record_count"] == len(_vector_ledger().records)
    summary["contract_record_count"] = 999
    updated = _replace_entry(entries, "public/summary.json", to_canonical_bytes(summary))
    out = tmp_path / "counts.nemotrace"
    write_trace_archive(out, updated)
    report = verify_archive(out)
    assert report.ok
    assert any("contract_record_count mismatch" in warning for warning in report.warnings)


def test_contract_validator_rejects_null_required_fields_like_the_schema(
    tmp_path: Path,
) -> None:
    """The shared validator must be at least as strict as the annotation schema.

    ``_check_values`` treated an explicitly null required field as an absent
    optional one, so ``effect_result(stage_id=None, effect_id=None)`` passed
    the ledger, the writer, and the archive verifier while the dedicated
    schema rejected it. For every recognized kind and every required field
    the schema itself rejects when null, the shared validator must reject it
    too; a required field the schema allows to be null (only
    ``commit_decision.binding``) is skipped (review round 1).
    """
    _, payloads = _open_contract_archive(_project_vector_ledger(tmp_path / "vector.nemotrace"))
    validator = _validators()["contract-annotation.schema.json"]
    schema = json.loads(
        (SCHEMA_DIR / "contract-annotation.schema.json").read_text(encoding="utf-8")
    )
    checked = 0
    for payload in payloads:
        definition = schema["$defs"][payload["kind"]]
        # The object schema is the ``allOf`` member that declares the required
        # fields; the other members are the envelope ref and the conditional
        # ``if``/``then`` constraints (review round 7).
        required = next(item["required"] for item in definition["allOf"] if "required" in item)
        for field in required:
            broken = dict(payload, **{field: None})
            if validator.is_valid(broken):
                # ``commit_decision.binding`` is required but explicitly
                # nullable (freshness-only commits carry no binding); the
                # validator must not be stricter than the schema either.
                continue
            with pytest.raises(ContractTraceError, match=field):
                validate_contract_record(
                    broken, run_id=payload["run_id"], ir_sha256=payload["ir_sha256"]
                )
            checked += 1
    assert checked > 0


def test_annotation_schema_enforces_conditional_fields_like_the_validator(
    tmp_path: Path,
) -> None:
    """The annotation schema must reject what the shared validator rejects.

    The dedicated schema typed every field but did not encode the
    outcome-dependent rules (a failed ``effect_result`` must name its error, a
    dispatched ``publication_result`` must not name a diagnostic, an approved
    confirmation must name its permit and no reason, and so on), so a
    schema-only consumer accepted records ``validate_contract_record``
    refuses. Every conditional rule is now an ``if``/``then`` constraint and
    this test pins the two validators together (W2 P7 review round 7).
    """
    _, payloads = _open_contract_archive(_project_vector_ledger(tmp_path / "vector.nemotrace"))
    validator = _validators()["contract-annotation.schema.json"]
    effect_digest = "sha256:" + "11" * 32
    violations: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "commit_decision": [
            ("denied without a diagnostic", {"outcome": "denied", "diagnostic": None}),
            ("error without a diagnostic", {"outcome": "error", "diagnostic": None}),
            (
                "admitted with a diagnostic",
                {"outcome": "admitted", "diagnostic": "NIR-EC001"},
            ),
        ],
        "effect_descriptor": [
            ("denied without a diagnostic", {"outcome": "denied", "diagnostic": None}),
            (
                "denied with a prepared effect id",
                {
                    "outcome": "denied",
                    "diagnostic": "NIR-EC015",
                    "effect_id": effect_digest,
                    "profile_id": None,
                    "normalized_args": None,
                    "path": None,
                    "content_sha256": None,
                },
            ),
            ("prepared without an effect id", {"outcome": "prepared", "effect_id": None}),
            ("prepared without a profile", {"outcome": "prepared", "profile_id": None}),
            (
                "prepared without normalized args",
                {"outcome": "prepared", "normalized_args": None},
            ),
            (
                "prepared with a diagnostic",
                {"outcome": "prepared", "diagnostic": "NIR-EC015"},
            ),
        ],
        "effect_confirmation": [
            ("approved without a permit", {"outcome": "approved", "permit_id": None}),
            ("approved without an effect id", {"outcome": "approved", "effect_id": None}),
            ("approved with a denial reason", {"outcome": "approved", "reason": "user_declined"}),
            ("denied without a reason", {"outcome": "denied", "reason": None, "permit_id": None}),
            (
                "denied with a permit",
                {"outcome": "denied", "reason": "user_declined", "permit_id": "permit-1"},
            ),
            (
                "denied with an effect id",
                {
                    "outcome": "denied",
                    "reason": "user_declined",
                    "permit_id": None,
                    "effect_id": effect_digest,
                },
            ),
        ],
        "effect_dispatch": [
            ("denied without a diagnostic", {"outcome": "denied", "diagnostic": None}),
            ("consumed without a permit", {"outcome": "consumed", "permit_id": None}),
            ("consumed without an effect id", {"outcome": "consumed", "effect_id": None}),
            (
                "consumed with a diagnostic",
                {"outcome": "consumed", "diagnostic": "NIR-EC015"},
            ),
            (
                "consumed with a comparison id",
                {"outcome": "consumed", "expected_effect_id": effect_digest},
            ),
        ],
        "publication_result": [
            ("failed without a diagnostic", {"outcome": "failed", "diagnostic": None}),
            ("dispatched with a diagnostic", {"outcome": "dispatched", "diagnostic": "NIR-EC020"}),
        ],
        "effect_result": [
            ("failed without an error", {"outcome": "failed", "error": None}),
            ("succeeded with an error", {"outcome": "succeeded", "error": "boom"}),
        ],
    }
    checked = 0
    for payload in payloads:
        assert validator.is_valid(payload), payload["kind"]
        validate_contract_record(payload, run_id=payload["run_id"], ir_sha256=payload["ir_sha256"])
        for label, mutation in violations.get(payload["kind"], []):
            broken = dict(payload, **mutation)
            assert not validator.is_valid(broken), f"schema accepted {payload['kind']}: {label}"
            with pytest.raises(ContractTraceError):
                validate_contract_record(
                    broken, run_id=payload["run_id"], ir_sha256=payload["ir_sha256"]
                )
            checked += 1
    assert checked == sum(len(items) for items in violations.values())


# ---------------------------------------------------------------------------
# 9. Frozen vectors
# ---------------------------------------------------------------------------


def test_frozen_contract_archive_vectors(tmp_path: Path) -> None:
    vector = json.loads(CONTRACT_VECTORS.read_text(encoding="utf-8"))
    assert vector["format"] == "nemoir.w2-contract-archive-vectors/0.1"
    ledger = _vector_ledger()
    assert ledger.to_ndjson() == vector["ledger_ndjson"]

    recorder = TraceRecorder.create(
        tmp_path / "vector.nemotrace",
        profile="audit",
        provenance=HostProvenance(
            frontend="nemo_dsl",
            target="python",
            compiler_version="0.1.9",
            ir_version="0.1",
            ir_sha256=vector["ir_sha256"],
        ),
        trace_id=vector["trace_id"],
        clock=lambda: FIXED_TIME,
    )
    recorder.begin_run(_vector_manifest())
    assert recorder.project_contract_trace(ledger) == len(ledger.records)
    recorder.finish_run("complete")
    entries = read_archive_entries(tmp_path / "vector.nemotrace")
    assert entries["public/events.ndjson"].decode("utf-8") == vector["events_ndjson"]
    summary = json.loads(entries["public/summary.json"].decode("utf-8"))
    assert summary == vector["summary"]
    manifest, payloads = _open_contract_archive(tmp_path / "vector.nemotrace")
    assert manifest["trace_id"] == vector["trace_id"]
    assert _kinds(payloads) == vector["kinds"]


# ---------------------------------------------------------------------------
# Vector + tamper helpers
# ---------------------------------------------------------------------------


def _vector_manifest() -> Any:
    return WorkflowManifest(
        workflow_id="w2_contract_archive_vector",
        entry_stage_id="Apply",
        exit_stage_ids=frozenset({"Publish"}),
        inputs=(),
        capabilities=frozenset(),
        policies=(),
        stages=(),
    )


def _vector_contract() -> Any:
    return ContractSpec(
        required_features=(),
        ir_sha256=VECTOR_IR_SHA256,
    )


def _vector_ledger() -> ContractTrace:
    """One record of every contract family, with fixed values.

    The frozen vector file pins the exact ledger NDJSON, the projected
    ``public/events.ndjson`` bytes, and the derived summary, so a shape change
    in any record family fails this test until the vector is regenerated.
    """
    trace = ContractTrace(run_id="run-vector", ir_sha256=VECTOR_IR_SHA256)
    trace.subject_snapshot(
        class_id="candidate",
        provider_id="candidate",
        schema="agent-workflow.subject/v1",
        canonicalizer_version="nm1",
        subject_version="sha256:" + "cd" * 32,
        entry_count=2,
        total_bytes=4,
    )
    trace.snapshot_failure(
        class_id="candidate",
        diagnostic="NIR-EC013",
        schema="agent-workflow.subject/v1",
        canonicalizer_version="nm1",
    )
    trace.invalidation(
        class_id="candidate",
        stage_id="Apply",
        prior_subject_version="sha256:" + "cd" * 32,
    )
    trace.verifier_evidence(
        class_id="candidate",
        verifier_id="FinalValidate",
        schema="agent-workflow.subject/v1",
        canonicalizer_version="nm1",
        subject_version="sha256:" + "cd" * 32,
        result_field_digests={"accepted": "sha256:" + "ee" * 32},
    )
    trace.commit_decision(
        class_id="candidate",
        binding="snapshot_handle",
        outcome="denied",
        schema="agent-workflow.effect/v1",
        canonicalizer_version="ew1",
        diagnostic="NIR-EC012",
        expected_subject_version="sha256:" + "cd" * 32,
        observed_subject_version="sha256:" + "ff" * 32,
    )
    trace.effect_descriptor(
        stage_id="Apply",
        capability="fs.write",
        policy_id="p1",
        outcome="prepared",
        schema="agent-workflow.effect/v1",
        canonicalizer_version="ew1",
        effect_id="sha256:" + "11" * 32,
        profile_id="fs.write",
        normalized_args={"path": "src/a.py", "content_sha256": "sha256:" + "22" * 32},
        path="src/a.py",
        content_sha256="sha256:" + "22" * 32,
    )
    trace.effect_confirmation(
        policy_id="p1",
        outcome="approved",
        schema="agent-workflow.effect/v1",
        canonicalizer_version="ew1",
        permit_id="permit-1",
        effect_id="sha256:" + "11" * 32,
        stage_id="Apply",
        capability="fs.write",
    )
    trace.effect_dispatch(
        policy_id="p1",
        outcome="consumed",
        schema="agent-workflow.effect/v1",
        canonicalizer_version="ew1",
        permit_id="permit-1",
        effect_id="sha256:" + "11" * 32,
    )
    trace.effect_result(
        stage_id="Apply",
        policy_id="p1",
        effect_id="sha256:" + "11" * 32,
        outcome="failed",
        permit_id="permit-1",
        error="tool_invocation",
    )
    trace.publication_descriptor(
        stage_id="Publish",
        class_id="candidate",
        subject_version="sha256:" + "cd" * 32,
        destination="published/candidate",
        effect_id="sha256:" + "44" * 32,
        schema="agent-workflow.effect/v1",
        canonicalizer_version="ew1",
    )
    trace.publication_result(
        stage_id="Publish",
        class_id="candidate",
        subject_version="sha256:" + "cd" * 32,
        destination="published/candidate",
        outcome="dispatched",
        effect_id="sha256:" + "44" * 32,
        schema="agent-workflow.effect/v1",
        canonicalizer_version="ew1",
    )
    trace.verify()
    return trace


def test_masked_contract_record_is_not_silently_dropped(tmp_path: Path) -> None:
    """A contract decision that cannot be written fails instead of vanishing.

    A seeded secret echoed into a structural contract field is masked by the
    cleartext scanner; the masked payload would no longer satisfy the
    contract schema, so the projection raises rather than writing a record
    the archive verifier would reject (or silently dropping it).
    """
    recorder = _recorder_for(tmp_path / "masked.nemotrace", _vector_contract(), secrets=(SECRET,))
    recorder.begin_run(_vector_manifest())
    record = dict(_vector_ledger().records[0], class_id=SECRET)
    with pytest.raises(TraceError, match="redacted fields"):
        recorder.record_contract_record(record)


def test_failed_individual_contract_write_poisons_finalization(tmp_path: Path) -> None:
    """A refused individual write must not yield a truncated archive.

    The projection poison covered whole-ledger projection only: writing one
    valid record, having the next refused by the scanner, and then finalizing
    wrote a one-record archive that ``verify_archive`` accepted. Any refused
    contract write now poisons finalization (review round 4).
    """
    path = tmp_path / "individual.nemotrace"
    recorder = _recorder_for(path, _vector_contract(), secrets=(SECRET,))
    recorder.begin_run(_vector_manifest())
    records = _vector_ledger().records
    recorder.record_contract_record(records[0])
    with pytest.raises(TraceError, match="redacted fields"):
        recorder.record_contract_record(dict(records[1], class_id=SECRET))
    with pytest.raises(TraceError, match="refusing to finalize"):
        recorder.finish_run("complete")
    assert not path.exists()


def test_writer_enforces_contract_sequence_continuity(tmp_path: Path) -> None:
    """The writer must not finalize an archive its own verifier rejects.

    ``record_contract_record`` accepted a first record with ``sequence: 2``,
    and ``finish_run`` then wrote an archive whose contract sequence starts
    at 2; ``verify_archive`` rejected the gap. The writer now enforces the
    same consecutive-from-1 rule the verifier enforces, for individual
    writes and for a projected ledger (W2 P7 review round 7).
    """
    path = tmp_path / "gap.nemotrace"
    recorder = _recorder_for(path, _vector_contract())
    recorder.begin_run(_vector_manifest())
    records = _vector_ledger().records
    with pytest.raises(TraceError, match="does not continue the archive"):
        recorder.record_contract_record(dict(records[0], sequence=2))
    with pytest.raises(TraceError, match="refusing to finalize"):
        recorder.finish_run("complete")
    assert not path.exists()

    # A gap after a valid record is refused too, and a ledger whose sequences
    # do not continue an archive that already holds contract records cannot
    # be projected into it.
    recorder = _recorder_for(tmp_path / "gap-after-record.nemotrace", _vector_contract())
    recorder.begin_run(_vector_manifest())
    recorder.record_contract_record(records[0])
    with pytest.raises(TraceError, match="does not continue the archive"):
        recorder.record_contract_record(dict(records[2], sequence=3))
    with pytest.raises(TraceError, match="refusing to finalize"):
        recorder.finish_run("complete")

    recorder = _recorder_for(tmp_path / "gap-projection.nemotrace", _vector_contract())
    recorder.begin_run(_vector_manifest())
    recorder.record_contract_record(records[0])
    with pytest.raises(TraceError, match="does not continue the archive"):
        recorder.project_contract_trace(_vector_ledger())
    with pytest.raises(TraceError, match="refusing to finalize"):
        recorder.finish_run("complete")


def _rewrite_entries(entries: dict[str, bytes], events: bytes) -> dict[str, bytes]:
    """Replace the ledger bytes and rebuild the integrity index/content id."""
    return _replace_entry(entries, "public/events.ndjson", events)


def _replace_entry(entries: dict[str, bytes], name: str, data: bytes) -> dict[str, bytes]:
    """Replace one archive entry and rebuild the integrity index/content id.

    Tamper tests must be indistinguishable from an honest archive at the
    integrity layer, so the rebuilt index is a precondition of the check
    under test.
    """
    updated = dict(entries)
    updated[name] = data
    integrity = json.loads(updated["integrity.json"].decode("utf-8"))
    for entry in integrity["entries"]:
        if entry["path"] == name:
            entry["uncompressed_bytes"] = len(data)
            entry["sha256"] = sha256_tag(data)
    identity = {
        "format": "nemoir.trace.content-identity/0.1",
        "entries": sorted(
            (
                {
                    "path": entry["path"],
                    "sha256": entry["sha256"],
                    "uncompressed_bytes": entry["uncompressed_bytes"],
                }
                for entry in integrity["entries"]
            ),
            key=lambda item: item["path"],
        ),
    }
    integrity["content_identity"] = sha256_tag(to_canonical_bytes(identity))
    updated["integrity.json"] = to_canonical_bytes(integrity)
    return updated


def _project_vector_ledger(path: Path) -> Path:
    """Write one archive carrying a record of every contract family."""
    recorder = _recorder_for(path, _vector_contract())
    recorder.begin_run(_vector_manifest())
    for record in _vector_ledger().records:
        recorder.record_contract_record(record)
    recorder.finish_run("complete")
    return path


def _tamper_events(
    archive: Path, mutate: Callable[[list[dict[str, Any]]], None], out: Path
) -> Path:
    """Rewrite the ledger through ``mutate`` and rebuild the integrity index."""
    entries = read_archive_entries(archive)
    events: list[dict[str, Any]] = [
        json.loads(line.decode("utf-8"))
        for line in entries["public/events.ndjson"].split(b"\n")
        if line.strip()
    ]
    mutate(events)
    payload = b"\n".join(to_canonical_bytes(event) for event in events) + b"\n"
    write_trace_archive(out, _replace_entry(entries, "public/events.ndjson", payload))
    return out
