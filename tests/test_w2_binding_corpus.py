"""W2 P9: the commit-binding corpus and parent-swap-resistant ``nm1`` traversal.

Spec §8.3 defines two admission modes:

* ``snapshot_handle`` (the headline mode) commits the exact immutable snapshot
  named by accepted verifier evidence; and
* ``live_admission`` (compatibility only) recomputes the current live subject
  version immediately before entry and requires equality with the evidence
  version, denying ``NIR-EC016`` otherwise. It detects many mutations,
  including declared-invalidation omissions, but it does not prevent a
  mutation between the check and the external effect, and it attaches no
  exact committed-object identity claim.

This module is the P9 corpus: it pins the live-admission positive and denial
paths, the weaker mode's deliberate differences from snapshot identity, the
verifier-materialization boundary, provider/canonicalizer disagreement,
malformed/ambiguous filesystem cases, the generated ``live_admission``
controls carried from the P5 approved deviation (2026-09-22), and the
directory-fd traversal that makes a parent-directory swap unable to redirect a
capture.

The generated-path controls compile real ``.nemo`` sources with the checked-in
compiler and drive the generated ``Agent``/``WorkflowRuntime``; the
hand-built-manifest cases use the public ``ContractEnforcement`` boundary for
the shapes a compiled artifact cannot present (foreign roots, unsupported
canonicalizers, provider disagreement).
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import os
import subprocess
import sys
from collections.abc import Mapping  # noqa: TC003 - runtime annotation
from pathlib import Path
from typing import Any, Literal, cast

import pytest  # type: ignore[import-untyped]

from nemoir_runtime import (
    CommitAdmission,
    ContractDeniedError,
    ContractEnforcement,
    ContractHostConfig,
    ContractSpec,
    ContractStageSpec,
    ContractTrace,
    LiveSubject,
    Nm1Error,
    SnapshotStore,
    SubjectProvider,
    Tool,
    ToolContext,
    ToolRegistry,
    WorkflowValidationError,
)
from nemoir_runtime.contract_trace import KIND_COMMIT_DECISION, KIND_VERIFIER_EVIDENCE
from nemoir_runtime.models import ModelResponse
from nemoir_runtime.subjects import capture_source_tree, scan_source_tree, subject_version

REPO_ROOT = Path(__file__).parents[3]
# ``NEMOIR_NEMO_BIN`` lets a worker test a compiler built in its own target dir.
NEMO_BIN = Path(
    os.environ.get("NEMOIR_NEMO_BIN") or REPO_ROOT / "compiler" / "target" / "debug" / "nemo"
)

# Local runs skip when the compiler binary has not been built; the meta CI job
# sets this variable so a clean checkout that forgot to build `nemo` fails
# loudly instead of silently skipping the generated-path controls.
if os.environ.get("NEMOIR_REQUIRE_GENERATED_TESTS") == "1" and not NEMO_BIN.exists():
    msg = (
        "NEMOIR_REQUIRE_GENERATED_TESTS=1 but the compiler binary is missing at "
        f"{NEMO_BIN}; build it with `cargo build` in compiler/ before running "
        "this suite"
    )
    raise RuntimeError(msg)

requires_nemo = pytest.mark.skipif(
    not NEMO_BIN.exists(), reason="compiler binary not built (run `cargo build`)"
)

TREE_A: dict[str, bytes] = {"src/a.py": b"a\n", "src/b.py": b"b\n"}

LIVE_SOURCE = """\
workflow p9_live {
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
    binding: live_admission
    prompt: "Accept."
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

LIVE_DECOY_SOURCE = LIVE_SOURCE.replace(
    "input { task: string }",
    "input { task: string\n    decoy: string }",
)

LIVE_PUBLISH_SOURCE = LIVE_SOURCE.replace(
    '    binding: live_admission\n    prompt: "Accept."',
    "    binding: live_admission\n"
    '    exec: fs.publish_snapshot(path: "published/candidate", subject: candidate)',
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def _compile_nemo(source: str, out_dir: Path, name: str) -> None:
    """Write an inline ``.nemo`` source and compile it to a Python package."""
    source_path = out_dir.parent / f"{name}.nemo"
    source_path.write_text(source, encoding="utf-8")
    subprocess.run(  # noqa: S603 - the binary path is controlled by the test
        [str(NEMO_BIN), "compile", str(source_path), "--target", "python", "-o", str(out_dir)],
        check=True,
        capture_output=True,
    )


def _load_package(out_dir: Path, package_name: str) -> Any:
    """Import a freshly generated package, bypassing any cached module."""
    for mod_name in list(sys.modules):
        if mod_name == package_name or mod_name.startswith(f"{package_name}."):
            del sys.modules[mod_name]
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    return cast("Any", importlib.import_module(package_name))


def _contract_of(package: Any) -> ContractSpec:
    return cast("ContractSpec", package.CONTRACT)


def _expected_version(tree: Path, provider: SubjectProvider) -> str:
    capture = capture_source_tree(tree, provider)
    return subject_version(provider, capture.entries)


def _trace_factory(contract: ContractSpec) -> tuple[Any, list[ContractTrace]]:
    ledgers: list[ContractTrace] = []

    def factory(run_id: str) -> ContractTrace:
        ledger = ContractTrace(run_id=run_id, ir_sha256=contract.ir_sha256)
        ledgers.append(ledger)
        return ledger

    return factory, ledgers


def _decisions(ledgers: list[ContractTrace]) -> list[Mapping[str, Any]]:
    assert len(ledgers) == 1
    ledger = ledgers[0]
    ledger.verify()
    return [record for record in ledger.records if record["kind"] == KIND_COMMIT_DECISION]


class _ContentModel:
    """Content-only fake adapter: ``{}`` for stages that declare no writes."""

    async def complete(self, request: Any) -> ModelResponse:
        del request
        return ModelResponse(content="{}")


def _shell_tool(handler: Any) -> Tool:
    return Tool(
        name="shell",
        capability="os.shell",
        description="deterministic verifier",
        input_schema={"command": str},
        handler=handler,
        output_schema={"passed": bool},
    )


async def _passing_shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
    del command, ctx
    return {"passed": True}


def _live_contract(
    binding: Literal["snapshot_handle", "live_admission"],
    provider: SubjectProvider,
    *,
    ir_sha256: str = "sha256:" + "9" * 64,
) -> ContractSpec:
    """A hand-built single-class contract in the requested admission mode."""
    return ContractSpec(
        ir_sha256=ir_sha256,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(provider,),
        stages=(
            ContractStageSpec(stage_id="Apply", invalidates=("candidate",)),
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding=binding,
            ),
        ),
    )


def _enforcement_for(
    contract: ContractSpec,
    root: Path,
    *,
    run_id: str,
    trace: ContractTrace | None = None,
) -> ContractEnforcement:
    return ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": root}),
        run_id=run_id,
        trace=trace,
    )


def _verify_candidate(enforcement: ContractEnforcement) -> str:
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
    evidence = enforcement.store.current_evidence("candidate") if enforcement.store else None
    assert evidence is not None
    return evidence.subject_version


# ---------------------------------------------------------------------------
# Live admission: positive and denial corpus
# ---------------------------------------------------------------------------


def test_live_admission_admits_on_live_version_equality(tmp_path: Path) -> None:
    """Equality between the recomputed live version and evidence admits."""
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    ledger = ContractTrace(run_id="run-live", ir_sha256=contract.ir_sha256)
    enforcement = _enforcement_for(contract, tree, run_id="run-live", trace=ledger)

    expected = _verify_candidate(enforcement)
    slots = enforcement.admit_batch(
        commit_stage="Accept", predecessor="Evaluate", binding="live_admission"
    )
    assert slots["candidate"].subject_version == expected

    result = enforcement.result(status="admitted")
    assert result.status == "admitted"
    assert result.classes["candidate"].subject_version == expected
    assert result.classes["candidate"].verifier == "Evaluate"

    ledger.verify()
    decisions = _decisions([ledger])
    assert len(decisions) == 1
    assert decisions[0]["binding"] == "live_admission"
    assert decisions[0]["outcome"] == "admitted"
    assert decisions[0]["expected_subject_version"] == expected
    assert decisions[0]["observed_subject_version"] == expected
    enforcement.close()


def test_live_admission_denies_a_changed_live_tree_with_nir_ec016(tmp_path: Path) -> None:
    """A mutation after verification denies the weaker mode's equality check.

    The denial names the class, provider, expected evidence version, observed
    live version, predecessor -> commit edge, and binding (spec §8.4), and the
    decision is traced as a denied ``live_admission`` record.
    """
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    ledger = ContractTrace(run_id="run-live", ir_sha256=contract.ir_sha256)
    enforcement = _enforcement_for(contract, tree, run_id="run-live", trace=ledger)

    expected = _verify_candidate(enforcement)
    (tree / "src" / "a.py").write_bytes(b"revised\n")
    observed = _expected_version(tree, provider)
    assert observed != expected

    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Accept", predecessor="Evaluate", binding="live_admission"
        )
    error = denied.value
    assert error.diagnostic == "NIR-EC016"
    assert error.class_id == "candidate"
    assert error.provider_id == "candidate"
    assert error.expected_subject_version == expected
    assert error.observed == observed
    assert error.commit_edge == "Evaluate -> Accept"
    assert error.binding == "live_admission"

    # A denial admits nothing and leaves no admitted decision in the ledger.
    assert dict(enforcement.result(status="admitted").classes) == {}
    ledger.verify()
    decisions = _decisions([ledger])
    assert len(decisions) == 1
    assert decisions[0]["binding"] == "live_admission"
    assert decisions[0]["outcome"] == "denied"
    assert decisions[0]["diagnostic"] == "NIR-EC016"
    assert decisions[0]["expected_subject_version"] == expected
    assert decisions[0]["observed_subject_version"] == observed
    enforcement.close()


def test_live_admission_scan_failure_is_a_scan_diagnostic(tmp_path: Path) -> None:
    """A live scan that cannot produce a version is NIR-EC013, not a mismatch.

    A symlink appearing in the live tree after verification makes the frozen
    ``nm1`` scan fail closed. The runtime cannot establish the live version at
    all, so the denial carries the scan diagnostic and no evidence or
    admission is created (spec §6, §8.2.1).
    """
    if os.name != "posix":
        pytest.skip("symlink semantics are POSIX")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    ledger = ContractTrace(run_id="run-live", ir_sha256=contract.ir_sha256)
    enforcement = _enforcement_for(contract, tree, run_id="run-live", trace=ledger)

    expected = _verify_candidate(enforcement)
    (tree / "link.py").symlink_to("src/a.py")

    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Accept", predecessor="Evaluate", binding="live_admission"
        )
    error = denied.value
    assert error.diagnostic == "NIR-EC013"
    assert error.class_id == "candidate"
    assert error.expected_subject_version == expected
    assert error.observed is not None
    assert "live scan failed" in error.observed
    assert error.binding == "live_admission"

    decisions = _decisions([ledger])
    assert [(record["outcome"], record["diagnostic"]) for record in decisions] == [
        ("denied", "NIR-EC013")
    ]
    enforcement.close()


def test_live_admission_refuses_a_presented_candidate(tmp_path: Path) -> None:
    """No workflow/model value is an admission input in live mode.

    The runtime recomputes the live version from trusted host configuration;
    a caller presenting a candidate (the snapshot-mode substitution seam) is
    refused before any scan or admission state change, so a live path can
    never become the commit input.
    """
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    enforcement = _enforcement_for(contract, tree, run_id="run-live")
    _verify_candidate(enforcement)

    for candidate in (tree, tree / "src" / "a.py", "src/a.py", object()):
        with pytest.raises(WorkflowValidationError, match="no candidate input is accepted"):
            enforcement.admit(
                "candidate",
                commit_stage="Accept",
                predecessor="Evaluate",
                binding="live_admission",
                candidate=candidate,
            )
    assert dict(enforcement.result(status="admitted").classes) == {}
    enforcement.close()


def test_live_admission_is_version_equality_not_handle_identity(tmp_path: Path) -> None:
    """The two modes differ exactly where the spec says they do.

    Snapshot mode denies a same-version second snapshot because handle
    identity, not version equality, gates the exact-identity claim
    (``NIR-EC014``). Live mode has no handle to compare: it admits on the
    recomputed live version, and it never asks the caller for a handle.
    """
    tree = tmp_path / "candidate"
    other = tmp_path / "other"
    _write_tree(tree, TREE_A)
    _write_tree(other, TREE_A)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))

    snapshot = _live_contract("snapshot_handle", provider, ir_sha256="sha256:" + "1" * 64)
    snapshot_enforcement = _enforcement_for(snapshot, tree, run_id="run-snapshot")
    _verify_candidate(snapshot_enforcement)
    store = snapshot_enforcement.store
    assert store is not None
    same_version_handle = store.create_snapshot("candidate", provider, other)
    assert store.describe(same_version_handle).subject_version == _expected_version(tree, provider)
    with pytest.raises(ContractDeniedError) as denied:
        snapshot_enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
            candidate=same_version_handle,
        )
    assert denied.value.diagnostic == "NIR-EC014"
    snapshot_enforcement.close()

    live = _live_contract("live_admission", provider, ir_sha256="sha256:" + "2" * 64)
    live_enforcement = _enforcement_for(live, tree, run_id="run-live")
    _verify_candidate(live_enforcement)
    admission = live_enforcement.admit_batch(
        commit_stage="Accept", predecessor="Evaluate", binding="live_admission"
    )
    assert admission["candidate"].subject_version == _expected_version(tree, provider)
    live_enforcement.close()


def test_live_admission_after_invalidation_denies_before_the_scan(tmp_path: Path) -> None:
    """A stale class is denied as NIR-EC014 even in live mode.

    Live admission only weakens the identity check; it does not weaken the
    freshness requirement. Invalidation after verification makes the class
    stale, and the denial happens before any live scan.
    """
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    enforcement = _enforcement_for(contract, tree, run_id="run-live")
    expected = _verify_candidate(enforcement)

    enforcement.invalidate(("candidate",))
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Accept", predecessor="Evaluate", binding="live_admission"
        )
    assert denied.value.diagnostic == "NIR-EC014"
    assert denied.value.class_id == "candidate"
    assert denied.value.expected_subject_version == expected
    assert denied.value.binding == "live_admission"
    enforcement.close()


def test_live_admission_requires_version_bound(tmp_path: Path) -> None:
    """The compatibility binding is a version-bound feature; freshness-only
    artifacts cannot declare it (``NIR-EC010``)."""
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    freshness_only = ContractSpec(
        ir_sha256="sha256:" + "3" * 64,
        required_features=("obligation_freshness/v1",),
        stages=(
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding="live_admission",
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="version_bound_subjects"):
        ContractEnforcement(
            contract=freshness_only,
            host_config=ContractHostConfig(roots={"workspace": tree}),
            run_id="run-live",
            trace=None,
        )


def test_live_admission_rejects_an_unsupported_canonicalizer(tmp_path: Path) -> None:
    """Provider/canonicalizer disagreement fails closed at the boundary.

    The runtime implements ``nm1`` only; an artifact naming another
    canonicalizer is refused (``NIR-EC009``) before any run, so live admission
    can never compute a version with a canonicalizer the target does not
    preserve.
    """
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(
        provider_id="candidate",
        root_id="workspace",
        include=("**",),
        canonicalizer_version="nm2",
    )
    contract = _live_contract("live_admission", provider)
    with pytest.raises(Nm1Error) as error:
        _enforcement_for(contract, tree, run_id="run-live")
    assert error.value.diagnostic == "NIR-EC009"
    assert "nm2" in error.value.message


def test_live_subject_binding_rejects_a_mismatched_provider(tmp_path: Path) -> None:
    """A store's bound live subject must use the class's own provider.

    ``provider_id == class_id`` is the frozen linkage rule (spec §1.2). The
    binding is construction input, so the mismatch is refused before the store
    exists rather than at resolve time; a direct caller cannot recompute a
    class's live version under a different provider.
    """
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    other = SubjectProvider(provider_id="other", root_id="workspace", include=("**",))
    with pytest.raises(ValueError, match="provider_id == class_id"):
        SnapshotStore(
            run_id="run-live",
            ir_sha256="sha256:" + "9" * 64,
            live_subjects={"candidate": LiveSubject(provider=other, root=tree)},
        )


def test_live_admission_scans_only_the_bound_trusted_root(tmp_path: Path) -> None:
    """The live check cannot be redirected to a decoy root.

    Reproduces the W2 P9 review-round-2 finding: a direct caller pointed
    ``resolve_live_commit`` at a pristine decoy root while the configured
    trusted root had changed, and the store issued a valid admission that
    ``record_admitted`` accepted. The provider and root are now bound at
    construction, so the check scans the trusted root and denies
    ``NIR-EC016``; there is no per-call root parameter to redirect.
    """
    trusted = tmp_path / "trusted"
    decoy = tmp_path / "decoy"
    _write_tree(trusted, TREE_A)
    _write_tree(decoy, TREE_A)  # pristine copy of the verified content
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    ledger = ContractTrace(run_id="run-live", ir_sha256=contract.ir_sha256)
    enforcement = _enforcement_for(contract, trusted, run_id="run-live", trace=ledger)
    expected = _verify_candidate(enforcement)
    store = enforcement.store
    assert store is not None

    # The decoy still holds the exact verified bytes, so the pre-fix
    # caller-supplied root would have passed the equality check.
    assert _expected_version(decoy, provider) == expected

    # The live authority is construction-bound: no per-call provider/root
    # override exists on the public resolve method.
    parameters = list(inspect.signature(SnapshotStore.resolve_live_commit).parameters)
    assert parameters == ["self", "class_id"]

    # The configured trusted root changes after verification while the decoy
    # still holds the verified bytes; the bound scan sees the change.
    (trusted / "src" / "a.py").write_bytes(b"CHANGED\n")
    with pytest.raises(ContractDeniedError) as denied:
        store.resolve_live_commit("candidate")
    assert denied.value.diagnostic == "NIR-EC016"
    assert denied.value.class_id == "candidate"
    assert denied.value.binding == "live_admission"
    decisions = _decisions([ledger])
    assert [(record["outcome"], record["diagnostic"]) for record in decisions] == [
        ("denied", "NIR-EC016")
    ]
    assert dict(enforcement.result(status="admitted").classes) == {}
    enforcement.close()


def test_live_admission_requires_a_bound_live_subject() -> None:
    """A store with no bound live subject refuses live admission.

    ``live_admission`` checks the run's trusted root; a store constructed
    without the binding has no trusted root to check and refuses
    (``NIR-EC009``) instead of accepting a caller-supplied one.
    """
    store = SnapshotStore(run_id="run-live", ir_sha256="sha256:" + "9" * 64)
    with pytest.raises(ContractDeniedError) as denied:
        store.resolve_live_commit("candidate")
    assert denied.value.diagnostic == "NIR-EC009"
    assert denied.value.class_id == "candidate"
    assert denied.value.binding == "live_admission"
    store.close()


def test_fabricated_live_admission_is_refused(tmp_path: Path) -> None:
    """A hand-built admission cannot record without the store's own resolve.

    ``record_admitted`` revalidates against current evidence, but that alone
    let a direct caller construct a ``CommitAdmission`` carrying the current
    evidence and record it as admitted without ``resolve_live_commit`` ever
    running (the live tree could have changed). Only admissions this store
    issued through ``resolve_commit``/``resolve_live_commit`` can be recorded;
    a fabricated token is denied ``NIR-EC014`` and traced, and a successful
    record consumes the token so it cannot be replayed.
    """
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    ledger = ContractTrace(run_id="run-live", ir_sha256=contract.ir_sha256)
    enforcement = _enforcement_for(contract, tree, run_id="run-live", trace=ledger)
    expected = _verify_candidate(enforcement)
    store = enforcement.store
    assert store is not None
    current = store.current_evidence("candidate")
    assert current is not None

    # The live tree changes after verification; no live scan is run.
    (tree / "src" / "a.py").write_bytes(b"changed\n")
    fabricated = CommitAdmission(
        class_id="candidate",
        subject_version=current.subject_version,
        binding="live_admission",
        snapshot_handle=current.snapshot_handle,
        evidence=current,
    )
    with pytest.raises(
        ContractDeniedError, match="was not issued by this store's resolve path"
    ) as denied:
        store.record_admitted("candidate", fabricated)
    assert denied.value.diagnostic == "NIR-EC014"
    assert denied.value.class_id == "candidate"
    assert denied.value.expected_subject_version == expected
    assert denied.value.binding == "live_admission"

    decisions = _decisions([ledger])
    assert [(record["outcome"], record["diagnostic"]) for record in decisions] == [
        ("denied", "NIR-EC014")
    ]
    assert dict(enforcement.result(status="admitted").classes) == {}

    # A store-issued token records once; replaying it is refused. The live
    # tree is restored first so the genuine resolve passes its equality check.
    (tree / "src" / "a.py").write_bytes(TREE_A["src/a.py"])
    issued = store.resolve_live_commit("candidate")
    assert isinstance(issued, CommitAdmission)
    store.record_admitted("candidate", issued)
    with pytest.raises(ContractDeniedError, match="was not issued by this store's resolve path"):
        store.record_admitted("candidate", issued)
    enforcement.close()


def test_live_admission_multi_class_batch_is_atomic(tmp_path: Path) -> None:
    """One changed live class denies the whole batch; no class is admitted."""
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_tree(root_a, {"a.txt": b"a"})
    _write_tree(root_b, {"b.txt": b"b"})
    contract = ContractSpec(
        ir_sha256="sha256:" + "4" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="alpha", root_id="root_a", include=("**",)),
            SubjectProvider(provider_id="beta", root_id="root_b", include=("**",)),
        ),
        stages=(
            ContractStageSpec(stage_id="VerifyA", verifier_for="alpha", verdict="passed"),
            ContractStageSpec(stage_id="VerifyB", verifier_for="beta", verdict="passed"),
            ContractStageSpec(
                stage_id="Commit",
                commit_requires=("alpha", "beta"),
                commit_binding="live_admission",
            ),
        ),
    )
    ledger = ContractTrace(run_id="run-batch", ir_sha256=contract.ir_sha256)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"root_a": root_a, "root_b": root_b}),
        run_id="run-batch",
        trace=ledger,
    )

    def _verify(class_id: str, verifier_id: str) -> None:
        session = enforcement.enter_verifier(
            class_id, verifier_id=verifier_id, declared_outputs=("passed",)
        )
        assert session is not None
        with session:
            enforcement.complete_verifier(
                class_id,
                verifier_id=verifier_id,
                session=session,
                outputs={"passed": True},
                declared_outputs=("passed",),
            )

    _verify("alpha", "VerifyA")
    _verify("beta", "VerifyB")
    # Only beta's live tree changed; the batch must still be all-or-nothing.
    (root_b / "b.txt").write_bytes(b"changed")

    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Commit", predecessor="VerifyB", binding="live_admission"
        )
    assert denied.value.diagnostic == "NIR-EC016"
    assert denied.value.class_id == "beta"
    assert dict(enforcement.result(status="admitted").classes) == {}
    enforcement.close()


def test_live_admission_rejects_an_unsupported_symlink_policy(tmp_path: Path) -> None:
    """Provider disagreement with the runtime surface fails closed.

    ``nm1`` has no ``follow_internal``, so a provider declaring it is refused
    at the boundary (``NIR-EC009``); live admission can never run with a
    provider shape the frozen canonicalizer does not implement.
    """
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(
        provider_id="candidate",
        root_id="workspace",
        include=("**",),
        symlinks="follow_internal",
    )
    contract = _live_contract("live_admission", provider)
    with pytest.raises(Nm1Error) as error:
        _enforcement_for(contract, tree, run_id="run-live")
    assert error.value.diagnostic == "NIR-EC009"
    assert "follow_internal" in error.value.message


def test_live_admission_special_file_fails_closed(tmp_path: Path) -> None:
    """An ambiguous filesystem entry in the live tree is a scan failure.

    A FIFO appearing after verification cannot be canonicalized by ``nm1``;
    the live admission scan fails closed with ``NIR-EC013`` and no evidence or
    admission is created.
    """
    if os.name != "posix":
        pytest.skip("POSIX special files")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    enforcement = _enforcement_for(contract, tree, run_id="run-live")
    expected = _verify_candidate(enforcement)
    os.mkfifo(tree / "entry.fifo")

    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Accept", predecessor="Evaluate", binding="live_admission"
        )
    assert denied.value.diagnostic == "NIR-EC013"
    assert denied.value.expected_subject_version == expected
    assert denied.value.binding == "live_admission"
    enforcement.close()


# ---------------------------------------------------------------------------
# Generated live_admission controls (P5 approved-deviation carryover)
# ---------------------------------------------------------------------------


@requires_nemo
def test_generated_live_admission_valid_path_admits(tmp_path: Path) -> None:
    """A compiled live-mode artifact admits A/A through the generated Agent."""
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LIVE_SOURCE, out_dir, "p9_live")
    package = _load_package(out_dir, "p9_live")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    factory, ledgers = _trace_factory(contract)

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        contract_trace_factory=factory,
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert result.commit_result.diagnostic is None
    expected = _expected_version(tree, contract.subject_providers[0])
    assert result.commit_result.classes["candidate"].subject_version == expected
    decisions = _decisions(ledgers)
    assert [(record["binding"], record["outcome"]) for record in decisions] == [
        ("live_admission", "admitted")
    ]
    # The manifest carries the declared binding, not a silent snapshot
    # fallback.
    manifest_source = (out_dir / "p9_live" / "_manifest.py").read_text(encoding="utf-8")
    assert 'commit_binding="live_admission"' in manifest_source
    assert 'commit_binding="snapshot_handle"' not in manifest_source


@requires_nemo
def test_generated_live_admission_verifier_runs_in_the_materialization(
    tmp_path: Path,
) -> None:
    """The live-mode verifier still runs only in the immutable materialization.

    Live admission changes the admission-time gate, not verifier isolation:
    the verifier receives the snapshot sandbox, the live root is untouched by
    verification, and the evidence version is the captured version. A live
    mutation after verification then denies ``NIR-EC016``.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LIVE_SOURCE, out_dir, "p9_live")
    package = _load_package(out_dir, "p9_live")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    version_a = _expected_version(tree, contract.subject_providers[0])
    sandboxes: list[Path | None] = []
    factory, ledgers = _trace_factory(contract)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        assert command == "./verify"
        sandbox = ctx.verifier_root
        assert sandbox is not None
        sandboxes.append(sandbox)
        assert (sandbox / "src" / "a.py").read_bytes() == b"a\n"
        return {"passed": True}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        contract_trace_factory=factory,
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert len(sandboxes) == 1
    assert sandboxes[0] is not None
    assert sandboxes[0] != tree
    assert "nemoir-snapshots-" in str(sandboxes[0])
    assert (tree / "src" / "a.py").read_bytes() == b"a\n"
    evidence = [r for r in ledgers[0].records if r["kind"] == KIND_VERIFIER_EVIDENCE]
    assert evidence[0]["subject_version"] == version_a


@requires_nemo
def test_generated_live_admission_changed_tree_denies_through_the_agent(
    tmp_path: Path,
) -> None:
    """P5 control 3 in live mode: evidence A + changed live tree denies.

    The verifier mutates the trusted live tree after the runtime captured the
    snapshot. The commit's admission-time equality check recomputes B, denies
    ``NIR-EC016`` through the generated ``Agent``, and attaches a denied
    terminal ``CommitResult``; the ledger records the denied decision and the
    evidence that was actually produced.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LIVE_SOURCE, out_dir, "p9_live")
    package = _load_package(out_dir, "p9_live")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    version_a = _expected_version(tree, contract.subject_providers[0])
    factory, ledgers = _trace_factory(contract)

    async def mutating_shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        (tree / "src" / "a.py").write_bytes(b"revised\n")
        return {"passed": True}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(mutating_shell)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        contract_trace_factory=factory,
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(agent.run(package.AgentInput(task="t")))

    error = denied.value
    assert error.diagnostic == "NIR-EC016"
    assert error.class_id == "candidate"
    assert error.expected_subject_version == version_a
    assert error.observed == _expected_version(tree, contract.subject_providers[0])
    assert error.binding == "live_admission"
    commit_result = cast("Any", error.commit_result)
    assert commit_result is not None
    assert commit_result.status == "denied"
    assert commit_result.diagnostic == "NIR-EC016"
    assert commit_result.ir_sha256 == contract.ir_sha256

    ledger = ledgers[0]
    ledger.verify()
    evidence = [r for r in ledger.records if r["kind"] == KIND_VERIFIER_EVIDENCE]
    assert len(evidence) == 1
    assert evidence[0]["subject_version"] == version_a
    assert [(r["binding"], r["outcome"]) for r in _decisions(ledgers)] == [
        ("live_admission", "denied")
    ]


@requires_nemo
def test_generated_live_admission_input_cannot_redirect_the_trusted_root(
    tmp_path: Path,
) -> None:
    """The live-path half of P5 control 4: an input path cannot be the subject.

    The workflow carries a decoy path to a pristine copy of the subject; the
    verifier mutates the trusted host root. If a workflow value could redirect
    the live check, the decoy would make admission pass. It denies
    ``NIR-EC016`` instead, proving the runtime recomputes from trusted host
    configuration (execution plan §3.5).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LIVE_DECOY_SOURCE, out_dir, "p9_live_decoy")
    package = _load_package(out_dir, "p9_live")
    tree = tmp_path / "candidate"
    pristine = tmp_path / "pristine"
    _write_tree(tree, TREE_A)
    _write_tree(pristine, TREE_A)
    contract = _contract_of(package)
    factory, ledgers = _trace_factory(contract)

    async def mutating_shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        (tree / "src" / "a.py").write_bytes(b"revised\n")
        return {"passed": True}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(mutating_shell)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        contract_trace_factory=factory,
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(agent.run(package.AgentInput(task="t", decoy=str(pristine / "src" / "a.py"))))
    assert denied.value.diagnostic == "NIR-EC016"
    assert denied.value.binding == "live_admission"
    assert [(r["binding"], r["outcome"]) for r in _decisions(ledgers)] == [
        ("live_admission", "denied")
    ]


@requires_nemo
def test_generated_live_admission_publication_publishes_the_verified_snapshot(
    tmp_path: Path,
) -> None:
    """Publication stays exact in live mode: the verified snapshot is published.

    Live admission weakens the admission-time gate, not the published object.
    ``fs.publish_snapshot`` publishes the evidence-named immutable snapshot
    (spec §8.3: publication from the immutable store is covered by the
    exact-version claim), while the trace records the ``live_admission``
    binding for the commit decision.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LIVE_PUBLISH_SOURCE, out_dir, "p9_live_publish")
    package = _load_package(out_dir, "p9_live")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    factory, ledgers = _trace_factory(contract)

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=ContractHostConfig(
            roots={"workspace": tree}, effect_workspace_root=tmp_path / "work"
        ),
        contract_trace_factory=factory,
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    commit_result = result.commit_result
    assert commit_result is not None
    assert commit_result.status == "admitted"
    assert len(commit_result.effects) == 1
    effect = commit_result.effects[0]
    assert effect.capability == "fs.publish_snapshot"
    assert effect.status == "dispatched"
    expected = _expected_version(tree, contract.subject_providers[0])
    assert effect.subject_version == expected
    assert effect.subject_version == commit_result.classes["candidate"].subject_version

    destination = tmp_path / "work" / "published" / "candidate"
    published = {relative: (destination / relative).read_bytes() for relative in TREE_A}
    assert published == TREE_A
    assert [(r["binding"], r["outcome"]) for r in _decisions(ledgers)] == [
        ("live_admission", "admitted")
    ]


# ---------------------------------------------------------------------------
# Traversal hardening: directory-fd/openat-style capture
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="directory-fd traversal is POSIX")
@pytest.mark.parametrize("entry_point", ["capture", "scan"])
def test_parent_directory_swap_fails_closed(
    tmp_path: Path, monkeypatch: Any, entry_point: str
) -> None:
    """A parent swap during the scan is detected and refused.

    The descriptor walk reads the directory that was actually listed (a swap
    cannot redirect the read to the attacker tree), but a version computed
    from a directory that is no longer reachable at the scanned path must not
    be accepted. The swap below leaves the attacker tree at the path after the
    directory descriptor is open; the post-walk identity check re-resolves the
    path and fails closed with ``NIR-EC013`` instead of returning the old
    tree's version. The attacker bytes are never returned either way.
    """
    root = tmp_path / "root"
    listed = root / "dir"
    listed.mkdir(parents=True)
    (listed / "a.txt").write_bytes(b"original\n")
    attacker = tmp_path / "attacker"
    attacker.mkdir()
    (attacker / "a.txt").write_bytes(b"attacker\n")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))

    real_scandir = os.scandir
    calls = {"count": 0}

    def swapping_scandir(path: Any = ".", *args: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 2:
            # The parent directory has already been opened (by descriptor in
            # the hardened walk, by path in a path-based walk); swap the path.
            listed.rename(tmp_path / "dir-original")
            attacker.rename(listed)
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", swapping_scandir)
    entry_point_fn = capture_source_tree if entry_point == "capture" else scan_source_tree
    with pytest.raises(Nm1Error) as error:
        entry_point_fn(root, provider)
    assert error.value.diagnostic == "NIR-EC013"
    assert "was replaced during the scan" in error.value.message
    assert "dir" in error.value.message


def test_live_admission_fails_closed_when_the_live_path_is_swapped_mid_scan(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A mid-scan parent swap cannot admit under the old live mapping.

    This is the live-admission form of the parent-swap finding: the descriptor
    walk would recompute the old directory's version and admit, while the
    current path holds changed bytes. The post-walk identity check refuses the
    scan, so the admission denies ``NIR-EC013`` and no class is admitted.
    """
    if os.name != "posix":
        pytest.skip("directory-fd traversal is POSIX")
    candidate = tmp_path / "candidate"
    (candidate / "dir").mkdir(parents=True)
    (candidate / "dir" / "a.txt").write_bytes(b"original\n")
    attacker = tmp_path / "attacker"
    attacker.mkdir()
    (attacker / "a.txt").write_bytes(b"attacker\n")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    contract = _live_contract("live_admission", provider)
    ledger = ContractTrace(run_id="run-live", ir_sha256=contract.ir_sha256)
    enforcement = _enforcement_for(contract, candidate, run_id="run-live", trace=ledger)
    expected = _verify_candidate(enforcement)

    real_scandir = os.scandir
    calls = {"count": 0}

    def swapping_scandir(path: Any = ".", *args: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] == 2:
            (candidate / "dir").rename(tmp_path / "dir-original")
            attacker.rename(candidate / "dir")
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", swapping_scandir)
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Accept", predecessor="Evaluate", binding="live_admission"
        )
    assert denied.value.diagnostic == "NIR-EC013"
    assert denied.value.class_id == "candidate"
    assert denied.value.expected_subject_version == expected
    assert denied.value.binding == "live_admission"
    assert dict(enforcement.result(status="admitted").classes) == {}
    decisions = _decisions([ledger])
    assert [(record["outcome"], record["diagnostic"]) for record in decisions] == [
        ("denied", "NIR-EC013")
    ]
    enforcement.close()


@pytest.mark.skipif(os.name != "posix", reason="FIFO semantics are POSIX")
def test_file_replaced_by_a_fifo_fails_closed_without_blocking(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A listed regular file replaced by a FIFO is rejected, not opened-blocked.

    ``O_RDONLY`` on a FIFO blocks until a writer appears. The read adds
    ``O_NONBLOCK`` so the open returns immediately and the descriptor-type
    check rejects the FIFO with ``NIR-EC013``; the flag is asserted directly
    so the regression does not depend on wall-clock behavior.
    """
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.txt").write_bytes(b"a\n")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))

    real_open = os.open
    raced = {"done": False}
    seen_flags: list[int] = []

    def racing_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if path == "a.txt" and kwargs.get("dir_fd") is not None and not raced["done"]:
            raced["done"] = True
            seen_flags.append(flags)
            (root / "a.txt").unlink()
            os.mkfifo(root / "a.txt")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(root, provider)
    assert error.value.diagnostic == "NIR-EC013"
    assert "unsupported filesystem entry" in error.value.message
    assert raced["done"]
    assert seen_flags
    assert seen_flags[0] & os.O_NONBLOCK


def test_traversal_fails_closed_without_dir_fd_support(tmp_path: Path, monkeypatch: Any) -> None:
    """A platform without directory-fd primitives fails closed, not by path."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.txt").write_bytes(b"a\n")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    monkeypatch.setattr(os, "supports_dir_fd", frozenset())
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(root, provider)
    assert error.value.diagnostic == "NIR-EC013"
    assert "directory-fd traversal" in error.value.message


def test_symlinked_entry_fails_closed_through_the_fd_walk(tmp_path: Path) -> None:
    """The hardened walk keeps the frozen symlink rejection (NIR-EC013)."""
    if os.name != "posix":
        pytest.skip("symlink semantics are POSIX")
    root = tmp_path / "root"
    root.mkdir()
    (root / "real.py").write_bytes(b"x")
    (root / "link.py").symlink_to("real.py")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(root, provider)
    assert error.value.diagnostic == "NIR-EC013"
    assert "link.py" in error.value.message


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory semantics")
def test_missing_root_fails_closed_through_the_fd_walk(tmp_path: Path) -> None:
    """A root that cannot be opened as a directory is NIR-EC013."""
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(tmp_path / "missing", provider)
    assert error.value.diagnostic == "NIR-EC013"
