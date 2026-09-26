"""W1 P4: snapshot-bound verifier evidence and commit admission (spec §8.2-8.3).

Controls from ``docs/submission/w1/execution-plan.md`` §P4:

1. snapshot A -> verify A -> commit A: admitted;
2. snapshot A -> verify A -> present a valid B handle/version: denied
   ``NIR-EC012``;
3. snapshot A -> verify A -> present a live path, forged handle, or handle not
   named by the evidence: denied ``NIR-EC014``;
4. the same A/B substitution with the ``invalidates`` declaration omitted: still
   denied ``NIR-EC012`` (the binding never reads declarations, spec §6.3);
5. use A's handle in another run or IR hash: denied;
6. fail snapshot materialization or verifier isolation: denied ``NIR-EC013`` and
   no evidence; and
7. change the provider contract/canonicalizer so the evidence and active
   contract disagree: denied before commit.

Logical admission only: atomic ``fs.publish_snapshot`` publication, generated
workflow threading, and trace events are W2 work.
"""

from __future__ import annotations

import json
import pickle
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

import pytest

from nemoir_runtime.canonical import sha256_tag, to_canonical_bytes
from nemoir_runtime.contract_trace import KIND_COMMIT_DECISION, KIND_SNAPSHOT_FAILURE, ContractTrace
from nemoir_runtime.errors import ContractDeniedError, StageOutputValidationError
from nemoir_runtime.snapshots import (
    COMMIT_BINDING_SNAPSHOT_HANDLE,
    CommitAdmission,
    SnapshotHandle,
    SnapshotStore,
    VerifierSession,
)
from nemoir_runtime.subjects import CANONICALIZER_NM1, SUBJECT_SCHEMA_ID, SubjectProvider

IR_SHA256 = "sha256:7ef690a58ec7136c141f8b40dc6246f4e961dda48368ec576ed71ee9b76d1782"
OTHER_IR_SHA256 = "sha256:" + "0" * 64
CONTRACT_FIXTURE = Path(__file__).resolve().parent / "vectors" / "contract" / "w1-canonical-ir.json"

PROVIDER = SubjectProvider(
    provider_id="candidate",
    root_id="workspace",
    include=("src/**",),
    exclude=("**/*_test.py",),
)

TREE_A: dict[str, bytes] = {
    "src/a.py": b"a\n",
    "src/b.py": b"b\n",
    "src/a_test.py": b"test\n",
}


def write_tree(root: Path, files: dict[str, bytes]) -> None:
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def run_verifier(session: VerifierSession, *, expected: bytes = b"a\n") -> dict[str, Any]:
    """Stand-in deterministic verifier over the materialized sandbox."""
    sandbox = session.sandbox
    assert (sandbox / "src" / "a.py").read_bytes() == expected
    assert not (sandbox / "src" / "a_test.py").exists()
    cache = sandbox / ".cache"
    cache.mkdir()
    (cache / "verifier.log").write_bytes(b"cache\n")
    return {"passed": True, "score": 1}


def verify_a(
    store: SnapshotStore,
    root: Path,
    provider: SubjectProvider = PROVIDER,
    *,
    expected: bytes = b"a\n",
) -> tuple[SnapshotHandle, str]:
    with store.enter_verifier(
        "candidate",
        provider,
        root,
        verifier_id="Evaluate",
        declared_outputs=("passed", "score"),
    ) as session:
        handle = session.handle
        session.complete(run_verifier(session, expected=expected))
    return handle, store.describe(handle).subject_version


def test_verify_a_admits_a_and_keeps_the_snapshot_immutable(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        handle, version = verify_a(store, root)

        evidence = store.current_evidence("candidate")
        assert evidence is not None
        assert evidence.run_id == "run-1"
        assert evidence.ir_sha256 == IR_SHA256
        assert evidence.verifier_id == "Evaluate"
        assert evidence.subject_version == version
        assert set(evidence.result_fields) == {"passed", "score"}
        assert all(
            digest.startswith("sha256:") for digest in evidence.result_field_digests.values()
        )

        admission = store.admit_commit("candidate", handle)
        assert admission.class_id == "candidate"
        assert admission.subject_version == version
        assert admission.binding == COMMIT_BINDING_SNAPSHOT_HANDLE
        assert admission.snapshot_handle is handle

        # A fresh materialization comes from stored bytes: verifier caches and
        # excluded paths never enter the subject.
        fresh = store.materialize(handle)
        assert (fresh / "src" / "a.py").read_bytes() == b"a\n"
        assert (fresh / "src" / "b.py").read_bytes() == b"b\n"
        assert not (fresh / ".cache").exists()
        assert not (fresh / "src" / "a_test.py").exists()

        # A later live-tree mutation cannot change the stored snapshot.
        (root / "src" / "a.py").write_bytes(b"changed\n")
        assert store.describe(handle).subject_version == version
        assert (store.materialize(handle) / "src" / "a.py").read_bytes() == b"a\n"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), {1, 2}])
def test_verifier_evidence_rejects_non_canonical_values(tmp_path: Path, bad: Any) -> None:
    """A non-canonical verifier output is a controlled boundary error.

    ``VerifierSession.complete`` is a public store entry point a host can drive
    directly (bypassing the runtime's output validation), so
    ``_record_evidence`` must wrap every canonicalizer refusal — unsupported
    value shapes (``TypeError``) and JCS-refused values such as non-finite
    numbers (``ValueError``) — as ``StageOutputValidationError`` and record no
    evidence, instead of letting a raw canonicalizer exception escape.
    """
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        with (
            store.enter_verifier(
                "candidate",
                PROVIDER,
                root,
                verifier_id="Evaluate",
                declared_outputs=("passed", "score"),
            ) as session,
            pytest.raises(StageOutputValidationError, match="not a canonical JSON value"),
        ):
            session.complete({"passed": True, "score": bad})
        assert store.current_evidence("candidate") is None


def test_record_admitted_rejects_stale_or_fabricated_admissions(tmp_path: Path) -> None:
    """A resolved admission must match the store's *current* accepted evidence.

    ``record_admitted`` is the second half of the split the runtime uses for
    batched commits. It revalidates the token against current evidence, so a
    resolve -> invalidate -> record sequence, a token left stale by
    re-verification, an unrelated evidence object, and a foreign run/IR all
    deny instead of recording an admitted decision (spec §8.3.1 step 2). Every
    refusal is also traced as a denied ``commit_decision``, so the ledger never
    shows a resolve without the denial that followed it.
    """
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    ledger = ContractTrace(run_id="run-1", ir_sha256=IR_SHA256)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256, trace=ledger) as store:
        handle, version = verify_a(store, root)
        evidence = store.current_evidence("candidate")
        assert evidence is not None
        assert evidence.subject_version == version

        # resolve -> invalidate -> record: the token is stale. The store has no
        # current evidence, so only the presented token's version is reported.
        stale = store.resolve_commit("candidate", handle)
        store.invalidate_evidence("candidate")
        with pytest.raises(ContractDeniedError) as invalidated:
            store.record_admitted("candidate", stale)
        assert invalidated.value.diagnostic == "NIR-EC014"
        assert invalidated.value.expected_subject_version is None
        assert invalidated.value.observed == version

        # Re-verification after a subject change creates a new evidence object
        # and a new version. The old token stays stale, and the denial reports
        # the current evidence as the expected side and the presented token as
        # the observed side, matching ``resolve_commit``'s convention (A
        # replayed after B must not read as expected A / observed B).
        (root / "src" / "a.py").write_bytes(b"revised\n")
        handle_again, version_again = verify_a(store, root, expected=b"revised\n")
        assert version_again != version
        with pytest.raises(ContractDeniedError, match="current accepted evidence") as replayed:
            store.record_admitted("candidate", stale)
        assert replayed.value.expected_subject_version == version_again
        assert replayed.value.observed == version

        # A token whose evidence object is not the current one is fabricated;
        # it was never issued by this store's resolve path.
        unrelated = replace(stale, evidence=replace(evidence, verifier_id="OtherVerifier"))
        with pytest.raises(
            ContractDeniedError, match="was not issued by this store's resolve path"
        ) as fabricated:
            store.record_admitted("candidate", unrelated)
        assert fabricated.value.expected_subject_version == version_again
        assert fabricated.value.observed == version

        # A foreign run/IR evidence object is refused too.
        foreign = replace(
            stale, evidence=replace(evidence, run_id="other-run", ir_sha256=OTHER_IR_SHA256)
        )
        with pytest.raises(
            ContractDeniedError, match="was not issued by this store's resolve path"
        ) as foreign_denied:
            store.record_admitted("candidate", foreign)
        assert foreign_denied.value.expected_subject_version == version_again
        assert foreign_denied.value.observed == version

        # The genuine, freshly resolved token still records, and recording it
        # consumes the one-shot token: a replay is refused rather than
        # emitting a second admitted decision.
        fresh = store.resolve_commit("candidate", handle_again)
        store.record_admitted("candidate", fresh)
        assert isinstance(fresh, CommitAdmission)
        with pytest.raises(
            ContractDeniedError, match="was not issued by this store's resolve path"
        ):
            store.record_admitted("candidate", fresh)

    # Each refused record call left a denied decision: five denials, then the
    # one admitted decision from the genuine token.
    decisions = [record for record in ledger.records if record["kind"] == KIND_COMMIT_DECISION]
    assert [record["outcome"] for record in decisions] == [
        "denied",
        "denied",
        "denied",
        "denied",
        "admitted",
        "denied",
    ]
    denials = [record for record in decisions if record["outcome"] == "denied"]
    assert all(record["diagnostic"] == "NIR-EC014" for record in denials)
    # The invalidated class has no current evidence (no expected version); the
    # later denials report the current re-verified version as expected and the
    # presented token's version as observed, the same convention as
    # resolve_commit. The final replay denial is the consumed fresh token, so
    # its observed version is the current one.
    assert denials[0]["expected_subject_version"] is None
    assert denials[0]["observed_subject_version"] == version
    assert all(record["expected_subject_version"] == version_again for record in denials[1:])
    assert [record["observed_subject_version"] for record in denials[1:]] == [
        version,
        version,
        version,
        version_again,
    ]


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "omitted"])
def test_ab_substitution_denied_under_declared_and_omitted_invalidation_ir(
    tmp_path: Path, *, declared: bool
) -> None:
    """Each IR variant keys its own store; admission never receives invalidates.

    The canonical fixture hashes to the frozen ir_sha256, and stripping the
    `Apply` invalidation declaration produces a different contract hash, so
    each shape runs under its own real contract. Both shapes share a provider
    and the store API has no invalidation input, so both deny the same A/B
    substitution; the static analyzer that reads the declaration is W2 work.
    """
    declared_ir = _canonical_ir(declared_invalidation=True)
    omitted_ir = _canonical_ir(declared_invalidation=False)
    assert declared_ir != omitted_ir
    declared_sha = sha256_tag(to_canonical_bytes(declared_ir))
    omitted_sha = sha256_tag(to_canonical_bytes(omitted_ir))
    assert declared_sha == IR_SHA256
    assert omitted_sha != IR_SHA256

    ir = declared_ir if declared else omitted_ir
    provider = SubjectProvider.from_ir_json(ir["subject_providers"][0])

    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(
        run_id="run-1", ir_sha256=declared_sha if declared else omitted_sha
    ) as store:
        _, version_a = verify_a(store, root, provider)

        # Undeclared (or declared) replacement of candidate A with candidate B.
        (root / "src" / "a.py").write_bytes(b"revised\n")
        handle_b = store.create_snapshot("candidate", provider, root)
        version_b = store.describe(handle_b).subject_version
        assert version_b != version_a

        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", handle_b)
        assert error.value.diagnostic == "NIR-EC012", declared
        assert error.value.class_id == "candidate"
        assert error.value.expected_subject_version == version_a
        assert error.value.observed == version_b
        assert error.value.binding == COMMIT_BINDING_SNAPSHOT_HANDLE


def _canonical_ir(*, declared_invalidation: bool) -> dict[str, Any]:
    ir: dict[str, Any] = json.loads(CONTRACT_FIXTURE.read_text(encoding="utf-8"))
    if not declared_invalidation:
        for node in ir["nodes"]:
            node["invalidates"] = []
    return ir


def test_forged_live_and_unbound_handles_are_denied_ec014(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        handle, _ = verify_a(store, root)

        candidates: list[object] = [
            SnapshotHandle(),
            object.__new__(SnapshotHandle),
            "src/a.py",
            root / "src" / "a.py",
            {"snapshot_handle": "…"},
        ]
        for candidate in candidates:
            with pytest.raises(ContractDeniedError) as error:
                store.admit_commit("candidate", candidate)
            assert error.value.diagnostic == "NIR-EC014", type(candidate).__name__

        # A different snapshot of identical content has the same version but is
        # not the handle named by accepted evidence: identity, not version
        # equality, gates the headline mode.
        unbound = store.create_snapshot("candidate", PROVIDER, root)
        assert store.describe(unbound).subject_version == store.describe(handle).subject_version
        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", unbound)
        assert error.value.diagnostic == "NIR-EC014"


def test_handle_from_another_run_or_ir_is_denied_ec014(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        handle, _ = verify_a(store, root)

    for run_id, ir_sha256 in (("run-2", IR_SHA256), ("run-3", OTHER_IR_SHA256)):
        with SnapshotStore(run_id=run_id, ir_sha256=ir_sha256) as other:
            verify_a(other, root)
            with pytest.raises(ContractDeniedError) as error:
                other.admit_commit("candidate", handle)
            assert error.value.diagnostic == "NIR-EC014"
            with pytest.raises(ContractDeniedError) as error:
                other.describe(handle)
            assert error.value.diagnostic == "NIR-EC014"


def test_provider_contract_change_denies_before_commit(tmp_path: Path) -> None:
    """Evidence is bound to the contract that produced it (spec §8.4)."""
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        _, version_a = verify_a(store, root)
        # A verified snapshot under a different provider contract (include set
        # changed) has a different subject version and cannot use A's evidence.
        other_provider = SubjectProvider(
            provider_id="candidate",
            root_id="workspace",
            include=("src/a.py",),
        )
        handle_other = store.create_snapshot("candidate", other_provider, root)
        assert store.describe(handle_other).subject_version != version_a
        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", handle_other)
        assert error.value.diagnostic == "NIR-EC012"


def test_materialization_failure_denies_ec013_and_records_no_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)

    def fail_materialization(_self: SnapshotStore, _record: Any) -> Path:
        msg = "scratch unavailable"
        raise OSError(msg)

    monkeypatch.setattr(SnapshotStore, "_materialize", fail_materialization)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        with pytest.raises(ContractDeniedError) as error:
            store.enter_verifier(
                "candidate",
                PROVIDER,
                root,
                verifier_id="Evaluate",
                declared_outputs=("passed",),
            )
        assert error.value.diagnostic == "NIR-EC013"
        assert store.current_evidence("candidate") is None


def test_snapshot_creation_failure_is_ec013(tmp_path: Path) -> None:
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        with pytest.raises(ContractDeniedError) as error:
            store.create_snapshot("candidate", PROVIDER, tmp_path / "missing")
        assert error.value.diagnostic == "NIR-EC013"
        assert store.current_evidence("candidate") is None


def test_reverification_replaces_current_evidence(tmp_path: Path) -> None:
    """Only the latest accepted evidence admits a commit (spec §8.3.1)."""
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        handle_first, _ = verify_a(store, root)
        (root / "src" / "a.py").write_bytes(b"reverified\n")
        handle_second, version_second = verify_a(store, root, expected=b"reverified\n")

        evidence = store.current_evidence("candidate")
        assert evidence is not None
        assert evidence.snapshot_handle is handle_second
        assert evidence.subject_version == version_second

        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", handle_first)
        assert error.value.diagnostic == "NIR-EC012"
        admission = store.admit_commit("candidate", handle_second)
        assert admission.subject_version == version_second


def test_missing_declared_output_records_no_evidence_and_blocks_commit(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        with store.enter_verifier(
            "candidate",
            PROVIDER,
            root,
            verifier_id="Evaluate",
            declared_outputs=("passed", "score"),
        ) as session:
            handle = session.handle
            with pytest.raises(StageOutputValidationError):
                session.complete({"score": 1})
        assert store.current_evidence("candidate") is None
        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", handle)
        assert error.value.diagnostic == "NIR-EC014"


def exploding_verifier(_session: VerifierSession) -> dict[str, Any]:
    msg = "verifier exploded"
    raise RuntimeError(msg)


def test_failed_verifier_records_no_evidence(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        with (
            pytest.raises(RuntimeError, match="verifier exploded"),
            store.enter_verifier(
                "candidate",
                PROVIDER,
                root,
                verifier_id="Evaluate",
                declared_outputs=("passed",),
            ) as session,
        ):
            exploding_verifier(session)
        handle = session.handle
        assert store.current_evidence("candidate") is None
        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", handle)
        assert error.value.diagnostic == "NIR-EC014"


def test_verifier_without_declared_outputs_is_rejected(tmp_path: Path) -> None:
    """Spec §2: a verifier must materialize at least one output (API precondition)."""
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        with pytest.raises(ValueError, match="at least one output"):
            store.enter_verifier(
                "candidate", PROVIDER, root, verifier_id="Evaluate", declared_outputs=()
            )
        assert store.current_evidence("candidate") is None


def test_complete_after_session_exit_is_refused(tmp_path: Path) -> None:
    """Evidence cannot be created after the isolation sandbox has ended."""
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        session = store.enter_verifier(
            "candidate", PROVIDER, root, verifier_id="Evaluate", declared_outputs=("passed",)
        )
        with session:
            result = run_verifier(session)
        with pytest.raises(RuntimeError, match="closed"):
            session.complete(result)
        assert store.current_evidence("candidate") is None
        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", session.handle)
        assert error.value.diagnostic == "NIR-EC014"


def test_handle_cannot_be_materialized_as_a_verifier_output(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        with store.enter_verifier(
            "candidate",
            PROVIDER,
            root,
            verifier_id="Evaluate",
            declared_outputs=("passed",),
        ) as session:
            handle = session.handle
            with pytest.raises(StageOutputValidationError):
                session.complete({"passed": handle})
        assert store.current_evidence("candidate") is None
        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", handle)
        assert error.value.diagnostic == "NIR-EC014"


def test_foreign_evidence_is_denied_ec014(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        handle, _ = verify_a(store, root)
        native = store.current_evidence("candidate")
        assert native is not None
        # Structural invariant guard: evidence for another run or IR hash can
        # never be accepted, even if a later refactor makes evidence injectable.
        store._evidence["candidate"] = replace(  # type: ignore[reportPrivateUsage]  # noqa: SLF001
            native, ir_sha256=OTHER_IR_SHA256
        )
        with pytest.raises(ContractDeniedError) as error:
            store.admit_commit("candidate", handle)
        assert error.value.diagnostic == "NIR-EC014"


def test_run_end_invalidates_handles(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    store = SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256)
    handle, _ = verify_a(store, root)
    assert store.admit_commit("candidate", handle).snapshot_handle is handle

    store.close()
    assert store.current_evidence("candidate") is None
    with pytest.raises(RuntimeError):
        store.describe(handle)
    with pytest.raises(RuntimeError):
        store.materialize(handle)
    with pytest.raises(RuntimeError):
        store.admit_commit("candidate", handle)


def test_handle_is_not_serializable_and_does_not_leak(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        handle, version = verify_a(store, root)

    with pytest.raises(TypeError):
        json.dumps({"subject": handle})
    with pytest.raises(TypeError):
        pickle.dumps(handle)
    with pytest.raises(TypeError):
        copy(handle)
    with pytest.raises(TypeError):
        deepcopy(handle)
    assert repr(handle) == "<OpaqueSnapshotHandle>"
    assert version not in repr(handle)
    assert not hasattr(handle, "__dict__")


class _ExplodingScanIterator:
    """A directory iterator that fails while the walk is consuming it."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def __iter__(self) -> _ExplodingScanIterator:
        return self

    def __next__(self) -> Any:
        msg = "simulated mid-scan directory failure"
        raise OSError(msg)


def test_mid_scan_io_error_is_ec013_and_records_snapshot_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error raised *during* the lazy walk is a fail-closed EC013 decision.

    A concurrent deletion or an I/O error surfaces from the directory iterator,
    not from the ``os.scandir`` call, so it must be classified like every other
    scan failure. Before the scanner converted it, the raw ``OSError`` escaped
    the store: no ``ContractDeniedError`` and no ``snapshot_failure`` record.
    """
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    ledger = ContractTrace(run_id="run-1", ir_sha256=IR_SHA256)

    def exploding_scandir(_path: Any) -> _ExplodingScanIterator:
        return _ExplodingScanIterator()

    monkeypatch.setattr("nemoir_runtime.subjects.os.scandir", exploding_scandir)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256, trace=ledger) as store:
        with pytest.raises(ContractDeniedError) as error:
            store.create_snapshot("candidate", PROVIDER, root)
        assert error.value.diagnostic == "NIR-EC013"
        assert store.current_evidence("candidate") is None

    ledger.verify()
    failures = [record for record in ledger if record["kind"] == KIND_SNAPSHOT_FAILURE]
    assert len(failures) == 1
    assert failures[0]["diagnostic"] == "NIR-EC013"
    assert failures[0]["class_id"] == "candidate"
    # The failed capture is still attributed to the canonical form it built.
    assert failures[0]["schema"] == SUBJECT_SCHEMA_ID
    assert failures[0]["canonicalizer_version"] == CANONICALIZER_NM1


def test_evidence_values_cannot_diverge_from_their_digests(tmp_path: Path) -> None:
    """A post-completion mutation of the caller's result must not reach evidence.

    Evidence stores verifier outputs next to their digests. If the stored value
    stayed aliased to the caller's object, a later in-place mutation would make
    ``result_fields`` disagree with ``result_field_digests``, and a commit
    predicate reading the value would be reading something the evidence never
    hashed (spec §8.2).
    """
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        result: dict[str, Any] = {"passed": [1], "score": {"detail": ["ok"]}}
        with store.enter_verifier(
            "candidate",
            PROVIDER,
            root,
            verifier_id="Evaluate",
            declared_outputs=("passed", "score"),
        ) as session:
            session.complete(result)

        result["passed"].append(2)
        result["score"]["detail"].append("tampered")

        evidence = store.current_evidence("candidate")
        assert evidence is not None
        assert evidence.result_fields["passed"] == [1]
        assert evidence.result_fields["score"] == {"detail": ["ok"]}
        for field, value in evidence.result_fields.items():
            assert sha256_tag(to_canonical_bytes(value)) == evidence.result_field_digests[field]


def test_evidence_cannot_be_mutated_through_result_fields(tmp_path: Path) -> None:
    """Mutating a value read out of evidence must not change the evidence.

    ``MappingProxyType`` guards only the top-level mapping, so a nested list
    returned by ``result_fields`` was still the stored object: appending to it
    made the reader's value disagree with ``result_field_digests`` while the
    digest stayed fixed (spec §8.2). Evidence now keeps canonical bytes and
    hands out a fresh decode per access.
    """
    root = tmp_path / "workspace"
    write_tree(root, TREE_A)
    with SnapshotStore(run_id="run-1", ir_sha256=IR_SHA256) as store:
        with store.enter_verifier(
            "candidate",
            PROVIDER,
            root,
            verifier_id="Evaluate",
            declared_outputs=("items", "detail"),
        ) as session:
            session.complete({"items": [1], "detail": {"notes": ["ok"]}})

        evidence = store.current_evidence("candidate")
        assert evidence is not None
        digest_before = dict(evidence.result_field_digests)

        # Mutate through the returned mapping; the proxy still rejects a
        # top-level rebind, and nested mutation must not reach the record.
        evidence.result_fields["items"].append(2)
        evidence.result_fields["detail"]["notes"].append("tampered")
        with pytest.raises(TypeError):
            evidence.result_fields["items"] = ["replaced"]  # type: ignore[index]

        assert evidence.result_fields["items"] == [1]
        assert evidence.result_fields["detail"] == {"notes": ["ok"]}
        assert dict(evidence.result_field_digests) == digest_before
        for field, value in evidence.result_fields.items():
            assert sha256_tag(to_canonical_bytes(value)) == evidence.result_field_digests[field]

        # A fresh read must not share objects with a previous one.
        first = evidence.result_fields["detail"]
        second = evidence.result_fields["detail"]
        assert first is not second
        assert first["notes"] is not second["notes"]
