"""W1 P6: one contract proof bound to the frozen IR hash (spec §§8.2-8.3, 8.7).

Controls from ``docs/submission/w1/execution-plan.md`` §P6:

| Case | Expected result |
|---|---|
| A verified, A admitted | admitted |
| A verified, B presented | denied, subject mismatch |
| A confirmed, B dispatched | denied, descriptor mismatch |
| Trace inspected | same run id and frozen IR hash on every decision |

The driver loads the canonical W1 IR fixture, requires its exact frozen
``ir_sha256``, and derives the contract facts it exercises (subject provider
and effect profile) from that artifact rather than from a hand-built
stand-in. It then runs the positive control and both denial families through
the real P4/P5 mechanisms with one shared
:class:`~nemoir_runtime.contract_trace.ContractTrace`, and asserts that every
recorded decision names the run, the contract-bearing IR hash, and the
schema/canonicalizer version it is about.

Scope: this is the minimal W1 proof fixture. Generated-workflow threading,
atomic ``fs.publish_snapshot`` publication, and projection into the released
``.nemotrace`` archive are W2 work (plan §P6 W2 handoff); W1 keeps this test as
the small proof oracle. The checked-in vectors in
``tests/vectors/contract/w1-proof-vectors.json`` are produced by
:func:`test_evidence_and_descriptor_vectors_are_stable` with
``NEMOIR_UPDATE_W1_VECTORS=1`` and compared byte-for-byte otherwise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import pytest

from nemoir_runtime.canonical import sha256_tag, to_canonical_bytes
from nemoir_runtime.capabilities import (
    FS_WRITE_EDIT_EXACT_DESCRIPTOR,
    FS_WRITE_EXACT_DESCRIPTOR,
)
from nemoir_runtime.contract_trace import (
    CONTRACT_TRACE_FORMAT,
    KIND_COMMIT_DECISION,
    KIND_EFFECT_CONFIRMATION,
    KIND_EFFECT_DESCRIPTOR,
    KIND_EFFECT_DISPATCH,
    KIND_SUBJECT_SNAPSHOT,
    KIND_VERIFIER_EVIDENCE,
    ContractTrace,
)
from nemoir_runtime.effects import (
    CANONICALIZER_EW1,
    EFFECT_SCHEMA_ID,
    ApprovalPermit,
    EffectMediator,
    PreparedEffect,
)
from nemoir_runtime.errors import ContractDeniedError
from nemoir_runtime.snapshots import (
    EVIDENCE_SCHEMA_ID,
    SnapshotStore,
    VerifierEvidence,
    VerifierSession,
)
from nemoir_runtime.subjects import CANONICALIZER_NM1, SUBJECT_SCHEMA_ID, SubjectProvider

CONTRACT_DIR = Path(__file__).resolve().parent / "vectors" / "contract"
IR_FIXTURE = CONTRACT_DIR / "w1-canonical-ir.json"
VECTOR_FIXTURE = CONTRACT_DIR / "w1-proof-vectors.json"
VECTOR_FORMAT = "nemoir.w1-proof-vectors/0.1"
UPDATE_ENV = "NEMOIR_UPDATE_W1_VECTORS"

IR_SHA256 = "sha256:6482cad8cae4b894fbed3a917729acdbf66cf145c754e8a9e37d727e77aa8923"
RUN_ID = "w1-proof"
CLASS_ID = "candidate"
VERIFIER_ID = "Evaluate"
STAGE_ID = "Apply"
POLICY_ID = "before fs.write(path, content) requires user.confirm"
WORKSPACE_ROOT_ID = "workspace"

TREE_A: dict[str, bytes] = {
    "src/a.py": b"a\n",
    "src/b.py": b"b\n",
    "src/a_test.py": b"test\n",
}
TREE_B: dict[str, bytes] = {"src/a.py": b"b\n"}

# The exact record families the driver emits, in enforcement order. Pinning
# the sequence here documents what one full proof run looked like.
EXPECTED_KINDS = (
    KIND_SUBJECT_SNAPSHOT,
    KIND_VERIFIER_EVIDENCE,
    KIND_COMMIT_DECISION,
    KIND_EFFECT_DESCRIPTOR,
    KIND_EFFECT_CONFIRMATION,
    KIND_EFFECT_DESCRIPTOR,
    KIND_EFFECT_DISPATCH,
    KIND_EFFECT_DESCRIPTOR,
    KIND_EFFECT_DISPATCH,
    KIND_SUBJECT_SNAPSHOT,
    KIND_COMMIT_DECISION,
    KIND_SUBJECT_SNAPSHOT,
    KIND_COMMIT_DECISION,
    KIND_EFFECT_DESCRIPTOR,
    KIND_EFFECT_CONFIRMATION,
    KIND_EFFECT_DESCRIPTOR,
    KIND_EFFECT_DISPATCH,
    KIND_EFFECT_DESCRIPTOR,
)


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def _load_contract_fixture() -> tuple[dict[str, Any], SubjectProvider]:
    """Load the canonical IR and require its frozen canonical hash.

    The provider and effect profile are taken from the artifact, so the proof
    cannot drift from the compiled contract it claims to enforce. Generated
    manifest loading (``_manifest.py``/``workflow.json``) is W2 handoff item 3;
    W1 reads the same serialized fields the generated manifest will carry.
    """
    ir: dict[str, Any] = json.loads(IR_FIXTURE.read_text(encoding="utf-8"))
    assert ir["ir_version"] == "0.2"
    assert ir["required_features"] == [
        "obligation_freshness/v1",
        "obligation_verdicts/v1",
        "version_bound_subjects/v1",
    ]
    assert sha256_tag(to_canonical_bytes(ir)) == IR_SHA256

    providers = cast("list[Any]", ir["subject_providers"])
    assert len(providers) == 1
    provider = SubjectProvider.from_ir_json(providers[0])
    assert provider.provider_id == CLASS_ID
    assert provider.kind == "source_tree"
    assert provider.root_id == WORKSPACE_ROOT_ID
    assert provider.canonicalizer_version == CANONICALIZER_NM1

    # The artifact declares every catalog operation of the confirmation-reached
    # capability, sorted by profile id (spec §8.4/§8.5).
    assert ir["effect_profiles"] == sorted(
        (
            {
                "profile_id": profile.profile_id,
                "capability": profile.capability,
                "tool_id": profile.tool_id,
                "protected_params": list(profile.protected_params),
                "canonicalizer_version": profile.canonicalizer_version,
                "binding": profile.binding,
            }
            for profile in (FS_WRITE_EDIT_EXACT_DESCRIPTOR, FS_WRITE_EXACT_DESCRIPTOR)
        ),
        key=lambda profile: profile["profile_id"],
    )
    confirmation = ir["policies"][0]["confirmation"]
    assert confirmation["binding"] == "exact_descriptor"
    assert confirmation["profile_ids"] == [
        "fs.write/edit/exact_descriptor",
        "fs.write/exact_descriptor",
    ]
    commit = next(node for node in ir["nodes"] if node.get("commit_requires"))
    assert commit["commit_requires"] == [CLASS_ID]
    assert commit["commit_binding"] == "snapshot_handle"
    assert ir["workflow"]["entry"] == "Propose"
    return ir, provider


def _run_verifier(session: VerifierSession) -> dict[str, Any]:
    """Deterministic verifier over the isolated materialization of snapshot A."""
    sandbox = session.sandbox
    assert (sandbox / "src" / "a.py").read_bytes() == b"a\n"
    assert (sandbox / "src" / "b.py").read_bytes() == b"b\n"
    assert not (sandbox / "src" / "a_test.py").exists()
    # Verifier caches stay inside the sandbox and never touch stored bytes.
    cache = sandbox / ".cache"
    cache.mkdir()
    (cache / "verifier.log").write_bytes(b"cache\n")
    return {"passed": True, "score": 1}


def _verify_a(store: SnapshotStore, provider: SubjectProvider, root: Path) -> VerifierEvidence:
    with store.enter_verifier(
        CLASS_ID,
        provider,
        root,
        verifier_id=VERIFIER_ID,
        declared_outputs=("passed", "score"),
    ) as session:
        session.complete(_run_verifier(session))
    evidence = store.current_evidence(CLASS_ID)
    assert evidence is not None
    return evidence


def _prepare_fs_write(
    mediator: EffectMediator,
    root: Path,
    *,
    path: str,
    content: str,
) -> PreparedEffect:
    return mediator.prepare(
        stage_id=STAGE_ID,
        capability="fs.write",
        args={"path": root / path, "content": content},
        policy_id=POLICY_ID,
        tool_id=FS_WRITE_EXACT_DESCRIPTOR.tool_id,
        tool_params=FS_WRITE_EXACT_DESCRIPTOR.protected_params,
    )


def _deny(
    mediator: EffectMediator, prepared: PreparedEffect, permit: ApprovalPermit | None
) -> ContractDeniedError:
    with pytest.raises(ContractDeniedError) as error:
        mediator.consume(permit, prepared)
    return error.value


def test_contract_proof_records_admission_and_both_denials(tmp_path: Path) -> None:
    """One run: A/A admitted, subject A/B denied, effect A/B denied."""
    _ir, provider = _load_contract_fixture()
    root = tmp_path / "workspace"
    other = tmp_path / "other"
    _write_tree(root, TREE_A)
    _write_tree(other, TREE_B)

    ledger = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
    with SnapshotStore(run_id=RUN_ID, ir_sha256=IR_SHA256, trace=ledger) as store:
        mediator = EffectMediator(
            run_id=RUN_ID,
            ir_sha256=IR_SHA256,
            workspace_root=root,
            trace=ledger,
        )

        # Positive control: snapshot A -> verify A -> admit A.
        evidence_a = _verify_a(store, provider, root)
        version_a = evidence_a.subject_version
        admission = store.admit_commit(CLASS_ID, evidence_a.snapshot_handle)
        assert admission.subject_version == version_a
        assert admission.binding == "snapshot_handle"

        # Positive control: confirm descriptor A -> dispatch descriptor A,
        # then refuse reuse of the consumed permit.
        prepared_a = _prepare_fs_write(mediator, root, path="src/a.py", content="a\n")
        permit_a = mediator.issue_permit(prepared_a)
        mediator.consume(
            permit_a, _prepare_fs_write(mediator, root, path="src/a.py", content="a\n")
        )
        assert (
            _deny(
                mediator,
                _prepare_fs_write(mediator, root, path="src/a.py", content="a\n"),
                permit_a,
            ).diagnostic
            == "NIR-EC015"
        )

        # Version substitution: B has never been verified, so A's evidence is
        # current; the commit must deny on the version comparison (EC012).
        handle_b = store.create_snapshot(CLASS_ID, provider, other)
        with pytest.raises(ContractDeniedError) as denied_b:
            store.admit_commit(CLASS_ID, handle_b)
        assert denied_b.value.diagnostic == "NIR-EC012"
        assert denied_b.value.expected_subject_version == version_a

        # Identity: a second snapshot of the same tree has an equal version but
        # is not the handle named by accepted evidence (EC014).
        handle_a2 = store.create_snapshot(CLASS_ID, provider, root)
        assert store.describe(handle_a2).subject_version == version_a
        with pytest.raises(ContractDeniedError) as denied_identity:
            store.admit_commit(CLASS_ID, handle_a2)
        assert denied_identity.value.diagnostic == "NIR-EC014"

        # Effect substitution: confirmation for descriptor A cannot dispatch B.
        prepared_a2 = _prepare_fs_write(mediator, root, path="src/a.py", content="a\n")
        permit_a2 = mediator.issue_permit(prepared_a2)
        prepared_b = _prepare_fs_write(mediator, root, path="src/b.py", content="b\n")
        assert _deny(mediator, prepared_b, permit_a2).diagnostic == "NIR-EC015"

        # Canonicalization failures deny before confirmation and still record
        # the attempted descriptor creation.
        with pytest.raises(ContractDeniedError) as denied_escape:
            mediator.prepare(
                stage_id=STAGE_ID,
                capability="fs.write",
                args={"path": "../escape.py", "content": "x\n"},
                policy_id=POLICY_ID,
                tool_id=FS_WRITE_EXACT_DESCRIPTOR.tool_id,
                tool_params=FS_WRITE_EXACT_DESCRIPTOR.protected_params,
            )
        assert denied_escape.value.diagnostic == "NIR-EC015"

    records = list(ledger)
    assert tuple(record["kind"] for record in records) == EXPECTED_KINDS
    ledger.verify()

    # Every record names the run, the contract IR, and its schema version.
    for record in records:
        assert record["format"] == CONTRACT_TRACE_FORMAT
        assert record["run_id"] == RUN_ID
        assert record["ir_sha256"] == IR_SHA256
    assert all(
        record["schema"] == SUBJECT_SCHEMA_ID
        and record["canonicalizer_version"] == CANONICALIZER_NM1
        for record in records
        if record["kind"] == KIND_SUBJECT_SNAPSHOT
    )
    assert all(
        record["schema"] == EVIDENCE_SCHEMA_ID
        and record["canonicalizer_version"] == CANONICALIZER_NM1
        and record["subject_version"] == version_a
        for record in records
        if record["kind"] == KIND_VERIFIER_EVIDENCE
    )
    commits = [record for record in records if record["kind"] == KIND_COMMIT_DECISION]
    assert [record["outcome"] for record in commits] == ["admitted", "denied", "denied"]
    # A commit decision compares subject versions, so it is attributed to the
    # subject schema and the canonicalizer that produced them.
    assert all(
        record["schema"] == SUBJECT_SCHEMA_ID
        and record["canonicalizer_version"] == CANONICALIZER_NM1
        for record in commits
    )
    assert commits[0]["expected_subject_version"] == version_a
    assert commits[1]["diagnostic"] == "NIR-EC012"
    assert commits[1]["expected_subject_version"] == version_a
    assert commits[2]["diagnostic"] == "NIR-EC014"
    descriptors = [record for record in records if record["kind"] == KIND_EFFECT_DESCRIPTOR]
    assert [record["outcome"] for record in descriptors] == [
        "prepared",
        "prepared",
        "prepared",
        "prepared",
        "prepared",
        "denied",
    ]
    dispatched = [record for record in records if record["kind"] == KIND_EFFECT_DISPATCH]
    assert [record["outcome"] for record in dispatched] == ["consumed", "denied", "denied"]
    assert [record["diagnostic"] for record in dispatched] == [None, "NIR-EC015", "NIR-EC015"]
    assert dispatched[0]["permit_id"] == "permit-1"
    assert dispatched[1]["permit_id"] == "permit-1"
    assert dispatched[2]["permit_id"] == "permit-2"
    confirmations = [record for record in records if record["kind"] == KIND_EFFECT_CONFIRMATION]
    assert [record["outcome"] for record in confirmations] == ["approved", "approved"]
    assert [record["permit_id"] for record in confirmations] == ["permit-1", "permit-2"]
    # Every effect-family record names the effect schema and canonicalizer it
    # was evaluated under, including a descriptor that never canonicalized:
    # the versions name the canonical form that was required.
    for record in records:
        if record["kind"] in (
            KIND_EFFECT_CONFIRMATION,
            KIND_EFFECT_DISPATCH,
            KIND_EFFECT_DESCRIPTOR,
        ):
            assert record["schema"] == EFFECT_SCHEMA_ID
            assert record["canonicalizer_version"] == CANONICALIZER_EW1
    denied_descriptors = [record for record in descriptors if record["outcome"] == "denied"]
    assert len(denied_descriptors) == 1
    assert denied_descriptors[0]["diagnostic"] == "NIR-EC015"


def test_contract_proof_trace_has_no_raw_content_or_handles(tmp_path: Path) -> None:
    """The redacted ledger never carries subject bytes, handles, or write data."""
    _ir, provider = _load_contract_fixture()
    root = tmp_path / "workspace"
    _write_tree(root, TREE_A)
    ledger = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
    with SnapshotStore(run_id=RUN_ID, ir_sha256=IR_SHA256, trace=ledger) as store:
        evidence = _verify_a(store, provider, root)
        store.admit_commit(CLASS_ID, evidence.snapshot_handle)

    text = ledger.to_ndjson()
    assert "OpaqueSnapshotHandle" not in text
    assert "SnapshotHandle(" not in text
    assert str(root) not in text
    # No record value carries raw subject or write content; only digests do.
    forbidden = {"a\n", "b\n", "test\n", "print('hi')"}
    for record in ledger:
        for value in record.values():
            assert not (isinstance(value, str) and value in forbidden)
        json.dumps(dict(record))


def test_evidence_and_descriptor_vectors_are_stable(tmp_path: Path) -> None:
    """Recompute the checked-in evidence and descriptor vectors from the fixture.

    Run with ``NEMOIR_UPDATE_W1_VECTORS=1`` to regenerate after a deliberate,
    reviewed semantics change; otherwise the checked-in bytes must match.
    """
    _ir, provider = _load_contract_fixture()
    root = tmp_path / "workspace"
    _write_tree(root, TREE_A)
    with SnapshotStore(run_id=RUN_ID, ir_sha256=IR_SHA256) as store:
        evidence_a = _verify_a(store, provider, root)
        version_a = evidence_a.subject_version
        mediator = EffectMediator(run_id=RUN_ID, ir_sha256=IR_SHA256, workspace_root=root)
        prepared = _prepare_fs_write(mediator, root, path="src/a.py", content="a\n")

    computed: dict[str, Any] = {
        "format": VECTOR_FORMAT,
        "ir_sha256": IR_SHA256,
        "subject": {
            "class_id": CLASS_ID,
            "provider_id": provider.provider_id,
            "provider_kind": provider.kind,
            "canonicalizer_version": provider.canonicalizer_version,
            "subject_version": version_a,
            "entry_count": 2,
            "total_bytes": 4,
        },
        "evidence": {
            "schema": EVIDENCE_SCHEMA_ID,
            "class_id": CLASS_ID,
            "verifier_id": VERIFIER_ID,
            "subject_version": version_a,
            "result_field_digests": dict(evidence_a.result_field_digests),
        },
        "effect": {
            "schema": prepared.descriptor.schema,
            "canonicalizer_version": prepared.profile.canonicalizer_version,
            "policy_id": prepared.descriptor.policy_id,
            "path": prepared.descriptor.normalized_sensitive_args["path"],
            "content_sha256": prepared.descriptor.normalized_sensitive_args["content_sha256"],
            "effect_id": prepared.descriptor.effect_id,
        },
    }
    serialized = json.dumps(computed, indent=2, sort_keys=True) + "\n"
    if os.environ.get(UPDATE_ENV) == "1":
        VECTOR_FIXTURE.write_text(serialized, encoding="utf-8")
    # Byte-for-byte, so whitespace or key-order drift in the checked-in file
    # cannot pass unnoticed.
    assert VECTOR_FIXTURE.read_text(encoding="utf-8") == serialized
