"""Integrity tests for the redacted contract-decision ledger (W1 P6, spec §8.7).

The P6 proof driver checks that the store and mediator *emit* the right
decisions. This module checks that :class:`~nemoir_runtime.contract_trace.ContractTrace`
itself cannot be undermined: callers cannot mutate what it published, and
:meth:`ContractTrace.verify` rejects records that were tampered with or that
carry malformed values, including well-formed digest substitutions.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from nemoir_runtime.contract_trace import (
    CONTRACT_TRACE_FORMAT,
    ContractTrace,
    ContractTraceError,
)
from nemoir_runtime.effects import EffectMediator
from nemoir_runtime.snapshots import SnapshotStore

if TYPE_CHECKING:
    from collections.abc import Callable

RUN_ID = "trace-integrity"
IR_SHA256 = "sha256:" + "a" * 64
SUBJECT_VERSION = "sha256:" + "b" * 64
FIELD_DIGEST = "sha256:" + "c" * 64
SUBJECT_SCHEMA = "agent-workflow.subject/v1"
EVIDENCE_SCHEMA = "agent-workflow.evidence/v1"


def _ledger() -> ContractTrace:
    trace = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
    trace.verifier_evidence(
        class_id="candidate",
        verifier_id="Evaluate",
        schema=EVIDENCE_SCHEMA,
        canonicalizer_version="nm1",
        subject_version=SUBJECT_VERSION,
        result_field_digests={"passed": FIELD_DIGEST},
    )
    return trace


def test_records_cannot_be_mutated_through_the_returned_view() -> None:
    """A caller cannot substitute a well-formed digest in a nested mapping."""
    trace = _ledger()
    before = trace.to_ndjson()
    published = trace.records[0]
    with pytest.raises(TypeError):
        published["class_id"] = "other"  # type: ignore[index]
    published["result_field_digests"]["passed"] = "sha256:" + "3" * 64
    assert trace.records[0]["result_field_digests"]["passed"] == FIELD_DIGEST
    trace.verify()
    assert trace.to_ndjson() == before


def test_records_iteration_yields_copies_too() -> None:
    trace = _ledger()
    for record in trace:
        record["result_field_digests"]["passed"] = "sha256:" + "3" * 64
    assert trace.records[0]["result_field_digests"]["passed"] == FIELD_DIGEST
    trace.verify()


def test_verify_rejects_an_unknown_commit_binding() -> None:
    trace = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
    trace.commit_decision(
        class_id="candidate",
        binding="eventual_consistency",
        outcome="admitted",
        schema=SUBJECT_SCHEMA,
        canonicalizer_version="nm1",
    )
    with pytest.raises(ContractTraceError) as error:
        trace.verify()
    assert "commit binding" in str(error.value)


def test_verify_rejects_mismatched_confirmation_shapes() -> None:
    """A confirmation record must describe exactly one real outcome.

    ``approved`` carries the issued permit and effect id and no reason;
    ``denied`` carries a known reason and no permit. Anything else is an
    internally inconsistent ledger entry.
    """

    def approved_missing_permit(trace: ContractTrace) -> None:
        trace.effect_confirmation(
            policy_id="policy-1",
            outcome="approved",
            schema="agent-workflow.effect/v1",
            canonicalizer_version="ew1",
            effect_id=FIELD_DIGEST,
        )

    def approved_with_reason(trace: ContractTrace) -> None:
        trace.effect_confirmation(
            policy_id="policy-1",
            outcome="approved",
            schema="agent-workflow.effect/v1",
            canonicalizer_version="ew1",
            permit_id="permit-1",
            effect_id=FIELD_DIGEST,
            reason="user_declined",
        )

    def denied_without_reason(trace: ContractTrace) -> None:
        trace.effect_confirmation(
            policy_id="policy-1",
            outcome="denied",
            schema="agent-workflow.effect/v1",
            canonicalizer_version="ew1",
        )

    def denied_unknown_reason(trace: ContractTrace) -> None:
        trace.effect_confirmation(
            policy_id="policy-1",
            outcome="denied",
            schema="agent-workflow.effect/v1",
            canonicalizer_version="ew1",
            reason="because",
        )

    def denied_with_permit(trace: ContractTrace) -> None:
        trace.effect_confirmation(
            policy_id="policy-1",
            outcome="denied",
            schema="agent-workflow.effect/v1",
            canonicalizer_version="ew1",
            permit_id="permit-1",
            reason="user_declined",
        )

    for emit in (
        approved_missing_permit,
        approved_with_reason,
        denied_without_reason,
        denied_unknown_reason,
        denied_with_permit,
    ):
        trace = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
        emit(trace)
        with pytest.raises(ContractTraceError) as error:
            trace.verify()
        assert "confirmation" in str(error.value)


def test_verify_requires_schema_and_canonicalizer_attribution() -> None:
    """Every decision family names the schema and canonicalizer it ran under.

    P6 requires per-family version attribution; a record that omits it cannot
    be attributed to a contract version, so the ledger must reject it.
    """

    def snapshot_failure(trace: ContractTrace) -> None:
        trace.snapshot_failure(
            class_id="candidate",
            diagnostic="NIR-EC013",
            schema=SUBJECT_SCHEMA,
            canonicalizer_version="nm1",
        )

    def verifier_evidence(trace: ContractTrace) -> None:
        trace.verifier_evidence(
            class_id="candidate",
            verifier_id="Evaluate",
            schema=EVIDENCE_SCHEMA,
            canonicalizer_version="nm1",
            subject_version=SUBJECT_VERSION,
            result_field_digests={"passed": FIELD_DIGEST},
        )

    def commit_decision(trace: ContractTrace) -> None:
        trace.commit_decision(
            class_id="candidate",
            binding="snapshot_handle",
            outcome="admitted",
            schema=SUBJECT_SCHEMA,
            canonicalizer_version="nm1",
        )

    def denied_descriptor(trace: ContractTrace) -> None:
        trace.effect_descriptor(
            stage_id="Apply",
            capability="fs.write",
            policy_id="policy-1",
            outcome="denied",
            schema="agent-workflow.effect/v1",
            canonicalizer_version="ew1",
            diagnostic="NIR-EC015",
        )

    for emit in (snapshot_failure, verifier_evidence, commit_decision, denied_descriptor):
        trace = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
        emit(trace)
        trace.verify()
        record = trace.records[0]
        assert record["schema"]
        assert record["canonicalizer_version"]
        # Dropping either attribution makes the record unattributable.
        for field in ("schema", "canonicalizer_version"):
            damaged = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
            emit(damaged)
            # Tamper through ``vars`` so the ledger's own copy is edited
            # without tripping the private-member lint.
            del vars(damaged)["_records"][0][field]
            with pytest.raises(ContractTraceError):
                damaged.verify()


def test_store_and_mediator_reject_a_foreign_trace_sink() -> None:
    """An enforcing component refuses a sink for another run or contract IR.

    The ledger stamps its own identity on every record, so a mismatched sink
    would attribute this component's decisions to the wrong run and IR while
    the ledger's own integrity check still passed.
    """
    cases = (
        ("run", ContractTrace(run_id="other-run", ir_sha256=IR_SHA256)),
        ("ir", ContractTrace(run_id=RUN_ID, ir_sha256="sha256:" + "d" * 64)),
    )
    for label, trace in cases:
        with pytest.raises(ContractTraceError) as error:
            SnapshotStore(run_id=RUN_ID, ir_sha256=IR_SHA256, trace=trace)
        assert "identity" in str(error.value), label
        with pytest.raises(ContractTraceError) as error:
            EffectMediator(
                run_id=RUN_ID,
                ir_sha256=IR_SHA256,
                workspace_root="/tmp",
                trace=trace,
            )
        assert "identity" in str(error.value), label
    # A matching sink is still accepted.
    matching = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
    SnapshotStore(run_id=RUN_ID, ir_sha256=IR_SHA256, trace=matching)
    EffectMediator(run_id=RUN_ID, ir_sha256=IR_SHA256, workspace_root="/tmp", trace=matching)


def test_verify_rejects_empty_or_malformed_ids_and_diagnostics() -> None:
    cases: tuple[tuple[str, Callable[[ContractTrace], None]], ...] = (
        (
            "class_id",
            lambda trace: trace.snapshot_failure(
                class_id="",
                diagnostic="NIR-EC013",
                schema=SUBJECT_SCHEMA,
                canonicalizer_version="nm1",
            ),
        ),
        (
            "provider_id",
            lambda trace: trace.subject_snapshot(
                class_id="candidate",
                provider_id="",
                schema="agent-workflow.subject/v1",
                canonicalizer_version="nm1",
                subject_version=SUBJECT_VERSION,
                entry_count=1,
                total_bytes=1,
            ),
        ),
        (
            "diagnostic",
            lambda trace: trace.snapshot_failure(
                class_id="candidate",
                diagnostic="EC013",
                schema=SUBJECT_SCHEMA,
                canonicalizer_version="nm1",
            ),
        ),
        (
            "subject_version",
            lambda trace: trace.verifier_evidence(
                class_id="candidate",
                verifier_id="Evaluate",
                schema=EVIDENCE_SCHEMA,
                canonicalizer_version="nm1",
                subject_version="sha256:not-hex",
                result_field_digests={"passed": FIELD_DIGEST},
            ),
        ),
    )
    for field, emit in cases:
        trace = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
        emit(trace)
        with pytest.raises(ContractTraceError) as error:
            trace.verify()
        assert field in str(error.value)


def test_ndjson_is_stable_and_plain_json() -> None:
    trace = _ledger()
    text = trace.to_ndjson()
    assert text == trace.to_ndjson()
    record = json.loads(text.splitlines()[0])
    assert record["format"] == CONTRACT_TRACE_FORMAT
    assert record["run_id"] == RUN_ID
    assert record["ir_sha256"] == IR_SHA256
    assert record["sequence"] == 1
