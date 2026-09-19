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

if TYPE_CHECKING:
    from collections.abc import Callable

RUN_ID = "trace-integrity"
IR_SHA256 = "sha256:" + "a" * 64
SUBJECT_VERSION = "sha256:" + "b" * 64
FIELD_DIGEST = "sha256:" + "c" * 64


def _ledger() -> ContractTrace:
    trace = ContractTrace(run_id=RUN_ID, ir_sha256=IR_SHA256)
    trace.verifier_evidence(
        class_id="candidate",
        verifier_id="Evaluate",
        schema="agent-workflow.evidence/v1",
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
    )
    with pytest.raises(ContractTraceError) as error:
        trace.verify()
    assert "commit binding" in str(error.value)


def test_verify_rejects_empty_or_malformed_ids_and_diagnostics() -> None:
    cases: tuple[tuple[str, Callable[[ContractTrace], None]], ...] = (
        ("class_id", lambda trace: trace.snapshot_failure(class_id="", diagnostic="NIR-EC013")),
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
            lambda trace: trace.snapshot_failure(class_id="candidate", diagnostic="EC013"),
        ),
        (
            "subject_version",
            lambda trace: trace.verifier_evidence(
                class_id="candidate",
                verifier_id="Evaluate",
                schema="agent-workflow.evidence/v1",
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
