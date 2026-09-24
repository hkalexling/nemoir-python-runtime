"""Redacted contract-decision ledger for the version-bound execution contract.

Design freeze: ``docs/submission/execution-contract-spec.md`` §§8.2-8.3, 8.7
(meta repository). This is the W1 P6 proof surface: it records the decisions
that :mod:`nemoir_runtime.snapshots` and :mod:`nemoir_runtime.effects` actually
make, so the A/A positive control and the A/B denial variants can be inspected
as one run-scoped, attributable trace instead of as separate unit assertions.

Every record names the run, the contract-bearing IR hash, and the schema and
canonicalizer version it is about. Record families follow the plan's P6 list:

* ``subject_snapshot`` / ``snapshot_failure`` — snapshot creation outcomes.
* ``verifier_evidence`` — bound evidence creation after verifier success.
* ``commit_decision`` — the admit/deny decision and the versions compared.
* ``effect_descriptor`` — ``ew1`` descriptor construction outcomes.
* ``effect_confirmation`` — a fresh permit issued for a confirmed effect.
* ``effect_dispatch`` — the permit-consume decision (consumed or denied); the
  external effect outcome belongs to the dispatch site (W2 archive
  projection), so ``consumed`` means the confirmed descriptor was admitted for
  immediate dispatch, not that the handler returned successfully.

Scope and non-claims (spec §6.3, §8.7): the ledger is content attribution to
one contract-bearing IR, not producer attestation; digests may still leak
equality or low-entropy information, and privacy is not claimed. It is not the
released ``.nemotrace`` archive either — W2 projects these families into the
archive per spec §8.7. Records never contain raw subject bytes, write content,
or an opaque snapshot handle: values are digests, ids, counts, and decisions,
and :meth:`ContractTrace.verify` fails if any record is not plain JSON. The one
path value that is recorded is the ``ew1``-normalized *workspace-relative*
path of a confirmed effect — the same value displayed to the confirming user
and hashed into the ``EffectId``; the absolute trusted root is never recorded.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Any, Protocol, cast

from nemoir_runtime.errors import NemoIRRuntimeError

CONTRACT_TRACE_FORMAT = "nemoir.contract-trace/0.1"

KIND_SUBJECT_SNAPSHOT = "subject_snapshot"
KIND_SNAPSHOT_FAILURE = "snapshot_failure"
KIND_VERIFIER_EVIDENCE = "verifier_evidence"
KIND_COMMIT_DECISION = "commit_decision"
KIND_EFFECT_DESCRIPTOR = "effect_descriptor"
KIND_EFFECT_CONFIRMATION = "effect_confirmation"
KIND_EFFECT_DISPATCH = "effect_dispatch"
KIND_PUBLICATION_DESCRIPTOR = "publication_descriptor"
KIND_PUBLICATION_RESULT = "publication_result"

COMMIT_OUTCOMES = frozenset({"admitted", "denied", "error"})
DESCRIPTOR_OUTCOMES = frozenset({"prepared", "denied"})
DISPATCH_OUTCOMES = frozenset({"consumed", "denied"})
PUBLICATION_OUTCOMES = frozenset({"dispatched", "failed"})
COMMIT_BINDINGS = frozenset({"snapshot_handle", "live_admission"})
# A confirmation outcome is a decision, not a diagnostic: a user declining is
# not a contract violation, so the denied form carries a `reason` instead of a
# NIR-EC code.
CONFIRMATION_OUTCOMES = frozenset({"approved", "denied"})
CONFIRMATION_DENIAL_REASONS = frozenset({"user_declined", "invalid_result"})

_DIGEST_PREFIX = "sha256:"
_DIGEST_LENGTH = len(_DIGEST_PREFIX) + 64
_DIAGNOSTIC_PATTERN = re.compile(r"NIR-EC[0-9]{3}")

_COMMON_FIELDS = ("format", "kind", "run_id", "ir_sha256", "sequence")

_REQUIRED_FIELDS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        KIND_SUBJECT_SNAPSHOT: frozenset(
            {
                "class_id",
                "provider_id",
                "schema",
                "canonicalizer_version",
                "subject_version",
                "entry_count",
                "total_bytes",
            }
        ),
        KIND_SNAPSHOT_FAILURE: frozenset(
            {"class_id", "diagnostic", "schema", "canonicalizer_version"}
        ),
        KIND_VERIFIER_EVIDENCE: frozenset(
            {
                "class_id",
                "verifier_id",
                "schema",
                "canonicalizer_version",
                "subject_version",
                "result_field_digests",
            }
        ),
        KIND_COMMIT_DECISION: frozenset(
            {"class_id", "binding", "outcome", "schema", "canonicalizer_version"}
        ),
        KIND_EFFECT_DESCRIPTOR: frozenset(
            {"stage_id", "capability", "policy_id", "outcome", "schema", "canonicalizer_version"}
        ),
        KIND_EFFECT_CONFIRMATION: frozenset(
            {"policy_id", "outcome", "schema", "canonicalizer_version"}
        ),
        KIND_EFFECT_DISPATCH: frozenset(
            {"policy_id", "outcome", "schema", "canonicalizer_version"}
        ),
        KIND_PUBLICATION_DESCRIPTOR: frozenset(
            {
                "stage_id",
                "class_id",
                "subject_version",
                "destination",
                "effect_id",
                "schema",
                "canonicalizer_version",
            }
        ),
        KIND_PUBLICATION_RESULT: frozenset(
            {
                "stage_id",
                "class_id",
                "subject_version",
                "destination",
                "outcome",
                "effect_id",
                "schema",
                "canonicalizer_version",
            }
        ),
    }
)

_OPTIONAL_FIELDS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        KIND_SUBJECT_SNAPSHOT: frozenset(),
        KIND_SNAPSHOT_FAILURE: frozenset(),
        KIND_VERIFIER_EVIDENCE: frozenset(),
        KIND_COMMIT_DECISION: frozenset(
            {"diagnostic", "expected_subject_version", "observed_subject_version"}
        ),
        KIND_EFFECT_DESCRIPTOR: frozenset(
            {"effect_id", "path", "content_sha256", "diagnostic", "profile_id", "normalized_args"}
        ),
        KIND_EFFECT_CONFIRMATION: frozenset(
            {"permit_id", "effect_id", "stage_id", "capability", "reason"}
        ),
        KIND_EFFECT_DISPATCH: frozenset(
            {
                "permit_id",
                "effect_id",
                "expected_effect_id",
                "observed_effect_id",
                "diagnostic",
            }
        ),
        KIND_PUBLICATION_DESCRIPTOR: frozenset(),
        KIND_PUBLICATION_RESULT: frozenset({"diagnostic"}),
    }
)


class ContractTraceError(NemoIRRuntimeError):
    """A contract-trace record or ledger failed its own integrity rules."""


def require_trace_identity(trace: ContractEventSink | None, *, run_id: str, ir_sha256: str) -> None:
    """Reject a sink that observes a different run or contract IR.

    A ledger stamps its own identity on every record, so an enforcing
    component wired to a foreign ledger would attribute its decisions to the
    wrong run and the wrong contract-bearing IR while the ledger's own
    integrity check still passed. Construction is the last moment where that
    mismatch is cheap to catch, so the store and the mediator refuse to build.
    """
    if trace is None:
        return
    if trace.run_id != run_id or trace.ir_sha256 != ir_sha256:
        msg = (
            "contract trace sink identity does not match the enforcing component: "
            f"sink run_id={trace.run_id!r} ir_sha256={trace.ir_sha256!r}, "
            f"component run_id={run_id!r} ir_sha256={ir_sha256!r}"
        )
        raise ContractTraceError(msg)


class ContractEventSink(Protocol):
    """The decision-notification surface :class:`ContractTrace` implements.

    :class:`~nemoir_runtime.snapshots.SnapshotStore` and
    :class:`~nemoir_runtime.effects.EffectMediator` accept an optional sink and
    call only the methods for the decisions they own. Every mechanism passes
    the values it enforced with, never a caller-supplied summary.

    ``run_id`` and ``ir_sha256`` are part of the protocol because a sink is
    only usable by a component enforcing the same run and contract IR;
    :func:`require_trace_identity` enforces that at construction.
    """

    @property
    def run_id(self) -> str: ...

    @property
    def ir_sha256(self) -> str: ...

    def subject_snapshot(
        self,
        *,
        class_id: str,
        provider_id: str,
        schema: str,
        canonicalizer_version: str,
        subject_version: str,
        entry_count: int,
        total_bytes: int,
    ) -> None: ...

    def snapshot_failure(
        self, *, class_id: str, diagnostic: str, schema: str, canonicalizer_version: str
    ) -> None: ...

    def verifier_evidence(
        self,
        *,
        class_id: str,
        verifier_id: str,
        schema: str,
        canonicalizer_version: str,
        subject_version: str,
        result_field_digests: Mapping[str, str],
    ) -> None: ...

    def commit_decision(
        self,
        *,
        class_id: str,
        binding: str | None,
        outcome: str,
        schema: str,
        canonicalizer_version: str,
        diagnostic: str | None = None,
        expected_subject_version: str | None = None,
        observed_subject_version: str | None = None,
    ) -> None: ...

    def effect_descriptor(
        self,
        *,
        stage_id: str,
        capability: str,
        policy_id: str,
        outcome: str,
        schema: str,
        canonicalizer_version: str,
        effect_id: str | None = None,
        profile_id: str | None = None,
        normalized_args: Mapping[str, Any] | None = None,
        path: str | None = None,
        content_sha256: str | None = None,
        diagnostic: str | None = None,
    ) -> None: ...

    def effect_confirmation(
        self,
        *,
        policy_id: str,
        outcome: str,
        schema: str,
        canonicalizer_version: str,
        permit_id: str | None = None,
        effect_id: str | None = None,
        stage_id: str | None = None,
        capability: str | None = None,
        reason: str | None = None,
    ) -> None: ...

    def effect_dispatch(
        self,
        *,
        policy_id: str,
        outcome: str,
        schema: str,
        canonicalizer_version: str,
        permit_id: str | None = None,
        effect_id: str | None = None,
        expected_effect_id: str | None = None,
        observed_effect_id: str | None = None,
        diagnostic: str | None = None,
    ) -> None: ...

    def publication_descriptor(
        self,
        *,
        stage_id: str,
        class_id: str,
        subject_version: str,
        destination: str,
        effect_id: str,
        schema: str,
        canonicalizer_version: str,
    ) -> None: ...

    def publication_result(
        self,
        *,
        stage_id: str,
        class_id: str,
        subject_version: str,
        destination: str,
        outcome: str,
        effect_id: str,
        schema: str,
        canonicalizer_version: str,
        diagnostic: str | None = None,
    ) -> None: ...


class ContractTrace:
    """Run-scoped, self-verifying, redacted contract-decision ledger.

    One ledger belongs to one run and one contract-bearing IR hash, matching
    the store and mediator it observes. ``records`` are returned read-only and
    :meth:`to_ndjson` serializes them with sorted keys, so the checked-in
    vectors are byte-stable.
    """

    def __init__(self, *, run_id: str, ir_sha256: str) -> None:
        if not isinstance(run_id, str) or not run_id:  # type: ignore[reportUnnecessaryIsInstance] - guards untrusted host input
            msg = "contract trace run_id must be a non-empty string"
            raise ContractTraceError(msg)
        if not _is_digest(ir_sha256):
            msg = (
                f"contract trace ir_sha256 must be 'sha256:' plus 64 lowercase hex digits, "
                f"got {ir_sha256!r}"
            )
            raise ContractTraceError(msg)
        self._run_id = run_id
        self._ir_sha256 = ir_sha256
        self._records: list[dict[str, Any]] = []

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def ir_sha256(self) -> str:
        return self._ir_sha256

    @property
    def records(self) -> tuple[Mapping[str, Any], ...]:
        """Read-only deep copies of every record, in enforcement order.

        Nested values are deep-copied too: returning a shallow copy would let
        a caller mutate (for example) a ``result_field_digests`` entry and have
        the ledger later emit the substituted value, which would defeat the
        point of a self-verifying proof ledger.
        """
        return tuple(MappingProxyType(deepcopy(record)) for record in self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[Mapping[str, Any]]:
        return iter(self.records)

    # -- record families (called by the store and the mediator) ----------

    def subject_snapshot(
        self,
        *,
        class_id: str,
        provider_id: str,
        schema: str,
        canonicalizer_version: str,
        subject_version: str,
        entry_count: int,
        total_bytes: int,
    ) -> None:
        """Record one immutable snapshot creation and its subject version."""
        self._append(
            KIND_SUBJECT_SNAPSHOT,
            class_id=class_id,
            provider_id=provider_id,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
            subject_version=subject_version,
            entry_count=entry_count,
            total_bytes=total_bytes,
        )

    def snapshot_failure(
        self, *, class_id: str, diagnostic: str, schema: str, canonicalizer_version: str
    ) -> None:
        """Record a failed snapshot capture, materialization, or isolation."""
        self._append(
            KIND_SNAPSHOT_FAILURE,
            class_id=class_id,
            diagnostic=diagnostic,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
        )

    def verifier_evidence(
        self,
        *,
        class_id: str,
        verifier_id: str,
        schema: str,
        canonicalizer_version: str,
        subject_version: str,
        result_field_digests: Mapping[str, str],
    ) -> None:
        """Record bound evidence creation; field values are digests only."""
        self._append(
            KIND_VERIFIER_EVIDENCE,
            class_id=class_id,
            verifier_id=verifier_id,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
            subject_version=subject_version,
            result_field_digests=dict(result_field_digests),
        )

    def commit_decision(
        self,
        *,
        class_id: str,
        binding: str | None,
        outcome: str,
        schema: str,
        canonicalizer_version: str,
        diagnostic: str | None = None,
        expected_subject_version: str | None = None,
        observed_subject_version: str | None = None,
    ) -> None:
        """Record one commit admission decision and the versions compared.

        ``binding`` is the stage's declared commit binding, or ``None`` for a
        freshness-only commit that declares none; the record must not claim a
        binding the contract never declared.
        """
        self._append(
            KIND_COMMIT_DECISION,
            class_id=class_id,
            binding=binding,
            outcome=outcome,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
            diagnostic=diagnostic,
            expected_subject_version=expected_subject_version,
            observed_subject_version=observed_subject_version,
        )

    def effect_descriptor(
        self,
        *,
        stage_id: str,
        capability: str,
        policy_id: str,
        outcome: str,
        schema: str,
        canonicalizer_version: str,
        effect_id: str | None = None,
        profile_id: str | None = None,
        normalized_args: Mapping[str, Any] | None = None,
        path: str | None = None,
        content_sha256: str | None = None,
        diagnostic: str | None = None,
    ) -> None:
        """Record one descriptor construction outcome (prepared or denied).

        ``schema`` and ``canonicalizer_version`` are recorded for denials too:
        they name the canonical form the mediator was required to build, which
        is what makes a denial attributable to a contract version.

        ``profile_id`` and ``normalized_args`` record the *complete* resolved
        operation descriptor, not only its ``path`` and ``content`` fields, so
        the ledger can attribute a decision to the exact mediated operation
        (spec §8.5/§8.8). ``normalized_args`` holds canonicalization output —
        normalized paths, digests, and booleans — never raw subject or content
        bytes.
        """
        self._append(
            KIND_EFFECT_DESCRIPTOR,
            stage_id=stage_id,
            capability=capability,
            policy_id=policy_id,
            outcome=outcome,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
            effect_id=effect_id,
            profile_id=profile_id,
            normalized_args=None if normalized_args is None else dict(normalized_args),
            path=path,
            content_sha256=content_sha256,
            diagnostic=diagnostic,
        )

    def effect_confirmation(
        self,
        *,
        policy_id: str,
        outcome: str,
        schema: str,
        canonicalizer_version: str,
        permit_id: str | None = None,
        effect_id: str | None = None,
        stage_id: str | None = None,
        capability: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Record one confirmation decision: an issued permit or a denial.

        Spec §8.7 requires the *confirmation decision* to be traceable, so a
        declined confirmation must appear in the ledger rather than leaving
        only a prepared descriptor behind. ``permit_id`` and ``effect_id`` are
        present exactly when the user approved and a permit was issued;
        ``reason`` is present exactly when the confirmation was denied.
        """
        self._append(
            KIND_EFFECT_CONFIRMATION,
            policy_id=policy_id,
            outcome=outcome,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
            permit_id=permit_id,
            effect_id=effect_id,
            stage_id=stage_id,
            capability=capability,
            reason=reason,
        )

    def effect_dispatch(
        self,
        *,
        policy_id: str,
        outcome: str,
        schema: str,
        canonicalizer_version: str,
        permit_id: str | None = None,
        effect_id: str | None = None,
        expected_effect_id: str | None = None,
        observed_effect_id: str | None = None,
        diagnostic: str | None = None,
    ) -> None:
        """Record one permit-consume decision (``consumed`` or ``denied``).

        ``consumed`` names the mediation decision, not the handler result: the
        mediator consumes the permit synchronously before the tool call, and
        the external outcome is recorded at the dispatch site (W2 archive
        projection).
        """
        self._append(
            KIND_EFFECT_DISPATCH,
            policy_id=policy_id,
            outcome=outcome,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
            permit_id=permit_id,
            effect_id=effect_id,
            expected_effect_id=expected_effect_id,
            observed_effect_id=observed_effect_id,
            diagnostic=diagnostic,
        )

    def publication_descriptor(
        self,
        *,
        stage_id: str,
        class_id: str,
        subject_version: str,
        destination: str,
        effect_id: str,
        schema: str,
        canonicalizer_version: str,
    ) -> None:
        """Record one built publication descriptor and its ``PublicationId``.

        The destination is the normalized workspace-relative directory, never
        the trusted absolute root; ``effect_id`` is exactly the descriptor's
        ``PublicationId``, which the following result record reuses.
        """
        self._append(
            KIND_PUBLICATION_DESCRIPTOR,
            stage_id=stage_id,
            class_id=class_id,
            subject_version=subject_version,
            destination=destination,
            effect_id=effect_id,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
        )

    def publication_result(
        self,
        *,
        stage_id: str,
        class_id: str,
        subject_version: str,
        destination: str,
        outcome: str,
        effect_id: str,
        schema: str,
        canonicalizer_version: str,
        diagnostic: str | None = None,
    ) -> None:
        """Record the external publication outcome (dispatched or failed).

        Unlike ``effect_dispatch`` (the permit-consume decision), this records
        whether the atomic rename completed. A failed publication carries the
        diagnostic that terminated the commit (``NIR-EC020``); the terminal
        ``CommitResult`` holds the same effect record.
        """
        self._append(
            KIND_PUBLICATION_RESULT,
            stage_id=stage_id,
            class_id=class_id,
            subject_version=subject_version,
            destination=destination,
            outcome=outcome,
            effect_id=effect_id,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
            diagnostic=diagnostic,
        )

    # -- integrity and export -------------------------------------------

    def problems(self) -> tuple[str, ...]:
        """Return every integrity problem; empty means the ledger is valid."""
        found: list[str] = []
        for index, record in enumerate(self._records, start=1):
            where = f"record {index}"
            if not isinstance(record, dict):  # type: ignore[reportUnnecessaryIsInstance]
                found.append(f"{where}: record must be an object")
                continue
            kind = record.get("kind")
            if kind not in _REQUIRED_FIELDS:
                found.append(f"{where}: unknown kind {kind!r}")
                continue
            found.extend(self._check_record(where, record, index))
        return tuple(found)

    def verify(self) -> None:
        """Raise :class:`ContractTraceError` when any record is invalid."""
        found = self.problems()
        if found:
            msg = "contract trace failed verification: " + "; ".join(found)
            raise ContractTraceError(msg)

    def to_ndjson(self) -> str:
        """Serialize every record as one sorted-key JSON line per record."""
        self.verify()
        lines = [
            json.dumps(dict(record), sort_keys=True, separators=(",", ":"))
            for record in self._records
        ]
        return "\n".join(lines)

    # -- internals -------------------------------------------------------

    def _append(self, kind: str, **fields: Any) -> None:
        self._records.append(
            {
                "format": CONTRACT_TRACE_FORMAT,
                "kind": kind,
                "run_id": self._run_id,
                "ir_sha256": self._ir_sha256,
                "sequence": len(self._records) + 1,
                **fields,
            }
        )

    def _check_record(self, where: str, record: dict[str, Any], index: int) -> list[str]:
        found: list[str] = []
        kind = record["kind"]
        if record.get("format") != CONTRACT_TRACE_FORMAT:
            found.append(f"{where}: wrong format {record.get('format')!r}")
        if record.get("run_id") != self._run_id:
            found.append(f"{where}: run_id does not match the ledger")
        if record.get("ir_sha256") != self._ir_sha256:
            found.append(f"{where}: ir_sha256 does not match the ledger")
        if record.get("sequence") != index:
            found.append(f"{where}: sequence {record.get('sequence')!r} is not {index}")
        required = _REQUIRED_FIELDS[kind]
        allowed = required | _OPTIONAL_FIELDS[kind] | frozenset(_COMMON_FIELDS)
        present = set(record)
        found.extend(
            f"{where}: missing required field {missing!r}" for missing in sorted(required - present)
        )
        found.extend(f"{where}: unknown field {unknown!r}" for unknown in sorted(present - allowed))
        found.extend(self._check_values(where, record))
        # A record must be plain JSON: this rejects an embedded handle,
        # bytes, or any non-serializable runtime object.
        try:
            json.dumps(record)
        except TypeError as exc:
            found.append(f"{where}: record is not JSON-serializable ({exc})")
        return found

    def _check_values(self, where: str, record: dict[str, Any]) -> list[str]:
        found: list[str] = []
        kind = record["kind"]
        for field in (
            "class_id",
            "provider_id",
            "verifier_id",
            "stage_id",
            "policy_id",
            "capability",
            "destination",
        ):
            value = record.get(field)
            if value is not None and (not isinstance(value, str) or not value):
                found.append(f"{where}: {field} must be a non-empty string")
        permit_id = record.get("permit_id")
        if permit_id is not None and (not isinstance(permit_id, str) or not permit_id):
            found.append(f"{where}: permit_id must be a non-empty string")
        for field in ("subject_version", "effect_id", "expected_effect_id", "observed_effect_id"):
            value = record.get(field)
            if value is not None and not _is_digest(value):
                found.append(f"{where}: {field} is not a sha256 digest")
        content_digest = record.get("content_sha256")
        if content_digest is not None and not _is_digest(content_digest):
            found.append(f"{where}: content_sha256 is not a sha256 digest")
        for field in ("schema", "canonicalizer_version"):
            value = record.get(field)
            if value is not None and (not isinstance(value, str) or not value):
                found.append(f"{where}: {field} must be a non-empty string")
        diagnostic = record.get("diagnostic")
        if diagnostic is not None and (
            not isinstance(diagnostic, str) or not _DIAGNOSTIC_PATTERN.fullmatch(diagnostic)
        ):
            found.append(f"{where}: diagnostic {diagnostic!r} is not a NIR-EC code")
        if kind == KIND_COMMIT_DECISION:
            outcome = record.get("outcome")
            if outcome not in COMMIT_OUTCOMES:
                found.append(f"{where}: invalid commit outcome {outcome!r}")
            binding = record.get("binding")
            if binding is not None and binding not in COMMIT_BINDINGS:
                found.append(f"{where}: invalid commit binding {binding!r}")
            if outcome in ("denied", "error") and diagnostic is None:
                found.append(f"{where}: a denied or errored commit must name its diagnostic")
        elif kind == KIND_EFFECT_DESCRIPTOR:
            outcome = record.get("outcome")
            if outcome not in DESCRIPTOR_OUTCOMES:
                found.append(f"{where}: invalid descriptor outcome {outcome!r}")
            if outcome == "denied" and diagnostic is None:
                found.append(f"{where}: a denied descriptor must name its diagnostic")
            profile_id = record.get("profile_id")
            if profile_id is not None and (not isinstance(profile_id, str) or not profile_id):
                found.append(f"{where}: profile_id must be a non-empty string")
            normalized = record.get("normalized_args")
            if normalized is not None:
                if not isinstance(normalized, dict) or not normalized:
                    found.append(f"{where}: normalized_args must be a non-empty mapping")
                else:
                    normalized_mapping = cast("Mapping[object, object]", normalized)
                    for name, value in normalized_mapping.items():
                        if not isinstance(name, str) or not name:
                            found.append(
                                f"{where}: normalized_args names must be non-empty strings"
                            )
                        elif not isinstance(value, (str, bool, int, float)):
                            found.append(
                                f"{where}: normalized_args['{name}'] must be a canonical scalar"
                            )
        elif kind == KIND_EFFECT_CONFIRMATION:
            outcome = record.get("outcome")
            if outcome not in CONFIRMATION_OUTCOMES:
                found.append(f"{where}: invalid confirmation outcome {outcome!r}")
            elif outcome == "approved":
                if record.get("permit_id") is None:
                    found.append(f"{where}: an approved confirmation must name its permit")
                if record.get("effect_id") is None:
                    found.append(f"{where}: an approved confirmation must name its effect id")
                if record.get("reason") is not None:
                    found.append(f"{where}: an approved confirmation must not carry a reason")
            else:
                reason = record.get("reason")
                if reason not in CONFIRMATION_DENIAL_REASONS:
                    found.append(f"{where}: invalid confirmation denial reason {reason!r}")
                if record.get("permit_id") is not None:
                    found.append(f"{where}: a denied confirmation must not carry a permit")
        elif kind == KIND_EFFECT_DISPATCH:
            outcome = record.get("outcome")
            if outcome not in DISPATCH_OUTCOMES:
                found.append(f"{where}: invalid dispatch outcome {outcome!r}")
            if outcome == "denied" and diagnostic is None:
                found.append(f"{where}: a denied dispatch must name its diagnostic")
            if outcome == "consumed":
                if record.get("permit_id") is None:
                    found.append(f"{where}: a consumed permit must name the permit")
                if record.get("effect_id") is None:
                    found.append(f"{where}: a consumed permit must name its effect id")
        elif kind == KIND_PUBLICATION_RESULT:
            outcome = record.get("outcome")
            if outcome not in PUBLICATION_OUTCOMES:
                found.append(f"{where}: invalid publication outcome {outcome!r}")
            elif outcome == "failed":
                if diagnostic is None:
                    found.append(f"{where}: a failed publication must name its diagnostic")
            elif diagnostic is not None:
                found.append(f"{where}: a dispatched publication must not name a diagnostic")
        elif kind == KIND_SNAPSHOT_FAILURE and diagnostic is None:
            found.append(f"{where}: a snapshot failure must name its diagnostic")
        if kind == KIND_VERIFIER_EVIDENCE:
            digests = record.get("result_field_digests")
            if not isinstance(digests, Mapping) or not digests:
                found.append(f"{where}: result_field_digests must be a non-empty mapping")
            else:
                for field, digest in cast("Mapping[Any, Any]", digests).items():
                    if not isinstance(field, str) or not field:
                        found.append(f"{where}: result field names must be non-empty strings")
                    if not isinstance(digest, str) or not _is_digest(digest):
                        found.append(f"{where}: digest for result field {field!r} is invalid")
        if kind == KIND_SUBJECT_SNAPSHOT:
            for field in ("entry_count", "total_bytes"):
                value = record.get(field)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    found.append(f"{where}: {field} must be a non-negative integer")
        return found


def _is_digest(value: object) -> bool:
    return is_sha256_digest(value)


def is_sha256_digest(value: object) -> bool:
    """True for exactly ``"sha256:"`` plus 64 lowercase hexadecimal digits."""
    if not isinstance(value, str) or len(value) != _DIGEST_LENGTH:
        return False
    if not value.startswith(_DIGEST_PREFIX):
        return False
    return all(character in "0123456789abcdef" for character in value[len(_DIGEST_PREFIX) :])


__all__ = [
    "COMMIT_BINDINGS",
    "COMMIT_OUTCOMES",
    "CONFIRMATION_DENIAL_REASONS",
    "CONFIRMATION_OUTCOMES",
    "CONTRACT_TRACE_FORMAT",
    "DESCRIPTOR_OUTCOMES",
    "DISPATCH_OUTCOMES",
    "KIND_COMMIT_DECISION",
    "KIND_EFFECT_CONFIRMATION",
    "KIND_EFFECT_DESCRIPTOR",
    "KIND_EFFECT_DISPATCH",
    "KIND_SNAPSHOT_FAILURE",
    "KIND_SUBJECT_SNAPSHOT",
    "KIND_VERIFIER_EVIDENCE",
    "ContractEventSink",
    "ContractTrace",
    "ContractTraceError",
    "is_sha256_digest",
    "require_trace_identity",
]
