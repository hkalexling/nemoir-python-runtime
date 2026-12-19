"""Run-scoped subject snapshots, verifier evidence, and commit admission.

Design freeze: ``docs/submission/execution-contract-spec.md`` §§8.2-8.3 (meta
repository). This is the W1 P4 proof slice of the version-bound runtime: it
proves that a protected commit can consume only the opaque snapshot handle
named by current verifier evidence.

The module owns four runtime objects and nothing else:

* :class:`SnapshotStore` captures an immutable ``source_tree`` snapshot through
  the frozen ``nm1`` canonicalizer, materializes verifier sandboxes solely from
  the captured bytes, and is the only authority that admits a commit.
* :class:`SnapshotHandle` is an opaque, run-scoped capability token. It has no
  data, no DSL value, no JSON form, and no meaning outside its store.
* :class:`VerifierEvidence` binds the verifier result to one run, one
  contract-bearing IR hash, one class, one verifier, and one subject version.
* :class:`VerifierSession` runs one verifier over one snapshot; evidence is
  created only by :meth:`VerifierSession.complete` after every declared output
  has been materialized.

Scope and non-claims (spec §6.3, §8.6): admission is declaration-independent —
it never reads ``invalidates``. The store implements both admission modes:
the exact ``snapshot_handle`` mode and the explicitly weaker
``live_admission`` compatibility mode, which recomputes the live subject
version immediately before entry and requires equality with the accepted
evidence version. Live admission is an admission-time equality check, never
exact committed-object identity; a mutation between the check and the
external effect is outside the claim (spec §8.3). An optional
:class:`~nemoir_runtime.contract_trace.ContractEventSink` receives the
store's own decisions (snapshot creation or failure, evidence creation, and
commit admission/denial) as redacted records for the W1 P6 proof; W2 projects
those families into the released trace archive per spec §8.7.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn, Self

from nemoir_runtime.canonical import sha256_tag, to_canonical_bytes
from nemoir_runtime.commit import PublishedSnapshot
from nemoir_runtime.contract_trace import (
    ContractEventSink,
    decision_record_lost,
    is_sha256_digest,
    require_trace_identity,
    rollback_scope,
    trace_record_count,
)
from nemoir_runtime.errors import ContractDeniedError, StageOutputValidationError
from nemoir_runtime.subjects import (
    CANONICALIZER_NM1,
    SUBJECT_SCHEMA_ID,
    Nm1Entry,
    Nm1Error,
    SubjectProvider,
    canonical_manifest_bytes,
    capture_source_tree,
    scan_source_tree,
    select_entries,
    subject_version,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterable, Mapping

EVIDENCE_SCHEMA_ID = "agent-workflow.evidence/v1"
COMMIT_BINDING_SNAPSHOT_HANDLE = "snapshot_handle"
COMMIT_BINDING_LIVE_ADMISSION = "live_admission"
COMMIT_BINDINGS = frozenset({COMMIT_BINDING_SNAPSHOT_HANDLE, COMMIT_BINDING_LIVE_ADMISSION})

_DIAGNOSTIC_PROVIDER_LINKAGE = "NIR-EC009"
_DIAGNOSTIC_NO_ACCEPTED_EVIDENCE = "NIR-EC014"
_DIAGNOSTIC_SUBJECT_MISMATCH = "NIR-EC012"
_DIAGNOSTIC_SNAPSHOT_FAILURE = "NIR-EC013"
_DIAGNOSTIC_BAD_HANDLE = "NIR-EC014"
_DIAGNOSTIC_LIVE_CHANGED = "NIR-EC016"


def _refuse_serialization() -> NoReturn:
    msg = "SnapshotHandle is runtime-only and is not serializable"
    raise TypeError(msg)


class SnapshotHandle:
    """Opaque, run-scoped reference to one immutable subject snapshot.

    The handle carries no data: the store keeps the record in an identity map,
    and admission resolves the candidate handle against that map. A forged
    object, a handle from another run or IR, and a workflow path or string
    therefore all fail closed (``NIR-EC014``). The handle is not a DSL value,
    JSON value, stage output, or model-visible value, and it refuses copy and
    pickle so it cannot be serialized accidentally.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "<OpaqueSnapshotHandle>"

    def __reduce__(self) -> NoReturn:
        _refuse_serialization()

    def __copy__(self) -> NoReturn:
        _refuse_serialization()

    def __deepcopy__(self, _memo: object) -> NoReturn:
        _refuse_serialization()


@dataclass(frozen=True)
class _SnapshotRecord:
    """Store-internal immutable snapshot. Never leaves the store."""

    class_id: str
    provider_id: str
    canonicalizer_version: str
    subject_version: str
    manifest: bytes
    entries: tuple[Nm1Entry, ...]
    contents: Mapping[str, bytes]


@dataclass(frozen=True)
class SnapshotInfo:
    """Read-only description of one stored snapshot.

    Carries the canonical manifest (paths, sizes, and content digests), never
    raw file bytes.
    """

    schema: str
    class_id: str
    provider_id: str
    canonicalizer_version: str
    subject_version: str
    manifest: bytes
    entries: tuple[Nm1Entry, ...]


@dataclass(frozen=True)
class VerifierEvidence:
    """Bound evidence created by the store after a successful verifier run.

    ``snapshot_handle`` is runtime-only and never serialized. The declared
    verifier outputs are kept here as their canonical bytes, and both
    ``result_fields`` and ``result_field_digests`` are derived views over those
    bytes: every access re-decodes a fresh copy and re-hashes it. A caller
    therefore cannot mutate evidence into disagreement with its own digests,
    and cannot reach the stored record through a returned value (spec §8.2).
    """

    ir_sha256: str
    run_id: str
    class_id: str
    verifier_id: str
    subject_version: str
    snapshot_handle: SnapshotHandle
    _result_field_bytes: Mapping[str, bytes]
    schema: str = EVIDENCE_SCHEMA_ID

    @property
    def result_fields(self) -> Mapping[str, Any]:
        """A fresh decode of the canonical verifier outputs."""
        return MappingProxyType(
            {name: json.loads(raw) for name, raw in self._result_field_bytes.items()}
        )

    @property
    def result_field_digests(self) -> Mapping[str, str]:
        """Digests of the same canonical bytes ``result_fields`` decodes."""
        return MappingProxyType(
            {name: sha256_tag(raw) for name, raw in self._result_field_bytes.items()}
        )


@dataclass(frozen=True)
class CommitAdmission:
    """Result of a successful snapshot-bound commit admission."""

    class_id: str
    subject_version: str
    binding: str
    snapshot_handle: SnapshotHandle
    evidence: VerifierEvidence


@dataclass(frozen=True)
class LiveSubject:
    """Trusted live-subject binding for one class: provider plus host root.

    ``live_admission`` recomputes the live subject version from exactly this
    root. The binding is store construction input — trusted host configuration
    — so there is no per-call root override: a direct store caller cannot
    point the live equality check at a decoy root while the configured
    trusted root has changed (W2 P9 review round 2).
    """

    provider: SubjectProvider
    root: Path

    def __post_init__(self) -> None:
        # Host configuration is supplied by the caller; coerce the path so a
        # plain string cannot smuggle a non-``Path`` root into the scan.
        object.__setattr__(self, "root", Path(self.root))


class SnapshotStore:
    """Run-scoped immutable snapshot store and commit-admission authority.

    One store belongs to one run and one contract-bearing IR hash; evidence and
    handles are never valid across stores (spec §8.2, §8.3.1). The ``root``
    passed to :meth:`create_snapshot` is resolved by trusted host
    configuration and is deliberately not part of the subject digest. Live
    admission scans only the trusted root bound for each class at construction
    (:class:`LiveSubject`); there is no per-call root override, so a direct
    caller cannot redirect the equality check away from the configured
    trusted root.

    An optional ``trace`` sink receives the decisions the store actually
    enforced: snapshot creation or failure, evidence creation, and every
    commit admission decision including denials. Records carry digests and
    decisions only — never subject bytes or an opaque handle. The sink covers
    the store's own workflow operations; a :meth:`describe` or
    :meth:`materialize` call with a handle this store never issued is
    direct-API misuse rather than a workflow decision and is not recorded
    (commit admission records every denial, including that case).
    """

    def __init__(
        self,
        *,
        run_id: str,
        ir_sha256: str,
        trace: ContractEventSink | None = None,
        on_contract_error: Callable[[ContractDeniedError], None] | None = None,
        on_lost_decision: Callable[[], None] | None = None,
        live_subjects: Mapping[str, LiveSubject] | None = None,
    ) -> None:
        if not run_id:
            msg = "run_id must be non-empty"
            raise ValueError(msg)
        if not _is_sha256_tag(ir_sha256):
            msg = f"ir_sha256 must be 'sha256:' plus 64 lowercase hex digits, got {ir_sha256!r}"
            raise ValueError(msg)
        # The trusted live subjects are construction input, validated here so
        # a malformed binding cannot reach a live scan: the class key must
        # match the provider's own id (spec §1.2) and the root must be
        # absolute. The mapping is frozen so a later mutation cannot redirect
        # a root that was already validated (mirrors ``ContractHostConfig``).
        bound: dict[str, LiveSubject] = {}
        if live_subjects is not None:
            for class_id, subject in live_subjects.items():
                if not isinstance(class_id, str) or not class_id:  # type: ignore[reportUnnecessaryIsInstance]
                    msg = "live subject class ids must be non-empty strings"
                    raise ValueError(msg)
                if not isinstance(subject, LiveSubject):  # type: ignore[reportUnnecessaryIsInstance]
                    msg = (
                        f"live subject for class '{class_id}' must be a LiveSubject, "
                        f"got {type(subject).__name__}"
                    )
                    raise TypeError(msg)
                if subject.provider.provider_id != class_id:
                    msg = (
                        f"live subject for class '{class_id}' is bound to provider "
                        f"'{subject.provider.provider_id}' (provider_id == class_id, "
                        "spec §1.2)"
                    )
                    raise ValueError(msg)
                if not subject.root.is_absolute():
                    msg = (
                        f"trusted live root for class '{class_id}' must be an "
                        f"absolute path, got {str(subject.root)!r}"
                    )
                    raise ValueError(msg)
                bound[class_id] = subject
        self._live_subjects: Mapping[str, LiveSubject] = MappingProxyType(bound)
        self._run_id = run_id
        self._ir_sha256 = ir_sha256
        # A sink stamps its own identity on every record, so a foreign sink
        # would silently attribute this store's decisions to another run and
        # another contract IR while the ledger still verified.
        require_trace_identity(trace, run_id=run_id, ir_sha256=ir_sha256)
        self._trace = trace
        # Per-class canonicalizer version, learned when the snapshot is taken.
        # Commit decisions need it for attribution even when the class has no
        # current evidence; the fallback is the only canonicalizer the frozen
        # profile admits (the IR validator pins `canonicalizer_version` to it).
        self._canonicalizers: dict[str, str] = {}
        self._scratch_root = Path(tempfile.mkdtemp(prefix="nemoir-snapshots-"))
        self._records: dict[SnapshotHandle, _SnapshotRecord] = {}
        self._evidence: dict[str, VerifierEvidence] = {}
        # Admissions this store itself issued through ``resolve_commit``/
        # ``resolve_live_commit``, keyed by identity. ``record_admitted`` only
        # accepts a token from this map and consumes it on success, so a
        # caller-constructed ``CommitAdmission`` cannot record an admitted
        # decision without the store's own resolve (and, for live admission,
        # the live equality check) having run (W2 P9 review round 1).
        self._issued_admissions: dict[int, tuple[CommitAdmission, str]] = {}
        self._closed = False
        # The owning ``ContractEnforcement`` installs this callback so a
        # denial this store raises is noted on the run-owned origin registry
        # the run loop consults for a terminal record. A trace-sink exception
        # of the same public type never passes through ``_denial`` and is
        # never certified (review round 9).
        self._on_contract_error = on_contract_error
        # The run installs this callback so a suppressed lost denial write
        # marks the archive incomplete when the record did not land; the run
        # then refuses finalization instead of writing an archive missing an
        # enforced denial (W2 P7 review round 17).
        self._on_lost_decision = on_lost_decision

    def _mark_lost_decision(self) -> None:
        """Mark the run's archive incomplete after a suppressed lost write."""
        if self._on_lost_decision is not None:
            self._on_lost_decision()

    @property
    def scratch_root(self) -> Path:
        """Private store root; only an individual verifier session may be mounted."""
        return self._scratch_root

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def ir_sha256(self) -> str:
        return self._ir_sha256

    def _denial(self, diagnostic: str, message: str, **fields: Any) -> ContractDeniedError:
        """Construct and note a denial this store itself is raising.

        The run loop attaches a terminal record only for a denial the runtime
        itself raised; a trace-sink exception of the same public type is not
        runtime-owned and never passes through here (review round 9).
        """
        denial = ContractDeniedError(diagnostic, message, **fields)
        if self._on_contract_error is not None:
            self._on_contract_error(denial)
        return denial

    def create_snapshot(
        self,
        class_id: str,
        provider: SubjectProvider,
        root: str | os.PathLike[str],
    ) -> SnapshotHandle:
        """Capture an immutable snapshot of ``class_id``'s subject at ``root``.

        The ``nm1`` scan runs once; its bytes are hashed into
        ``subject_version`` and kept for materialization, so a live-tree
        mutation after this call cannot change the snapshot.
        """
        self._require_open()
        if provider.provider_id != class_id:
            msg = (
                f"subject provider '{provider.provider_id}' is not linked to class "
                f"'{class_id}' (provider_id == class_id, spec §1.2)"
            )
            raise self._denial(
                _DIAGNOSTIC_PROVIDER_LINKAGE,
                msg,
                class_id=class_id,
                provider_id=provider.provider_id,
            )
        try:
            capture = capture_source_tree(root, provider)
            selected = select_entries(provider, capture.entries)
        except Nm1Error as exc:
            # Construct the denial before recording the failure: a trace-sink
            # failure while recording must not replace the snapshot denial the
            # store enforced (review round 12).
            denial = self._denial(
                exc.diagnostic,
                exc.message,
                class_id=class_id,
                provider_id=provider.provider_id,
            )
            self._record_snapshot_failure(
                class_id,
                exc.diagnostic,
                canonicalizer_version=provider.canonicalizer_version,
                note_on=denial,
            )
            raise denial from exc
        contents = {entry.path: capture.contents[entry.path] for entry in selected}
        record = _SnapshotRecord(
            class_id=class_id,
            provider_id=provider.provider_id,
            canonicalizer_version=provider.canonicalizer_version,
            subject_version=subject_version(provider, selected),
            manifest=canonical_manifest_bytes(provider, selected),
            entries=selected,
            contents=MappingProxyType(contents),
        )
        handle = SnapshotHandle()
        # Trace before committing store state (spec §8.3.1 step 2, review
        # round 15): a trace-sink failure must fail the run closed before the
        # snapshot is stored, matching the admission path's record-then-write
        # order. The store writes below cannot fail, so a recorded trace event
        # always names a stored snapshot. The scope rolls the archive record
        # back out of a composite sink when its host half fails, so the
        # archive cannot certify a snapshot the store never took (W2 P7
        # review round 7).
        self._trace_subject_snapshot(record)
        self._records[handle] = record
        self._canonicalizers[record.class_id] = record.canonicalizer_version
        return handle

    def describe(self, snapshot_handle: object) -> SnapshotInfo:
        """Describe a stored snapshot; unknown handles deny with ``NIR-EC014``."""
        self._require_open()
        record = self._require_record(snapshot_handle)
        return SnapshotInfo(
            schema=SUBJECT_SCHEMA_ID,
            class_id=record.class_id,
            provider_id=record.provider_id,
            canonicalizer_version=record.canonicalizer_version,
            subject_version=record.subject_version,
            manifest=record.manifest,
            entries=record.entries,
        )

    def materialize(self, snapshot_handle: object) -> Path:
        """Write a fresh isolated copy of the snapshot and return its directory.

        The copy is made from the stored immutable bytes, never from the live
        tree, so verifier caches and outputs cannot change the subject. An
        unknown handle denies with ``NIR-EC014``; that direct-API misuse is not
        a snapshot decision, so it is not recorded on the trace sink (unlike
        commit admission, which records every denial).
        """
        self._require_open()
        record = self._require_record(snapshot_handle)
        try:
            return self._materialize(record)
        except OSError as exc:
            msg = f"snapshot materialization for class '{record.class_id}' failed: {exc}"
            # Construct the denial before recording the failure (review round
            # 12): a trace-sink failure must not replace the materialization
            # denial.
            denial = self._denial(
                _DIAGNOSTIC_SNAPSHOT_FAILURE,
                msg,
                class_id=record.class_id,
                provider_id=record.provider_id,
                observed=record.subject_version,
                binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
            )
            self._record_snapshot_failure(
                record.class_id,
                _DIAGNOSTIC_SNAPSHOT_FAILURE,
                canonicalizer_version=record.canonicalizer_version,
                note_on=denial,
            )
            raise denial from exc

    def publication_payload(self, snapshot_handle: object) -> PublishedSnapshot:
        """Return the immutable payload the publication mediator may write.

        The payload is the stored snapshot's canonical entries and bytes, never
        the live tree, so a mutation after verification cannot change what is
        published (spec §8.3). An unknown handle denies with ``NIR-EC014`` like
        any other direct-API misuse; the publication mediator only ever passes
        the handle named by current accepted evidence, so this denial is a
        structural guard rather than a workflow decision.
        """
        self._require_open()
        record = self._require_record(snapshot_handle)
        return PublishedSnapshot(
            class_id=record.class_id,
            subject_version=record.subject_version,
            entries=record.entries,
            contents=record.contents,
        )

    def enter_verifier(
        self,
        class_id: str,
        provider: SubjectProvider,
        root: str | os.PathLike[str],
        *,
        verifier_id: str,
        declared_outputs: Iterable[str],
    ) -> VerifierSession:
        """Create the snapshot and verifier sandbox at verifier entry.

        The snapshot is created here, before any verifier code runs. A
        materialization or isolation failure denies verification
        (``NIR-EC013``), discards the snapshot record, and no evidence is
        recorded. A verifier with no declared output is an invalid declaration
        and is rejected as an API precondition (``ValueError``); the
        frontend/IR validator owns the static ``NIR-EC002`` form.
        """
        self._require_open()
        declared = tuple(declared_outputs)
        if not declared:
            msg = f"verifier '{verifier_id}' must declare at least one output (spec §2)"
            raise ValueError(msg)
        handle = self.create_snapshot(class_id, provider, root)
        try:
            sandbox = self.materialize(handle)
        except ContractDeniedError:
            del self._records[handle]
            raise
        return VerifierSession(
            self,
            handle,
            sandbox,
            verifier_id=verifier_id,
            declared_outputs=declared,
        )

    def current_evidence(self, class_id: str) -> VerifierEvidence | None:
        """Return the latest accepted evidence for a class, if any."""
        return self._evidence.get(class_id)

    def invalidate_evidence(self, class_id: str) -> None:
        """Discard the class's current evidence because it was invalidated.

        The generated runtime calls this after a successful stage that declares
        ``invalidates`` for the class, so the next commit finds no *current*
        evidence and denies ``NIR-EC014``. The store itself stays
        declaration-independent (spec §6.3): it clears whatever evidence the
        caller names and never reads ``invalidates``. Stored snapshots are
        untouched — only the accepted-evidence pointer is dropped — so a later
        verifier run records fresh evidence for the new subject version.
        Like every other store operation it refuses after ``close``.
        """
        self._require_open()
        self._evidence.pop(class_id, None)

    def admit_commit(self, class_id: str, snapshot_handle: object) -> CommitAdmission:
        """Admit a protected commit only against the evidence-named handle.

        Admission order is fixed: current evidence, then handle membership,
        then subject-version equality (``NIR-EC012``), then handle identity
        (``NIR-EC014``). Version equality alone is never sufficient — the
        headline mode commits the exact snapshot the verifier inspected.
        Generated workflows must call this with the runtime's evidence-named
        handle itself, never a workflow- or model-supplied value.

        Every outcome is recorded on the optional trace sink before it is
        returned or raised, so the decision and the versions compared are
        attributable to the same run and IR as the evidence. Multi-class
        callers resolve every class with :meth:`resolve_commit` and then
        record the batch through :meth:`record_admitted`, so a later denial
        cannot leave an earlier class partially admitted (spec §8.3.1 step 2).
        """
        admission = self.resolve_commit(class_id, snapshot_handle)
        self.record_admitted(class_id, admission)
        return admission

    def resolve_commit(self, class_id: str, snapshot_handle: object) -> CommitAdmission:
        """Validate a commit admission without recording the admitted outcome.

        Applies the same fixed order as :meth:`_admit_commit` and raises the
        same denials, but only a denial is traced here: it is the decision the
        store enforced, and it is the only decision a failed multi-class batch
        produces. The admitted decision is recorded later, once every class in
        the batch has resolved.
        """
        self._require_open()
        try:
            return self._admit_commit(class_id, snapshot_handle)
        except ContractDeniedError as exc:
            # A trace-sink failure while recording the denial must not replace
            # the denial the store enforced: the run loop attaches a terminal
            # ``denied`` record only for the runtime's own denial, so a
            # replacement would terminate the run with no terminal record
            # (review round 11). The lost write becomes a note; when the
            # archive ledger did not receive the record, finalization is
            # refused so the archive cannot omit an enforced denial (review
            # round 17).
            before = trace_record_count(self._trace)
            try:
                self._trace_commit_decision(
                    class_id=class_id,
                    binding=exc.binding or COMMIT_BINDING_SNAPSHOT_HANDLE,
                    outcome="denied",
                    diagnostic=exc.diagnostic,
                    expected_subject_version=exc.expected_subject_version,
                    observed_subject_version=_digest_or_none(exc.observed),
                )
            except Exception as trace_exc:
                if decision_record_lost(self._trace, before):
                    self._mark_lost_decision()
                exc.add_note(f"contract trace decision write failed: {trace_exc!r}")
            raise

    def resolve_live_commit(self, class_id: str) -> CommitAdmission:
        """Validate a ``live_admission`` commit against the bound live subject.

        Live admission is the explicitly weaker compatibility mode (spec §8.3):
        the store recomputes the current live subject version from the trusted
        root bound for the class at construction (:class:`LiveSubject`) and
        requires equality with the accepted evidence version. The root is not
        a parameter — there is no per-call override — so the live check always
        scans the run's configured trusted root. It detects many mutations,
        including declared-invalidation omissions, but it does not prevent a
        mutation between this check and the external effect, and it attaches
        no exact committed-object identity claim. The admitted object is still
        the evidence-named immutable snapshot; only the admission-time gate is
        weaker.

        A class with no bound live subject is refused (``NIR-EC009``); a live
        scan that cannot produce a version (a missing root, a symlink, a
        special file, or an unreadable directory) fails closed with the scan's
        own diagnostic (``NIR-EC009``/``NIR-EC013``) rather than becoming a
        mismatch; no evidence or admission is created.
        """
        self._require_open()
        try:
            return self._admit_live_commit(class_id)
        except ContractDeniedError as exc:
            before = trace_record_count(self._trace)
            try:
                self._trace_commit_decision(
                    class_id=class_id,
                    binding=exc.binding or COMMIT_BINDING_LIVE_ADMISSION,
                    outcome="denied",
                    diagnostic=exc.diagnostic,
                    expected_subject_version=exc.expected_subject_version,
                    observed_subject_version=_digest_or_none(exc.observed),
                )
            except Exception as trace_exc:
                if decision_record_lost(self._trace, before):
                    self._mark_lost_decision()
                exc.add_note(f"contract trace decision write failed: {trace_exc!r}")
            raise

    def record_admitted(self, class_id: str, admission: CommitAdmission) -> None:
        """Record the admitted decision for an admission already resolved.

        Only an admission this store issued through :meth:`resolve_commit` or
        :meth:`resolve_live_commit` can be recorded, and a successful record
        consumes the token: a caller-constructed ``CommitAdmission`` carrying
        the current evidence object is refused rather than recorded, and a
        recorded admission cannot be replayed to emit a second admitted
        decision. The admission is revalidated against the store's *current*
        accepted evidence: it must be the exact evidence object the store
        currently holds for the class, name the same snapshot handle and
        subject version, and carry this store's run and contract IR. A token
        resolved before an invalidation or re-verification, a token replayed
        from another run or store, and a fabricated :class:`CommitAdmission`
        that merely carries a local handle are all denied, so the
        ``resolve_commit``/``record_admitted`` split cannot record a stale or
        fabricated admission. Like every other store operation it refuses
        after ``close``.
        """
        self._require_open()

        def _record() -> None:
            """Revalidate the token against current evidence and record it."""
            current = self._evidence.get(class_id)
            # The comparison fields follow ``resolve_commit``: the store's
            # current accepted evidence is the expected side, and the presented
            # token is the observed side. A token resolved before a
            # re-verification (A replayed after B) must not read as though the
            # store expected A and observed B.
            expected_version = current.subject_version if current is not None else None
            entry = self._issued_admissions.get(id(admission))
            if entry is None or entry[0] is not admission:
                msg = (
                    f"admission for class '{class_id}' was not issued by this "
                    "store's resolve path; a fabricated or foreign admission "
                    "cannot be recorded"
                )
                raise self._denial(
                    _DIAGNOSTIC_NO_ACCEPTED_EVIDENCE,
                    msg,
                    class_id=class_id,
                    expected_subject_version=expected_version,
                    observed=admission.subject_version,
                    binding=admission.binding,
                )
            if admission.class_id != class_id or admission.binding not in COMMIT_BINDINGS:
                msg = (
                    f"admission for class '{class_id}' does not describe a bound "
                    f"admission of this class (presented class '{admission.class_id}', "
                    f"binding '{admission.binding}')"
                )
                raise self._denial(
                    _DIAGNOSTIC_BAD_HANDLE,
                    msg,
                    class_id=class_id,
                    expected_subject_version=expected_version,
                    observed=admission.subject_version,
                    binding=admission.binding,
                )
            if (
                current is None
                or current is not admission.evidence
                or current.snapshot_handle is not admission.snapshot_handle
                or current.subject_version != admission.subject_version
                or current.run_id != self._run_id
                or current.ir_sha256 != self._ir_sha256
            ):
                msg = (
                    f"admission for class '{class_id}' does not match this store's "
                    "current accepted evidence; a stale, replayed, or fabricated "
                    "admission cannot be recorded"
                )
                raise self._denial(
                    _DIAGNOSTIC_NO_ACCEPTED_EVIDENCE,
                    msg,
                    class_id=class_id,
                    expected_subject_version=expected_version,
                    observed=admission.subject_version,
                    binding=admission.binding,
                )
            record = self._require_record(
                admission.snapshot_handle,
                class_id=class_id,
                expected_subject_version=admission.subject_version,
                binding=admission.binding,
            )
            if record.class_id != class_id or record.subject_version != admission.subject_version:
                msg = (
                    f"admission for class '{class_id}' does not match this store's snapshot record"
                )
                raise self._denial(
                    _DIAGNOSTIC_BAD_HANDLE,
                    msg,
                    class_id=class_id,
                    expected_subject_version=record.subject_version,
                    observed=admission.subject_version,
                    binding=admission.binding,
                )

        try:
            _record()
        except ContractDeniedError as exc:
            # Every outcome is traced, including the stale, replayed, or
            # fabricated denials a direct ``resolve_commit``/``record_admitted``
            # caller reaches: a refused record call must leave a denied
            # decision in the ledger, not only the admitted decisions that
            # follow a successful record, and its comparison fields are
            # attributable to this run and IR like ``resolve_commit``'s. A
            # trace-sink failure must not replace the denial (review round
            # 11); it is noted on the denial instead, and a record the archive
            # ledger did not receive refuses finalization (review round 17).
            before = trace_record_count(self._trace)
            try:
                self._trace_commit_decision(
                    class_id=class_id,
                    binding=exc.binding or admission.binding,
                    outcome="denied",
                    diagnostic=exc.diagnostic,
                    expected_subject_version=exc.expected_subject_version,
                    observed_subject_version=_digest_or_none(exc.observed),
                )
            except Exception as trace_exc:
                if decision_record_lost(self._trace, before):
                    self._mark_lost_decision()
                exc.add_note(f"contract trace decision write failed: {trace_exc!r}")
            raise
        self._trace_commit_decision(
            class_id=class_id,
            binding=admission.binding,
            outcome="admitted",
            expected_subject_version=admission.subject_version,
            observed_subject_version=admission.subject_version,
        )
        # One-shot: a recorded admission cannot be replayed to emit a second
        # admitted decision. A failed record (the trace write above raising)
        # leaves the token issued, so a direct caller can retry it.
        self._issued_admissions.pop(id(admission), None)

    def _require_evidence(self, class_id: str, *, binding: str) -> VerifierEvidence:
        """Return current bound evidence for ``class_id`` or deny.

        Evidence belongs to one run and one contract-bearing IR hash. The store
        creates evidence itself, so this is a structural invariant guard, but
        it keeps the binding explicit if evidence ever becomes injectable.
        """
        evidence = self._evidence.get(class_id)
        if evidence is None:
            msg = (
                f"class '{class_id}' has no current verifier evidence, so the commit "
                "consumed no handle named by accepted evidence; commit denied"
            )
            raise self._denial(
                _DIAGNOSTIC_NO_ACCEPTED_EVIDENCE,
                msg,
                class_id=class_id,
                binding=binding,
            )
        if evidence.ir_sha256 != self._ir_sha256 or evidence.run_id != self._run_id:
            msg = (
                f"class '{class_id}' has evidence from run '{evidence.run_id}' and IR "
                f"'{evidence.ir_sha256}', not the current run and IR"
            )
            raise self._denial(
                _DIAGNOSTIC_NO_ACCEPTED_EVIDENCE,
                msg,
                class_id=class_id,
                expected_subject_version=evidence.subject_version,
                observed=f"{evidence.ir_sha256} run '{evidence.run_id}'",
                binding=binding,
            )
        return evidence

    def _admit_live_commit(self, class_id: str) -> CommitAdmission:
        """Recompute the bound live version and require equality with the evidence."""
        subject = self._live_subjects.get(class_id)
        if subject is None:
            # The store is the admission authority, so its live check must
            # scan the trusted root it was constructed with. A class without a
            # bound live subject has no trusted root to check and is refused
            # rather than accepting a caller-supplied one (review round 2).
            msg = (
                f"class '{class_id}' has no trusted live subject bound in this "
                "store; live admission requires trusted host configuration"
            )
            raise self._denial(
                _DIAGNOSTIC_PROVIDER_LINKAGE,
                msg,
                class_id=class_id,
                binding=COMMIT_BINDING_LIVE_ADMISSION,
            )
        evidence = self._require_evidence(class_id, binding=COMMIT_BINDING_LIVE_ADMISSION)
        try:
            entries = scan_source_tree(subject.root, subject.provider)
            live_version = subject_version(subject.provider, entries)
        except Nm1Error as exc:
            # A live scan that cannot produce a version is a snapshot/scan
            # failure (the scan's own ``NIR-EC009``/``NIR-EC013``), not a
            # version mismatch: the runtime cannot establish the live version
            # at all. No evidence or admission is created.
            raise self._denial(
                exc.diagnostic,
                f"live admission for class '{class_id}' cannot recompute the live "
                f"subject version: {exc.message}",
                class_id=class_id,
                expected_subject_version=evidence.subject_version,
                observed=f"live scan failed: {exc.message}",
                binding=COMMIT_BINDING_LIVE_ADMISSION,
            ) from None
        if live_version != evidence.subject_version:
            raise self._denial(
                _DIAGNOSTIC_LIVE_CHANGED,
                f"live admission for class '{class_id}': the recomputed live subject "
                f"version '{live_version}' does not match accepted evidence "
                f"'{evidence.subject_version}'; live state changed between "
                "verification and admission",
                class_id=class_id,
                expected_subject_version=evidence.subject_version,
                observed=live_version,
                binding=COMMIT_BINDING_LIVE_ADMISSION,
            )
        # The admitted object is still the evidence-named immutable snapshot:
        # live admission adds the admission-time equality gate, it does not
        # weaken what the commit consumes or what a publication publishes
        # (spec §8.3, §8.3.1 step 2).
        return self._issue_admission(
            CommitAdmission(
                class_id=class_id,
                subject_version=evidence.subject_version,
                binding=COMMIT_BINDING_LIVE_ADMISSION,
                snapshot_handle=evidence.snapshot_handle,
                evidence=evidence,
            )
        )

    def _admit_commit(self, class_id: str, snapshot_handle: object) -> CommitAdmission:
        """Apply the fixed admission order and return the admission."""
        evidence = self._require_evidence(class_id, binding=COMMIT_BINDING_SNAPSHOT_HANDLE)
        # Admission order is fixed: membership, then subject-version equality,
        # then handle identity. A valid B handle is both version-mismatched and
        # unbound, and is reported as NIR-EC012; a same-version second snapshot
        # is reported as NIR-EC014, because identity, not equality, gates the
        # headline mode.
        record = self._require_record(
            snapshot_handle,
            class_id=class_id,
            expected_subject_version=evidence.subject_version,
        )
        if record.subject_version != evidence.subject_version:
            msg = (
                f"commit for class '{class_id}' presented subject version "
                f"'{record.subject_version}' but accepted evidence names "
                f"'{evidence.subject_version}'"
            )
            raise self._denial(
                _DIAGNOSTIC_SUBJECT_MISMATCH,
                msg,
                class_id=class_id,
                expected_subject_version=evidence.subject_version,
                observed=record.subject_version,
                binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
            )
        if snapshot_handle is not evidence.snapshot_handle:
            msg = (
                f"commit for class '{class_id}' consumed a snapshot handle not named by "
                "accepted evidence; handle identity, not version equality, gates admission"
            )
            raise self._denial(
                _DIAGNOSTIC_BAD_HANDLE,
                msg,
                class_id=class_id,
                expected_subject_version=evidence.subject_version,
                observed=record.subject_version,
                binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
            )
        return self._issue_admission(
            CommitAdmission(
                class_id=class_id,
                subject_version=evidence.subject_version,
                binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
                snapshot_handle=evidence.snapshot_handle,
                evidence=evidence,
            )
        )

    def _issue_admission(self, admission: CommitAdmission) -> CommitAdmission:
        """Register an admission this store resolved and return it.

        Identity-keyed with the object retained in the value, so a recycled
        ``id`` cannot alias a different admission.
        """
        self._issued_admissions[id(admission)] = (admission, admission.class_id)
        return admission

    def close(self) -> None:
        """End the run: discard sandboxes, records, and evidence.

        Snapshots are run-scoped (spec §8.3.1); after ``close`` the handles
        from this store are invalid and any use fails closed.
        """
        if self._closed:
            return
        self._closed = True
        self._records.clear()
        self._evidence.clear()
        self._issued_admissions.clear()
        shutil.rmtree(self._scratch_root, ignore_errors=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            msg = "SnapshotStore is closed"
            raise RuntimeError(msg)

    def _require_record(
        self,
        snapshot_handle: object,
        *,
        class_id: str | None = None,
        expected_subject_version: str | None = None,
        binding: str = COMMIT_BINDING_SNAPSHOT_HANDLE,
    ) -> _SnapshotRecord:
        if isinstance(snapshot_handle, SnapshotHandle):
            record = self._records.get(snapshot_handle)
            if record is not None:
                return record
        msg = (
            "commit admission requires the opaque snapshot handle named by accepted "
            "evidence; received a live path, forged handle, or handle from another store"
        )
        raise self._denial(
            _DIAGNOSTIC_BAD_HANDLE,
            msg,
            class_id=class_id,
            expected_subject_version=expected_subject_version,
            observed=_describe_candidate(snapshot_handle),
            binding=binding,
        )

    def _materialize(self, record: _SnapshotRecord) -> Path:
        sandbox = Path(tempfile.mkdtemp(prefix=f"{record.class_id}-", dir=self._scratch_root))
        for entry in record.entries:
            target = sandbox / entry.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(record.contents[entry.path])
            target.chmod(0o555 if entry.executable else 0o444)
        return sandbox

    def _discard_sandbox(self, sandbox: Path) -> None:
        shutil.rmtree(sandbox, ignore_errors=True)

    def _record_evidence(
        self,
        snapshot_handle: SnapshotHandle,
        *,
        verifier_id: str,
        result: Mapping[str, Any],
        declared_outputs: tuple[str, ...],
    ) -> VerifierEvidence:
        record = self._require_record(snapshot_handle)
        field_bytes: dict[str, bytes] = {}
        digests: dict[str, str] = {}
        for name in declared_outputs:
            value = result[name]
            # A ``path``-typed stage output is validated as a ``Path`` (spec §1),
            # but evidence fields are canonical JSON values; the path's string
            # form is its canonical JSON value.
            if isinstance(value, Path):
                value = str(value)
            try:
                canonical = to_canonical_bytes(value)
            except (TypeError, ValueError) as exc:
                # ``TypeError`` is an unsupported value shape; ``ValueError``
                # is a value JCS refuses (a non-finite number or lone
                # surrogate) that an output type accepted. Both are boundary
                # failures, not raw canonicalizer errors.
                msg = (
                    f"verifier '{verifier_id}' output '{name}' is not a canonical JSON value: {exc}"
                )
                raise StageOutputValidationError(msg) from exc
            # Keep the canonical bytes only: ``result_fields`` decodes a fresh
            # copy from them and ``result_field_digests`` re-hashes them, so the
            # value a reader sees and the digest it is checked against can never
            # disagree (spec §8.2).
            field_bytes[name] = canonical
            digests[name] = sha256_tag(canonical)
        evidence = VerifierEvidence(
            ir_sha256=self._ir_sha256,
            run_id=self._run_id,
            class_id=record.class_id,
            verifier_id=verifier_id,
            subject_version=record.subject_version,
            snapshot_handle=snapshot_handle,
            _result_field_bytes=MappingProxyType(field_bytes),
        )
        # Trace before committing evidence (spec §8.3.1 step 2, review round
        # 15): a trace-sink failure leaves no accepted evidence for the class,
        # matching the admission path's record-then-write order. The scope
        # rolls the archive record back out of a composite sink when its host
        # half fails, so the archive cannot certify evidence the store never
        # accepted (W2 P7 review round 7).
        if self._trace is not None:
            with rollback_scope(self._trace):
                self._trace.verifier_evidence(
                    class_id=record.class_id,
                    verifier_id=verifier_id,
                    schema=EVIDENCE_SCHEMA_ID,
                    canonicalizer_version=record.canonicalizer_version,
                    subject_version=record.subject_version,
                    result_field_digests=dict(digests),
                )
        self._evidence[record.class_id] = evidence
        return evidence

    def _trace_subject_snapshot(self, record: _SnapshotRecord) -> None:
        """Record a created snapshot without exposing any subject content."""
        if self._trace is None:
            return
        total_bytes = sum(entry.size for entry in record.entries)
        with rollback_scope(self._trace):
            self._trace.subject_snapshot(
                class_id=record.class_id,
                provider_id=record.provider_id,
                schema=SUBJECT_SCHEMA_ID,
                canonicalizer_version=record.canonicalizer_version,
                subject_version=record.subject_version,
                entry_count=len(record.entries),
                total_bytes=total_bytes,
            )

    def _record_snapshot_failure(
        self,
        class_id: str,
        diagnostic: str,
        *,
        canonicalizer_version: str,
        note_on: BaseException | None = None,
    ) -> None:
        """Record a fail-closed snapshot or materialization failure.

        The canonicalizer version is recorded even though the capture failed:
        the failure is only attributable to a contract version when the ledger
        names the canonical form that was being built.

        ``note_on`` is set when this write records a failure already
        represented by a runtime-owned denial: a trace-sink failure must not
        replace the denial and drop its terminal record, so the lost write
        becomes a note on the denial instead (review round 12). A write the
        archive ledger did not receive marks the archive incomplete so
        finalization refuses to omit the enforced failure (review round 17).
        """
        if self._trace is None:
            return
        before = trace_record_count(self._trace)
        try:
            self._trace.snapshot_failure(
                class_id=class_id,
                diagnostic=diagnostic,
                schema=SUBJECT_SCHEMA_ID,
                canonicalizer_version=canonicalizer_version,
            )
        except Exception as trace_exc:
            if note_on is None:
                raise
            if decision_record_lost(self._trace, before):
                self._mark_lost_decision()
            note_on.add_note(f"contract trace snapshot-failure write failed: {trace_exc!r}")

    def _trace_commit_decision(
        self,
        *,
        class_id: str,
        binding: str,
        outcome: str,
        diagnostic: str | None = None,
        expected_subject_version: str | None = None,
        observed_subject_version: str | None = None,
    ) -> None:
        """Record one commit admission decision on the optional trace sink."""
        if self._trace is None:
            return
        self._trace.commit_decision(
            class_id=class_id,
            binding=binding,
            outcome=outcome,
            schema=SUBJECT_SCHEMA_ID,
            canonicalizer_version=self._canonicalizers.get(class_id, CANONICALIZER_NM1),
            diagnostic=diagnostic,
            expected_subject_version=expected_subject_version,
            observed_subject_version=observed_subject_version,
        )


class VerifierSession:
    """One verifier run over one immutable snapshot.

    The sandbox is an isolated materialization of the snapshot; verifier caches
    and build outputs belong inside it and never touch the stored subject
    bytes. Evidence is created only by :meth:`complete`, and only when every
    declared output was materialized. Leaving the session (success or failure)
    discards the sandbox and closes the session; :meth:`complete` after
    :meth:`close` is refused, so evidence cannot be created after isolation
    ends.
    """

    def __init__(
        self,
        store: SnapshotStore,
        handle: SnapshotHandle,
        sandbox: Path,
        *,
        verifier_id: str,
        declared_outputs: tuple[str, ...],
    ) -> None:
        self._store = store
        self._handle = handle
        self._sandbox = sandbox
        self._verifier_id = verifier_id
        self._declared_outputs = declared_outputs
        self._completed = False
        self._closed = False

    @property
    def handle(self) -> SnapshotHandle:
        return self._handle

    @property
    def sandbox(self) -> Path:
        return self._sandbox

    @property
    def verifier_id(self) -> str:
        return self._verifier_id

    @property
    def declared_outputs(self) -> tuple[str, ...]:
        return self._declared_outputs

    def complete(self, result: Mapping[str, Any]) -> VerifierEvidence:
        """Record evidence after a successful verifier run.

        Every declared output must be present. A missing output raises
        :class:`StageOutputValidationError` and records no evidence, so a
        partially materialized verifier never discharges its obligation.
        """
        self._store._require_open()  # type: ignore[reportPrivateUsage]  # noqa: SLF001 - session is store-owned
        if self._closed:
            msg = (
                f"verifier session '{self._verifier_id}' is closed; evidence must be "
                "recorded before the session ends"
            )
            raise RuntimeError(msg)
        if self._completed:
            msg = f"verifier '{self._verifier_id}' already completed"
            raise StageOutputValidationError(msg)
        missing = [name for name in self._declared_outputs if name not in result]
        if missing:
            msg = (
                f"verifier '{self._verifier_id}' did not materialize declared output(s): "
                f"{', '.join(missing)}"
            )
            raise StageOutputValidationError(msg)
        evidence = self._store._record_evidence(  # type: ignore[reportPrivateUsage]  # noqa: SLF001 - session is store-owned
            self._handle,
            verifier_id=self._verifier_id,
            result=result,
            declared_outputs=self._declared_outputs,
        )
        self._completed = True
        return evidence

    def close(self) -> None:
        """End verification: discard the sandbox and refuse further evidence."""
        if self._closed:
            return
        self._closed = True
        self._store._discard_sandbox(self._sandbox)  # type: ignore[reportPrivateUsage]  # noqa: SLF001 - session is store-owned

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


def _is_sha256_tag(value: str) -> bool:
    """True for exactly ``"sha256:"`` plus 64 lowercase hexadecimal digits."""
    return is_sha256_digest(value)


def _describe_candidate(candidate: object) -> str:
    """Describe a rejected commit candidate without echoing snapshot material."""
    if isinstance(candidate, SnapshotHandle):
        return "SnapshotHandle(unknown to this store)"
    return type(candidate).__name__


def _digest_or_none(value: str | None) -> str | None:
    """Keep a compared subject version only when it is a well-formed digest."""
    return value if is_sha256_digest(value) else None
