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
it never reads ``invalidates``. ``commit_binding: live_admission``, atomic
``fs.publish_snapshot`` publication, generated-workflow threading, and trace
events are later W1/W2 work and are deliberately absent here.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn, Self

from nemoir_runtime.canonical import sha256_tag, to_canonical_bytes
from nemoir_runtime.errors import NemoIRRuntimeError, StageOutputValidationError
from nemoir_runtime.subjects import (
    SUBJECT_SCHEMA_ID,
    Nm1Entry,
    Nm1Error,
    SubjectProvider,
    canonical_manifest_bytes,
    capture_source_tree,
    select_entries,
    subject_version,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Iterable, Mapping

EVIDENCE_SCHEMA_ID = "agent-workflow.evidence/v1"
COMMIT_BINDING_SNAPSHOT_HANDLE = "snapshot_handle"

_DIGEST_PREFIX = "sha256:"
_DIGEST_LENGTH = len(_DIGEST_PREFIX) + 64
_DIAGNOSTIC_PROVIDER_LINKAGE = "NIR-EC009"
_DIAGNOSTIC_NO_ACCEPTED_EVIDENCE = "NIR-EC014"
_DIAGNOSTIC_SUBJECT_MISMATCH = "NIR-EC012"
_DIAGNOSTIC_SNAPSHOT_FAILURE = "NIR-EC013"
_DIAGNOSTIC_BAD_HANDLE = "NIR-EC014"


class ContractDeniedError(NemoIRRuntimeError):
    """Runtime denial from snapshot, evidence, or commit binding enforcement.

    ``diagnostic`` is one of the frozen runtime identifiers (spec §6):
    ``NIR-EC012`` when the presented subject version differs from the accepted
    evidence version, ``NIR-EC013`` when snapshot creation or materialization
    fails, and ``NIR-EC014`` when the commit consumes no handle named by
    current accepted evidence — a live path, a forged handle, a handle from
    another run or IR, or a commit entered with no evidence at all. The
    remaining fields carry the comparison the denial is about so the runtime
    can report it without leaking snapshot bytes (spec §8.4; provider and
    commit-edge attribution arrive with the generated runtime ABI in W2).
    """

    def __init__(
        self,
        diagnostic: str,
        message: str,
        *,
        class_id: str | None = None,
        expected_subject_version: str | None = None,
        observed: str | None = None,
        binding: str | None = None,
    ) -> None:
        super().__init__(f"{diagnostic} {message}")
        self.diagnostic = diagnostic
        self.message = message
        self.class_id = class_id
        self.expected_subject_version = expected_subject_version
        self.observed = observed
        self.binding = binding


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

    ``snapshot_handle`` is runtime-only and never serialized. ``result_fields``
    holds the declared verifier outputs; ``result_field_digests`` hashes each
    of them from canonical bytes so the trace can compare results without
    recording raw values.
    """

    ir_sha256: str
    run_id: str
    class_id: str
    verifier_id: str
    subject_version: str
    snapshot_handle: SnapshotHandle
    result_fields: Mapping[str, Any]
    result_field_digests: Mapping[str, str]
    schema: str = EVIDENCE_SCHEMA_ID


@dataclass(frozen=True)
class CommitAdmission:
    """Result of a successful snapshot-bound commit admission."""

    class_id: str
    subject_version: str
    binding: str
    snapshot_handle: SnapshotHandle
    evidence: VerifierEvidence


class SnapshotStore:
    """Run-scoped immutable snapshot store and commit-admission authority.

    One store belongs to one run and one contract-bearing IR hash; evidence and
    handles are never valid across stores (spec §8.2, §8.3.1). The ``root``
    passed to :meth:`create_snapshot` is resolved by trusted host
    configuration and is deliberately not part of the subject digest.
    """

    def __init__(self, *, run_id: str, ir_sha256: str) -> None:
        if not run_id:
            msg = "run_id must be non-empty"
            raise ValueError(msg)
        if not _is_sha256_tag(ir_sha256):
            msg = f"ir_sha256 must be 'sha256:' plus 64 lowercase hex digits, got {ir_sha256!r}"
            raise ValueError(msg)
        self._run_id = run_id
        self._ir_sha256 = ir_sha256
        self._scratch_root = Path(tempfile.mkdtemp(prefix="nemoir-snapshots-"))
        self._records: dict[SnapshotHandle, _SnapshotRecord] = {}
        self._evidence: dict[str, VerifierEvidence] = {}
        self._closed = False

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def ir_sha256(self) -> str:
        return self._ir_sha256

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
            raise ContractDeniedError(_DIAGNOSTIC_PROVIDER_LINKAGE, msg, class_id=class_id)
        try:
            capture = capture_source_tree(root, provider)
            selected = select_entries(provider, capture.entries)
        except Nm1Error as exc:
            raise ContractDeniedError(exc.diagnostic, exc.message, class_id=class_id) from exc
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
        self._records[handle] = record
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
        tree, so verifier caches and outputs cannot change the subject.
        """
        self._require_open()
        record = self._require_record(snapshot_handle)
        try:
            return self._materialize(record)
        except OSError as exc:
            msg = f"snapshot materialization for class '{record.class_id}' failed: {exc}"
            raise ContractDeniedError(
                _DIAGNOSTIC_SNAPSHOT_FAILURE,
                msg,
                class_id=record.class_id,
                observed=record.subject_version,
                binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
            ) from exc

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

    def admit_commit(self, class_id: str, snapshot_handle: object) -> CommitAdmission:
        """Admit a protected commit only against the evidence-named handle.

        Admission order is fixed: current evidence, then handle membership,
        then subject-version equality (``NIR-EC012``), then handle identity
        (``NIR-EC014``). Version equality alone is never sufficient — the
        headline mode commits the exact snapshot the verifier inspected.
        Generated workflows must call this with the runtime's evidence-named
        handle itself, never a workflow- or model-supplied value.
        """
        self._require_open()
        evidence = self._evidence.get(class_id)
        if evidence is None:
            msg = (
                f"class '{class_id}' has no current verifier evidence, so the commit "
                "consumed no handle named by accepted evidence; commit denied"
            )
            raise ContractDeniedError(
                _DIAGNOSTIC_NO_ACCEPTED_EVIDENCE,
                msg,
                class_id=class_id,
                binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
            )
        # Evidence belongs to one run and one contract-bearing IR hash. The store
        # creates evidence itself, so this is a structural invariant guard, but
        # it keeps the binding explicit if evidence ever becomes injectable.
        if evidence.ir_sha256 != self._ir_sha256 or evidence.run_id != self._run_id:
            msg = (
                f"class '{class_id}' has evidence from run '{evidence.run_id}' and IR "
                f"'{evidence.ir_sha256}', not the current run and IR"
            )
            raise ContractDeniedError(
                _DIAGNOSTIC_NO_ACCEPTED_EVIDENCE,
                msg,
                class_id=class_id,
                expected_subject_version=evidence.subject_version,
                observed=f"{evidence.ir_sha256} run '{evidence.run_id}'",
                binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
            )
        # Admission order is fixed: membership, then subject-version equality,
        # then handle identity. A valid B handle is both version-mismatched and
        # unbound, and is reported as NIR-EC012; a same-version second snapshot
        # is reported as NIR-EC014, because identity, not equality, gates the
        # headline mode.
        record = self._require_record(snapshot_handle)
        if record.subject_version != evidence.subject_version:
            msg = (
                f"commit for class '{class_id}' presented subject version "
                f"'{record.subject_version}' but accepted evidence names "
                f"'{evidence.subject_version}'"
            )
            raise ContractDeniedError(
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
            raise ContractDeniedError(
                _DIAGNOSTIC_BAD_HANDLE,
                msg,
                class_id=class_id,
                expected_subject_version=evidence.subject_version,
                observed=record.subject_version,
                binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
            )
        return CommitAdmission(
            class_id=class_id,
            subject_version=evidence.subject_version,
            binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
            snapshot_handle=evidence.snapshot_handle,
            evidence=evidence,
        )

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
        shutil.rmtree(self._scratch_root, ignore_errors=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            msg = "SnapshotStore is closed"
            raise RuntimeError(msg)

    def _require_record(self, snapshot_handle: object) -> _SnapshotRecord:
        if isinstance(snapshot_handle, SnapshotHandle):
            record = self._records.get(snapshot_handle)
            if record is not None:
                return record
        msg = (
            "commit admission requires the opaque snapshot handle named by accepted "
            "evidence; received a live path, forged handle, or handle from another store"
        )
        raise ContractDeniedError(
            _DIAGNOSTIC_BAD_HANDLE,
            msg,
            observed=_describe_candidate(snapshot_handle),
            binding=COMMIT_BINDING_SNAPSHOT_HANDLE,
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
        fields: dict[str, Any] = {}
        digests: dict[str, str] = {}
        for name in declared_outputs:
            value = result[name]
            try:
                digest = sha256_tag(to_canonical_bytes(value))
            except TypeError as exc:
                msg = (
                    f"verifier '{verifier_id}' output '{name}' is not a canonical JSON value: {exc}"
                )
                raise StageOutputValidationError(msg) from exc
            fields[name] = value
            digests[name] = digest
        evidence = VerifierEvidence(
            ir_sha256=self._ir_sha256,
            run_id=self._run_id,
            class_id=record.class_id,
            verifier_id=verifier_id,
            subject_version=record.subject_version,
            snapshot_handle=snapshot_handle,
            result_fields=MappingProxyType(fields),
            result_field_digests=MappingProxyType(digests),
        )
        self._evidence[record.class_id] = evidence
        return evidence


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
    if len(value) != _DIGEST_LENGTH or not value.startswith(_DIGEST_PREFIX):
        return False
    return all(character in "0123456789abcdef" for character in value[len(_DIGEST_PREFIX) :])


def _describe_candidate(candidate: object) -> str:
    """Describe a rejected commit candidate without echoing snapshot material."""
    if isinstance(candidate, SnapshotHandle):
        return "SnapshotHandle(unknown to this store)"
    return type(candidate).__name__
