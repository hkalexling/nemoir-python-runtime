"""Atomic ``fs.publish_snapshot`` publication and the commit-result ABI.

Design freeze: ``docs/submission/execution-contract-spec.md`` §8.3.1 (meta
repository). A ``@commit(c)`` stage is a terminal admission point, not an
effect by itself; when the stage also declares
``exec: fs.publish_snapshot(path, subject)`` the mediator publishes the exact
immutable snapshot named by the accepted verifier evidence:

* the destination is a workspace-relative directory normalized under the
  trusted effect workspace root, and traversal, symlinked parents, and an
  existing destination are refused before anything is written;
* the complete selected tree is materialized into a temporary sibling
  directory with the snapshot's canonical relative paths and modes, file data
  and directory entries are flushed, and the temporary directory is
  atomically renamed onto the destination; and
* any I/O, flush, or rename failure removes the temporary material; a
  failed dispatch is ``NIR-EC020`` and terminates the commit with status
  ``error``. When the rename completed but the parent flush failed, the
  mediator rolls back by atomically renaming the destination into a private
  holder directory reserved by this invocation (never deleting files inside
  a still-published destination) and flushing the unpublish. If the rollback
  cannot be confirmed, the destination may still exist but is always the
  complete published tree — never partial — so the failure is recorded as a
  *dispatched* effect (the terminal status remains ``error``) and the record
  never claims a failed, absent publication the filesystem contradicts
  (review rounds 2-4).

The module also defines the frozen result ABI: :class:`CommitResult`,
:class:`EffectRecord`, :class:`PublicationDescriptor`, and
``PublicationId = hash_record("agent-workflow.publication/v1", descriptor)``.
Publication is mediator-owned: :class:`PublicationMediator` is built from the
generated artifact and trusted host configuration only, and
``fs.publish_snapshot`` never appears in a stage's ``requires`` or the
ordinary tool registry, so no model stage can dispatch it.

Scope and non-claims (spec §8.6): publication is covered by the exact-version
claim only for the ``source_tree`` snapshot the verifier inspected. The
destination existence check and the rename are not a concurrency or
linearizability claim; a concurrent writer that wins the race is outside the
stated TCB. ``file``-subject publication is logical-only and out of scope.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NoReturn

from nemoir_runtime.canonical import hash_record, sha256_tag
from nemoir_runtime.contract_trace import (
    ContractEventSink,
    decision_record_lost,
    is_sha256_digest,
    require_trace_identity,
    trace_record_count,
)
from nemoir_runtime.errors import CommitPublicationError, PublicationTraceError
from nemoir_runtime.subjects import CANONICALIZER_NM1, Nm1Entry, Nm1Error, validate_path

COMMIT_RESULT_SCHEMA = "agent-workflow.commit-result/v1"
EFFECT_RECORD_SCHEMA = "agent-workflow.effect-record/v1"
PUBLICATION_SCHEMA = "agent-workflow.publication/v1"

DIAGNOSTIC_PUBLICATION_FAILURE = "NIR-EC020"
DIAGNOSTIC_COMMIT_BODY_FAILURE = "NIR-EC021"

PUBLICATION_OPERATION = "fs.publish_snapshot"
# Mediator operations are recorded in the workflow-level ``capabilities`` list
# for target-preservation checks but are never stage requirements or ordinary
# tools: no model stage can dispatch them (spec §8.3.1 step 4).
MEDIATOR_OPERATIONS = frozenset({PUBLICATION_OPERATION})


@dataclass(frozen=True)
class ClassCommitOutcome:
    """One class entry in a :class:`CommitResult` (spec §8.3.1 step 7).

    ``subject_version`` is present only for a version-bound class with current
    evidence; a logical-only acceptance in a freshness-only artifact still
    names the verifier that produced the accepted result.
    """

    subject_version: str | None = None
    verifier: str | None = None


@dataclass(frozen=True)
class PublicationDescriptor:
    """The descriptor hashed into a ``PublicationId`` (spec §8.3.1 step 4).

    ``destination`` is the normalized workspace-relative destination directory,
    never the trusted absolute root; ``subject_version`` is the admitted
    subject version, so the publication is attributable to exactly one run,
    one contract-bearing IR hash, one commit stage, and one admitted snapshot.
    """

    schema: str
    ir_sha256: str
    run_id: str
    stage_id: str
    subject_class: str
    subject_version: str
    destination: str

    def canonical_value(self) -> dict[str, Any]:
        """The descriptor object serialized into the ``PublicationId`` hash."""
        return {
            "schema": self.schema,
            "ir_sha256": self.ir_sha256,
            "run_id": self.run_id,
            "stage_id": self.stage_id,
            "subject_class": self.subject_class,
            "subject_version": self.subject_version,
            "destination": self.destination,
        }

    @property
    def publication_id(self) -> str:
        """``hash_record("agent-workflow.publication/v1", descriptor)``."""
        return hash_record(self.schema, self.canonical_value())

    def to_record(self) -> dict[str, Any]:
        """The descriptor as the frozen JSON record shape."""
        return self.canonical_value()


@dataclass(frozen=True)
class EffectRecord:
    """One commit-bound dispatch in a :class:`CommitResult` (spec §8.3.1).

    ``effect_id`` is exactly the :class:`PublicationDescriptor`'s
    ``PublicationId``. ``status`` is ``dispatched`` for a completed atomic
    rename and ``failed`` for a refused or failed dispatch; a failed record
    carries the diagnostic that terminated the commit.
    """

    schema: str
    effect_id: str
    capability: str
    destination: str
    subject_class: str
    subject_version: str
    status: Literal["dispatched", "failed"]
    diagnostic: str | None = None

    def to_record(self) -> dict[str, Any]:
        """The effect record as the frozen JSON shape."""
        return {
            "schema": self.schema,
            "effect_id": self.effect_id,
            "capability": self.capability,
            "destination": self.destination,
            "subject_class": self.subject_class,
            "subject_version": self.subject_version,
            "status": self.status,
            "diagnostic": self.diagnostic,
        }


@dataclass(frozen=True)
class CommitResult:
    """The ``agent-workflow.commit-result/v1`` terminal record (spec §8.3.1).

    Status semantics are fixed: a plain ``@exit`` returns ``exited`` with an
    empty classes map; a logical or published commit returns ``admitted``; a
    pre-entry obligation or evidence failure returns ``denied``; and any
    failure after admission returns ``error`` with the admitted classes
    preserved. ``effects`` holds commit-bound dispatches in order.
    """

    schema: str = COMMIT_RESULT_SCHEMA
    status: Literal["admitted", "exited", "denied", "error"] = "exited"
    run_id: str = ""
    ir_sha256: str = ""
    classes: Mapping[str, ClassCommitOutcome] = field(default_factory=dict)  # type: ignore[reportUnknownVariableType]
    effects: tuple[EffectRecord, ...] = ()
    diagnostic: str | None = None

    def to_record(self) -> dict[str, Any]:
        """The terminal record as the frozen JSON shape."""
        return {
            "schema": self.schema,
            "status": self.status,
            "run_id": self.run_id,
            "ir_sha256": self.ir_sha256,
            "classes": {
                class_id: {
                    "subject_version": outcome.subject_version,
                    "verifier": outcome.verifier,
                }
                for class_id, outcome in self.classes.items()
            },
            "effects": [effect.to_record() for effect in self.effects],
            "diagnostic": self.diagnostic,
        }


@dataclass(frozen=True)
class PublishedSnapshot:
    """The immutable store payload the publication mediator may write.

    Built by :meth:`nemoir_runtime.snapshots.SnapshotStore.publication_payload`
    from the stored snapshot bytes, never from the live tree, so a mutation
    after verification cannot change what is published (spec §8.3).
    """

    class_id: str
    subject_version: str
    entries: tuple[Nm1Entry, ...]
    contents: Mapping[str, bytes]


class _PublicationFailure(Exception):  # noqa: N818 - an internal failure marker, not a public error
    """Internal fail-closed publication failure carrying its diagnostic.

    ``dispatched`` is set only when the atomic rename completed but its
    durability could not be confirmed and the rollback could not be confirmed
    either: the destination may still exist, so the effect record must be
    ``dispatched`` rather than a failed, absent one (review round 2).
    """

    def __init__(
        self,
        message: str,
        *,
        diagnostic: str = DIAGNOSTIC_PUBLICATION_FAILURE,
        dispatched: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.diagnostic = diagnostic
        self.dispatched = dispatched


def _write_entry(path: Path, data: bytes, *, executable: bool) -> None:
    """Write one staged file, freeze its canonical mode, and flush both.

    The mode is set before the file's only fsync so a crash cannot leave the
    published bytes without the promised executable/read-only mode (review
    round 5).
    """
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        path.chmod(0o555 if executable else 0o444)
        os.fsync(handle.fileno())


def _fsync_dir(path: Path) -> None:
    """Flush one directory entry so the rename is durable on POSIX."""
    if os.name != "posix":  # pragma: no cover - Windows has no directory fsync
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename(source: Path, destination: Path) -> None:
    """Atomically rename the staged tree onto the destination.

    ``Path.rename`` (backed by ``os.rename``, not ``os.replace``) never
    replaces an existing non-empty directory, and the mediator has already
    refused an existing destination. A concurrent writer that creates an
    empty destination directory between the check and the rename is outside
    the stated concurrency non-claims (spec §8.6); W2 does not attempt a
    portable ``RENAME_NOREPLACE``.
    """
    source.rename(destination)


def _discard_tree(path: Path, *, note_on: BaseException | None = None) -> None:
    """Remove temporary publication material and surface a failed removal.

    The publication contract removes its temporary sibling on every failure;
    ``shutil.rmtree(..., ignore_errors=True)`` would silently leave snapshot
    bytes behind and still report a successful cleanup. A failed removal is
    attached to the failure being raised as a note (``note_on``); when no
    failure is active it is raised as a typed publication failure instead
    (review round 14).
    """
    try:
        shutil.rmtree(path)
    except OSError as exc:
        msg = f"temporary publication material '{path.name}' could not be removed: {exc}"
        if note_on is not None:
            note_on.add_note(msg)
            return
        raise _PublicationFailure(msg) from exc


class PublicationMediator:
    """Run-scoped atomic ``fs.publish_snapshot`` dispatch (spec §8.3.1 step 4).

    The mediator is the only authority that may publish an admitted snapshot.
    It is built from the generated artifact and the trusted effect workspace
    root, and every dispatch is recorded on the optional contract trace sink
    as a descriptor and a result before the terminal record is returned or
    raised.
    """

    def __init__(
        self,
        *,
        run_id: str,
        ir_sha256: str,
        workspace_root: str | os.PathLike[str],
        trace: ContractEventSink | None = None,
        on_contract_error: Callable[[BaseException], None] | None = None,
        on_lost_decision: Callable[[], None] | None = None,
    ) -> None:
        if not isinstance(run_id, str) or not run_id:  # type: ignore[reportUnnecessaryIsInstance]
            msg = "publication run_id must be a non-empty string"
            raise ValueError(msg)
        if not is_sha256_digest(ir_sha256):
            msg = (
                f"publication ir_sha256 must be 'sha256:' plus 64 lowercase hex digits, "
                f"got {ir_sha256!r}"
            )
            raise ValueError(msg)
        # Keep the trusted root lexical, like the effect mediator: a symlinked
        # root must not silently rewrite the normalized destination.
        self._workspace_root = Path(os.path.normpath(os.fspath(workspace_root)))
        if not self._workspace_root.is_absolute():
            msg = (
                "publication workspace_root must be an absolute path resolved by host configuration"
            )
            raise ValueError(msg)
        require_trace_identity(trace, run_id=run_id, ir_sha256=ir_sha256)
        self._run_id = run_id
        self._ir_sha256 = ir_sha256
        self._trace = trace
        # The owning ``ContractEnforcement`` installs this callback so the
        # outcome errors this mediator itself raises are noted on the
        # run-owned origin registry. A trace-sink exception of the same public
        # type is never constructed here and never noted (review round 9).
        self._on_contract_error = on_contract_error
        # The run installs this callback so a publication result the archive
        # ledger did not receive marks the archive incomplete: the run then
        # refuses finalization instead of writing a failed archive that shows
        # a dispatched publication descriptor with no outcome (W2 P7 review
        # round 17).
        self._on_lost_decision = on_lost_decision

    def _mark_lost_decision(self) -> None:
        """Mark the run's archive incomplete after a lost publication result."""
        if self._on_lost_decision is not None:
            self._on_lost_decision()

    def _note_error(self, exc: BaseException) -> None:
        """Note an outcome error this mediator itself is raising."""
        if self._on_contract_error is not None:
            self._on_contract_error(exc)

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def ir_sha256(self) -> str:
        return self._ir_sha256

    def publish(
        self,
        *,
        stage_id: str,
        snapshot: PublishedSnapshot,
        destination: str,
    ) -> EffectRecord:
        """Publish ``snapshot`` to ``destination`` and return its effect record.

        The destination is validated and refused before anything is written;
        any later I/O, flush, or rename failure raises
        :class:`~nemoir_runtime.errors.CommitPublicationError` with the
        outcome :class:`EffectRecord` attached (``failed``, or ``dispatched``
        when the rename completed but the rollback could not be confirmed).
        A trace failure after a completed rename raises
        :class:`~nemoir_runtime.errors.PublicationTraceError` carrying the
        dispatched record instead of losing it. Both outcomes are recorded on
        the optional trace sink (spec §8.7). The mediator is public, so a
        payload that is not a :class:`PublishedSnapshot` is refused with
        ``NIR-EC020`` before the descriptor is built, rather than raising a
        raw ``AttributeError`` (review round 10). The descriptor's identity
        fields — ``stage_id``, ``destination``, ``class_id``, and
        ``subject_version`` — are validated before the descriptor is built or
        traced, so a direct caller cannot mint a publication ID attributed to
        an invalid stage, publish with a non-string destination (which
        previously raised a raw ``TypeError``), or append a schema-invalid
        descriptor record to the trace (review round 13).
        """
        if not isinstance(snapshot, PublishedSnapshot):  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
            self._refuse_malformed(
                f"publication payload must be a PublishedSnapshot, got {type(snapshot).__name__}"
            )
        if not isinstance(stage_id, str) or not stage_id:  # type: ignore[reportUnnecessaryIsInstance] - guards a direct caller
            self._refuse_malformed(
                f"publication stage_id must be a non-empty string, got {stage_id!r}"
            )
        if not isinstance(destination, str) or not destination:  # type: ignore[reportUnnecessaryIsInstance] - guards a direct caller
            self._refuse_malformed(
                f"publication destination must be a non-empty string, got {destination!r}"
            )
        try:
            # A non-canonical destination has no ``NormalizedPath`` form, so
            # it cannot appear in a schema-valid ``PublicationDescriptor``/
            # ``EffectRecord``. Refuse it before the descriptor is built or
            # traced; the filesystem-state checks (symlinked parent, existing
            # destination) stay in ``_resolve_destination`` because their
            # canonical destination can be recorded (review round 14).
            validate_path(destination)
        except Nm1Error as exc:
            self._refuse_malformed(
                f"publication destination is not a canonical workspace path: {exc}"
            )
        if not isinstance(snapshot.class_id, str) or not snapshot.class_id:  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
            self._refuse_malformed("publication payload class_id must be a non-empty string")
        if not is_sha256_digest(snapshot.subject_version):
            self._refuse_malformed(
                "publication payload subject_version must be 'sha256:' plus 64 "
                f"lowercase hex digits, got {snapshot.subject_version!r}"
            )
        descriptor = PublicationDescriptor(
            schema=PUBLICATION_SCHEMA,
            ir_sha256=self._ir_sha256,
            run_id=self._run_id,
            stage_id=stage_id,
            subject_class=snapshot.class_id,
            subject_version=snapshot.subject_version,
            destination=destination,
        )
        self._trace_descriptor(descriptor)
        try:
            target = self._resolve_destination(destination)
            self._publish_tree(target, snapshot)
        except _PublicationFailure as failure:
            # An unconfirmed rollback leaves the destination in place, so the
            # record is ``dispatched``; every other refusal or I/O failure
            # leaves no destination and is ``failed``.
            record = self._record(
                descriptor,
                status="dispatched" if failure.dispatched else "failed",
                diagnostic=None if failure.dispatched else failure.diagnostic,
            )
            error = CommitPublicationError(
                failure.diagnostic, failure.message, effect_record=record
            )
            # A failed cleanup of temporary material is noted on the internal
            # failure (it runs in ``_publish_tree``'s ``finally``); carry the
            # notes onto the public error so the residual material is never
            # silently claimed as removed (review round 14).
            for note in getattr(failure, "__notes__", ()):
                error.add_note(note)
            self._note_error(error)
            before = trace_record_count(self._trace)
            try:
                self._trace_result(descriptor, record)
            except Exception as trace_exc:
                # The publication failure (and its failed or dispatched record)
                # is the error the caller must see; the trace failure is the
                # cause chain, not a replacement. When the archive ledger did
                # not receive the outcome, the archive is incomplete and must
                # refuse finalization (review round 17).
                if decision_record_lost(self._trace, before):
                    self._mark_lost_decision()
                raise error from trace_exc
            raise error from failure
        record = self._record(descriptor, status="dispatched")
        before = trace_record_count(self._trace)
        try:
            self._trace_result(descriptor, record)
        except Exception as trace_exc:
            # The tree is already renamed into place. A trace failure must not
            # make the caller lose the dispatched record, or the terminal
            # ``error`` result would claim no effect happened while the
            # destination exists. A result the archive ledger did not receive
            # marks the archive incomplete, so finalization refuses to write a
            # failed archive that shows the descriptor with no outcome (review
            # round 17).
            if decision_record_lost(self._trace, before):
                self._mark_lost_decision()
            msg = f"publication outcome could not be recorded on the contract trace: {trace_exc}"
            trace_error = PublicationTraceError(
                DIAGNOSTIC_COMMIT_BODY_FAILURE, msg, effect_record=record
            )
            self._note_error(trace_error)
            raise trace_error from trace_exc
        return record

    def _refuse_malformed(self, msg: str) -> NoReturn:
        """Refuse a malformed direct-API publication with a typed failure.

        A payload or identity field that cannot produce a schema-valid
        ``PublicationDescriptor``/``EffectRecord`` is refused with
        ``NIR-EC020`` before the descriptor is built or traced; the failure
        carries no outcome record because no valid record exists for it
        (review rounds 10 and 13).
        """
        malformed = CommitPublicationError(DIAGNOSTIC_PUBLICATION_FAILURE, msg)
        self._note_error(malformed)
        raise malformed

    def _resolve_destination(self, destination: str) -> Path:
        """Validate the destination and return its absolute path.

        Traversal, drive prefixes, and non-canonical shapes are refused by the
        frozen ``nm1`` path rules; a symlinked parent below the trusted root
        and an existing destination (including a broken symlink) are refused
        so the atomic rename can only create a new directory.
        """
        try:
            validate_path(destination)
        except Nm1Error as exc:
            msg = f"publication destination is not a canonical workspace path: {exc}"
            raise _PublicationFailure(msg) from exc
        target = self._workspace_root / destination
        current = self._workspace_root
        segments = destination.split("/")
        for segment in segments[:-1]:
            current = current / segment
            if current.is_symlink():
                msg = (
                    f"publication destination parent '{segment}' is a symlink; "
                    "a symlinked parent cannot be published through"
                )
                raise _PublicationFailure(msg)
            if current.exists() and not current.is_dir():
                msg = f"publication destination parent '{segment}' is not a directory"
                raise _PublicationFailure(msg)
        if os.path.lexists(target):
            msg = (
                f"publication destination '{destination}' already exists; "
                "atomic publication never replaces an existing tree"
            )
            raise _PublicationFailure(msg)
        return target

    @staticmethod
    def _validate_payload(snapshot: PublishedSnapshot) -> tuple[tuple[Nm1Entry, bytes], ...]:
        """Validate a snapshot payload and capture it as plain values.

        The store only ever hands over entries produced by the frozen ``nm1``
        scanner, but the mediator is public: a hand-built payload must not be
        able to name an absolute or traversing entry path (which
        ``staging / entry.path`` would honour), carry non-bytes contents,
        duplicate an entry, hand over a non-``Nm1Entry`` item or a
        non-mapping ``contents`` (which would otherwise raise a raw
        ``AttributeError`` instead of a typed publication failure), publish
        an empty tree (``nm1`` refuses an empty selection, spec §8.2.1), or
        carry bytes that contradict the entry's declared size and
        ``content_sha256`` (which would publish content inconsistent with the
        claimed ``subject_version``).

        Validation and publication read the payload exactly once, and the
        returned ``(entry, bytes)`` pairs are what ``_publish_tree`` writes.
        Reading through ``contents[entry.path]`` (never ``get``) keeps the
        check and the write on the same accessor, so a mapping whose ``get``
        disagrees with ``__getitem__`` cannot pass validation and then raise
        a raw ``KeyError`` or publish different bytes; a stateful mapping
        cannot present one value to validation and another to the write. The
        checks run before any staging directory is created, so a malformed
        payload never touches the filesystem.
        """
        if not isinstance(snapshot.class_id, str) or not snapshot.class_id:  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
            msg = "publication payload class_id must be a non-empty string"
            raise _PublicationFailure(msg)
        if not is_sha256_digest(snapshot.subject_version):
            msg = (
                "publication payload subject_version must be 'sha256:' plus 64 "
                f"lowercase hex digits, got {snapshot.subject_version!r}"
            )
            raise _PublicationFailure(msg)
        seen: set[str] = set()
        entries = snapshot.entries
        if not isinstance(entries, tuple):  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
            msg = (
                "publication payload entries must be a tuple of Nm1Entry values, "
                f"got {type(entries).__name__}"
            )
            raise _PublicationFailure(msg)
        if not entries:
            # ``nm1`` refuses an empty selection (``NIR-EC013``), so the store
            # can never hand one over; a hand-built empty payload is not a
            # valid snapshot and must not publish an empty tree (spec §8.2.1).
            msg = "publication payload must contain at least one entry"
            raise _PublicationFailure(msg)
        contents = snapshot.contents
        if not isinstance(contents, Mapping):  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
            msg = (
                "publication payload contents must be a mapping of entry path to "
                f"bytes, got {type(contents).__name__}"
            )
            raise _PublicationFailure(msg)
        validated: list[tuple[Nm1Entry, bytes]] = []
        for entry in entries:
            if not isinstance(entry, Nm1Entry):  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
                msg = (
                    "publication payload entries must be Nm1Entry values, got "
                    f"{type(entry).__name__}"
                )
                raise _PublicationFailure(msg)
            if not isinstance(entry.path, str) or not entry.path:  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
                msg = f"snapshot entry path must be a non-empty string, got {entry.path!r}"
                raise _PublicationFailure(msg)
            try:
                validate_path(entry.path)
            except Nm1Error as exc:
                msg = f"snapshot entry '{entry.path}' is not a canonical relative path: {exc}"
                raise _PublicationFailure(msg) from exc
            if entry.path in seen:
                msg = f"snapshot entry '{entry.path}' appears more than once"
                raise _PublicationFailure(msg)
            seen.add(entry.path)
            if not isinstance(entry.executable, bool):  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
                msg = (
                    f"snapshot entry '{entry.path}' executable flag must be a bool, "
                    f"got {type(entry.executable).__name__}"
                )
                raise _PublicationFailure(msg)
            try:
                data = contents[entry.path]
            except KeyError as exc:
                msg = f"snapshot entry '{entry.path}' has no stored bytes"
                raise _PublicationFailure(msg) from exc
            except Exception as exc:
                # The payload mapping is public input: any failure to read an
                # entry is a malformed payload, never a raw exception out of
                # the publication boundary.
                msg = f"snapshot entry '{entry.path}' contents could not be read: {exc!r}"
                raise _PublicationFailure(msg) from exc
            if not isinstance(data, bytes):  # type: ignore[reportUnnecessaryIsInstance] - guards a hand-built payload
                msg = f"snapshot entry '{entry.path}' does not carry bytes"
                raise _PublicationFailure(msg)
            if entry.size != len(data):
                msg = (
                    f"snapshot entry '{entry.path}' declares size {entry.size!r} but "
                    f"its stored bytes are {len(data)} bytes long"
                )
                raise _PublicationFailure(msg)
            digest = sha256_tag(data)
            if entry.content_sha256 != digest:
                msg = (
                    f"snapshot entry '{entry.path}' declares content digest "
                    f"{entry.content_sha256!r} but its stored bytes hash to {digest!r}"
                )
                raise _PublicationFailure(msg)
            validated.append((entry, data))
        return tuple(validated)

    def _publish_tree(self, target: Path, snapshot: PublishedSnapshot) -> None:
        """Materialize a temporary sibling, flush it, and rename it into place."""
        # Validate and capture the payload once; the captured entries and bytes
        # are what get written, so a stateful or lying payload mapping cannot
        # change what validation saw (review round 11).
        entries = self._validate_payload(snapshot)
        staging: Path | None = None
        try:
            self._make_destination_parent(target)
            staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=str(target.parent)))
            for entry, data in entries:
                staged = staging / entry.path
                staged.parent.mkdir(parents=True, exist_ok=True)
                _write_entry(staged, data, executable=entry.executable)
            self._fsync_tree(staging)
            _rename(staging, target)
            staging = None
            try:
                # Flush the destination's parent directory so the rename
                # itself is durable, not only the staged contents. A failure
                # here triggers a rollback so a failed publication leaves no
                # destination; a rollback that cannot be confirmed leaves the
                # destination in place and is reported as a dispatched effect
                # (review round 2).
                _fsync_dir(target.parent)
            except OSError as flush_error:
                self._roll_back(target, flush_error)
                raise
        except _PublicationFailure:
            raise
        except OSError as exc:
            msg = f"publication of class '{snapshot.class_id}' to '{target.name}' failed: {exc}"
            raise _PublicationFailure(msg) from exc
        finally:
            if staging is not None:
                # The staging tree holds snapshot bytes (the rename never
                # happened), so a failed removal must not be reported as a
                # successful cleanup; it is noted on the failure being raised
                # (review round 14).
                _discard_tree(staging, note_on=sys.exc_info()[1])

    @staticmethod
    def _make_destination_parent(target: Path) -> None:
        """Create missing destination ancestors and flush every new entry.

        ``mkdir(parents=True)`` may create several directories, and each new
        directory's entry lives in its parent, so flushing only the immediate
        destination parent would leave the upper new entries non-durable on a
        first publication into a nested destination (review round 5).
        """
        missing: list[Path] = []
        current = target.parent
        while not current.exists():
            missing.append(current)
            current = current.parent
        target.parent.mkdir(parents=True, exist_ok=True)
        for directory in reversed(missing):
            _fsync_dir(directory.parent)

    @staticmethod
    def _roll_back(target: Path, flush_error: OSError) -> None:
        """Unpublish a just-renamed destination and flush the unpublish.

        Called when the destination's parent flush fails after the rename.
        The destination exists on disk; atomically renaming it into a private
        holder directory removes the published entry without ever deleting
        files inside a still-published destination, so the rollback can never
        leave a partially deleted destination. The rollback is confirmed only
        when the unpublish rename succeeds, the destination's parent flush
        succeeds, and the destination is gone; otherwise the destination may
        still exist (complete), so the failure is raised as a dispatched
        effect rather than a failed, absent one.

        The holder is created by this invocation with ``mkdtemp``, so its
        name is reserved atomically and cannot collide with a pre-existing
        directory; the cleanup removes only material this rollback created.
        """
        try:
            holder = Path(
                tempfile.mkdtemp(prefix=f".{target.name}.rollback-", dir=str(target.parent))
            )
        except OSError as holder_error:
            msg = (
                "publication rollback after a parent flush failure could not "
                f"create a private rollback directory: {holder_error}"
            )
            raise _PublicationFailure(msg, dispatched=True) from flush_error
        unpublish = holder / "tree"
        failure: _PublicationFailure | None = None
        try:
            try:
                _rename(target, unpublish)
            except OSError as unpublish_error:
                msg = (
                    "publication rollback after a parent flush failure could not "
                    f"unpublish the complete destination: {unpublish_error}"
                )
                failure = _PublicationFailure(msg, dispatched=True)
                raise failure from flush_error
            try:
                _fsync_dir(target.parent)
            except OSError as fsync_error:
                msg = (
                    "publication rollback after a parent flush failure could not "
                    f"flush the unpublish: {fsync_error}"
                )
                failure = _PublicationFailure(msg, dispatched=True)
                raise failure from flush_error
            if os.path.lexists(target):
                msg = (
                    "publication rollback after a parent flush failure left the "
                    "destination in place"
                )
                failure = _PublicationFailure(msg, dispatched=True)
                raise failure from flush_error
        finally:
            # The holder was created by this invocation, so the cleanup can
            # never touch a directory the rollback does not own; if the
            # unpublish rename failed, the holder is simply an empty
            # directory of ours. A failed removal must not be reported as a
            # successful cleanup: it is noted on the rollback failure, or
            # raised as a typed failure when the rollback itself succeeded
            # (review round 14).
            _discard_tree(holder, note_on=failure)

    @staticmethod
    def _fsync_tree(staging: Path) -> None:
        """Flush every staged directory, deepest first, then the staging root."""
        directories = sorted(
            (path for path in staging.rglob("*") if path.is_dir()),
            key=lambda path: len(path.parts),
            reverse=True,
        )
        for directory in directories:
            _fsync_dir(directory)
        _fsync_dir(staging)

    def _record(
        self,
        descriptor: PublicationDescriptor,
        *,
        status: Literal["dispatched", "failed"],
        diagnostic: str | None = None,
    ) -> EffectRecord:
        """Build the frozen effect record for this dispatch outcome."""
        return EffectRecord(
            schema=EFFECT_RECORD_SCHEMA,
            effect_id=descriptor.publication_id,
            capability=PUBLICATION_OPERATION,
            destination=descriptor.destination,
            subject_class=descriptor.subject_class,
            subject_version=descriptor.subject_version,
            status=status,
            diagnostic=diagnostic,
        )

    def _trace_descriptor(self, descriptor: PublicationDescriptor) -> None:
        if self._trace is None:
            return
        self._trace.publication_descriptor(
            stage_id=descriptor.stage_id,
            class_id=descriptor.subject_class,
            subject_version=descriptor.subject_version,
            destination=descriptor.destination,
            effect_id=descriptor.publication_id,
            schema=descriptor.schema,
            canonicalizer_version=CANONICALIZER_NM1,
        )

    def _trace_result(self, descriptor: PublicationDescriptor, record: EffectRecord) -> None:
        if self._trace is None:
            return
        self._trace.publication_result(
            stage_id=descriptor.stage_id,
            class_id=descriptor.subject_class,
            subject_version=descriptor.subject_version,
            destination=descriptor.destination,
            outcome=record.status,
            effect_id=record.effect_id,
            schema=descriptor.schema,
            canonicalizer_version=CANONICALIZER_NM1,
            diagnostic=record.diagnostic,
        )


__all__ = [
    "COMMIT_RESULT_SCHEMA",
    "DIAGNOSTIC_COMMIT_BODY_FAILURE",
    "DIAGNOSTIC_PUBLICATION_FAILURE",
    "EFFECT_RECORD_SCHEMA",
    "MEDIATOR_OPERATIONS",
    "PUBLICATION_OPERATION",
    "PUBLICATION_SCHEMA",
    "ClassCommitOutcome",
    "CommitResult",
    "EffectRecord",
    "PublicationDescriptor",
    "PublicationMediator",
    "PublishedSnapshot",
]
