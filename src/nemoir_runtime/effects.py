"""Exact-effect descriptors and one-dispatch permits (spec §8.5).

Design freeze: ``docs/submission/execution-contract-spec.md`` §8.5 (meta
repository). This is the W1 P5 proof slice of the version-bound runtime: it
proves that a boolean confirmation cannot authorize a different mediated
dispatch than the concrete ``fs.write`` effect it approved.

The module owns the exact-effect path and nothing else:

* :class:`EffectMediator` canonicalizes a concrete ``fs.write`` call into an
  :class:`EffectDescriptor` with the frozen ``ew1`` rules (root-relative
  workspace path plus content digest), renders the confirmation display,
  issues one :class:`ApprovalPermit` per confirmation, and consumes that
  permit only when the descriptor being dispatched is byte-for-byte the
  confirmed one.
* :class:`EffectContract` is the host configuration that enables descriptor
  binding. W1 uses it as the stand-in for the compiled ``Policy.confirmation``
  metadata; generated manifests do not carry that field yet (W2 handoff).

Scope and non-claims (spec §6.3, §8.5): a permit is a one-dispatch equality
record, not semantic replay resistance; the confirmation UI and the ``ew1``
canonicalizer are in the TCB; canonicalization is lexical, so symlink-aware
containment remains a deny-policy and W2-hardening concern; ``os.shell`` has
no W1 profile. An optional
:class:`~nemoir_runtime.contract_trace.ContractEventSink` receives the
mediator's own decisions (descriptor construction, permit issuance, and
consume/dispatch decisions including denials) as redacted records for the W1
P6 proof; W2 projects those families into the released trace archive per spec
§8.7.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn

from nemoir_runtime.canonical import hash_record, sha256_tag
from nemoir_runtime.capabilities import (
    FS_WRITE_EXACT_DESCRIPTOR,
    EffectProfile,
    effect_profile_for_capability,
)
from nemoir_runtime.contract_trace import (
    ContractEventSink,
    is_sha256_digest,
    require_trace_identity,
)
from nemoir_runtime.errors import ContractDeniedError
from nemoir_runtime.subjects import Nm1Error, validate_path

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

EFFECT_SCHEMA_ID = "agent-workflow.effect/v1"
CANONICALIZER_EW1 = "ew1"
CONFIRMATION_BINDING_EXACT_DESCRIPTOR = "exact_descriptor"
DIAGNOSTIC_EFFECT_DENIED = "NIR-EC015"
DIAGNOSTIC_NO_EFFECT_PROFILE = "NIR-EC018"

_SUMMARY_LINE_LIMIT = 60
_WRITE_PROTECTED_PARAMS = frozenset(FS_WRITE_EXACT_DESCRIPTOR.protected_params)


def _deny(
    message: str,
    *,
    policy_id: str | None = None,
    permit_id: str | None = None,
    expected_effect_id: str | None = None,
    observed: str | None = None,
    diagnostic: str = DIAGNOSTIC_EFFECT_DENIED,
) -> NoReturn:
    raise ContractDeniedError(
        diagnostic,
        message,
        binding=CONFIRMATION_BINDING_EXACT_DESCRIPTOR,
        policy_id=policy_id,
        permit_id=permit_id,
        expected_effect_id=expected_effect_id,
        observed=observed,
    )


@dataclass(frozen=True)
class EffectDescriptor:
    """The canonical effect descriptor hashed into an ``EffectId`` (spec §8.5).

    ``normalized_sensitive_args`` holds exactly the profile's protected
    parameters in canonical form: for ``fs.write`` that is
    ``{"path": <ew1 workspace path>, "content_sha256": <digest>}``.
    ``subject_version`` is present only when the effect consumes a snapshot;
    ordinary mutation effects omit it.
    """

    schema: str
    ir_sha256: str
    run_id: str
    stage_id: str
    capability: str
    normalized_sensitive_args: Mapping[str, str]
    policy_id: str
    subject_version: str | None = None

    def canonical_value(self) -> dict[str, Any]:
        """The descriptor object serialized into the ``EffectId`` hash."""
        value: dict[str, Any] = {
            "schema": self.schema,
            "ir_sha256": self.ir_sha256,
            "run_id": self.run_id,
            "stage_id": self.stage_id,
            "capability": self.capability,
            "normalized_sensitive_args": dict(self.normalized_sensitive_args),
            "policy_id": self.policy_id,
        }
        if self.subject_version is not None:
            value["subject_version"] = self.subject_version
        return value

    @property
    def effect_id(self) -> str:
        """``hash_record("agent-workflow.effect/v1", canonical_descriptor)``."""
        return hash_record(EFFECT_SCHEMA_ID, self.canonical_value())


@dataclass(frozen=True)
class PreparedEffect:
    """A descriptor plus the display and catalog context it was built under."""

    descriptor: EffectDescriptor
    profile: EffectProfile
    display: str


@dataclass
class ApprovalPermit:
    """A fresh, one-dispatch approval bound to one confirmed ``EffectId``."""

    permit_id: str
    effect_id: str
    consumed: bool = False


@dataclass
class _PermitRecord:
    permit_id: str
    effect_id: str
    policy_id: str
    profile_id: str
    consumed: bool = False


class EffectMediator:
    """Run-scoped ``ew1`` canonicalization, display, and permit store.

    The mediator is the only authority that may consume an :class:`ApprovalPermit`.
    Permits are issued after a confirmation for one :class:`PreparedEffect` and
    are consumed against the descriptor rebuilt from the arguments actually
    being dispatched. A missing, forged, mismatched, or already-consumed permit
    is denied with ``NIR-EC015``.
    """

    def __init__(
        self,
        *,
        run_id: str,
        ir_sha256: str,
        workspace_root: str | os.PathLike[str],
        trace: ContractEventSink | None = None,
    ) -> None:
        self._run_id = run_id
        self._ir_sha256 = ir_sha256
        # A sink stamps its own identity on every record, so a foreign sink
        # would silently attribute this mediator's decisions to another run
        # and another contract IR while the ledger still verified.
        require_trace_identity(trace, run_id=run_id, ir_sha256=ir_sha256)
        self._trace = trace
        # The trusted root is host configuration; keep it lexical so a
        # symlinked root does not silently rewrite the descriptor path.
        self._workspace_root = Path(os.path.normpath(os.fspath(workspace_root)))
        if not self._workspace_root.is_absolute():
            msg = "workspace_root must be an absolute path resolved by host configuration"
            raise ValueError(msg)
        self._permits: dict[str, _PermitRecord] = {}
        self._sequence = 0

    # ------------------------------------------------------------------
    # Descriptor construction and display
    # ------------------------------------------------------------------

    def prepare(
        self,
        *,
        stage_id: str,
        capability: str,
        args: Mapping[str, Any],
        policy_id: str,
        profile: EffectProfile | None = None,
    ) -> PreparedEffect:
        """Canonicalize a concrete mediated call into a prepared effect.

        Raises :class:`ContractDeniedError` with ``NIR-EC015`` on any
        canonicalization failure, before any confirmation is requested. The
        outcome — prepared or denied — is recorded on the optional trace sink.
        """
        try:
            prepared = self._prepare(
                stage_id=stage_id,
                capability=capability,
                args=args,
                policy_id=policy_id,
                profile=profile,
            )
        except ContractDeniedError as exc:
            self._trace_descriptor(
                stage_id=stage_id,
                capability=capability,
                policy_id=policy_id,
                outcome="denied",
                diagnostic=exc.diagnostic,
            )
            raise
        descriptor = prepared.descriptor
        self._trace_descriptor(
            stage_id=descriptor.stage_id,
            capability=descriptor.capability,
            policy_id=descriptor.policy_id,
            outcome="prepared",
            schema=descriptor.schema,
            canonicalizer_version=prepared.profile.canonicalizer_version,
            effect_id=descriptor.effect_id,
            path=descriptor.normalized_sensitive_args["path"],
            content_sha256=descriptor.normalized_sensitive_args["content_sha256"],
        )
        return prepared

    def _prepare(
        self,
        *,
        stage_id: str,
        capability: str,
        args: Mapping[str, Any],
        policy_id: str,
        profile: EffectProfile | None = None,
    ) -> PreparedEffect:
        """Build the descriptor or deny with ``NIR-EC015``."""
        resolved = profile if profile is not None else effect_profile_for_capability(capability)
        if resolved is None:
            _deny(f"capability '{capability}' has no catalog effect profile")
        if resolved.profile_id != FS_WRITE_EXACT_DESCRIPTOR.profile_id:
            _deny(f"effect profile '{resolved.profile_id}' has no W1 canonicalizer")
        if resolved.canonicalizer_version != CANONICALIZER_EW1:
            _deny(
                f"effect profile '{resolved.profile_id}' requires "
                f"canonicalizer '{resolved.canonicalizer_version}', not '{CANONICALIZER_EW1}'"
            )
        if resolved.capability != capability:
            _deny(
                f"effect profile '{resolved.profile_id}' covers capability "
                f"'{resolved.capability}', not '{capability}'"
            )
        missing = sorted(param for param in _WRITE_PROTECTED_PARAMS if args.get(param) is None)
        if missing:
            _deny(f"fs.write call is missing protected parameter(s): {', '.join(missing)}")

        normalized_path = self._normalize_path(args.get("path"))
        content_digest, summary = self._content_digest(args.get("content"))
        descriptor = EffectDescriptor(
            schema=EFFECT_SCHEMA_ID,
            ir_sha256=self._ir_sha256,
            run_id=self._run_id,
            stage_id=stage_id,
            capability=capability,
            normalized_sensitive_args=MappingProxyType(
                {"path": normalized_path, "content_sha256": content_digest}
            ),
            policy_id=policy_id,
        )
        return PreparedEffect(
            descriptor=descriptor,
            profile=resolved,
            display=self._render_display(descriptor, summary),
        )

    def _normalize_path(self, raw: object) -> str:
        """Normalize an ``fs.write`` path to a root-relative ``ew1`` path.

        Absolute paths must be lexically inside the trusted workspace root;
        the result is validated with the frozen ``nm1`` path rules, so ``.``,
        ``..``, empty segments, drive prefixes, backslashes, and NUL are
        rejected rather than repaired. Symlinks are not resolved: containment
        against the live filesystem stays with the declared deny policies.
        """
        if isinstance(raw, Path):
            text = raw.as_posix()
            absolute = raw.is_absolute()
        elif isinstance(raw, str):
            text = raw
            absolute = text.startswith("/")
        else:
            _deny("fs.write path must be a string or Path")
        if absolute:
            try:
                text = Path(text).relative_to(self._workspace_root).as_posix()
            except ValueError:
                _deny("fs.write path is not inside the trusted workspace root")
        try:
            validate_path(text)
        except Nm1Error as exc:
            _deny(f"fs.write path is not a canonical ew1 workspace path: {exc.message}")
        return text

    @staticmethod
    def _content_digest(raw: object) -> tuple[str, str]:
        if isinstance(raw, str):
            data = raw.encode("utf-8")
        elif isinstance(raw, (bytes, bytearray)):
            data = bytes(raw)
        else:
            _deny("fs.write content must be a string or bytes")
        digest = sha256_tag(data)
        first_line = data.decode("utf-8", errors="replace").split("\n", 1)[0]
        preview = (
            first_line
            if len(first_line) <= _SUMMARY_LINE_LIMIT
            else first_line[: _SUMMARY_LINE_LIMIT - 1] + "…"
        )
        return digest, f"{len(data)} bytes; first line: {preview!r}"

    @staticmethod
    def _render_display(descriptor: EffectDescriptor, summary: str) -> str:
        args = descriptor.normalized_sensitive_args
        lines = [
            "Confirm effect:",
            f"  capability: {descriptor.capability}",
            f"  path: {args.get('path', '<unknown>')}",
            f"  policy: {descriptor.policy_id}",
            f"  content: {args.get('content_sha256', '<unknown>')}",
            f"  summary: {summary}",
            f"  effect_id: {descriptor.effect_id}",
        ]
        if descriptor.subject_version is not None:
            lines.append(f"  subject_version: {descriptor.subject_version}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Permit lifecycle
    # ------------------------------------------------------------------

    def issue_permit(self, prepared: PreparedEffect) -> ApprovalPermit:
        """Create a fresh permit bound to the prepared effect's descriptor."""
        self._sequence += 1
        permit_id = f"permit-{self._sequence}"
        record = _PermitRecord(
            permit_id=permit_id,
            effect_id=prepared.descriptor.effect_id,
            policy_id=prepared.descriptor.policy_id,
            profile_id=prepared.profile.profile_id,
        )
        self._permits[permit_id] = record
        if self._trace is not None:
            self._trace.effect_confirmation(
                policy_id=record.policy_id,
                outcome="approved",
                schema=EFFECT_SCHEMA_ID,
                canonicalizer_version=CANONICALIZER_EW1,
                permit_id=record.permit_id,
                effect_id=record.effect_id,
                stage_id=prepared.descriptor.stage_id,
                capability=prepared.descriptor.capability,
            )
        return ApprovalPermit(permit_id=permit_id, effect_id=record.effect_id)

    def confirmation_denied(self, prepared: PreparedEffect, *, reason: str) -> None:
        """Record that the user did not approve a prepared effect.

        Spec §8.7 requires the *confirmation decision* to be traceable, so a
        declined confirmation must appear in the ledger instead of leaving a
        prepared descriptor with no following decision. ``reason`` is one of
        :data:`~nemoir_runtime.contract_trace.CONFIRMATION_DENIAL_REASONS`.
        """
        if self._trace is None:
            return
        self._trace.effect_confirmation(
            policy_id=prepared.descriptor.policy_id,
            outcome="denied",
            schema=EFFECT_SCHEMA_ID,
            canonicalizer_version=CANONICALIZER_EW1,
            stage_id=prepared.descriptor.stage_id,
            capability=prepared.descriptor.capability,
            reason=reason,
        )

    def deny_missing_profile(self, *, stage_id: str, capability: str, policy_id: str) -> NoReturn:
        """Deny a confirmation policy whose capability has no catalog profile.

        Under ``version_bound_subjects/v1`` every confirmation governed by an
        effect profile is descriptor-bound (spec §8.5), so a capability with no
        catalog effect profile has no canonical descriptor to display or
        dispatch. A compiled artifact is rejected statically as ``NIR-EC018``;
        this denial covers a host that configures an effect contract directly,
        where boolean confirmation would otherwise be a silent fail-open.
        """
        self._trace_descriptor(
            stage_id=stage_id,
            capability=capability,
            policy_id=policy_id,
            outcome="denied",
            diagnostic=DIAGNOSTIC_NO_EFFECT_PROFILE,
        )
        _deny(
            f"capability '{capability}' has no catalog effect profile, so its "
            "confirmation cannot be descriptor-bound (spec §8.5)",
            policy_id=policy_id,
            diagnostic=DIAGNOSTIC_NO_EFFECT_PROFILE,
        )

    def consume(self, permit: ApprovalPermit | None, prepared: PreparedEffect) -> None:
        """Bind ``permit`` to the descriptor being dispatched, then consume it.

        The check-and-consume is synchronous, so no await can interleave
        between validation and the dispatch that follows it. The mediation
        decision — consumed or denied — is recorded on the optional trace
        sink; ``consumed`` does not claim the handler itself succeeded.
        """
        try:
            self._consume(permit, prepared)
        except ContractDeniedError as exc:
            self._trace_dispatch(
                policy_id=prepared.descriptor.policy_id,
                outcome="denied",
                permit_id=permit.permit_id if permit is not None else None,
                effect_id=prepared.descriptor.effect_id,
                expected_effect_id=exc.expected_effect_id,
                observed_effect_id=_digest_or_none(exc.observed),
                diagnostic=exc.diagnostic,
            )
            raise
        self._trace_dispatch(
            policy_id=prepared.descriptor.policy_id,
            outcome="consumed",
            permit_id=permit.permit_id if permit is not None else None,
            effect_id=prepared.descriptor.effect_id,
        )

    def _consume(self, permit: ApprovalPermit | None, prepared: PreparedEffect) -> None:
        """Apply the permit checks and mark the permit consumed."""
        if permit is None:
            _deny("dispatch has no approval permit")
        record = self._permits.get(permit.permit_id)
        if record is None:
            _deny(
                f"approval permit '{permit.permit_id}' was not issued by this mediator",
                permit_id=permit.permit_id,
            )
        if record.consumed or permit.consumed:
            _deny(
                f"approval permit '{permit.permit_id}' was already consumed",
                permit_id=permit.permit_id,
            )
        expected = prepared.descriptor.effect_id
        if permit.effect_id != expected or record.effect_id != expected:
            _deny(
                "confirmed effect descriptor does not match the dispatched effect descriptor",
                policy_id=prepared.descriptor.policy_id,
                permit_id=permit.permit_id,
                expected_effect_id=record.effect_id,
                observed=expected,
            )
        if record.policy_id != prepared.descriptor.policy_id:
            _deny(
                f"approval permit '{permit.permit_id}' was issued for another policy",
                policy_id=prepared.descriptor.policy_id,
                permit_id=permit.permit_id,
                expected_effect_id=record.effect_id,
                observed=expected,
            )
        if record.profile_id != prepared.profile.profile_id:
            _deny(
                f"approval permit '{permit.permit_id}' was issued for another effect profile",
                policy_id=prepared.descriptor.policy_id,
                permit_id=permit.permit_id,
                expected_effect_id=record.effect_id,
                observed=expected,
            )
        record.consumed = True
        permit.consumed = True

    def dispatch_args(self, prepared: PreparedEffect, args: Mapping[str, Any]) -> dict[str, Any]:
        """Return mediated arguments in canonical dispatch form.

        ``ew1`` treats absolute-under-root and root-relative spellings of the
        same workspace path as one effect (spec §8.5), so the ``EffectId``
        alone cannot distinguish them. The canonical dispatch form passes the
        absolute path under the trusted workspace root, so a last-moment
        respelling cannot redirect the handler at a different file (for
        example one resolved against a ``cwd`` input) while keeping the
        confirmed descriptor.
        """
        resolved = dict(args)
        normalized = prepared.descriptor.normalized_sensitive_args
        path = normalized.get("path")
        if path is not None:
            resolved["path"] = self._workspace_root / path
        return resolved

    # ------------------------------------------------------------------
    # Trace recording
    # ------------------------------------------------------------------

    def _trace_descriptor(
        self,
        *,
        stage_id: str,
        capability: str,
        policy_id: str,
        outcome: str,
        schema: str = EFFECT_SCHEMA_ID,
        canonicalizer_version: str = CANONICALIZER_EW1,
        effect_id: str | None = None,
        path: str | None = None,
        content_sha256: str | None = None,
        diagnostic: str | None = None,
    ) -> None:
        if self._trace is None:
            return
        self._trace.effect_descriptor(
            stage_id=stage_id,
            capability=capability,
            policy_id=policy_id,
            outcome=outcome,
            schema=schema,
            canonicalizer_version=canonicalizer_version,
            effect_id=effect_id,
            path=path,
            content_sha256=content_sha256,
            diagnostic=diagnostic,
        )

    def _trace_dispatch(
        self,
        *,
        policy_id: str,
        outcome: str,
        permit_id: str | None = None,
        effect_id: str | None = None,
        expected_effect_id: str | None = None,
        observed_effect_id: str | None = None,
        diagnostic: str | None = None,
    ) -> None:
        if self._trace is None:
            return
        self._trace.effect_dispatch(
            policy_id=policy_id,
            outcome=outcome,
            schema=EFFECT_SCHEMA_ID,
            canonicalizer_version=CANONICALIZER_EW1,
            permit_id=permit_id,
            effect_id=effect_id,
            expected_effect_id=expected_effect_id,
            observed_effect_id=observed_effect_id,
            diagnostic=diagnostic,
        )


@dataclass(frozen=True)
class EffectContract:
    """Host configuration enabling descriptor-bound confirmation (spec §8.5).

    W1 stand-in for the compiled ``Policy.confirmation`` metadata: the frozen
    lowering synthesizes that field, but generated Python manifests do not
    carry it yet (W2 handoff item 3). Enabling this contract switches every
    ``before ... requires user.confirm`` policy whose trigger capability has a
    catalog effect profile to descriptor-bound confirmation; omitting it keeps
    the released boolean confirmation semantics unchanged. The W2 flip must
    make this mandatory for contract-bearing manifests: require the compiled
    ``Policy.confirmation`` binding and verify ``ir_sha256`` against the
    manifest's artifact hash before descriptor binding is enabled, so the
    binding cannot remain a host-optional upgrade.
    """

    ir_sha256: str
    workspace_root: Path
    # ``WorkflowRuntime`` generates the run id itself, so a fixed sink cannot
    # be bound here: a caller that wants the run's contract decisions recorded
    # supplies a factory and receives the ledger the run was enforced under.
    # Threading this through *generated* workflows is still W2 handoff item 3.
    trace_factory: Callable[[str], ContractEventSink | None] | None = None

    def mediator_for(
        self, run_id: str, *, trace: ContractEventSink | None = None
    ) -> EffectMediator:
        """Create the run-scoped mediator for one workflow run."""
        if trace is None and self.trace_factory is not None:
            trace = self.trace_factory(run_id)
        return EffectMediator(
            run_id=run_id,
            ir_sha256=self.ir_sha256,
            workspace_root=self.workspace_root,
            trace=trace,
        )


__all__ = [
    "CANONICALIZER_EW1",
    "CONFIRMATION_BINDING_EXACT_DESCRIPTOR",
    "DIAGNOSTIC_EFFECT_DENIED",
    "DIAGNOSTIC_NO_EFFECT_PROFILE",
    "EFFECT_SCHEMA_ID",
    "ApprovalPermit",
    "EffectContract",
    "EffectDescriptor",
    "EffectMediator",
    "PreparedEffect",
]


def _digest_or_none(value: str | None) -> str | None:
    """Keep a compared effect id only when it is a well-formed digest."""
    return value if is_sha256_digest(value) else None
