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
  metadata. W2 P4 now emits that metadata into generated manifests as
  ``CONTRACT`` (``ContractPolicySpec.confirmation``); P5 wires the generated
  contract into mediation, and this host-restated object remains the W1
  compatibility path.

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
    FS_WRITE_EDIT_EXACT_DESCRIPTOR,
    FS_WRITE_EXACT_DESCRIPTOR,
    EffectProfile,
    effect_profiles_for_capability,
)
from nemoir_runtime.contract_trace import (
    ContractEventSink,
    decision_record_lost,
    is_sha256_digest,
    require_trace_identity,
    rollback_scope,
    trace_record_count,
)
from nemoir_runtime.errors import ContractDeniedError, WorkflowValidationError
from nemoir_runtime.subjects import Nm1Error, validate_path

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

EFFECT_SCHEMA_ID = "agent-workflow.effect/v1"
CANONICALIZER_EW1 = "ew1"
CONFIRMATION_BINDING_EXACT_DESCRIPTOR = "exact_descriptor"
CONFIRMATION_BINDING_BOOLEAN = "boolean"
DIAGNOSTIC_EFFECT_DENIED = "NIR-EC015"
DIAGNOSTIC_NO_EFFECT_PROFILE = "NIR-EC018"

_SUMMARY_LINE_LIMIT = 60

# How ``ew1`` canonicalizes each protected parameter of a catalog operation.
# ``path`` normalizes a root-relative workspace path, ``digest`` represents the
# value by its ``sha256:`` digest under ``<param>_sha256``, and ``bool``
# canonicalizes a JSON boolean. A profile without an entry here has no W1
# canonicalizer and is denied.
_EW1_PARAM_KINDS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        FS_WRITE_EXACT_DESCRIPTOR.profile_id: {
            "path": "path",
            "content": "digest",
        },
        FS_WRITE_EDIT_EXACT_DESCRIPTOR.profile_id: {
            "path": "path",
            "content": "digest",
            "new_content": "digest",
            "replace_all": "bool",
        },
    }
)


@dataclass(frozen=True)
class EffectDescriptor:
    """The canonical effect descriptor hashed into an ``EffectId`` (spec §8.5).

    ``profile_id`` names the resolved catalog operation, so a confirmation for
    one mediated operation can never authorize another. ``normalized_sensitive_args``
    holds exactly that operation's protected parameters in canonical form; for
    the whole-file ``fs.write`` operation that is
    ``{"path": <ew1 workspace path>, "content_sha256": <digest>}``.
    ``subject_version`` is present only when the effect consumes a snapshot;
    ordinary mutation effects omit it.
    """

    schema: str
    ir_sha256: str
    run_id: str
    stage_id: str
    capability: str
    profile_id: str
    normalized_sensitive_args: Mapping[str, Any]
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
            "profile_id": self.profile_id,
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
        profiles: Sequence[EffectProfile] | None = None,
        confirmations: Mapping[str, ConfirmationSpec] | None = None,
        on_denial: Callable[[ContractDeniedError], None] | None = None,
        on_lost_decision: Callable[[], None] | None = None,
    ) -> None:
        if not run_id:
            msg = "run_id must be non-empty"
            raise ValueError(msg)
        if not is_sha256_digest(ir_sha256):
            msg = f"ir_sha256 must be 'sha256:' plus 64 lowercase hex digits, got {ir_sha256!r}"
            raise ValueError(msg)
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
        # A generated artifact carries the closed set of operations the
        # compiler snapshotted for its confirmation-reached capabilities
        # (spec §8.4); resolution must never fall back to the wider released
        # catalog for such an artifact. ``None`` keeps the released global
        # catalog for the W1 host-configured compatibility path.
        self._profiles_by_capability = (
            None if profiles is None else _index_artifact_profiles(profiles)
        )
        self._confirmations = None if confirmations is None else dict(confirmations)
        self._permits: dict[str, _PermitRecord] = {}
        self._sequence = 0
        # The owning ``ContractEnforcement`` installs this callback so every
        # denial this mediator raises is recorded on the run-owned origin
        # registry the run loop consults for a terminal record. Noting happens
        # inside ``_deny`` at the raise site, so neither a handler nor a
        # trace sink raising the same public type passes through here
        # (review rounds 8-9).
        self._on_denial = on_denial
        # The run installs this callback so a decision whose trace write is
        # suppressed (a denial kept authoritative over a failed record write)
        # marks the archive incomplete when the record did not land; the run
        # then refuses finalization instead of writing an archive missing an
        # enforced denial (W2 P7 review round 17).
        self._on_lost_decision = on_lost_decision

    def _mark_lost_decision(self) -> None:
        """Mark the run's archive incomplete after a suppressed lost write."""
        if self._on_lost_decision is not None:
            self._on_lost_decision()

    def _denial(
        self,
        message: str,
        *,
        policy_id: str | None = None,
        permit_id: str | None = None,
        expected_effect_id: str | None = None,
        observed: str | None = None,
        diagnostic: str = DIAGNOSTIC_EFFECT_DENIED,
    ) -> ContractDeniedError:
        """Construct and note a denial this mediator itself is raising.

        Noting happens at the raise site, not around a call boundary that may
        invoke a user-supplied trace sink: a sink exception of the same public
        type is not runtime-owned and is never certified (review round 9).
        """
        denial = ContractDeniedError(
            diagnostic,
            message,
            binding=CONFIRMATION_BINDING_EXACT_DESCRIPTOR,
            policy_id=policy_id,
            permit_id=permit_id,
            expected_effect_id=expected_effect_id,
            observed=observed,
        )
        if self._on_denial is not None:
            self._on_denial(denial)
        return denial

    def _deny(
        self,
        message: str,
        *,
        policy_id: str | None = None,
        permit_id: str | None = None,
        expected_effect_id: str | None = None,
        observed: str | None = None,
        diagnostic: str = DIAGNOSTIC_EFFECT_DENIED,
    ) -> NoReturn:
        """Construct, note, and raise a denial this mediator itself raised."""
        raise self._denial(
            message,
            policy_id=policy_id,
            permit_id=permit_id,
            expected_effect_id=expected_effect_id,
            observed=observed,
            diagnostic=diagnostic,
        )

    def capability_has_profile(self, capability: str) -> bool:
        """Whether this mediator's catalog covers ``capability``.

        For a generated artifact this answers from the emitted
        ``effect_profiles`` set, not the released global catalog, so a host
        cannot descriptor-bind a capability the compiler did not snapshot.
        """
        return bool(self._profiles_for_capability(capability))

    def _profiles_for_capability(self, capability: str) -> tuple[EffectProfile, ...]:
        if self._profiles_by_capability is None:
            return effect_profiles_for_capability(capability)
        return self._profiles_by_capability.get(capability, ())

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
        tool_id: str | None,
        tool_params: Sequence[str] | None,
        tool_defaults: Mapping[str, Any] | None = None,
        profile: EffectProfile | None = None,
    ) -> PreparedEffect:
        """Canonicalize a concrete mediated call into a prepared effect.

        Raises :class:`ContractDeniedError` with ``NIR-EC015`` on any
        canonicalization failure, before any confirmation is requested. The
        outcome — prepared or denied — is recorded on the optional trace sink.

        ``tool_id`` and ``tool_params`` are the dispatching tool's canonical
        identity and its complete declared parameter set. They select the one
        catalog operation this call resolves to and let the mediator refuse a
        dispatch whose parameters the profile does not bind. ``tool_defaults``
        are the dispatching tool's declared parameter defaults: a protected
        parameter the concrete call omits is filled from this mapping, so the
        descriptor binds the effective value the handler will apply instead of
        denying a valid defaulted call (spec §8.5). An explicitly supplied
        value, including ``None``, is never overridden.
        """
        try:
            prepared = self._prepare(
                stage_id=stage_id,
                capability=capability,
                args=args,
                policy_id=policy_id,
                tool_id=tool_id,
                tool_params=tool_params,
                tool_defaults=tool_defaults,
                profile=profile,
            )
        except ContractDeniedError as exc:
            # A trace-sink failure while recording the denied descriptor must
            # not replace the denial the mediator enforced (review round 12);
            # the lost write becomes a note on the denial. When the archive
            # ledger did not receive the record, the denial is still
            # authoritative but the archive can no longer prove the decision
            # set, so finalization is refused (review round 17).
            before = trace_record_count(self._trace)
            try:
                self._trace_descriptor(
                    stage_id=stage_id,
                    capability=capability,
                    policy_id=policy_id,
                    outcome="denied",
                    diagnostic=exc.diagnostic,
                )
            except Exception as trace_exc:
                if decision_record_lost(self._trace, before):
                    self._mark_lost_decision()
                exc.add_note(f"contract trace descriptor write failed: {trace_exc!r}")
            raise
        descriptor = prepared.descriptor
        # The prepared decision is recorded before the descriptor is returned,
        # inside a rollback scope: a failed write — including the host half of
        # a composite sink — must not leave a prepared decision in the archive
        # for a descriptor the caller never received (review round 20).
        with rollback_scope(self._trace):
            self._trace_descriptor(
                stage_id=descriptor.stage_id,
                capability=descriptor.capability,
                policy_id=descriptor.policy_id,
                outcome="prepared",
                schema=descriptor.schema,
                canonicalizer_version=prepared.profile.canonicalizer_version,
                effect_id=descriptor.effect_id,
                profile_id=descriptor.profile_id,
                normalized_args=dict(descriptor.normalized_sensitive_args),
                # Both W1 operations cover ``path`` and ``content``; use ``get`` so a
                # future catalog operation without them records a partial descriptor
                # instead of raising from the trace path.
                path=_text_or_none(descriptor.normalized_sensitive_args.get("path")),
                content_sha256=_text_or_none(
                    descriptor.normalized_sensitive_args.get("content_sha256")
                ),
            )
        return prepared

    def _prepare(
        self,
        *,
        stage_id: str,
        capability: str,
        args: Mapping[str, Any],
        policy_id: str,
        tool_id: str | None,
        tool_params: Sequence[str] | None,
        tool_defaults: Mapping[str, Any] | None = None,
        profile: EffectProfile | None = None,
    ) -> PreparedEffect:
        """Resolve the catalog operation, then build the descriptor."""
        resolved = (
            profile
            if profile is not None
            else self._resolve_operation(
                capability=capability,
                tool_id=tool_id,
                tool_params=tool_params,
            )
        )
        if resolved.capability != capability:
            self._deny(
                f"effect profile '{resolved.profile_id}' covers capability "
                f"'{resolved.capability}', not '{capability}'"
            )
        self._require_confirmation_covers(policy_id, resolved)
        if profile is not None:
            self._require_operation_match(resolved, tool_id=tool_id, tool_params=tool_params)
        if resolved.canonicalizer_version != CANONICALIZER_EW1:
            self._deny(
                f"effect profile '{resolved.profile_id}' requires "
                f"canonicalizer '{resolved.canonicalizer_version}', not '{CANONICALIZER_EW1}'"
            )
        kinds = _EW1_PARAM_KINDS.get(resolved.profile_id)
        if kinds is None:
            self._deny(f"effect profile '{resolved.profile_id}' has no W1 canonicalizer")
        effective = self._apply_tool_defaults(args, resolved.protected_params, tool_defaults)
        missing = sorted(
            param for param in resolved.protected_params if effective.get(param) is None
        )
        if missing:
            self._deny(
                f"'{capability}' call is missing protected parameter(s): {', '.join(missing)}"
            )
        # ``_require_operation_match`` proves the operation covers the tool's
        # declared parameters; this proves the concrete call supplies nothing
        # else. An unbound parameter would otherwise be forwarded to the
        # handler after confirmation bought only the covered arguments
        # (spec §8.5).
        unexpected = sorted(set(effective) - set(resolved.protected_params))
        if unexpected:
            self._deny(
                f"'{capability}' call passes parameter(s) that operation "
                f"'{resolved.profile_id}' does not bind: {', '.join(unexpected)}"
            )

        normalized, summary = self._canonicalize(kinds, effective)
        descriptor = EffectDescriptor(
            schema=EFFECT_SCHEMA_ID,
            ir_sha256=self._ir_sha256,
            run_id=self._run_id,
            stage_id=stage_id,
            capability=capability,
            profile_id=resolved.profile_id,
            normalized_sensitive_args=MappingProxyType(normalized),
            policy_id=policy_id,
        )
        return PreparedEffect(
            descriptor=descriptor,
            profile=resolved,
            display=self._render_display(descriptor, summary),
        )

    @staticmethod
    def _apply_tool_defaults(
        args: Mapping[str, Any],
        protected: Sequence[str],
        defaults: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Fill omitted protected parameters with the dispatch tool's defaults.

        A handler default is the value the tool will actually apply, so an
        omitted parameter with a default is not a different effect. Only
        parameters absent from the concrete call are filled; an explicitly
        supplied value, including ``None``, is never overridden and remains
        subject to the missing-value denial.
        """
        effective = dict(args)
        if defaults is None:
            return effective
        for param in protected:
            if param not in effective and param in defaults:
                effective[param] = defaults[param]
        return effective

    def _resolve_operation(
        self,
        *,
        capability: str,
        tool_id: str | None,
        tool_params: Sequence[str] | None,
    ) -> EffectProfile:
        """Select the one catalog operation a mediated call resolves to.

        A capability may have several operations, so identity is taken from the
        dispatching tool and the operation is confirmed to bind that tool's
        complete parameter set. A call that matches nothing, or matches more
        than one operation, is denied instead of being confirmed against a
        partial descriptor (spec §8.5). When the mediator was built from a
        generated artifact, the resolved operation must also be one the
        compiler bound to this policy (``ConfirmationSpec.profile_ids``), so a
        confirmation can never authorize an operation outside its closed set.
        """
        catalog = self._profiles_for_capability(capability)
        if not catalog:
            self._deny(f"capability '{capability}' has no catalog effect profile")
        if tool_id is None:
            self._deny(
                f"capability '{capability}' cannot be descriptor-bound without the "
                "dispatching tool identity"
            )
        candidates = [item for item in catalog if item.tool_id == tool_id]
        if not candidates:
            self._deny(
                f"tool '{tool_id}' has no catalog effect operation for capability "
                f"'{capability}', so its dispatch cannot be descriptor-bound"
            )
        if len(candidates) > 1:  # pragma: no cover - catalog invariant
            self._deny(
                f"tool '{tool_id}' matches more than one catalog effect operation for "
                f"capability '{capability}'"
            )
        resolved = candidates[0]
        self._require_operation_match(resolved, tool_id=tool_id, tool_params=tool_params)
        return resolved

    def _require_confirmation_covers(self, policy_id: str, resolved: EffectProfile) -> None:
        """Fail closed when a policy's compiled confirmation omits the operation.

        ``ConfirmationSpec.profile_ids`` is the closed set of operations the
        policy may dispatch under (spec §8.5). The generated runtime builds the
        mediator with this metadata, so a resolved operation outside the set is
        a binding violation rather than an ordinary catalog miss. A policy the
        artifact bound to ``exact_descriptor`` must carry a non-empty set.
        """
        if self._confirmations is None:
            return
        confirmation = self._confirmations.get(policy_id)
        if confirmation is None:
            self._deny(
                f"policy '{policy_id}' has no compiler-synthesized confirmation binding",
                policy_id=policy_id,
            )
        if resolved.profile_id not in confirmation.profile_ids:
            self._deny(
                f"operation '{resolved.profile_id}' is not in the confirmed closed set for "
                f"policy '{policy_id}'",
                policy_id=policy_id,
            )

    def _require_operation_match(
        self, resolved: EffectProfile, *, tool_id: str | None, tool_params: Sequence[str] | None
    ) -> None:
        """Fail closed unless the dispatch is exactly the resolved operation."""
        if tool_id is not None and resolved.tool_id != tool_id:
            self._deny(
                f"effect profile '{resolved.profile_id}' dispatches tool "
                f"'{resolved.tool_id}', not '{tool_id}'"
            )
        if tool_params is None:
            self._deny(
                f"operation '{resolved.profile_id}' cannot be descriptor-bound without "
                "the dispatching tool's declared parameter set"
            )
        declared = set(tool_params)
        protected = set(resolved.protected_params)
        uncovered = sorted(declared - protected)
        if uncovered:
            self._deny(
                f"tool '{resolved.tool_id}' declares parameter(s) that operation "
                f"'{resolved.profile_id}' does not bind: {', '.join(uncovered)}"
            )
        unbound = sorted(protected - declared)
        if unbound:
            self._deny(
                f"tool '{resolved.tool_id}' does not declare protected parameter(s) of "
                f"operation '{resolved.profile_id}': {', '.join(unbound)}"
            )

    def _canonicalize(
        self, kinds: Mapping[str, str], args: Mapping[str, Any]
    ) -> tuple[dict[str, Any], str]:
        """Apply the frozen ``ew1`` rules to every protected parameter."""
        normalized: dict[str, Any] = {}
        summaries: list[str] = []
        for name, kind in kinds.items():
            if kind == "path":
                normalized[name] = self._normalize_path(args.get(name))
            elif kind == "digest":
                digest, summary = self._content_digest(name, args.get(name))
                normalized[f"{name}_sha256"] = digest
                summaries.append(summary)
            else:
                value = args.get(name)
                if not isinstance(value, bool):
                    self._deny(f"fs.write parameter '{name}' must be a boolean")
                normalized[name] = value
        return normalized, "; ".join(summaries)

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
            self._deny("fs.write path must be a string or Path")
        if absolute:
            try:
                text = Path(text).relative_to(self._workspace_root).as_posix()
            except ValueError:
                self._deny("fs.write path is not inside the trusted workspace root")
        try:
            validate_path(text)
        except Nm1Error as exc:
            self._deny(f"fs.write path is not a canonical ew1 workspace path: {exc.message}")
        return text

    def _content_digest(self, name: str, raw: object) -> tuple[str, str]:
        if isinstance(raw, str):
            data = raw.encode("utf-8")
        elif isinstance(raw, (bytes, bytearray)):
            data = bytes(raw)
        else:
            self._deny("fs.write content must be a string or bytes")
        digest = sha256_tag(data)
        first_line = data.decode("utf-8", errors="replace").split("\n", 1)[0]
        preview = (
            first_line
            if len(first_line) <= _SUMMARY_LINE_LIMIT
            else first_line[: _SUMMARY_LINE_LIMIT - 1] + "…"
        )
        return digest, f"{name}: {len(data)} bytes; first line: {preview!r}"

    @staticmethod
    def _render_display(descriptor: EffectDescriptor, summary: str) -> str:
        args = descriptor.normalized_sensitive_args
        lines = [
            "Confirm effect:",
            f"  capability: {descriptor.capability}",
            f"  operation: {descriptor.profile_id}",
            f"  policy: {descriptor.policy_id}",
        ]
        for name in sorted(args):
            value = args[name]
            lines.append(
                f"  {name}: {value if not isinstance(value, bool) else str(value).lower()}"
            )
        lines.append(f"  summary: {summary}")
        lines.append(f"  effect_id: {descriptor.effect_id}")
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
        if self._trace is not None:
            # Record the approval before the permit is registered, inside a
            # rollback scope: a failed write — including the host half of a
            # composite sink — must not leave a certified approval in the
            # archive for a permit the caller never received, nor an orphan
            # permit in the store (review round 16).
            with rollback_scope(self._trace):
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
        self._permits[permit_id] = record
        return ApprovalPermit(permit_id=permit_id, effect_id=record.effect_id)

    def confirmation_denied(
        self,
        prepared: PreparedEffect,
        *,
        reason: str,
        note_on: BaseException | None = None,
    ) -> None:
        """Record that the user did not approve a prepared effect.

        Spec §8.7 requires the *confirmation decision* to be traceable, so a
        declined confirmation must appear in the ledger instead of leaving a
        prepared descriptor with no following decision. ``reason`` is one of
        :data:`~nemoir_runtime.contract_trace.CONFIRMATION_DENIAL_REASONS`.

        ``note_on`` marks an already-authoritative policy denial: a trace-sink
        failure then becomes a note on it instead of replacing it, and a
        record the archive ledger did not receive marks the archive incomplete
        so finalization refuses rather than writing an archive that omits the
        confirmation decision (W2 P7 review round 18).
        """
        if self._trace is None:
            return
        before = trace_record_count(self._trace)
        try:
            self._trace.effect_confirmation(
                policy_id=prepared.descriptor.policy_id,
                outcome="denied",
                schema=EFFECT_SCHEMA_ID,
                canonicalizer_version=CANONICALIZER_EW1,
                stage_id=prepared.descriptor.stage_id,
                capability=prepared.descriptor.capability,
                reason=reason,
            )
        except Exception as trace_exc:
            if decision_record_lost(self._trace, before):
                self._mark_lost_decision()
            if note_on is None:
                raise
            note_on.add_note(f"contract trace confirmation write failed: {trace_exc!r}")

    def deny_missing_profile(self, *, stage_id: str, capability: str, policy_id: str) -> NoReturn:
        """Deny a confirmation policy whose capability has no catalog profile.

        Under ``version_bound_subjects/v1`` every confirmation governed by an
        effect profile is descriptor-bound (spec §8.5), so a capability with no
        catalog effect profile has no canonical descriptor to display or
        dispatch. A compiled artifact is rejected statically as ``NIR-EC018``;
        this denial covers a host that configures an effect contract directly,
        where boolean confirmation would otherwise be a silent fail-open.
        """
        denial = self._denial(
            f"capability '{capability}' has no catalog effect profile, so its "
            "confirmation cannot be descriptor-bound (spec §8.5)",
            policy_id=policy_id,
            diagnostic=DIAGNOSTIC_NO_EFFECT_PROFILE,
        )
        # The denial is constructed before the trace write so a sink failure
        # cannot replace it (review round 12); a write the archive ledger did
        # not receive still refuses finalization (review round 17).
        before = trace_record_count(self._trace)
        try:
            self._trace_descriptor(
                stage_id=stage_id,
                capability=capability,
                policy_id=policy_id,
                outcome="denied",
                diagnostic=DIAGNOSTIC_NO_EFFECT_PROFILE,
            )
        except Exception as trace_exc:
            if decision_record_lost(self._trace, before):
                self._mark_lost_decision()
            denial.add_note(f"contract trace descriptor write failed: {trace_exc!r}")
        raise denial

    def consume(self, permit: ApprovalPermit | None, prepared: PreparedEffect) -> None:
        """Bind ``permit`` to the descriptor being dispatched, then consume it.

        The check-and-consume is synchronous, so no await can interleave
        between validation and the dispatch that follows it. The mediation
        decision — consumed or denied — is recorded on the optional trace
        sink; ``consumed`` does not claim the handler itself succeeded.

        The consumed decision is recorded before the permit state moves,
        inside a rollback scope: a failed write — including the host half of
        a composite sink — rolls the provisional archive record back and
        leaves the permit unconsumed, so a consumed permit can never lack its
        ``effect_dispatch`` decision and no ``effect_result`` can be recorded
        for a permit without one (review round 16).
        """
        try:
            checked_permit, record = self._check_consume(permit, prepared)
        except ContractDeniedError as exc:
            # A trace-sink failure while recording the denied dispatch must not
            # replace the denial (review round 12); a record the archive
            # ledger did not receive still refuses finalization (review round
            # 17).
            before = trace_record_count(self._trace)
            try:
                self._trace_dispatch(
                    policy_id=prepared.descriptor.policy_id,
                    outcome="denied",
                    permit_id=permit.permit_id if permit is not None else None,
                    effect_id=prepared.descriptor.effect_id,
                    expected_effect_id=exc.expected_effect_id,
                    observed_effect_id=_digest_or_none(exc.observed),
                    diagnostic=exc.diagnostic,
                )
            except Exception as trace_exc:
                if decision_record_lost(self._trace, before):
                    self._mark_lost_decision()
                exc.add_note(f"contract trace dispatch write failed: {trace_exc!r}")
            raise
        with rollback_scope(self._trace):
            self._trace_dispatch(
                policy_id=prepared.descriptor.policy_id,
                outcome="consumed",
                permit_id=checked_permit.permit_id,
                effect_id=prepared.descriptor.effect_id,
            )
            record.consumed = True
            checked_permit.consumed = True

    def _check_consume(
        self, permit: ApprovalPermit | None, prepared: PreparedEffect
    ) -> tuple[ApprovalPermit, _PermitRecord]:
        """Apply the permit checks and return the permit and record to consume."""
        if permit is None:
            self._deny("dispatch has no approval permit")
        record = self._permits.get(permit.permit_id)
        if record is None:
            self._deny(
                f"approval permit '{permit.permit_id}' was not issued by this mediator",
                permit_id=permit.permit_id,
            )
        if record.consumed or permit.consumed:
            self._deny(
                f"approval permit '{permit.permit_id}' was already consumed",
                permit_id=permit.permit_id,
            )
        expected = prepared.descriptor.effect_id
        if permit.effect_id != expected or record.effect_id != expected:
            self._deny(
                "confirmed effect descriptor does not match the dispatched effect descriptor",
                policy_id=prepared.descriptor.policy_id,
                permit_id=permit.permit_id,
                expected_effect_id=record.effect_id,
                observed=expected,
            )
        if record.policy_id != prepared.descriptor.policy_id:
            self._deny(
                f"approval permit '{permit.permit_id}' was issued for another policy",
                policy_id=prepared.descriptor.policy_id,
                permit_id=permit.permit_id,
                expected_effect_id=record.effect_id,
                observed=expected,
            )
        if record.profile_id != prepared.profile.profile_id:
            self._deny(
                f"approval permit '{permit.permit_id}' was issued for another effect profile",
                policy_id=prepared.descriptor.policy_id,
                permit_id=permit.permit_id,
                expected_effect_id=record.effect_id,
                observed=expected,
            )
        return permit, record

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

    @property
    def contract_record_count(self) -> int | None:
        """The archive ledger's record count, or ``None`` when the sink has none.

        The runtime checks this around an outcome write to distinguish an
        archive-half failure (the record is missing and finalization must be
        refused) from a host-half failure (the archive already holds the
        record). ``None`` means the sink owns no archive ledger.
        """
        return trace_record_count(self._trace)

    def record_dispatch_result(
        self,
        *,
        stage_id: str,
        policy_id: str,
        effect_id: str,
        permit_id: str,
        outcome: str,
        error: str | None = None,
    ) -> None:
        """Record the external outcome of a consumed permit's dispatch.

        :meth:`consume` records the mediation decision (``consumed`` or
        ``denied``); this records what the handler then did, as a separate
        record, so an archive cannot read ``consumed`` as handler success
        (spec §8.7). ``error`` is a stable error category, never a message.
        """
        if self._trace is None:
            return
        self._trace.effect_result(
            stage_id=stage_id,
            policy_id=policy_id,
            effect_id=effect_id,
            outcome=outcome,
            permit_id=permit_id,
            error=error,
        )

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
        profile_id: str | None = None,
        normalized_args: Mapping[str, Any] | None = None,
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
            profile_id=profile_id,
            normalized_args=normalized_args,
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
class ConfirmationSpec:
    """Compiler-synthesized confirmation binding for an effect-profile policy.

    ``profile_ids`` is the closed set of catalog operations the mediated
    dispatch for this policy may resolve to (spec §8.5). The compiler
    synthesizes this from the policy's trigger capability and copies it into
    the generated manifest (``CONTRACT``); P5 constructs the mediator from
    that contract rather than from host configuration, so neither the binding
    nor the operation set is inferred by the host.
    """

    binding: str
    profile_ids: tuple[str, ...]


@dataclass(frozen=True)
class EffectContract:
    """Host configuration enabling descriptor-bound confirmation (spec §8.5).

    W1 stand-in for the compiled ``Policy.confirmation`` metadata. W2 P4 now
    emits that metadata into generated manifests as ``CONTRACT``
    (``ContractPolicySpec.confirmation``); P5 builds the mediator from the
    generated contract and trusted host configuration instead of this
    host-restated object. Enabling this contract directly still switches every
    ``before ... requires user.confirm`` policy whose trigger capability has a
    catalog effect profile to descriptor-bound confirmation; omitting it keeps
    the released boolean confirmation semantics unchanged.
    """

    ir_sha256: str
    workspace_root: Path
    # ``WorkflowRuntime`` generates the run id itself, so a fixed sink cannot
    # be bound here: a caller that wants the run's contract decisions recorded
    # supplies a factory and receives the ledger the run was enforced under.
    # P5 threads the generated ``CONTRACT`` through the runtime instead.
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
    "CONFIRMATION_BINDING_BOOLEAN",
    "CONFIRMATION_BINDING_EXACT_DESCRIPTOR",
    "DIAGNOSTIC_EFFECT_DENIED",
    "DIAGNOSTIC_NO_EFFECT_PROFILE",
    "EFFECT_SCHEMA_ID",
    "ApprovalPermit",
    "ConfirmationSpec",
    "EffectContract",
    "EffectDescriptor",
    "EffectMediator",
    "PreparedEffect",
]


def _digest_or_none(value: str | None) -> str | None:
    """Keep a compared effect id only when it is a well-formed digest."""
    return value if is_sha256_digest(value) else None


def _index_artifact_profiles(
    profiles: Sequence[EffectProfile],
) -> Mapping[str, tuple[EffectProfile, ...]]:
    """Index a generated artifact's closed operation set by capability.

    Duplicate profile ids are a malformed artifact rather than a host error, so
    the mediator refuses to build instead of silently keeping one of them
    (``NIR-EC018``, mirroring the compiler's duplicate-profile rule).
    """
    by_capability: dict[str, list[EffectProfile]] = {}
    seen: set[str] = set()
    for profile in profiles:
        if profile.profile_id in seen:
            msg = (
                f"NIR-EC018 duplicate effect profile id '{profile.profile_id}' "
                "in the generated contract"
            )
            raise WorkflowValidationError(msg)
        seen.add(profile.profile_id)
        by_capability.setdefault(profile.capability, []).append(profile)
    return MappingProxyType({name: tuple(items) for name, items in by_capability.items()})


def _text_or_none(value: object) -> str | None:
    """Render a normalized descriptor argument for the trace, if present."""
    return None if value is None else str(value)
