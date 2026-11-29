from __future__ import annotations

import asyncio
import collections.abc
import contextlib
import dataclasses
import inspect
import math
import os
import sys
import uuid

# `Iterable`/`Mapping` are imported at runtime, not only for type checking:
# public dataclasses such as ``ContractHostConfig`` and ``StageExecutionSpec``
# use them in annotations, so ``typing.get_type_hints`` must be able to
# resolve them for downstream hosts. ``Callable`` backs the public
# ``ContractTraceFactory`` alias, which the generated agent imports.
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import (
    Path,
    PosixPath,
    PurePath,
    PurePosixPath,
    PureWindowsPath,
    WindowsPath,
)
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, get_origin

from nemoir_runtime.canonical import parse_json_strict, sha256_tag, to_canonical_bytes
from nemoir_runtime.capabilities import (
    CAPABILITY_CATALOG,
    CapabilityParamType,
    EffectProfile,
    effect_profiles_for_capability,
    get_effect_profile,
)
from nemoir_runtime.commit import (
    DIAGNOSTIC_COMMIT_BODY_FAILURE,
    MEDIATOR_OPERATIONS,
    PUBLICATION_OPERATION,
    ClassCommitOutcome,
    CommitResult,
    EffectRecord,
    PublicationMediator,
)
from nemoir_runtime.confine import (
    BwrapSelection,
    CallModeRecord,
    ConfinementConfig,
    RunConfinement,
    StageConfinementPlan,
    bind_shell_call,
    declared_exposed_roots,
    require_bwrap_available,
)
from nemoir_runtime.contract_trace import (
    ContractEventSink,
    ContractTrace,
    ContractTraceError,
    decision_record_lost,
    discard_trace_records,
    is_sha256_digest,
    require_trace_identity,
    rollback_scope,
    trace_record_count,
    trace_record_is_admitted,
)

# Imported at runtime, not only for type checking: ``ContractPolicySpec``
# exposes ``confirmation: ConfirmationSpec`` as public API, so
# ``typing.get_type_hints`` must be able to resolve it, and ``ContractEnforcement``
# builds the generated artifact's mediator directly. ``effects`` does not
# import this module, so there is no cycle.
from nemoir_runtime.effects import (
    CONFIRMATION_BINDING_EXACT_DESCRIPTOR,
    ConfirmationSpec,
    EffectMediator,
)
from nemoir_runtime.errors import (
    ConfinementError,
    ContractDeniedError,
    DataUnavailableError,
    MaxStepsExceededError,
    MissingCapabilityError,
    NoTransitionMatchedError,
    PolicyDeniedError,
    PolicyEvaluationError,
    StageOutputValidationError,
    WorkflowValidationError,
)
from nemoir_runtime.events import WorkflowEvent, WorkflowEventEmitter, WorkflowEventSink
from nemoir_runtime.official_tools import run_check, run_shell
from nemoir_runtime.snapshots import (
    COMMIT_BINDING_LIVE_ADMISSION,
    COMMIT_BINDING_SNAPSHOT_HANDLE,
    CommitAdmission,
    LiveSubject,
    SnapshotHandle,
    SnapshotStore,
    VerifierEvidence,
    VerifierSession,
)
from nemoir_runtime.subjects import (
    CANONICALIZER_NM1,
    SUBJECT_SCHEMA_ID,
    Nm1Error,
    SubjectProvider,
    live_subject_digest,
    resolve_provider_root,
    validate_path,
    validate_provider,
)
from nemoir_runtime.tools import AdmittedSubject, Tool, ToolContext, ToolRegistry
from nemoir_runtime.trace import (
    NoOpTraceRecorder,
    TraceRecorder,
    resolve_recorder,
    stable_error,
    tool_error_taxonomy,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable

    from nemoir_runtime.effects import (
        ApprovalPermit,
        EffectContract,
        PreparedEffect,
    )

# The runtime asks the host for a run-scoped contract trace sink through this
# factory. The runtime supplies the run id, so a sink can bind every record it
# receives to the run it observed; the generated agent threads a host-provided
# factory into every ``WorkflowRuntime`` it constructs.
ContractTraceFactory = Callable[[str], ContractEventSink | None]
# ---------------------------------------------------------------------------
# Manifest dataclasses (mirror Rust IR shape)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InputSpec:
    name: str
    type: str


@dataclass(frozen=True)
class RefSpec:
    kind: Literal["input", "node_output", "bound"]
    name: str | None = None
    node: str | None = None
    field: str | None = None


@dataclass(frozen=True)
class ExprSpec:
    kind: Literal["not", "method_call", "ref", "literal", "and", "or", "compare", "binop"]
    expr: ExprSpec | None = None
    receiver: ExprSpec | None = None
    method: str | None = None
    args: tuple[ExprSpec, ...] = ()
    exprs: tuple[ExprSpec, ...] = ()
    ref: RefSpec | None = None
    type: str | None = None
    value: Any = None
    op: str | None = None
    left: ExprSpec | None = None
    right: ExprSpec | None = None


@dataclass(frozen=True)
class GuardSpec:
    kind: Literal["always", "has_value", "missing", "eq", "if"]
    ref: RefSpec | None = None
    left: ExprSpec | None = None
    right: ExprSpec | None = None
    cond: ExprSpec | None = None


@dataclass(frozen=True)
class ReadSpec:
    ref: RefSpec
    optional: bool


@dataclass(frozen=True)
class WriteSpec:
    name: str
    type: str
    optional: bool


@dataclass(frozen=True)
class TransitionSpec:
    to: str
    priority: int
    reason: str
    guard: GuardSpec


@dataclass(frozen=True)
class StageExecutionSpec:
    kind: Literal["model", "tool"] = "model"
    capability: str | None = None
    args: Mapping[str, ExprSpec] = field(default_factory=dict)  # type: ignore[reportUnknownVariableType]


@dataclass(frozen=True)
class StageSpec:
    id: str
    prompt: str
    reads: tuple[ReadSpec, ...]
    writes: tuple[WriteSpec, ...]
    requires: frozenset[str]
    transitions: tuple[TransitionSpec, ...]
    execution: StageExecutionSpec = field(default_factory=StageExecutionSpec)


@dataclass(frozen=True)
class TriggerSpec:
    capability: str
    bind: Mapping[str, str]


@dataclass(frozen=True)
class RequiredCapabilitySpec:
    capability: str
    args: Mapping[str, RefSpec]


@dataclass(frozen=True)
class PolicySpec:
    id: str
    kind: Literal["before", "deny"]
    trigger: TriggerSpec
    requires: tuple[RequiredCapabilitySpec, ...] = ()
    condition: ExprSpec | None = None


@dataclass(frozen=True)
class WorkflowManifest:
    workflow_id: str
    entry_stage_id: str
    exit_stage_ids: frozenset[str]
    inputs: tuple[InputSpec, ...]
    capabilities: frozenset[str]
    policies: tuple[PolicySpec, ...]
    stages: tuple[StageSpec, ...]


# ---------------------------------------------------------------------------
# Execution-contract manifest surface (spec §§1.2, 8)
# ---------------------------------------------------------------------------
#
# The contract surface is a separate generated object rather than extra fields
# on the released `WorkflowManifest`. The W1 manifest is serialized verbatim
# into trace vault records (`dataclasses.asdict`) whose frozen cross-language
# vectors are shared with the Web runtime; extending it would silently change
# those bytes. Keeping the contract separate also mirrors the specification's
# split between the base workflow IR and the version-bound extension.


@dataclass(frozen=True)
class PublishSnapshotSpec:
    """A deterministic `fs.publish_snapshot(path, subject)` execution (spec §8.3.1).

    The destination is an IR expression and the subject is a class id; the
    runtime-only opaque handle is never represented here.
    """

    path: ExprSpec
    subject: str


@dataclass(frozen=True)
class ContractStageSpec:
    """Per-stage execution-contract role fields (spec §1.2).

    Legacy stages have no entry in the contract's `stages` tuple; a stage that
    participates in the contract declares exactly the fields it uses. The
    `publish` execution is carried here rather than on `StageExecutionSpec` so
    the released manifest shape (and its frozen trace vectors) is unchanged.
    """

    stage_id: str
    invalidates: tuple[str, ...] = ()
    verifier_for: str | None = None
    commit_requires: tuple[str, ...] = ()
    commit_binding: Literal["snapshot_handle", "live_admission"] | None = None
    publish: PublishSnapshotSpec | None = None
    # Designated verdict of a ``@verifier`` stage: the declared ``bool``
    # output that must be literally ``True`` in the current evidence at every
    # admission of the class (revision Change A, ``NIR-EC027``). The compiler
    # always emits it for a verifier; a verifier spec without one is refused.
    verdict: str | None = None
    # Classes the stage asserts it does not change (`preserves:`), copied from
    # the hashed IR. In a version-bound artifact the run loop digests each
    # class's live subject immediately before and after the stage body and
    # stops the run with ``NIR-EC030`` if it changed (preserves check). In a
    # freshness-only artifact there is no subject to digest and the assertion
    # stays trusted.
    preserves: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContractPolicySpec:
    """Per-policy compiler-synthesized confirmation binding (spec §8.5)."""

    policy_id: str
    confirmation: ConfirmationSpec


@dataclass(frozen=True)
class ContractSpec:
    """The generated artifact's execution-contract surface (spec §§1.2, 8).

    Emitted into the package's `_manifest.py` as `CONTRACT` alongside the
    released `WORKFLOW_MANIFEST`, so the generated runtime builds every
    enforcement object from the artifact itself rather than from host-
    restated fields (P5). `ir_sha256` is the canonical digest of the emitted
    `workflow.json`; `required_features`, providers, profiles, stage roles,
    and confirmation metadata are empty for a legacy package.
    """

    ir_sha256: str
    required_features: tuple[str, ...] = ()
    subject_providers: tuple[SubjectProvider, ...] = ()
    effect_profiles: tuple[EffectProfile, ...] = ()
    stages: tuple[ContractStageSpec, ...] = ()
    confirmations: tuple[ContractPolicySpec, ...] = ()


# A stage that asserts ``preserves: c`` changed c's live subject during its
# body (version-bound artifacts; the preserves check, assumption A6).
DIAGNOSTIC_PRESERVES_VIOLATED = "NIR-EC030"

CONTRACT_FEATURE_FRESHNESS = "obligation_freshness/v1"
CONTRACT_FEATURE_VERSION_BOUND = "version_bound_subjects/v1"
# Revision semantics: capability-inferred invalidation and designated verdicts,
# materialized in the hashed IR (normal form). The runtime enforces designated
# verdicts for every committed class whether or not this feature is declared
# (fail closed); the feature exists so ``ir_sha256`` names the semantics and a
# runtime that predates it refuses the artifact with ``NIR-EC011``.
CONTRACT_FEATURE_VERDICTS = "obligation_verdicts/v1"
# The features this runtime enforces. ``required_features`` is the enforcement
# gate, so an unrecognized name must deny rather than run with less enforcement
# than the artifact declares.
RUNTIME_SUPPORTED_FEATURES = frozenset(
    {CONTRACT_FEATURE_FRESHNESS, CONTRACT_FEATURE_VERDICTS, CONTRACT_FEATURE_VERSION_BOUND}
)
# The provider kinds the Python target's ``nm1`` canonicalizer implements. The
# compiler's ``python_target_support()`` lists exactly ``source_tree``; the
# runtime re-checks a hand-built artifact's providers at construction because
# capture-time validation only runs when a verifier reaches its provider, and
# a run that exits before its verifier would never validate the shape.
RUNTIME_SUPPORTED_PROVIDER_KINDS = frozenset({"source_tree"})


def _contract_requires_effect_root(contract: ContractSpec) -> bool:
    """Whether the contract's effects need the trusted effect workspace root.

    Effect canonicalization and `fs.publish_snapshot` normalize their paths
    under that root, so a provider-less artifact whose confirmation policies
    synthesize effect profiles still needs it.
    """
    return (
        bool(contract.effect_profiles)
        or bool(contract.confirmations)
        or any(stage.publish is not None for stage in contract.stages)
    )


def _contract_requires_host_config(contract: ContractSpec) -> bool:
    """Whether the artifact names any trusted host configuration at all."""
    return bool(contract.subject_providers) or _contract_requires_effect_root(contract)


# ---------------------------------------------------------------------------
# Trusted host configuration (execution contract)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractHostConfig:
    """Trusted host configuration for a contract-bearing generated package.

    ``roots`` maps each logical ``root_id`` a subject provider declares to an
    absolute host path; ``effect_workspace_root`` is the trusted root that
    effect canonicalization normalizes ``ew1`` paths under. Both are host
    configuration: no workflow input, model output, or DSL expression can
    supply, manufacture, or replace them (execution plan §3.5).

    The config is validated against the generated contract before a run
    starts. :meth:`from_pairs` exists because duplicate root ids cannot be
    represented in a mapping; the constructor rejects relative paths and empty
    ids.
    """

    roots: Mapping[str, Path]
    effect_workspace_root: Path | None = None

    def __post_init__(self) -> None:
        for root_id, root in self.roots.items():
            # Host configuration is supplied by the caller; the shape checks
            # fail closed even though the annotation says `str`.
            if not isinstance(root_id, str) or not root_id:  # type: ignore[reportUnnecessaryIsInstance]
                msg = "contract host root ids must be non-empty strings"
                raise WorkflowValidationError(msg)
            if not Path(root).is_absolute():
                msg = (
                    f"contract host root '{root_id}' must be an absolute path, "
                    f"got {os.fspath(root)!r}"
                )
                raise WorkflowValidationError(msg)
        if (
            self.effect_workspace_root is not None
            and not Path(self.effect_workspace_root).is_absolute()
        ):
            msg = (
                "effect workspace root must be an absolute path, "
                f"got {os.fspath(self.effect_workspace_root)!r}"
            )
            raise WorkflowValidationError(msg)
        # Freeze the mapping after validation: a later mutation must not be
        # able to redirect a root that was already checked against the
        # artifact's declarations.
        object.__setattr__(self, "roots", MappingProxyType(dict(self.roots)))

    @classmethod
    def from_pairs(
        cls,
        pairs: Iterable[tuple[str, str | os.PathLike[str]]],
        *,
        effect_workspace_root: str | os.PathLike[str] | None = None,
    ) -> ContractHostConfig:
        """Build from ``(root_id, root)`` pairs, rejecting duplicate ids."""
        roots: dict[str, Path] = {}
        for root_id, root in pairs:
            if root_id in roots:
                msg = f"duplicate contract host root id '{root_id}'"
                raise WorkflowValidationError(msg)
            roots[root_id] = Path(root)
        workspace = Path(effect_workspace_root) if effect_workspace_root is not None else None
        return cls(roots=roots, effect_workspace_root=workspace)

    def validate_for(self, contract: ContractSpec) -> None:
        """Reject a contract/config mismatch before any run starts.

        Every declared provider root must be mapped, every mapping must be
        declared by a provider, and each mapping must resolve to an absolute
        path. Missing and undeclared mappings are both fail-closed: a provider
        that names an unconfigured root could never resolve its subject, and
        an extra mapping means the host is configuring a root this artifact
        does not declare. A contract that carries effect profiles or a
        snapshot publication must also receive the trusted effect workspace
        root, because the mediator normalizes every ``ew1`` path and
        publication destination under it.
        """
        declared: set[str] = set()
        for provider in contract.subject_providers:
            declared.add(provider.root_id)
            resolve_provider_root(provider, self.roots)
        undeclared = sorted(set(self.roots) - declared)
        if undeclared:
            msg = (
                "contract host configuration declares root id(s) the artifact "
                "does not: " + ", ".join(undeclared)
            )
            raise WorkflowValidationError(msg)
        needs_effect_root = _contract_requires_effect_root(contract)
        if needs_effect_root and self.effect_workspace_root is None:
            msg = (
                "contract declares effect profiles or snapshot publication; "
                "trusted effect workspace root is required before a run starts"
            )
            raise WorkflowValidationError(msg)


def verify_ir_sha256(contract: ContractSpec, workflow_json_text: str) -> str:
    """Verify an emitted ``workflow.json`` against the contract's canonical digest.

    Strictly parses the resource (duplicate JSON keys rejected), canonicalizes
    the parsed IR with RFC 8785, hashes the canonical bytes, and requires the
    result to equal the digest the compiler embedded in the generated manifest.
    The pretty-printed file bytes are never hashed and the contract is never
    reconstructed from partial fields. Raises :class:`WorkflowValidationError`
    when the digest is malformed or the resource disagrees.
    """
    claimed = contract.ir_sha256
    if not is_sha256_digest(claimed):
        msg = f"contract ir_sha256 must be 'sha256:' plus 64 lowercase hex digits, got {claimed!r}"
        raise WorkflowValidationError(msg)
    try:
        value = parse_json_strict(workflow_json_text)
    except ValueError as exc:
        msg = f"workflow.json is not strict JSON: {exc}"
        raise WorkflowValidationError(msg) from exc
    try:
        actual = sha256_tag(to_canonical_bytes(value))
    except (TypeError, ValueError) as exc:
        msg = f"workflow.json is not canonicalizable: {exc}"
        raise WorkflowValidationError(msg) from exc
    if actual != claimed:
        msg = (
            f"workflow.json canonical hash {actual} does not match the contract ir_sha256 {claimed}"
        )
        raise WorkflowValidationError(msg)
    return actual


def _ir_stage_roles(node: Mapping[str, Any]) -> tuple[Any, ...] | None:
    """The contract role tuple a hashed IR node declares, or ``None``."""
    invalidates = tuple(cast("list[Any]", node.get("invalidates") or []))
    verifier_for = node.get("verifier_for")
    verdict = node.get("verdict")
    commit_requires = tuple(cast("list[Any]", node.get("commit_requires") or []))
    commit_binding = node.get("commit_binding")
    execution: object = node.get("execution") or {}
    publish: tuple[Any, ...] | None = None
    if isinstance(execution, Mapping):
        execution = cast("Mapping[str, Any]", execution)
        if execution.get("kind") == "publish_snapshot":
            path: object = execution.get("path") or {}
            publish = (
                execution.get("subject"),
                cast("Mapping[str, Any]", path).get("value") if isinstance(path, Mapping) else None,
            )
    preserves = tuple(cast("list[Any]", node.get("preserves") or []))
    if not (
        invalidates or verifier_for or commit_requires or commit_binding or publish or preserves
    ):
        return None
    return (invalidates, verifier_for, verdict, commit_requires, commit_binding, publish, preserves)


def _spec_stage_roles(spec: ContractStageSpec) -> tuple[Any, ...]:
    publish: tuple[Any, ...] | None = None
    if spec.publish is not None:
        publish = (spec.publish.subject, spec.publish.path.value)
    return (
        tuple(spec.invalidates),
        spec.verifier_for,
        spec.verdict,
        tuple(spec.commit_requires),
        spec.commit_binding,
        publish,
        _normalized_preserves(spec),
    )


def verify_contract_matches_ir(contract: ContractSpec, workflow_json_text: str) -> None:
    """Require the manifest's contract roles to equal the hashed IR's roles.

    ``verify_ir_sha256`` binds ``workflow.json`` to ``ir_sha256``; this check
    binds the enforced ``ContractSpec`` to ``workflow.json``. Together they
    make the runtime enforce exactly the roles named by the hash. Under
    ``obligation_verdicts/v1`` the compiler emits the IR in normal form (the
    capability-inferred invalidation set and the resolved designated verdict
    are materialized), so this is a field-by-field comparison and the runtime
    does not restate the inference rule. Compared: ``required_features`` and,
    per stage, ``invalidates`` (order included), ``verifier_for``,
    ``verdict``, ``commit_requires``, ``commit_binding``, the publication
    subject and destination, and ``preserves`` (the classes the run loop's
    preserves check digests, so a manifest with the check stripped is
    refused). Raises :class:`WorkflowValidationError` on any
    difference. A contract without ``obligation_verdicts/v1`` is refused,
    because its hashed IR does not carry the effective roles.
    """
    try:
        value = parse_json_strict(workflow_json_text)
    except ValueError as exc:
        msg = f"workflow.json is not strict JSON: {exc}"
        raise WorkflowValidationError(msg) from exc
    if not isinstance(value, Mapping):
        msg = "workflow.json is not a workflow IR object"
        raise WorkflowValidationError(msg)
    value = cast("Mapping[str, Any]", value)
    features = tuple(cast("list[Any]", value.get("required_features") or []))
    if features != tuple(contract.required_features):
        msg = (
            f"contract required_features {tuple(contract.required_features)!r} do not match "
            f"the hashed IR {features!r}"
        )
        raise WorkflowValidationError(msg)
    if features and CONTRACT_FEATURE_VERDICTS not in features:
        msg = (
            f"NIR-EC011 contract-bearing IR without '{CONTRACT_FEATURE_VERDICTS}' does not "
            "carry its effective invalidation sets and designated verdicts; recompile it"
        )
        raise WorkflowValidationError(msg)
    nodes = cast("list[object]", value.get("nodes") or [])
    expected: dict[str, tuple[Any, ...]] = {}
    for raw_node in nodes:
        if not isinstance(raw_node, Mapping):
            msg = "workflow.json node is not an object"
            raise WorkflowValidationError(msg)
        node = cast("Mapping[str, Any]", raw_node)
        roles = _ir_stage_roles(node)
        if roles is not None:
            expected[str(node.get("id"))] = roles
    actual = {spec.stage_id: _spec_stage_roles(spec) for spec in contract.stages}
    if len(actual) != len(contract.stages):
        msg = "contract declares a duplicate stage id"
        raise WorkflowValidationError(msg)
    for stage_id in sorted(set(expected) | set(actual)):
        if expected.get(stage_id) != actual.get(stage_id):
            msg = (
                f"contract roles for stage '{stage_id}' {actual.get(stage_id)!r} do not "
                f"match the hashed IR {expected.get(stage_id)!r}"
            )
            raise WorkflowValidationError(msg)


# ---------------------------------------------------------------------------
# Run-scoped contract enforcement
# ---------------------------------------------------------------------------


RUNTIME_CLASS_NONE = "none"
RUNTIME_CLASS_DIRTY = "dirty"
RUNTIME_CLASS_VERIFIED = "verified"

# Classes and stage roles the generated runtime can enforce. A generated
# artifact is validated statically, but a hand-built contract can reach the
# runtime directly, so every role is checked before a run starts instead of
# being trusted.


def _commit_edge(predecessor: str | None, commit_stage: str) -> str:
    """Render the failing predecessor -> commit edge for a denial (W1 handoff 10)."""
    return f"{predecessor or '<entry>'} -> {commit_stage}"


@dataclass(frozen=True)
class _Undigestable:
    """A preserved class whose live subject could not be digested."""

    class_id: str
    reason: str
    provider_id: str | None
    # ``"before"`` or ``"after"`` the stage body.
    when: str


@dataclass
class _ClassState:
    """Run-scoped mirror of one class's declared freshness boundary.

    The runtime state machine is the executable twin of the P1 lattice: a
    successful stage declaring ``invalidates`` moves the class to ``dirty`` and
    drops its current evidence, and a completed verifier moves it to
    ``verified`` with the evidence it produced. Admission requires
    ``verified``; a stale or never-verified class is denied before the commit
    body runs.
    """

    state: str = RUNTIME_CLASS_NONE
    evidence: VerifierEvidence | None = None
    verifier_id: str | None = None
    # The designated verdict value recorded with the current evidence. For a
    # version-bound class it is read back from the store's canonical evidence
    # record at admission; this copy serves freshness-only artifacts, which
    # have no store. Cleared by invalidation.
    verdict_value: object = None
    # The subject version of the most recently invalidated evidence. A stale
    # denial names it as the expected version so the denial and its trace
    # record show what the commit would have needed (spec §8.4; review round
    # 11). Cleared when a fresh verification restores the class.
    last_subject_version: str | None = None


@dataclass
class _ActiveVerification:
    """One verifier entry the boundary has not yet completed.

    ``complete_verifier`` requires and consumes the matching entry, so a
    caller cannot mark a class verified without entering a verifier for the
    contract's declared (class, verifier) pair, and cannot complete the same
    entry twice. ``session`` is the exact object ``enter_verifier`` returned
    (``None`` for a freshness-only artifact), so a version-bound completion
    proves session ownership by identity rather than by trusting the
    caller-supplied class or verifier ids.
    """

    class_id: str
    verifier_id: str
    declared_outputs: tuple[str, ...]
    session: VerifierSession | None


@dataclass(frozen=True)
class _PreparedAdmission:
    """One validated, not-yet-committed admission (spec §8.3.1 step 2).

    Internal to :meth:`ContractEnforcement.admit_batch`: it is created and
    consumed inside one synchronous call, so it is never a transferable or
    replayable public token. ``slot`` carries the runtime-only handle the
    commit body reads; ``store_admission`` is the store's resolved admission
    whose decision is recorded at commit time.
    """

    class_id: str
    binding: str | None
    slot: AdmittedSubject
    store_admission: CommitAdmission | None = field(default=None, repr=False)


class _CompositeContractSink:
    """Write every contract decision to the archive ledger and a host sink.

    The runtime-owned archive ledger is written first: the host sink is an
    optional observer, so a host failure can never remove a decision the
    runtime already enforced from the archive (review round 3). The method
    bodies forward the exact keyword arguments the protocol declares; the
    archive ledger re-validates every field it stores, so a forwarded value
    cannot become a malformed record silently.
    """

    def __init__(self, *, archive: ContractTrace, host: ContractEventSink) -> None:
        self._archive = archive
        self._host = host

    @property
    def record_count(self) -> int:
        """The archive ledger's record count (the provisional-rollback index)."""
        return self._archive.record_count

    def discard_records(self, indices: Iterable[int]) -> None:
        """Drop provisional archive records and renumber the survivors."""
        self._archive.discard_records(indices)

    def is_admitted_commit(self, index: int) -> bool:
        """Whether the archive record at ``index`` is an admitted commit."""
        return self._archive.is_admitted_commit(index)

    @contextmanager
    def rollback_scope(self) -> Generator[None, None, None]:
        """Discard the archive record this scope's write appended on failure.

        The archive half of this sink is written before the host half, so a
        host failure would otherwise leave the archive certifying a decision
        the caller aborted. Delegating to the archive ledger lets a
        trace-before-write caller roll only that record back (W2 P7 review
        round 7); a reentrant decision the host enforced keeps its own
        record (review round 8). A record written after its decision was
        enforced is outside any such scope and is kept even if the host
        fails.
        """
        with self._archive.rollback_scope():
            yield

    @property
    def run_id(self) -> str:
        return self._archive.run_id

    @property
    def ir_sha256(self) -> str:
        return self._archive.ir_sha256

    def subject_snapshot(self, **kwargs: Any) -> None:
        self._archive.subject_snapshot(**kwargs)
        self._host.subject_snapshot(**kwargs)

    def snapshot_failure(self, **kwargs: Any) -> None:
        self._archive.snapshot_failure(**kwargs)
        self._host.snapshot_failure(**kwargs)

    def verifier_evidence(self, **kwargs: Any) -> None:
        self._archive.verifier_evidence(**kwargs)
        self._host.verifier_evidence(**kwargs)

    def commit_decision(self, **kwargs: Any) -> None:
        self._archive.commit_decision(**kwargs)
        self._host.commit_decision(**kwargs)

    def effect_descriptor(self, **kwargs: Any) -> None:
        self._archive.effect_descriptor(**kwargs)
        self._host.effect_descriptor(**kwargs)

    def effect_confirmation(self, **kwargs: Any) -> None:
        self._archive.effect_confirmation(**kwargs)
        self._host.effect_confirmation(**kwargs)

    def effect_dispatch(self, **kwargs: Any) -> None:
        self._archive.effect_dispatch(**kwargs)
        self._host.effect_dispatch(**kwargs)

    def publication_descriptor(self, **kwargs: Any) -> None:
        self._archive.publication_descriptor(**kwargs)
        self._host.publication_descriptor(**kwargs)

    def publication_result(self, **kwargs: Any) -> None:
        self._archive.publication_result(**kwargs)
        self._host.publication_result(**kwargs)

    def invalidation(self, **kwargs: Any) -> None:
        self._archive.invalidation(**kwargs)
        self._host.invalidation(**kwargs)

    def effect_result(self, **kwargs: Any) -> None:
        self._archive.effect_result(**kwargs)
        self._host.effect_result(**kwargs)


class _ReentrancyGuard:
    """Refuse a contract trace write while another write is in flight.

    Every decision the enforcement, store, or mediator enforces is recorded
    through one run-scoped guard, so a host sink or trace subclass that calls
    back into the contract boundary from inside a trace write cannot
    interleave a second decision with the first. The outer write's rollback
    scope can then attribute its own record exactly: without the guard, a
    reentrant decision could append its record before the outer write
    appended its own (or after the outer write failed), and the provisional
    rollback could erase an enforced record (W2 P7 review rounds 8-9).
    Refusal happens before the reentrant write appends a record or moves any
    state, so the run fails closed with a controlled error and nothing
    partial is left behind.
    """

    def __init__(self, inner: ContractEventSink) -> None:
        self._inner = inner
        self._active = False

    @property
    def run_id(self) -> str:
        return self._inner.run_id

    @property
    def ir_sha256(self) -> str:
        return self._inner.ir_sha256

    def _forward(self, method: str, kwargs: dict[str, Any]) -> None:
        if self._active:
            msg = (
                "a contract trace callback cannot reenter the contract decision "
                f"boundary; the reentrant '{method}' write was refused"
            )
            raise ContractTraceError(msg)
        self._active = True
        try:
            getattr(self._inner, method)(**kwargs)
        finally:
            self._active = False

    def subject_snapshot(self, **kwargs: Any) -> None:
        self._forward("subject_snapshot", kwargs)

    def snapshot_failure(self, **kwargs: Any) -> None:
        self._forward("snapshot_failure", kwargs)

    def verifier_evidence(self, **kwargs: Any) -> None:
        self._forward("verifier_evidence", kwargs)

    def commit_decision(self, **kwargs: Any) -> None:
        self._forward("commit_decision", kwargs)

    def effect_descriptor(self, **kwargs: Any) -> None:
        self._forward("effect_descriptor", kwargs)

    def effect_confirmation(self, **kwargs: Any) -> None:
        self._forward("effect_confirmation", kwargs)

    def effect_dispatch(self, **kwargs: Any) -> None:
        self._forward("effect_dispatch", kwargs)

    def publication_descriptor(self, **kwargs: Any) -> None:
        self._forward("publication_descriptor", kwargs)

    def publication_result(self, **kwargs: Any) -> None:
        self._forward("publication_result", kwargs)

    def invalidation(self, **kwargs: Any) -> None:
        self._forward("invalidation", kwargs)

    def effect_result(self, **kwargs: Any) -> None:
        self._forward("effect_result", kwargs)

    @contextmanager
    def rollback_scope(self) -> Generator[None, None, None]:
        """Forward the inner sink's provisional-record rollback scope."""
        scope = getattr(self._inner, "rollback_scope", None)
        if scope is None:
            yield
            return
        with scope():
            yield

    @property
    def record_count(self) -> int | None:
        """The inner ledger's record count, or ``None`` without one."""
        return trace_record_count(self._inner)

    def discard_records(self, indices: Iterable[int]) -> None:
        """Forward provisional-record rollback to the inner ledger."""
        discard_trace_records(self._inner, indices)

    def is_admitted_commit(self, index: int) -> bool:
        """Forward the admitted-record check to the inner ledger."""
        return trace_record_is_admitted(self._inner, index)


class ContractEnforcement:
    """One run's generated-contract enforcement objects (spec §§8.2-8.3.1).

    Built per run from the generated :class:`ContractSpec` and trusted
    :class:`ContractHostConfig` only. Nothing here is host-restated: providers,
    effect profiles, confirmation bindings, class roles, and the canonical IR
    hash all come from the artifact, and the workflow can neither manufacture
    nor replace a root mapping, snapshot handle, or evidence object
    (execution plan §3.5).

    ``WorkflowRuntime`` builds one per run and discards it when the run
    terminates. It is public because it is the admission boundary the runtime
    enforces at: tests (and the live-state binding) drive the same
    ``enter_verifier``/``complete_verifier``/``admit`` path the generated
    commit uses, rather than restating the contract by hand. Construction
    re-validates the artifact's feature set, stage roles, providers, and
    confirmation bindings and validates the trusted host configuration itself,
    so the public boundary fails closed even when a host bypasses
    ``WorkflowRuntime``.
    """

    def __init__(
        self,
        *,
        contract: ContractSpec,
        host_config: ContractHostConfig | None,
        run_id: str,
        trace: ContractEventSink | None,
        archive_trace: ContractTrace | None = None,
        on_lost_decision: Callable[[], None] | None = None,
    ) -> None:
        # The admission boundary does not trust its caller: an artifact whose
        # features or stage roles the generated runtime would refuse must not
        # be constructible directly either (execution plan §3.5). The
        # class/provider and confirmation/profile checks are manifest-free, so
        # they run here too; only the policy-to-manifest binding check needs
        # the full ``WorkflowRuntime`` validation.
        _validate_contract_features(contract)
        _validate_contract_stage_roles(contract)
        _validate_contract_classes_and_confirmations(contract)
        # Provider kind and full ``nm1`` shape are validated here, not only at
        # snapshot capture: a hand-built artifact whose run exits before its
        # verifier would otherwise never reach the capture-time check.
        _validate_contract_providers(contract)
        # The digest is the artifact's identity on every terminal record and
        # every store/mediator decision. A malformed value must not construct
        # an enforcement object even when a freshness-only contract builds no
        # store or mediator to validate it (mirrors ``WorkflowRuntime``).
        if not is_sha256_digest(contract.ir_sha256):
            msg = (
                "contract ir_sha256 must be 'sha256:' plus 64 lowercase hex "
                f"digits, got {contract.ir_sha256!r}"
            )
            raise WorkflowValidationError(msg)
        # The trace sink is run-scoped: a foreign ledger would attribute this
        # run's decisions to another run or contract IR while the ledger's own
        # integrity check still passed. The store and mediator check this too,
        # but a freshness-only contract builds neither, so the boundary checks
        # it directly before any decision can be recorded.
        require_trace_identity(trace, run_id=run_id, ir_sha256=contract.ir_sha256)
        # The archive ledger is a separate identity-checked component: it is
        # what the runtime projects, even when a host sink also observes the
        # decisions (review round 3).
        require_trace_identity(archive_trace, run_id=run_id, ir_sha256=contract.ir_sha256)
        # One run-scoped guard wraps every trace write the enforcement, store,
        # and mediators make, so a host sink or trace subclass that calls back
        # into the boundary from inside a write is refused before it can
        # append a record or move state (W2 P7 review round 9). The raw
        # archive ledger stays available for projection, and a directly
        # supplied ``ContractTrace`` is retained for :attr:`ledger` rather
        # than being hidden behind the guard (review round 10).
        supplied_ledger = trace if isinstance(trace, ContractTrace) else None
        if trace is not None:
            trace = _ReentrancyGuard(trace)
        # Trusted root resolution is host configuration, validated before any
        # run starts: every declared provider root must be mapped and any
        # required effect workspace root must be present.
        if _contract_requires_host_config(contract) and host_config is None:
            msg = (
                "contract declares subject providers or effects; trusted host "
                "configuration is required before a run starts"
            )
            raise WorkflowValidationError(msg)
        if host_config is not None:
            host_config.validate_for(contract)
        self.contract = contract
        self.run_id = run_id
        self._host_config = host_config
        self._version_bound = CONTRACT_FEATURE_VERSION_BOUND in contract.required_features
        self._providers: dict[str, SubjectProvider] = {
            provider.provider_id: provider for provider in contract.subject_providers
        }
        self._stages: dict[str, ContractStageSpec] = {
            stage.stage_id: stage for stage in contract.stages
        }
        # The validated, normalised ``preserves`` of every stage: the only
        # value the preserves check reads (review F5).
        self._preserves: dict[str, tuple[str, ...]] = {
            stage.stage_id: _normalized_preserves(stage) for stage in contract.stages
        }
        self._classes = _contract_classes(contract)
        self._states: dict[str, _ClassState] = {
            class_id: _ClassState() for class_id in self._classes
        }
        # Runtime-owned record of the slots this run actually admitted. Only
        # the immutable ``subject_version`` string is kept here: the terminal
        # ``CommitResult`` is built from this map, and the handler-visible
        # ``AdmittedSubject`` copies on the stage's ``ToolContext`` share no
        # object with it. ``_admitted_handles`` keeps the opaque store token
        # the commit-bound publication must write, again private to the
        # enforcement so no workflow value can reach the publication.
        self._admissions: dict[str, str | None] = {}
        self._admitted_handles: dict[str, object] = {}
        # The commit stage that wrote each admission. Publication is bound to
        # the stage that admitted the class: a second commit stage in the same
        # run must not publish an admission it did not make, even when it
        # declares the same class (review round 16).
        self._admission_stages: dict[str, str] = {}
        # Exceptions the runtime itself raised at its own boundaries, keyed by
        # identity and holding the exception object (so a recycled ``id``
        # cannot alias). The terminal record trusts a diagnostic or outcome
        # effect record only from an entry here; the public contract exception
        # types are constructible by a stage handler, so the type alone is
        # never proof of ownership (review round 8).
        self._runtime_origins: dict[int, tuple[BaseException, str, object | None]] = {}
        # Verifier entries that have not completed yet, keyed by class. A
        # completion must match and consume its entry, so the public boundary
        # cannot fabricate a verified class without entering the contract's
        # declared verifier (execution plan §3.5).
        self._active_verifications: dict[str, _ActiveVerification] = {}
        # Live-subject digests taken immediately before the body of a stage
        # that asserts ``preserves:`` (version-bound artifacts only), consumed
        # by ``finish_preserves_check`` after the body.
        self._preserves_baselines: dict[str, dict[str, str]] = {}
        # One-shot lifetime guard: a closed enforcement refuses further
        # admission, so a run-scoped object can never be replayed after its
        # run ended.
        self._closed = False
        # The run installs this callback so a decision whose trace write is
        # suppressed (a denial kept authoritative over a failed record write)
        # marks the archive incomplete when the record did not land; the run
        # then refuses finalization instead of writing an archive missing an
        # enforced denial (W2 P7 review round 17). The same callback is
        # passed to the store and both mediators.
        self._on_lost_decision = on_lost_decision
        self._trace = trace
        self._archive_trace = archive_trace
        # The ledger a direct caller supplied as ``trace`` (no separate archive
        # ledger): retained unwrapped so :attr:`ledger` can return it.
        self._supplied_ledger = supplied_ledger
        # The mediator is built before the store so a failed construction can
        # never leak the store's scratch directory: the store allocates it in
        # ``SnapshotStore.__init__`` and only a successful constructor is
        # followed by any other step that can raise.
        self._effect_mediator = self._build_effect_mediator(trace)
        # Publication is mediator-owned and absent from the ordinary tool
        # registry, so no model stage can dispatch it (spec §8.3.1 step 4).
        self._publication_mediator = self._build_publication_mediator(trace)
        # The store's live-admission authority is bound to the run's trusted
        # host configuration at construction: every provider root is resolved
        # once from the validated host config, and ``resolve_live_commit`` has
        # no per-call root override, so the live equality check can never be
        # pointed at a decoy root while the configured trusted root changed
        # (W2 P9 review round 2).
        live_subjects = (
            {
                provider.provider_id: LiveSubject(
                    provider=provider,
                    root=resolve_provider_root(provider, self._host_config.roots),
                )
                for provider in contract.subject_providers
            }
            if self._host_config is not None
            else {}
        )
        self._store = (
            SnapshotStore(
                run_id=run_id,
                ir_sha256=contract.ir_sha256,
                trace=trace,
                on_contract_error=self._note_runtime_origin,
                on_lost_decision=on_lost_decision,
                live_subjects=live_subjects,
            )
            if self._version_bound
            else None
        )

    @property
    def store(self) -> SnapshotStore | None:
        """The run's snapshot store, or ``None`` for a freshness-only artifact."""
        return self._store

    # -- runtime-owned exception provenance ------------------------------

    def _note_runtime_origin(self, exc: BaseException) -> None:
        """Record an exception the runtime itself raised at its own boundary.

        Called only by the ``_denial`` constructors and by the effect and
        publication mediators' error callbacks, all of which the runtime owns;
        no workflow value, stage handler, or trace sink can reach this method.
        """
        diagnostic = getattr(exc, "diagnostic", None)
        self._runtime_origins[id(exc)] = (
            exc,
            diagnostic if isinstance(diagnostic, str) else "",
            getattr(exc, "effect_record", None),
        )

    def runtime_origin(self, exc: BaseException) -> tuple[str, object | None] | None:
        """Return the noted ``(diagnostic, effect_record)`` for ``exc``.

        ``None`` when ``exc`` was not noted by runtime-owned code — a handler
        exception of the same public type is never believed, and its own
        attributes are never read for a terminal record.
        """
        entry = self._runtime_origins.get(id(exc))
        if entry is None or entry[0] is not exc:
            return None
        return entry[1], entry[2]

    def _denial(self, diagnostic: str, message: str, **fields: Any) -> ContractDeniedError:
        """Construct and note a denial this enforcement itself is raising.

        Noting happens at the raise site, not around a call boundary that may
        invoke a user-supplied trace sink: a sink exception of the same public
        type is not runtime-owned and is never certified (review round 9).
        """
        denial = ContractDeniedError(diagnostic, message, **fields)
        self._note_runtime_origin(denial)
        return denial

    @property
    def effect_mediator(self) -> EffectMediator | None:
        return self._effect_mediator

    def stage(self, stage_id: str) -> ContractStageSpec | None:
        return self._stages.get(stage_id)

    def close(self) -> None:
        self._closed = True
        self._admitted_handles.clear()
        self._admission_stages.clear()
        for active in self._active_verifications.values():
            if active.session is not None:
                active.session.close()
        self._active_verifications.clear()
        if self._store is not None:
            self._store.close()

    @property
    def ledger(self) -> ContractTrace | None:
        """The run's canonical contract ledger, when one is owned here.

        The runtime always creates this ledger when tracing is enabled, even
        if the host supplied another :class:`ContractEventSink`; a custom sink
        observes decisions but owns no projection. A directly constructed
        enforcement without an archive ledger falls back to a canonical trace
        sink, preserving the W1 ledger behavior. The fallback is the raw
        ledger the caller supplied, not the reentrancy-guarded wrapper that
        now carries the trace writes (review round 10).
        """
        if self._archive_trace is not None:
            return self._archive_trace
        return self._supplied_ledger

    def _require_open(self) -> None:
        if self._closed:
            msg = (
                "ContractEnforcement is closed; a run-scoped admission cannot be "
                "replayed after the run ended"
            )
            raise WorkflowValidationError(msg)

    # -- freshness state ------------------------------------------------

    def invalidate(self, class_ids: Iterable[str], *, stage_id: str | None = None) -> None:
        """Apply a successful stage's declared invalidation boundary.

        ``stage_id`` names the stage that declared the boundary; the generated
        run loop always supplies it so the archive attributes the invalidation
        to its declaring stage. The stored snapshot is untouched; only the
        "current evidence" pointer is dropped, so a subsequent commit finds no
        accepted evidence and denies. A later verifier run records fresh
        evidence for the new subject version, which is what makes
        re-verification restore the class. An unknown class id is refused
        rather than ignored: the public boundary must not accept an
        invalidation the contract never declared, because silently dropping it
        would report a successful stage that changed less than it named (the
        generated path only ever passes declared ids). An invalidation also
        cancels any active verifier entry for the class: the snapshot that
        entry is inspecting is stale, so its completion must not move the
        class from ``dirty`` back to ``verified``. Like every other run-scoped
        operation it refuses after ``close``.
        """
        self._require_open()
        for class_id in class_ids:
            state = self._states.get(class_id)
            if state is None:
                msg = (
                    f"invalidation names unknown class '{class_id}'; the contract "
                    "declares no such subject class"
                )
                raise WorkflowValidationError(msg)
            # Record the declared boundary before the evidence pointer moves:
            # the archive must show that the stage declared the class dirty,
            # and a trace failure must leave the runtime state untouched
            # (mirrors the snapshot/evidence trace-before-write order).
            prior_version = (
                state.evidence.subject_version
                if state.evidence is not None
                else state.last_subject_version
            )
            if self._trace is not None:
                # The class becomes dirty only after this write returns, so a
                # failed write (including the host half of a composite sink)
                # must not leave an archive record for an invalidation that
                # never took effect (W2 P7 review round 7).
                with rollback_scope(self._trace):
                    self._trace.invalidation(
                        class_id=class_id,
                        stage_id=stage_id,
                        prior_subject_version=prior_version,
                    )
            state.state = RUNTIME_CLASS_DIRTY
            if state.evidence is not None:
                # Remember the version the commit would have needed before the
                # current-evidence pointer is dropped, so a stale denial can
                # name it (spec §8.4). A second invalidation without a fresh
                # verification keeps the remembered version.
                state.last_subject_version = state.evidence.subject_version
            state.evidence = None
            state.verdict_value = None
            self._cancel_active_verification(class_id)
            if self._store is not None:
                self._store.invalidate_evidence(class_id)

    def _cancel_active_verification(self, class_id: str) -> None:
        """Discard an unfinished verifier entry and close its sandbox.

        Called by :meth:`invalidate` (the entry's snapshot is now stale) and
        by :meth:`close` (the run is over). Closing the session releases the
        verifier materialization; the run loop's own ``finally`` close is a
        no-op after this.
        """
        active = self._active_verifications.pop(class_id, None)
        if active is not None and active.session is not None:
            active.session.close()

    # -- verifier sessions ----------------------------------------------

    def enter_verifier(
        self,
        class_id: str,
        *,
        verifier_id: str,
        declared_outputs: Iterable[str],
    ) -> VerifierSession | None:
        """Create the immutable snapshot and verifier sandbox at verifier entry.

        A freshness-only artifact has no subject provider, so it returns
        ``None``; the class is still tracked and its verifier completion still
        marks it ``verified``. A provider linkage failure, an unresolvable
        root, and a materialization failure all deny verification before any
        verifier code runs (``NIR-EC009``/``NIR-EC013``). An empty declared-
        output set is rejected here, before the store branch, so the public
        boundary cannot mark a class verified with no evidence at all
        (spec §2: a verifier must materialize at least one output). The
        (class, verifier) pair must be the contract's declared pairing, the
        entry is recorded for :meth:`complete_verifier`, and a class cannot
        have two concurrent entries.
        """
        declared = tuple(declared_outputs)
        if not declared:
            msg = f"verifier '{verifier_id}' must declare at least one output (spec §2)"
            raise ValueError(msg)
        self._require_open()
        self._require_declared_verifier(class_id, verifier_id)
        if class_id in self._active_verifications:
            msg = (
                f"class '{class_id}' already has an active verifier entry; a verifier "
                "must complete before another entry for the same class"
            )
            raise WorkflowValidationError(msg)
        if self._store is None:
            session = None
        else:
            provider = self._providers.get(class_id)
            if provider is None:
                msg = (
                    f"class '{class_id}' has no subject provider in the generated contract; "
                    "verifier entry cannot create a snapshot"
                )
                diagnostic = "NIR-EC009"
                raise self._denial(diagnostic, msg, class_id=class_id)
            if self._host_config is None:  # pragma: no cover - validated in __init__
                msg = "contract verifier entry requires trusted host configuration"
                raise WorkflowValidationError(msg)
            root = resolve_provider_root(provider, self._host_config.roots)
            session = self._store.enter_verifier(
                class_id,
                provider,
                root,
                verifier_id=verifier_id,
                declared_outputs=declared,
            )
        self._active_verifications[class_id] = _ActiveVerification(
            class_id=class_id,
            verifier_id=verifier_id,
            declared_outputs=declared,
            session=session,
        )
        return session

    def complete_verifier(
        self,
        class_id: str,
        *,
        verifier_id: str,
        session: VerifierSession | None,
        outputs: Mapping[str, Any],
        declared_outputs: Iterable[str],
    ) -> None:
        """Record evidence and mark the class verified after a verifier run.

        The store creates evidence only when every declared output is present
        (spec §8.2); a missing output raises before any state change, so a
        partially materialized verifier never discharges its obligation. A
        freshness-only artifact has no store session, so the same declared-
        output rule is enforced here: optional verifier outputs are still
        declared outputs, and a verifier that omits one has not completed. An
        empty declared-output set is rejected outright, matching
        :meth:`enter_verifier` and the store, so no direct caller can complete
        a verifier that declared nothing to materialize. The session argument
        must match the artifact: a version-bound run completes through the
        exact session its entry created (a missing or foreign session would
        mark the class verified with no evidence or with another run's
        snapshot), and a freshness-only run has no store, so a supplied
        session is refused instead of being trusted. Completion requires and
        consumes the active entry recorded by :meth:`enter_verifier` for the
        contract's declared (class, verifier) pair, so a verified class can
        never be fabricated without entering its verifier.
        """
        self._require_open()
        declared = tuple(declared_outputs)
        if not declared:
            msg = f"verifier '{verifier_id}' must declare at least one output (spec §2)"
            raise ValueError(msg)
        active = self._active_verifications.get(class_id)
        if active is None:
            msg = (
                f"no active verifier entry for class '{class_id}'; "
                "complete_verifier requires a preceding enter_verifier"
            )
            raise WorkflowValidationError(msg)
        if active.verifier_id != verifier_id:
            msg = (
                f"verifier '{verifier_id}' does not match the active entry for class "
                f"'{class_id}' ('{active.verifier_id}')"
            )
            raise WorkflowValidationError(msg)
        if active.declared_outputs != declared:
            msg = (
                f"declared outputs for verifier '{verifier_id}' do not match the "
                f"active entry for class '{class_id}'"
            )
            raise WorkflowValidationError(msg)

        # The call now names this entry's verifier and declared outputs: the
        # verifier run is over, so any failure below releases the entry (and
        # its sandbox). Otherwise a direct caller whose completion failed —
        # for example a missing declared output — could never enter a fresh
        # verifier for the class (``enter_verifier`` refuses a concurrent
        # entry). The run loop's own session close stays a no-op afterwards.
        def _materialize() -> VerifierEvidence | None:
            """Materialize the completion once the entry has matched."""
            if self._store is None:
                if session is not None:
                    msg = (
                        f"verifier '{verifier_id}' supplied a snapshot session, but this "
                        "artifact has no subject store (freshness-only)"
                    )
                    raise WorkflowValidationError(msg)
                missing = [name for name in declared if name not in outputs]
                if missing:
                    msg = (
                        f"verifier '{verifier_id}' did not materialize declared output(s): "
                        f"{', '.join(missing)}"
                    )
                    raise StageOutputValidationError(msg)
                return None
            if session is None:
                msg = (
                    f"verifier '{verifier_id}' completed without a snapshot session; "
                    "a version-bound class cannot be marked verified without evidence"
                )
                raise WorkflowValidationError(msg)
            if session is not active.session:
                msg = f"session does not belong to the active verifier entry for class '{class_id}'"
                raise WorkflowValidationError(msg)
            return session.complete(outputs)

        try:
            evidence = _materialize()
        except BaseException:
            self._cancel_active_verification(class_id)
            raise
        # The entry is consumed only after the call matched it and the store
        # recorded evidence, so a fabricated or replayed completion cannot
        # mark a class verified and one entry can complete at most once.
        del self._active_verifications[class_id]
        state = self._states[class_id]
        state.state = RUNTIME_CLASS_VERIFIED
        state.evidence = evidence
        state.verifier_id = verifier_id
        verdict_field = self._stages[verifier_id].verdict
        state.verdict_value = outputs.get(verdict_field) if verdict_field is not None else None
        # A fresh verification supersedes any remembered invalidated version.
        state.last_subject_version = None

    def _require_declared_verifier(self, class_id: str, verifier_id: str) -> None:
        """Require the contract's declared (class, verifier) pairing."""
        stage_spec = self._stages.get(verifier_id)
        if stage_spec is None or stage_spec.verifier_for != class_id:
            msg = f"stage '{verifier_id}' is not the declared verifier for class '{class_id}'"
            raise WorkflowValidationError(msg)

    # -- preserves check -------------------------------------------------

    def preserves_checked(self, stage_id: str) -> bool:
        """Whether the run loop checks ``stage_id``'s ``preserves:`` classes.

        True exactly when the stage declares ``preserves`` and the artifact is
        version-bound (every class then has a ``source_tree`` provider and a
        trusted root, so its live subject can be digested). In a
        freshness-only artifact there is no subject to digest, and the
        assertion stays trusted (assumption A6).
        """
        return bool(self._preserves.get(stage_id)) and self._store is not None

    def _preserved_digest(self, class_id: str, *, stage_id: str, when: str) -> str | _Undigestable:
        """Digest one preserved class's live subject.

        Returns the digest, or an :class:`_Undigestable` describing why the
        subject cannot be digested. The caller compares every preserved class
        first and only then clears and records all affected classes, so one
        undigestable class cannot hide a change to another (review F1).
        """
        provider = self._providers.get(class_id)
        if provider is None or self._host_config is None:
            # Unreachable for a validated version-bound contract (every class
            # has a provider and a trusted root); refuse rather than skip.
            # Providers do not change during a run, so this already fires in
            # ``begin_preserves_check``, before the body can write anything.
            msg = (
                f"stage '{stage_id}' preserves class '{class_id}', which has no subject "
                "provider or trusted root to digest"
            )
            raise self._denial(DIAGNOSTIC_PRESERVES_VIOLATED, msg, class_id=class_id)
        try:
            root = resolve_provider_root(provider, self._host_config.roots)
            return live_subject_digest(root, provider)
        except Nm1Error as exc:
            # The live subject cannot be digested, so the assertion cannot be
            # shown to hold: the class loses its evidence and the run stops.
            return _Undigestable(
                class_id=class_id,
                reason=f"{exc.diagnostic} {exc.message}",
                provider_id=provider.provider_id,
                when=when,
            )

    def _stop_preserves(
        self,
        stage_id: str,
        *,
        undigestable: list[_Undigestable],
        changed: list[tuple[str, str, str]],
    ) -> ContractDeniedError:
        """Clear and record every affected class, then build the one denial.

        ``undigestable`` and ``changed`` are complete: every preserved class
        has already been compared. All of them are invalidated in a single
        ``invalidation`` step attributed to the stage before the denial is
        returned for the caller to raise.
        """
        affected = {u.class_id for u in undigestable} | {c for c, _, _ in changed}
        order = self._preserves.get(stage_id, ())
        self.invalidate(tuple(c for c in order if c in affected), stage_id=stage_id)
        names = ", ".join(f"'{c}'" for c in order if c in affected)
        if undigestable:
            first = undigestable[0]
            observed = f"live scan {first.when} the stage failed: {first.reason}"
            cleared = (
                "its evidence is cleared"
                if len(affected) == 1
                else f"the evidence of {names} is cleared"
            )
            msg = (
                f"stage '{stage_id}' asserts `preserves: {first.class_id}`, but the live subject "
                f"cannot be digested {first.when} the stage ({first.reason}); {cleared} and "
                "the run stops"
            )
            return self._denial(
                DIAGNOSTIC_PRESERVES_VIOLATED,
                msg,
                class_id=first.class_id,
                provider_id=first.provider_id,
                observed=observed,
            )
        class_id, before, after = changed[0]
        msg = (
            f"stage '{stage_id}' asserts `preserves:` for {names}, but the live subject "
            f"of '{class_id}' changed during the stage ('{before}' before, '{after}' "
            "after); the changed classes' evidence is cleared and the run stops"
        )
        return self._denial(
            DIAGNOSTIC_PRESERVES_VIOLATED,
            msg,
            class_id=class_id,
            provider_id=class_id,
            expected_subject_version=before,
            observed=after,
        )

    def begin_preserves_check(self, stage_id: str) -> None:
        """Digest every preserved class's live subject before the stage body.

        The baseline is kept inside the enforcement, keyed by stage, so no
        caller value can supply it. A no-op when :meth:`preserves_checked` is
        false (freshness-only artifact or no ``preserves``).
        """
        self._require_open()
        if not self.preserves_checked(stage_id):
            return
        baseline: dict[str, str] = {}
        undigestable: list[_Undigestable] = []
        for class_id in self._preserves[stage_id]:
            digest = self._preserved_digest(class_id, stage_id=stage_id, when="before")
            if isinstance(digest, _Undigestable):
                undigestable.append(digest)
            else:
                baseline[class_id] = digest
        if undigestable:
            raise self._stop_preserves(stage_id, undigestable=undigestable, changed=[])
        self._preserves_baselines[stage_id] = baseline

    def finish_preserves_check(self, stage_id: str) -> None:
        """Re-digest after the stage body and fail closed on any change.

        Called after the body, including every tool call it made, has
        returned. For every preserved class whose live digest differs from
        the baseline the class's current evidence is cleared (recorded as an
        ``invalidation`` ledger record attributed to the stage) and the run
        stops with ``NIR-EC030`` before any outgoing edge is taken. Every
        class is compared first; then every changed or undigestable class is
        cleared and recorded, and one denial is raised. Equal digests leave
        the evidence as it was.
        """
        self._require_open()
        if not self.preserves_checked(stage_id):
            return
        baseline = self._preserves_baselines.pop(stage_id, None)
        if baseline is None:
            msg = (
                f"stage '{stage_id}' finished a preserves check that was never begun; "
                "the live subject has no baseline digest"
            )
            raise self._denial(DIAGNOSTIC_PRESERVES_VIOLATED, msg)
        changed: list[tuple[str, str, str]] = []
        undigestable: list[_Undigestable] = []
        for class_id, before in baseline.items():
            after = self._preserved_digest(class_id, stage_id=stage_id, when="after")
            if isinstance(after, _Undigestable):
                undigestable.append(after)
            elif after != before:
                changed.append((class_id, before, after))
        if not changed and not undigestable:
            return
        raise self._stop_preserves(stage_id, undigestable=undigestable, changed=changed)

    # -- commit admission ------------------------------------------------

    def admit_batch(
        self,
        *,
        commit_stage: str,
        predecessor: str | None,
        binding: str | None,
    ) -> dict[str, AdmittedSubject]:
        """Atomically admit every class a protected commit requires.

        The class set comes from the stage's own ``commit_requires``, so a
        caller cannot admit a subset, reorder classes, or fabricate one. Every
        class is resolved and validated against current evidence first; only
        then are all admitted slots written and all admitted decisions
        recorded. A denial anywhere in the batch leaves no admitted slot and
        no admitted trace decision (spec §8.3.1 step 2). The operation is
        synchronous and one-shot: there is no intermediate token a caller
        could replay after an invalidation, close, or in another run.
        """
        self._require_open()
        stage_spec = self._require_commit_stage(commit_stage)
        if not stage_spec.commit_requires:
            msg = f"stage '{commit_stage}' is not a protected commit"
            raise WorkflowValidationError(msg)
        prepared = {
            class_id: self._prepare_admission(
                class_id,
                commit_stage=commit_stage,
                predecessor=predecessor,
                binding=binding,
            )
            for class_id in stage_spec.commit_requires
        }
        return self._commit_prepared(prepared, commit_stage=commit_stage)

    def admit(
        self,
        class_id: str,
        *,
        commit_stage: str,
        predecessor: str | None,
        binding: str | None,
        candidate: object | None = None,
    ) -> AdmittedSubject:
        """Resolve the evidence-named handle and admit one protected commit.

        Single-class convenience over :meth:`admit_batch` for the direct
        boundary and the substitution control; the generated runtime always
        calls :meth:`admit_batch` with the stage's complete class set. The
        generated commit path passes no ``candidate``: the handle always comes
        from current accepted evidence, so no workflow, model, or DSL value can
        reach admission (execution-plan P5 stop condition). ``candidate`` is
        the runtime's own presentation point for the snapshot binding: the
        substitution denial is proven by presenting a different snapshot
        handle. A ``live_admission`` commit refuses any presented candidate,
        because the runtime recomputes the live version from trusted host
        configuration rather than accepting one.
        """
        self._require_open()
        stage_spec = self._require_commit_stage(commit_stage)
        if class_id not in stage_spec.commit_requires:
            msg = (
                f"commit stage '{commit_stage}' does not declare 'commit_requires' "
                f"for class '{class_id}'"
            )
            raise WorkflowValidationError(msg)
        if stage_spec.commit_requires != (class_id,):
            msg = (
                f"commit stage '{commit_stage}' requires classes "
                f"{list(stage_spec.commit_requires)}; single-class admit() may only "
                "be used on a single-class commit, and never for a partial batch"
            )
            raise WorkflowValidationError(msg)
        if candidate is None:
            return self.admit_batch(
                commit_stage=commit_stage,
                predecessor=predecessor,
                binding=binding,
            )[class_id]
        prepared = self._prepare_admission(
            class_id,
            commit_stage=commit_stage,
            predecessor=predecessor,
            binding=binding,
            candidate=candidate,
        )
        return self._commit_prepared({class_id: prepared}, commit_stage=commit_stage)[class_id]

    def _require_commit_stage(self, commit_stage: str) -> ContractStageSpec:
        stage_spec = self._stages.get(commit_stage)
        if stage_spec is None:
            msg = f"commit stage '{commit_stage}' is not in the generated contract"
            raise WorkflowValidationError(msg)
        return stage_spec

    def _prepare_admission(
        self,
        class_id: str,
        *,
        commit_stage: str,
        predecessor: str | None,
        binding: str | None,
        candidate: object | None = None,
    ) -> _PreparedAdmission:
        """Validate and resolve one class without committing the admission.

        The stage's own ``commit_binding`` is authoritative: ``binding`` must
        present exactly that value, and a mismatch, a stage that does not
        declare the class, or an unknown stage is refused rather than trusted,
        so direct construction cannot admit under a fabricated binding. A
        stale class is denied before the store is consulted; an unknown or
        mismatched handle is denied by the store and enriched here with the
        class, provider, expected subject version, failing edge, and binding
        (spec §8.4). Denials are traced as they happen; no admitted decision is
        emitted until the batch commits.
        """
        self._require_open()
        stage_spec = self._require_commit_stage(commit_stage)
        if class_id not in stage_spec.commit_requires:
            msg = (
                f"commit stage '{commit_stage}' does not declare 'commit_requires' "
                f"for class '{class_id}'"
            )
            raise WorkflowValidationError(msg)
        effective_binding = stage_spec.commit_binding
        if binding != effective_binding:
            msg = (
                f"commit stage '{commit_stage}' declares binding "
                f"{effective_binding!r}, but the caller presented {binding!r}; the "
                "artifact's binding is authoritative at the admission boundary"
            )
            raise WorkflowValidationError(msg)
        state = self._states.get(class_id)
        edge = _commit_edge(predecessor, commit_stage)
        provider_id = class_id if class_id in self._providers else None
        if state is None or state.state != RUNTIME_CLASS_VERIFIED:
            stale = state is not None and state.state == RUNTIME_CLASS_DIRTY
            detail = (
                "was invalidated after its last verification"
                if stale
                else "has never been verified on this path"
            )
            msg = (
                f"commit '{commit_stage}' for class '{class_id}': the class {detail}; "
                "no current verifier evidence is accepted"
            )
            diagnostic = "NIR-EC014"
            # A stale class still names the version its last accepted evidence
            # carried, so the denial reports the comparison the commit needed
            # (spec §8.4; review round 11). A never-verified class has none.
            expected_version = state.last_subject_version if state is not None and stale else None
            # Construct the denial before recording the decision: a trace-sink
            # failure while recording must not replace the denial the runtime
            # decided on, or the run would terminate with no terminal record
            # (review round 11).
            denial = self._denial(
                diagnostic,
                msg,
                class_id=class_id,
                binding=effective_binding,
                provider_id=provider_id,
                commit_edge=edge,
                observed=state.state if state is not None else RUNTIME_CLASS_NONE,
                expected_subject_version=expected_version,
            )
            self._record_commit_decision(
                class_id=class_id,
                binding=effective_binding,
                outcome="denied",
                diagnostic=diagnostic,
                expected_subject_version=expected_version,
                observed_subject_version=None,
                note_on=denial,
            )
            raise denial
        self._require_passing_verdict(
            class_id,
            state,
            commit_stage=commit_stage,
            edge=edge,
            binding=effective_binding,
            provider_id=provider_id,
        )
        if self._store is None:
            return _PreparedAdmission(
                class_id=class_id,
                binding=effective_binding,
                slot=AdmittedSubject(class_id=class_id, subject_version=None),
            )
        evidence = state.evidence
        if evidence is None:  # pragma: no cover - verified implies evidence
            diagnostic = "NIR-EC014"
            denial = self._denial(
                diagnostic,
                f"commit '{commit_stage}' for class '{class_id}' has no bound evidence",
                class_id=class_id,
                binding=effective_binding,
                provider_id=provider_id,
                commit_edge=edge,
            )
            self._record_commit_decision(
                class_id=class_id,
                binding=effective_binding,
                outcome="denied",
                diagnostic=diagnostic,
                note_on=denial,
            )
            raise denial
        if effective_binding == COMMIT_BINDING_LIVE_ADMISSION:
            # Live admission is the explicitly weaker compatibility mode: the
            # runtime recomputes the live subject version from the trusted root
            # immediately before entry and requires equality with the accepted
            # evidence version (spec §8.3). A workflow or model value is never
            # an input: the root mapping is trusted host configuration, so a
            # presented candidate is refused rather than ignored.
            if candidate is not None:
                msg = (
                    f"commit stage '{commit_stage}' declares the live_admission "
                    "binding; the runtime recomputes the live subject version from "
                    "trusted host configuration, so no candidate input is accepted"
                )
                raise WorkflowValidationError(msg)
            provider = self._providers.get(class_id)
            if provider is None:
                msg = (
                    f"NIR-EC017 class '{class_id}' has no subject provider; live "
                    "admission cannot recompute the live subject version"
                )
                raise WorkflowValidationError(msg)
            if self._host_config is None:  # pragma: no cover - providers imply host config
                msg = "live admission requires trusted host configuration"
                raise WorkflowValidationError(msg)
            try:
                admission = self._store.resolve_live_commit(class_id)
            except ContractDeniedError as exc:
                raise exc.with_commit_context(
                    class_id=class_id,
                    provider_id=provider_id,
                    expected_subject_version=evidence.subject_version,
                    commit_edge=edge,
                    binding=effective_binding,
                ) from None
        else:
            handle = candidate if candidate is not None else evidence.snapshot_handle
            try:
                admission = self._store.resolve_commit(class_id, handle)
            except ContractDeniedError as exc:
                raise exc.with_commit_context(
                    class_id=class_id,
                    provider_id=provider_id,
                    expected_subject_version=evidence.subject_version,
                    commit_edge=edge,
                    binding=effective_binding,
                ) from None
        return _PreparedAdmission(
            class_id=class_id,
            binding=effective_binding,
            slot=AdmittedSubject(
                class_id=class_id,
                subject_version=admission.subject_version,
                snapshot_handle=admission.snapshot_handle,
            ),
            store_admission=admission,
        )

    def _require_passing_verdict(
        self,
        class_id: str,
        state: _ClassState,
        *,
        commit_stage: str,
        edge: str,
        binding: str | None,
        provider_id: str | None,
    ) -> None:
        """Deny admission unless the current designated verdict is literally ``True``.

        Revision Change A: a completed verifier is not enough; its designated
        verdict field must be the JSON boolean ``true`` in the current
        evidence. For a version-bound class the value is read from the store's
        canonical, snapshot-bound evidence record (``result_fields``), never
        from a workflow or model value; a freshness-only class uses the value
        captured at verifier completion. Anything else (``False``, a missing
        field, ``1``, ``"true"``) is denied with ``NIR-EC027`` before the
        commit body runs, and the denial is traced like every other denial.
        """
        verifier_id = state.verifier_id
        spec = self._stages.get(verifier_id) if verifier_id is not None else None
        field = spec.verdict if spec is not None else None
        if state.evidence is not None and field is not None:
            value = state.evidence.result_fields.get(field)
        else:
            value = state.verdict_value
        if field is not None and value is True:
            return
        diagnostic = "NIR-EC027"
        msg = (
            f"commit '{commit_stage}' for class '{class_id}': designated verdict "
            f"'{verifier_id}.{field}' is {value!r}, not true; a completed verifier "
            "with a non-passing verdict cannot admit a commit"
        )
        denial = self._denial(
            diagnostic,
            msg,
            class_id=class_id,
            binding=binding,
            provider_id=provider_id,
            commit_edge=edge,
            observed=f"verdict={value!r}",
            expected_subject_version=(
                state.evidence.subject_version if state.evidence is not None else None
            ),
        )
        self._record_commit_decision(
            class_id=class_id,
            binding=binding,
            outcome="denied",
            diagnostic=diagnostic,
            expected_subject_version=(
                state.evidence.subject_version if state.evidence is not None else None
            ),
            observed_subject_version=None,
            note_on=denial,
        )
        raise denial

    def _commit_prepared(
        self, prepared: Mapping[str, _PreparedAdmission], *, commit_stage: str
    ) -> dict[str, AdmittedSubject]:
        """Commit a fully resolved batch and emit one admitted decision each.

        Called only after every class in ``prepared`` resolved without denial
        (and only from within :meth:`admit_batch`/``admit``). Every decision is
        recorded before any admission state is written, so a failure while
        recording (a trace sink or store error) leaves no class in the
        runtime's admitted record and no admitted slot: a terminal
        ``admitted`` result can never report a partially recorded batch
        (spec §8.3.1 step 2). Only the batch's own provisional admitted
        records are rolled back on failure: a reentrant decision the host
        enforced while a write was in flight (for example an invalidation,
        or the denial that then aborts the batch) keeps its record and the
        ledger is renumbered around it (W2 P7 review round 8). A host-only
        sink without a ledger cannot be rolled back; its prefix remains a
        host-side observation only.
        """
        self._require_open()
        store = self._store
        if store is None:  # pragma: no cover - store admission implies store
            for class_id, item in prepared.items():
                if item.store_admission is not None:
                    msg = (
                        f"prepared admission for class '{class_id}' has a store "
                        "admission but the run has no snapshot store"
                    )
                    raise WorkflowValidationError(msg)
        store = cast("SnapshotStore", store)
        # Record every class's decision first. If recording class k raises,
        # ``_admissions`` and the returned slots stay untouched, so
        # ``result("admitted")`` reports no class. Each write's record index
        # is captured before the call: the admitted record lands at that
        # index, while any reentrant record lands after it and is preserved.
        # A denial appended by ``record_admitted`` is not an admitted record
        # and is kept (review round 8).
        provisional: list[int] = []
        current: int | None = None
        try:
            for class_id, item in prepared.items():
                current = trace_record_count(self._trace)
                if item.store_admission is not None:
                    store.record_admitted(class_id, item.store_admission)
                else:
                    # A freshness-only commit has no store to record its decision,
                    # so the runtime records the admitted decision itself (spec
                    # §8.2 requirement 7).
                    self._record_commit_decision(
                        class_id=class_id,
                        binding=item.binding,
                        outcome="admitted",
                    )
                if current is not None:
                    provisional.append(current)
        except BaseException:
            rollback = list(provisional)
            if current is not None and trace_record_is_admitted(self._trace, current):
                rollback.append(current)
            discard_trace_records(self._trace, rollback)
            raise
        # Only now, with every decision recorded, write the runtime-owned
        # admission state the terminal result and the commit body derive from.
        slots: dict[str, AdmittedSubject] = {}
        for class_id, item in prepared.items():
            self._admissions[class_id] = item.slot.subject_version
            # The admitting stage is part of the admission state: only this
            # stage's declared publication may consume the slot (review round
            # 16).
            self._admission_stages[class_id] = commit_stage
            if item.slot.snapshot_handle is not None:
                # Keep the opaque token private: the publication mediator reads
                # it from here, never from a caller-supplied value.
                self._admitted_handles[class_id] = item.slot.snapshot_handle
            slots[class_id] = item.slot
        return slots

    def publish(self, *, stage_id: str) -> EffectRecord:
        """Execute the stage's declared ``fs.publish_snapshot`` for its class.

        The destination and subject come from the artifact's own
        ``PublishSnapshotSpec``, and the opaque handle comes from the
        runtime's private admission record, so no workflow, model, or DSL
        value can redirect a publication. The stage must have admitted its
        class in this run (not merely find an admission a different commit
        stage made); a stage without a declared publication, or one whose
        class was not admitted by this stage, is refused rather than
        dispatched.
        """
        self._require_open()
        stage_spec = self._require_commit_stage(stage_id)
        publish_spec = stage_spec.publish
        if publish_spec is None:
            msg = f"commit stage '{stage_id}' declares no fs.publish_snapshot execution"
            raise WorkflowValidationError(msg)
        class_id = publish_spec.subject
        if class_id not in stage_spec.commit_requires:
            msg = (
                f"publish_snapshot subject '{class_id}' is not in commit_requires "
                f"for stage '{stage_id}'"
            )
            raise WorkflowValidationError(msg)
        admitting_stage = self._admission_stages.get(class_id)
        if admitting_stage != stage_id:
            # Admission is bound to the stage that made it. The generated run
            # loop always admits and publishes the current stage, but the
            # public boundary must not let a second commit stage publish an
            # admission it did not make (review round 16).
            msg = (
                f"stage '{stage_id}' cannot publish class '{class_id}': the class "
                f"was admitted by stage '{admitting_stage}'"
            )
            raise WorkflowValidationError(msg)
        handle = self._admitted_handles.get(class_id)
        if handle is None:
            msg = (
                f"stage '{stage_id}' cannot publish class '{class_id}': the class "
                "has no admitted snapshot for this run"
            )
            raise WorkflowValidationError(msg)
        store = self._store
        mediator = self._publication_mediator
        if store is None or mediator is None:  # pragma: no cover - built together
            msg = "commit-bound publication requires the run's snapshot store and mediator"
            raise WorkflowValidationError(msg)
        destination = _publish_destination(publish_spec.path)
        return mediator.publish(
            stage_id=stage_id,
            snapshot=store.publication_payload(handle),
            destination=destination,
        )

    def record_commit_error(
        self,
        *,
        diagnostic: str,
        binding: str | None,
        note_on: BaseException | None = None,
    ) -> bool:
        """Record a post-admission commit failure for every admitted class.

        A failure after admission cannot be a denial: the admission decision
        was already recorded, and spec §8.3.1 step 7 requires the terminal
        ``error`` record to preserve the admitted classes. The error decision
        is recorded alongside the admitted one so the trace shows both, and
        the diagnostic (``NIR-EC021``) names the failure the ABI table has no
        more specific code for.

        Every admitted class is attempted even when an earlier write fails, so
        a host-sink failure cannot drop a later class's error decision. A
        class whose error decision did not reach the archive ledger leaves the
        decision set incomplete, and the caller must refuse archive
        finalization (W2 P7 review round 15). Returns ``True`` when every
        error decision reached the trace sink (or there is no sink).
        ``note_on`` marks an already-authoritative failure: each lost write
        becomes a note on it instead of an exception out of this boundary;
        without ``note_on`` the first failure is raised after every class has
        been attempted.
        """
        if self._trace is None:
            return True
        failures: list[BaseException] = []
        complete = True
        for class_id in self._admissions:
            before = trace_record_count(self._trace)
            try:
                self._record_commit_decision(
                    class_id=class_id,
                    binding=binding,
                    outcome="error",
                    diagnostic=diagnostic,
                )
            except BaseException as trace_exc:
                # Cancellation must not drop the later classes' decisions
                # either (W2 P7 review round 14's rule).
                failures.append(trace_exc)
                if before is not None and trace_record_count(self._trace) == before:
                    # The archive ledger did not append the error decision, so
                    # the decision set is not provably complete.
                    complete = False
                if note_on is not None:
                    note_on.add_note(f"contract trace error-decision write failed: {trace_exc!r}")
        if failures and note_on is None:
            raise failures[0]
        return complete

    def result(
        self,
        *,
        status: Literal["admitted", "exited", "denied", "error"],
        diagnostic: str | None = None,
        effects: tuple[EffectRecord, ...] = (),
    ) -> CommitResult:
        """Build the terminal ``agent-workflow.commit-result/v1`` record.

        A plain ``@exit`` returns ``exited`` with an empty classes map; a
        logical or published commit returns ``admitted`` with each admitted
        class's subject version and verifying stage; a denied commit returns
        ``denied`` with the identifier that caused it; and a failure after
        admission returns ``error`` with the admitted classes preserved and
        the commit-bound dispatches in order (already-dispatched effects, plus
        a failed effect record for a publication failure) in ``effects``
        (spec §8.3.1 step 7).

        ``classes`` is projected from :attr:`_admissions`, the runtime's own
        record of what it admitted — immutable subject-version strings that no
        workflow value and no commit-stage handler can reach — so the terminal
        record cannot be forged. The mapping on the stage's ``ToolContext`` is
        a frozen mapping of fresh copies exposed for the commit body only.
        """
        classes: dict[str, ClassCommitOutcome] = {}
        if status in ("admitted", "error"):
            for class_id, subject_version in self._admissions.items():
                state = self._states.get(class_id)
                classes[class_id] = ClassCommitOutcome(
                    subject_version=subject_version,
                    verifier=state.verifier_id if state is not None else None,
                )
        return CommitResult(
            status=status,
            run_id=self.run_id,
            ir_sha256=self.contract.ir_sha256,
            classes=MappingProxyType(classes),
            effects=effects,
            diagnostic=diagnostic,
        )

    def _record_commit_decision(
        self,
        *,
        class_id: str,
        binding: str | None,
        outcome: str,
        diagnostic: str | None = None,
        expected_subject_version: str | None = None,
        observed_subject_version: str | None = None,
        note_on: BaseException | None = None,
    ) -> None:
        """Record a pre-store commit decision on the optional trace sink.

        The snapshot store records every admission it decides itself. A denial
        the runtime reaches before consulting the store (a stale or unverified
        class) would otherwise leave no ``commit_decision`` record even though
        the runtime enforced the decision, so it is recorded here against the
        class's provider schema and canonicalizer. The recorded binding is the
        stage's declared binding as-is: a freshness-only commit has no binding,
        and tracing ``snapshot_handle`` for it would disagree with both the
        contract and the raised denial.

        ``note_on`` is set when this write records a decision that is already
        represented by a runtime-owned exception (a denial): a trace-sink
        failure must not replace that decision and drop its terminal record,
        so the lost write becomes a note on the exception instead of an
        exception out of the boundary (review round 11). Without ``note_on``
        the failure propagates and the decision is not committed.
        """
        if self._trace is None:
            return
        provider = self._providers.get(class_id)
        before = trace_record_count(self._trace)
        try:
            self._trace.commit_decision(
                class_id=class_id,
                binding=binding,
                outcome=outcome,
                schema=SUBJECT_SCHEMA_ID,
                canonicalizer_version=(
                    provider.canonicalizer_version if provider is not None else CANONICALIZER_NM1
                ),
                diagnostic=diagnostic,
                expected_subject_version=expected_subject_version,
                observed_subject_version=observed_subject_version,
            )
        except Exception as trace_exc:
            if note_on is None:
                raise
            # The denial stays authoritative, but a record the archive ledger
            # did not receive leaves the decision set incomplete: the run must
            # refuse finalization rather than write an archive that omits an
            # enforced denial (W2 P7 review round 17).
            if decision_record_lost(self._trace, before):
                self._mark_lost_decision()
            note_on.add_note(f"contract trace decision write failed: {trace_exc!r}")

    def _mark_lost_decision(self) -> None:
        """Mark the run's archive incomplete after a suppressed lost write."""
        if self._on_lost_decision is not None:
            self._on_lost_decision()

    def _build_effect_mediator(self, trace: ContractEventSink | None) -> EffectMediator | None:
        """Build exact-effect mediation from the generated artifact, if any.

        An artifact that carries confirmation bindings but no closed profile
        set is malformed: building no mediator would fall back to ordinary
        boolean confirmation, which is the silent downgrade the closed-profile
        requirement forbids (spec §§8.4-8.5).
        """
        if not self.contract.effect_profiles:
            if self.contract.confirmations:
                msg = (
                    "the contract carries confirmation bindings but no effect profiles; "
                    "refusing to fall back to boolean confirmation"
                )
                raise WorkflowValidationError(msg)
            return None
        if self._host_config is None or self._host_config.effect_workspace_root is None:
            # ``WorkflowRuntime`` already refuses a contract that needs effect
            # canonicalization without the trusted root; this is a structural
            # guard for direct construction.
            msg = "generated effect profiles require the trusted effect workspace root"
            raise WorkflowValidationError(msg)
        return EffectMediator(
            run_id=self.run_id,
            ir_sha256=self.contract.ir_sha256,
            workspace_root=self._host_config.effect_workspace_root,
            trace=trace,
            profiles=self.contract.effect_profiles,
            confirmations={
                item.policy_id: item.confirmation for item in self.contract.confirmations
            },
            on_denial=self._note_runtime_origin,
            on_lost_decision=self._on_lost_decision,
        )

    def _build_publication_mediator(
        self, trace: ContractEventSink | None
    ) -> PublicationMediator | None:
        """Build the atomic publication mediator when a stage publishes.

        Publication normalizes its destination under the same trusted effect
        workspace root effect canonicalization uses, so an artifact that
        declares a publication without that host configuration is malformed
        and refused before any run starts (execution plan §3.5).
        """
        if not any(stage.publish is not None for stage in self.contract.stages):
            return None
        if self._host_config is None or self._host_config.effect_workspace_root is None:
            msg = "commit-bound publication requires the trusted effect workspace root"
            raise WorkflowValidationError(msg)
        return PublicationMediator(
            run_id=self.run_id,
            ir_sha256=self.contract.ir_sha256,
            workspace_root=self._host_config.effect_workspace_root,
            trace=trace,
            on_contract_error=self._note_runtime_origin,
            on_lost_decision=self._on_lost_decision,
        )


def _publish_destination(expr: ExprSpec) -> str:
    """Resolve a ``PublishSnapshotSpec`` destination literal.

    The IR validator pins the destination to a single-line ``path`` string
    literal; re-checking the shape here keeps a hand-built contract from
    smuggling a non-literal destination into the mediator, which normalizes
    and validates the value itself.
    """
    if expr.kind != "literal" or expr.type != "path" or not isinstance(expr.value, str):
        msg = (
            "NIR-EC019 publish_snapshot destination must be a single-line string "
            "literal of type 'path'"
        )
        raise WorkflowValidationError(msg)
    return expr.value


def _contract_classes(contract: ContractSpec) -> list[str]:
    """Every class the contract names, in stable order."""
    classes: set[str] = {provider.provider_id for provider in contract.subject_providers}
    for stage in contract.stages:
        classes.update(stage.invalidates)
        classes.update(stage.commit_requires)
        # Already a plain tuple of str: ``_validate_contract_stage_roles``
        # (``_normalized_preserves``) runs before this on every path.
        classes.update(stage.preserves)
        if stage.verifier_for is not None:
            classes.add(stage.verifier_for)
    return sorted(classes)


def _validate_contract_features(contract: ContractSpec) -> None:
    """Reject ``required_features`` this runtime cannot enforce.

    The list is the runtime's enforcement gate and mirrors the frozen IR
    validator rules: only implemented identifiers are accepted (``NIR-EC011``),
    the list must be sorted and unique, and ``version_bound_subjects/v1``
    requires ``obligation_freshness/v1`` (both ``NIR-EC008``).
    """
    unknown = sorted(set(contract.required_features) - RUNTIME_SUPPORTED_FEATURES)
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        msg = (
            f"NIR-EC011 runtime cannot preserve required feature(s) {names}; an "
            "unrecognized feature would run with less enforcement than the artifact "
            "declares"
        )
        raise WorkflowValidationError(msg)
    if list(contract.required_features) != sorted(set(contract.required_features)):
        msg = "NIR-EC008 required_features must be sorted and unique"
        raise WorkflowValidationError(msg)
    if (
        CONTRACT_FEATURE_VERSION_BOUND in contract.required_features
        and CONTRACT_FEATURE_FRESHNESS not in contract.required_features
    ):
        msg = (
            f"NIR-EC008 '{CONTRACT_FEATURE_VERSION_BOUND}' requires '{CONTRACT_FEATURE_FRESHNESS}'"
        )
        raise WorkflowValidationError(msg)


def _validate_contract_stage_roles(contract: ContractSpec) -> None:
    """Validate contract roles that do not need the workflow manifest.

    Shared by ``WorkflowRuntime`` (full validation before a run starts) and
    :class:`ContractEnforcement` (the public admission boundary), so direct
    construction cannot accept a binding or operation the generated runtime
    would refuse. Manifest-dependent checks (stage existence, verifier writes,
    and policy bindings) stay in the caller.
    """
    version_bound = CONTRACT_FEATURE_VERSION_BOUND in contract.required_features
    seen_stages: set[str] = set()
    seen_verifiers: dict[str, str] = {}
    # A designated verdict is required for every class a protected commit
    # consumes (revision Change A); a verifier no commit relies on needs none.
    committed_classes = {
        class_id for stage_spec in contract.stages for class_id in stage_spec.commit_requires
    }
    for stage_spec in contract.stages:
        # A duplicate stage id would make the runtime's role map last-wins, so a
        # later entry could silently replace a protected role with an inert one
        # (execution plan §3.5). Refuse the shape before any map is built.
        if stage_spec.stage_id in seen_stages:
            msg = (
                f"contract declares duplicate stage id '{stage_spec.stage_id}'; a "
                "last-wins role map would silently drop enforcement for one of them"
            )
            raise WorkflowValidationError(msg)
        seen_stages.add(stage_spec.stage_id)
        # Repeated role classes are a malformed contract, not a set to collapse:
        # the compiler rejects them as ``NIR-EC001``, and the boundary's own
        # class maps are keyed by class id, so a duplicate would silently drop
        # one declared role (for example in ``admit_batch``'s batch). Mirror
        # the compiler rather than trusting the hand-built shape.
        seen_invalidates: set[str] = set()
        for class_id in stage_spec.invalidates:
            if class_id in seen_invalidates:
                msg = (
                    f"NIR-EC001 stage '{stage_spec.stage_id}' declares duplicate "
                    f"invalidated class '{class_id}'"
                )
                raise WorkflowValidationError(msg)
            seen_invalidates.add(class_id)
        seen_commits: set[str] = set()
        for class_id in stage_spec.commit_requires:
            if class_id in seen_commits:
                msg = (
                    f"NIR-EC001 stage '{stage_spec.stage_id}' declares duplicate "
                    f"commit class '{class_id}'"
                )
                raise WorkflowValidationError(msg)
            seen_commits.add(class_id)
        # Both released admission bindings are implemented (P9):
        # ``snapshot_handle`` commits the exact evidence-named snapshot and
        # ``live_admission`` adds the weaker admission-time equality gate.
        # A hand-built contract cannot reach an unknown binding by omitting
        # the feature list, and ``fs.publish_snapshot`` (P6) is implemented,
        # but only for a version-bound protected commit whose subject is
        # admitted.
        _validate_stage_operation(stage_spec, version_bound=version_bound)
        _validate_stage_preserves(stage_spec)
        # A verifier cannot invalidate the class it verifies: the transfer
        # order in the runtime applies invalidation before verification, so
        # such a declaration would silently cancel its own evidence (spec §2,
        # ``NIR-EC002``). Static validation rejects it; the runtime refuses a
        # hand-built contract too.
        if (
            stage_spec.verifier_for is not None
            and stage_spec.verifier_for in stage_spec.invalidates
        ):
            msg = (
                f"verifier stage '{stage_spec.stage_id}' invalidates the class it "
                f"verifies ('{stage_spec.verifier_for}')"
            )
            raise WorkflowValidationError(msg)
        # One verifier per class, mirroring the compiler's ``NIR-EC002``: the
        # boundary keys verifier entries by class, so an ambiguous pairing
        # would make "the declared verifier" undefined.
        if stage_spec.verifier_for is None and stage_spec.verdict is not None:
            msg = (
                f"NIR-EC024 stage '{stage_spec.stage_id}' names verdict "
                f"'{stage_spec.verdict}' but verifies no class"
            )
            raise WorkflowValidationError(msg)
        if (
            stage_spec.verifier_for is not None
            and stage_spec.verifier_for in committed_classes
            and (
                not isinstance(stage_spec.verdict, str)  # type: ignore[reportUnnecessaryIsInstance]
                or not stage_spec.verdict
            )
        ):
            # Admission checks the designated verdict; a verifier without one
            # would leave nothing to check, so it is refused rather than
            # degraded to "completed means passed".
            msg = (
                f"NIR-EC024 verifier stage '{stage_spec.stage_id}' for class "
                f"'{stage_spec.verifier_for}' names no designated verdict"
            )
            raise WorkflowValidationError(msg)
        if stage_spec.verifier_for is not None:
            previous = seen_verifiers.get(stage_spec.verifier_for)
            if previous is not None:
                msg = (
                    f"NIR-EC002 duplicate verifier for class '{stage_spec.verifier_for}': "
                    f"stages '{previous}' and '{stage_spec.stage_id}'"
                )
                raise WorkflowValidationError(msg)
            seen_verifiers[stage_spec.verifier_for] = stage_spec.stage_id
    # Version-bound fields are only meaningful with the governing feature; a
    # hand-built artifact that declares providers, effect profiles, or exact
    # confirmation bindings without it is malformed, and honoring the fields
    # would be an undeclared extension of the released freshness semantics.
    if (
        contract.subject_providers or contract.effect_profiles or contract.confirmations
    ) and not version_bound:
        msg = (
            "subject providers, effect profiles, and confirmation bindings require "
            f"the '{CONTRACT_FEATURE_VERSION_BOUND}' feature"
        )
        raise WorkflowValidationError(msg)
    # Enforcement is gated on ``required_features``; a hand-built artifact that
    # carries obligation roles but no feature would otherwise run with no
    # invalidation, verifier, or commit enforcement at all.
    if contract.stages and CONTRACT_FEATURE_FRESHNESS not in contract.required_features:
        msg = (
            f"contract stage roles require the '{CONTRACT_FEATURE_FRESHNESS}' feature; "
            "an artifact without it would run with no obligation enforcement"
        )
        raise WorkflowValidationError(msg)
    for stage_spec in contract.stages:
        if stage_spec.commit_requires:
            if not version_bound:
                if stage_spec.commit_binding is not None:
                    msg = (
                        f"a commit binding requires the '{CONTRACT_FEATURE_VERSION_BOUND}' feature"
                    )
                    raise WorkflowValidationError(msg)
            elif stage_spec.commit_binding not in (
                COMMIT_BINDING_SNAPSHOT_HANDLE,
                COMMIT_BINDING_LIVE_ADMISSION,
            ):
                # A missing or unknown binding must deny rather than fall
                # through to snapshot admission (spec §8.4, NIR-EC010).
                msg = (
                    f"NIR-EC010: version-bound commit stage '{stage_spec.stage_id}' "
                    f"must bind '{COMMIT_BINDING_SNAPSHOT_HANDLE}' or "
                    f"'{COMMIT_BINDING_LIVE_ADMISSION}', got "
                    f"{stage_spec.commit_binding!r}; a missing or unknown commit "
                    "binding would silently fall back to snapshot admission"
                )
                raise WorkflowValidationError(msg)
        elif stage_spec.commit_binding is not None:
            msg = (
                f"NIR-EC010: stage '{stage_spec.stage_id}' declares a commit binding "
                "without 'commit_requires'"
            )
            raise WorkflowValidationError(msg)


def _normalized_preserves(stage_spec: ContractStageSpec) -> tuple[str, ...]:
    """Return ``stage_spec.preserves`` as a plain tuple of plain ``str``.

    The one normalisation every consumer uses (loader role comparison, class
    set, run-loop gate), so no consumer can see a different value from the
    others. Anything other than an exact ``tuple`` of non-empty exact ``str``
    is refused: a ``tuple`` subclass could, for example, be falsy while
    carrying classes, which would switch the run-time check off while the
    loader's role comparison still matched (review F5).
    """
    value: object = stage_spec.preserves
    if type(value) is not tuple:
        msg = (
            f"NIR-EC025 stage '{stage_spec.stage_id}' preserves must be a plain tuple of "
            f"class ids, got {type(value).__name__}"
        )
        raise WorkflowValidationError(msg)
    items = cast("tuple[object, ...]", value)
    if any(type(c) is not str or not c for c in items):
        msg = f"NIR-EC025 stage '{stage_spec.stage_id}' preserves a malformed class id"
        raise WorkflowValidationError(msg)
    return tuple(cast("tuple[str, ...]", items))


def _validate_stage_preserves(stage_spec: ContractStageSpec) -> None:
    """Mirror the compiler's ``NIR-EC025`` shape rules for ``preserves``.

    The run loop digests exactly these classes around the stage body, so a
    hand-built contract must carry them in the compiler's sorted, unique form,
    disjoint from ``invalidates`` and without the verifier's own class.
    """
    preserves = _normalized_preserves(stage_spec)
    if not preserves:
        return
    if list(preserves) != sorted(set(preserves)):
        msg = (
            f"NIR-EC025 stage '{stage_spec.stage_id}' preserves {list(preserves)!r}; the "
            "list must be sorted and unique"
        )
        raise WorkflowValidationError(msg)
    overlap = sorted(set(preserves) & set(stage_spec.invalidates))
    if overlap:
        msg = f"NIR-EC025 stage '{stage_spec.stage_id}' both invalidates and preserves {overlap!r}"
        raise WorkflowValidationError(msg)
    if stage_spec.verifier_for is not None and stage_spec.verifier_for in preserves:
        msg = (
            f"NIR-EC025 verifier stage '{stage_spec.stage_id}' preserves its own class "
            f"'{stage_spec.verifier_for}'"
        )
        raise WorkflowValidationError(msg)


def _validate_contract_classes_and_confirmations(contract: ContractSpec) -> None:
    """Validate class/provider and confirmation/profile consistency.

    These checks need no workflow manifest, so the public
    :class:`ContractEnforcement` boundary runs them too: every provider must
    name a verification class (mirroring the compiler's ``NIR-EC001``) and
    there is exactly one provider per class (``NIR-EC017``); every
    confirmation must be ``exact_descriptor``-bound with a non-empty, sorted,
    unique profile-id set (``NIR-EC018``); every declared profile must match
    the frozen catalog definition and name a catalog operation; every
    confirmation profile id must be declared in the artifact's own closed
    ``effect_profiles`` set; and a confirmation must declare exactly the
    catalog's closed profile set for its capability (spec §8.4: a set omitting
    any catalog profile of a confirmation-reached capability is invalid). A
    malformed confirmation would otherwise run with no mediator (or no
    matching profile) and degrade to boolean confirmation (``NIR-EC018``/
    silent downgrade).
    """
    if CONTRACT_FEATURE_VERSION_BOUND not in contract.required_features:
        return
    verifier_classes = {
        stage.verifier_for for stage in contract.stages if stage.verifier_for is not None
    }
    seen_providers: set[str] = set()
    for provider in contract.subject_providers:
        if provider.provider_id in seen_providers:
            msg = (
                f"class '{provider.provider_id}' has more than one subject provider "
                "in the generated contract"
            )
            raise WorkflowValidationError(msg)
        seen_providers.add(provider.provider_id)
        if provider.provider_id not in verifier_classes:
            msg = (
                f"subject provider '{provider.provider_id}' names no verification class; "
                "a provider must own a class a verifier declares (NIR-EC001)"
            )
            raise WorkflowValidationError(msg)
    for class_id in _contract_classes(contract):
        if class_id not in seen_providers:
            msg = f"class '{class_id}' has no subject provider in the generated contract"
            raise WorkflowValidationError(msg)
    declared_profiles = {profile.profile_id: profile for profile in contract.effect_profiles}
    profile_ids = [profile.profile_id for profile in contract.effect_profiles]
    duplicates = sorted(
        {profile_id for profile_id in profile_ids if profile_ids.count(profile_id) > 1}
    )
    if duplicates:
        msg = f"NIR-EC018 duplicate effect profile(s): {', '.join(duplicates)}"
        raise WorkflowValidationError(msg)
    if profile_ids != sorted(profile_ids):
        msg = "NIR-EC018 effect_profiles must be sorted by profile_id"
        raise WorkflowValidationError(msg)
    for profile in contract.effect_profiles:
        # The mediator resolves artifact profiles, so a hand-built manifest
        # must not be able to restate the canonicalization contract: every
        # profile must be a catalog operation with the frozen definition
        # (spec §8.4, NIR-EC018). This also guarantees the catalog lookup used
        # for the confirmation-set check below is well defined.
        catalog = get_effect_profile(profile.profile_id)
        if catalog is None:
            msg = (
                f"effect profile '{profile.profile_id}' is not a catalog operation; "
                "the runtime has no canonicalizer for it"
            )
            raise WorkflowValidationError(msg)
        if (
            profile.capability != catalog.capability
            or profile.tool_id != catalog.tool_id
            or tuple(profile.protected_params) != tuple(catalog.protected_params)
            or profile.canonicalizer_version != catalog.canonicalizer_version
            or profile.binding != catalog.binding
        ):
            msg = (
                f"effect profile '{profile.profile_id}' does not match the frozen "
                "catalog definition; a hand-built manifest cannot restate the "
                "mediation contract"
            )
            raise WorkflowValidationError(msg)
    for item in contract.confirmations:
        confirmation = item.confirmation
        if confirmation.binding != CONFIRMATION_BINDING_EXACT_DESCRIPTOR:
            msg = (
                f"confirmation for policy '{item.policy_id}' must bind "
                f"'{CONFIRMATION_BINDING_EXACT_DESCRIPTOR}', got {confirmation.binding!r}; "
                "silent downgrade to boolean confirmation is forbidden"
            )
            raise WorkflowValidationError(msg)
        if not confirmation.profile_ids:
            msg = (
                f"confirmation for policy '{item.policy_id}' must declare at least one "
                "effect profile"
            )
            raise WorkflowValidationError(msg)
        if tuple(confirmation.profile_ids) != tuple(sorted(set(confirmation.profile_ids))):
            msg = (
                f"confirmation for policy '{item.policy_id}' profile_ids must be sorted and unique"
            )
            raise WorkflowValidationError(msg)
        for profile_id in confirmation.profile_ids:
            if profile_id not in declared_profiles:
                msg = (
                    f"confirmation for policy '{item.policy_id}' names effect profile "
                    f"'{profile_id}' which the artifact does not declare; silent "
                    "downgrade to boolean confirmation is forbidden"
                )
                raise WorkflowValidationError(msg)
        capabilities = {
            declared_profiles[profile_id].capability for profile_id in confirmation.profile_ids
        }
        if len(capabilities) != 1:
            msg = (
                f"confirmation for policy '{item.policy_id}' mixes effect-profile "
                f"capabilities {sorted(capabilities)}"
            )
            raise WorkflowValidationError(msg)
        capability = next(iter(capabilities))
        expected = tuple(
            sorted(profile.profile_id for profile in effect_profiles_for_capability(capability))
        )
        if tuple(confirmation.profile_ids) != expected:
            # A confirmation that names only part of the catalog would show the
            # user a descriptor set the compiler contract never described
            # (spec §8.4: an `effect_profiles` set omitting any catalog profile
            # of a confirmation-reached capability is invalid).
            missing = sorted(set(expected) - set(confirmation.profile_ids))
            extra = sorted(set(confirmation.profile_ids) - set(expected))
            msg = (
                f"confirmation for policy '{item.policy_id}' must declare exactly the "
                f"catalog profile set {list(expected)}; missing {missing}, extra {extra}"
            )
            raise WorkflowValidationError(msg)


def _validate_contract_providers(contract: ContractSpec) -> None:
    """Validate provider kind and full ``nm1`` shape before a run starts.

    ``subjects.validate_provider`` runs during snapshot capture, so a
    hand-built artifact whose run exits before its verifier would otherwise
    never validate its providers (the compiler's ``python_target_support()``
    check is bypassed too). The boundary mirrors both: an unsupported kind is
    ``NIR-EC011`` (the compiler rejects it the same way) and a malformed
    supported provider is ``NIR-EC009``.
    """
    for provider in contract.subject_providers:
        if provider.kind not in RUNTIME_SUPPORTED_PROVIDER_KINDS:
            msg = (
                f"NIR-EC011 runtime cannot canonicalize provider kind "
                f"'{provider.kind}' for class '{provider.provider_id}'; the Python "
                "target supports 'source_tree' only"
            )
            raise WorkflowValidationError(msg)
        validate_provider(provider)


def _validate_mediator_operation_shape(manifest: WorkflowManifest) -> None:
    """Reject a model-visible mediator operation in any manifest.

    ``fs.publish_snapshot`` is dispatched by the runtime's publication
    mediator, never by a stage handler: no stage may require it, and it must
    never be lowered to a tool execution (spec §8.3.1 step 4, ``NIR-EC019``).
    The check is unconditional so a non-contract artifact cannot smuggle the
    reserved capability into the ordinary tool registry either.
    """
    for stage in manifest.stages:
        if PUBLICATION_OPERATION in stage.requires:
            msg = (
                f"NIR-EC019 '{PUBLICATION_OPERATION}' must not appear in stage "
                f"'{stage.id}' requires; it is a mediator operation, not a "
                "model-visible capability"
            )
            raise WorkflowValidationError(msg)
        if stage.execution.kind == "tool" and stage.execution.capability == PUBLICATION_OPERATION:
            msg = (
                f"NIR-EC019 mediator operation '{PUBLICATION_OPERATION}' must not "
                f"be lowered as a tool execution on stage '{stage.id}'"
            )
            raise WorkflowValidationError(msg)


def _validate_contract_roles(contract: ContractSpec, manifest: WorkflowManifest) -> None:
    """Fail closed on contract shapes the generated runtime cannot enforce.

    Static validation rejects these artifacts, but a hand-built
    ``WorkflowRuntime`` bypasses the compiler, so the runtime re-checks the
    roles it acts on. Both released admission bindings (``snapshot_handle``
    and the weaker ``live_admission`` equality check) are implemented; a
    declared ``fs.publish_snapshot`` must
    carry the same mediator-operation shape the compiler emits (workflow-level
    capability, absent from every stage's ``requires``, no tool execution). A
    ``version_bound_subjects/v1`` artifact must provide the trusted host root
    for every class it names, and every
    ``before ... requires user.confirm`` policy must carry the
    compiler-synthesized ``exact_descriptor`` binding (no silent fallback to
    boolean confirmation).
    """
    _validate_contract_features(contract)
    _validate_contract_stage_roles(contract)
    _validate_contract_classes_and_confirmations(contract)
    _validate_contract_providers(contract)
    version_bound = CONTRACT_FEATURE_VERSION_BOUND in contract.required_features
    stages_by_id = {stage.id: stage for stage in manifest.stages}
    # Named stages must exist in the manifest, since the runtime resolves roles
    # by stage id.
    for stage_spec in contract.stages:
        if stage_spec.stage_id not in stages_by_id:
            msg = (
                f"contract names stage '{stage_spec.stage_id}' which is not in the "
                "workflow manifest"
            )
            raise WorkflowValidationError(msg)
    # Publication is a mediator operation: the compiler records it in the
    # workflow-level capabilities list for target preservation, lowers it to
    # the typed `publish_snapshot` form, and keeps it out of every stage's
    # `requires`. Re-check the same shape at the boundary so a hand-built
    # artifact cannot present a model-visible or mistyped publication
    # (mirroring the compiler's ``NIR-EC019``).
    for stage_spec in contract.stages:
        if stage_spec.publish is None:
            continue
        stage = stages_by_id[stage_spec.stage_id]
        if PUBLICATION_OPERATION not in manifest.capabilities:
            msg = (
                f"NIR-EC019 '{PUBLICATION_OPERATION}' must be recorded in the "
                f"workflow-level capabilities list for stage '{stage.id}'"
            )
            raise WorkflowValidationError(msg)
        if stage.execution.kind == "tool":
            msg = (
                f"NIR-EC019 mediator operation '{PUBLICATION_OPERATION}' must use the "
                f"typed publish_snapshot execution form, not a tool execution on "
                f"stage '{stage.id}'"
            )
            raise WorkflowValidationError(msg)
        if stage.writes:
            # Publication is a mediator-owned deterministic body: it writes
            # the admitted snapshot and produces no stage output, so a
            # declared write could never be materialized. The compiler
            # refuses the shape (`NIR-EC019`); re-check it here so a
            # hand-built artifact cannot publish and then fail output
            # validation after the external effect (review round 11).
            msg = (
                f"NIR-EC019 publication stage '{stage.id}' declares outputs; "
                "fs.publish_snapshot produces no stage output"
            )
            raise WorkflowValidationError(msg)
    if not contract.required_features:
        return
    for stage_spec in contract.stages:
        stage = stages_by_id[stage_spec.stage_id]
        if stage_spec.verifier_for is not None:
            # ``NIR-EC002``: a verifier must use deterministic tool execution.
            # A model- or prompt-driven verifier would create evidence from
            # model output, so it is refused before any run starts.
            if stage.execution.kind != "tool":
                msg = f"NIR-EC002 verifier stage '{stage.id}' must use deterministic tool execution"
                raise WorkflowValidationError(msg)
            if not stage.writes:
                msg = (
                    f"verifier stage '{stage.id}' declares no outputs; a verifier "
                    "must materialize at least one declared output"
                )
                raise WorkflowValidationError(msg)
            verdict_write = next(
                (write for write in stage.writes if write.name == stage_spec.verdict), None
            )
            if stage_spec.verdict is not None and (
                verdict_write is None or verdict_write.type != "bool" or verdict_write.optional
            ):
                msg = (
                    f"NIR-EC024 verifier stage '{stage.id}' names verdict "
                    f"'{stage_spec.verdict}', which is not a required bool output"
                )
                raise WorkflowValidationError(msg)
        if stage_spec.commit_requires and (
            stage.id not in manifest.exit_stage_ids or stage.transitions
        ):
            # ``NIR-EC003``: a protected commit is a terminal admission point.
            # A non-exit or a commit with outgoing transitions could continue
            # running after admission, so it is refused before any run starts.
            msg = (
                f"NIR-EC003 protected commit stage '{stage.id}' must be an exit "
                "with no outgoing transitions"
            )
            raise WorkflowValidationError(msg)
    if not version_bound:
        return
    confirmations = {item.policy_id: item.confirmation for item in contract.confirmations}
    declared_profiles = {profile.profile_id: profile for profile in contract.effect_profiles}
    for policy in manifest.policies:
        if policy.kind != "before":
            continue
        if not any(requirement.capability == "user.confirm" for requirement in policy.requires):
            continue
        confirmation = confirmations.get(policy.id)
        if (
            confirmation is None
            or confirmation.binding != "exact_descriptor"
            or not confirmation.profile_ids
        ):
            msg = (
                f"policy '{policy.id}' requires user confirmation but the artifact "
                "carries no compiler-synthesized exact_descriptor binding; silent "
                "downgrade to boolean confirmation is forbidden"
            )
            raise WorkflowValidationError(msg)
        for profile_id in confirmation.profile_ids:
            profile = declared_profiles[profile_id]
            if profile.capability != policy.trigger.capability:
                msg = (
                    f"confirmation for policy '{policy.id}' names effect profile "
                    f"'{profile_id}' for capability '{profile.capability}', not the "
                    f"policy's trigger capability '{policy.trigger.capability}'"
                )
                raise WorkflowValidationError(msg)


def _validate_stage_operation(stage_spec: ContractStageSpec, *, version_bound: bool) -> None:
    """Fail closed on contract operations or bindings the runtime cannot preserve.

    Both released admission bindings are implemented: ``snapshot_handle``
    commits the exact evidence-named snapshot, and ``live_admission`` adds the
    weaker admission-time live-version equality gate (spec §8.3). A declared
    ``fs.publish_snapshot`` is preserved only for a version-bound protected
    commit whose subject is in ``commit_requires``: a freshness-only artifact
    has no snapshot handle to publish, and a publication outside the commit's
    subject set would publish a class the commit never admitted (mirroring
    the compiler's ``NIR-EC019``).
    """
    if stage_spec.publish is None:
        return
    if not version_bound:
        msg = (
            f"NIR-EC019 fs.publish_snapshot requires the '{CONTRACT_FEATURE_VERSION_BOUND}' feature"
        )
        raise WorkflowValidationError(msg)
    if stage_spec.publish.subject not in stage_spec.commit_requires:
        msg = (
            f"NIR-EC019 publish_snapshot subject '{stage_spec.publish.subject}' must be "
            f"listed in commit_requires for stage '{stage_spec.stage_id}'"
        )
        raise WorkflowValidationError(msg)
    # The destination is a single-line ``path`` literal normalized under the
    # trusted workspace root. The mediator re-checks it before writing, but a
    # malformed intrinsic must fail closed at construction rather than after
    # admission (review round 16): the compiler's static validation already
    # rejects it as ``NIR-EC019``.
    destination = _publish_destination(stage_spec.publish.path)
    try:
        validate_path(destination)
    except Nm1Error as exc:
        msg = (
            f"NIR-EC019 publish_snapshot destination '{destination}' for stage "
            f"'{stage_spec.stage_id}' is not a canonical nm1 path: {exc.message}"
        )
        raise WorkflowValidationError(msg) from exc


# ---------------------------------------------------------------------------
# Run options and results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunOptions:
    max_steps: int = 64
    max_model_retries: int = 3
    max_tool_rounds: int | None = 32  # None = unlimited
    # Accepted but not enforced in Phase 2. Only max_steps is enforced.
    timeout_s: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)  # type: ignore[reportUnknownVariableType]
    reasoning: Literal["none", "raw"] = "none"


@dataclass(frozen=True)
class WorkflowState:
    current_stage_id: str
    stage_outputs: Mapping[str, Mapping[str, Any]]
    steps: int


@dataclass(frozen=True)
class WorkflowResult:
    output: Mapping[str, Any]
    state: WorkflowState
    # Present only for a contract-bearing run; a legacy workflow keeps the
    # released result shape and never fabricates a commit record.
    commit_result: CommitResult | None = None


# ---------------------------------------------------------------------------
# Stage execution boundary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StageContext:
    workflow_id: str
    stage: StageSpec
    inputs: Mapping[str, Any]
    readable_context: Mapping[str, Any]
    allowed_capabilities: frozenset[str]
    options: RunOptions
    call_tool: Callable[..., Awaitable[Any]]
    event_emitter: WorkflowEventEmitter | None = None
    # NemoTrace audit recorder (Phase 1). ``None`` disables tracing; the
    # runtime substitutes a no-op so execution paths stay identical.
    trace_recorder: Any = None
    # Runtime-only contract slots (spec §8.3.1): the verifier sandbox and the
    # admitted-subject slots. Suppressed from ``repr`` so a logged context
    # never prints a trusted absolute root or an opaque handle.
    verifier_root: Path | None = field(default=None, repr=False)
    admitted: Mapping[str, AdmittedSubject] = field(  # type: ignore[reportUnknownVariableType]
        default_factory=dict, repr=False, compare=False
    )


class StageExecutor(Protocol):
    async def execute(self, ctx: StageContext) -> Mapping[str, Any]: ...


# ---------------------------------------------------------------------------
# DeterministicStageExecutor
# ---------------------------------------------------------------------------


class DeterministicStageExecutor:
    """Executes a stage by calling one fixed capability with resolved args.

    No model call.  Routes through ``ctx.call_tool`` so policies, capability
    visibility, events, and output validation are all enforced.
    """

    def __init__(
        self,
        *,
        tools: ToolRegistry,
        tool_for_stage: Mapping[str, str],
    ) -> None:
        self._tools = tools
        self._tool_for_stage = tool_for_stage

    async def execute(self, ctx: StageContext) -> Mapping[str, Any]:
        exec_spec = ctx.stage.execution
        capability = exec_spec.capability or ""

        tool_name = self._tool_for_stage[ctx.stage.id]

        # Resolve args
        resolved_args: dict[str, Any] = {}
        for arg_name, expr in exec_spec.args.items():
            resolved_args[arg_name] = self._resolve_exec_arg(expr, ctx.inputs, ctx.readable_context)

        # Coerce catalog path args from str -> Path
        resolved_args = self._coerce_path_args(capability, resolved_args)

        # Call through ctx.call_tool (policy enforcement, events)
        result = await ctx.call_tool(capability, resolved_args, tool_name=tool_name)

        # Output normalization (§1.9)
        return self._normalize_deterministic_output(ctx.stage, result)

    @staticmethod
    def _resolve_exec_arg(
        expr: ExprSpec,
        inputs: Mapping[str, Any],
        readable_context: Mapping[str, Any],
    ) -> Any:
        """Resolve a single exec arg expression to a concrete value."""
        if expr.kind == "literal":
            return expr.value
        if expr.kind == "ref":
            if expr.ref is None:
                msg = "Exec arg expression has no ref"
                raise DataUnavailableError(msg)
            if expr.ref.kind == "input":
                name = expr.ref.name
                return inputs.get(name) if name is not None else None
            if expr.ref.kind == "node_output":
                node = expr.ref.node or ""
                field = expr.ref.field or ""
                return readable_context.get(f"{node}.{field}")
        msg = f"Unsupported exec arg expression kind '{expr.kind}'"
        raise DataUnavailableError(msg)

    @staticmethod
    def _coerce_path_args(
        capability: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        """Coerce catalog path-typed args from str to Path."""
        spec = CAPABILITY_CATALOG.get(capability)
        if spec is None:
            return args
        for param in spec.required_params:
            if param.type == CapabilityParamType.PATH and param.name in args:
                val = args[param.name]
                if isinstance(val, str):
                    args[param.name] = Path(val)
        return args

    @staticmethod
    def _normalize_deterministic_output(
        stage: StageSpec,
        result: Any,
    ) -> dict[str, Any]:
        """Normalize a deterministic tool result to stage outputs.

        Implements §1.9: empty writes → {}, Mapping → dict(), dataclass →
        asdict(), project to declared writes, coerce path str → Path.
        """
        if not stage.writes:
            return {}

        # Normalize result to a plain dict
        if isinstance(result, collections.abc.Mapping):
            raw: dict[str, Any] = dict(result)  # type: ignore[reportUnknownArgumentType]
        elif dataclasses.is_dataclass(result) and not isinstance(result, type):
            raw = dataclasses.asdict(result)
        else:
            msg = (
                f"deterministic stage '{stage.id}' requires a Mapping or "
                f"dataclass result; got {type(result).__name__}"
            )
            raise StageOutputValidationError(msg)

        # Project: keep only declared write names
        output: dict[str, Any] = {}
        for w in stage.writes:
            if w.name in raw:
                output[w.name] = raw[w.name]

        # Coerce path-typed outputs from str to Path
        for w in stage.writes:
            if w.type == "path" and w.name in output:
                val = output[w.name]
                if isinstance(val, str):
                    output[w.name] = Path(val)

        return output


# ---------------------------------------------------------------------------
# WorkflowRuntime
# ---------------------------------------------------------------------------


def _set_terminal_result(exc: BaseException, result: CommitResult | None) -> None:
    """Write the runtime-owned terminal record onto a failed run.

    ``commit_result`` is a runtime-owned channel on a failed run: the runtime
    attaches its own record when it has one and clears any attribute a
    handler or finalization failure supplied when it does not, so an
    untrusted value can never reach the caller. An exception type that
    refuses the attribute could not have carried a forged one either, so a
    refused write is ignored rather than masking the original failure
    (review round 15).
    """
    with contextlib.suppress(AttributeError):
        cast("Any", exc).commit_result = result


def _attach_terminal_result(exc: BaseException, result: WorkflowResult | None) -> None:
    """Attach a completed run's terminal record to a finalization failure.

    ``finish_run`` runs after ``run_completed`` has been emitted; if archive
    finalization then fails, the commit already happened and the caller must
    still see its terminal ``CommitResult`` (spec §8.3.1 step 7). The commit
    status stays ``admitted``: the failure is in the archive recorder, not in
    the commit, and the contract trace already holds the admitted decision
    and the publication result. The run's own record always wins over any
    ``commit_result`` attribute the finalization exception carries; a run
    whose terminal result has no contract record clears the attribute
    instead (review rounds 8 and 15).
    """
    _set_terminal_result(exc, None if result is None else result.commit_result)


def _shell_reachable(manifest: WorkflowManifest) -> bool:
    # Hand-built manifests aren't guaranteed to carry the compiler's union.
    return (
        "os.shell" in manifest.capabilities
        or any(
            "os.shell" in s.requires or s.execution.capability == "os.shell"
            for s in manifest.stages
        )
        or any(req.capability == "os.shell" for p in manifest.policies for req in p.requires)
    )


class WorkflowRuntime:
    def __init__(
        self,
        *,
        manifest: WorkflowManifest,
        tools: ToolRegistry,
        stage_executor: StageExecutor,
        effect_contract: EffectContract | None = None,
        contract: ContractSpec | None = None,
        host_config: ContractHostConfig | None = None,
        contract_trace_factory: ContractTraceFactory | None = None,
        confinement: ConfinementConfig | None = None,
        _taped_replay: bool = False,
    ) -> None:
        # Select trusted host policy first, before even resolving an executable.
        # RunOptions, workflow inputs and tool arguments do not affect it.
        self._confinement = (
            confinement if confinement is not None else ConfinementConfig.from_host_environment()
        )
        self._live_shell = not _taped_replay and _shell_reachable(manifest)
        self._bwrap = (
            BwrapSelection.resolve(self._confinement)
            if self._live_shell and self._confinement.mode == "on"
            else None
        )
        self._manifest = manifest
        self._tools = tools
        self._stage_executor = stage_executor
        self._effect_contract = effect_contract
        self._contract = contract
        self._host_config = host_config
        self._contract_trace_factory = contract_trace_factory
        self._shell_grants: tuple[Path, ...] = ()
        if self._live_shell and self._confinement.mode == "on":
            if host_config is None:
                self._shell_grants = (Path.cwd(),)
            elif host_config.effect_workspace_root is None:
                self._shell_grants = tuple(host_config.roots.values())
            else:
                self._shell_grants = (
                    *host_config.roots.values(),
                    host_config.effect_workspace_root,
                )
        if effect_contract is not None:
            if contract is not None:
                msg = (
                    "a runtime takes either the generated contract or the W1 "
                    "EffectContract, not both; the generated contract already carries "
                    "the compiler-synthesized confirmation bindings"
                )
                raise WorkflowValidationError(msg)
            if not effect_contract.workspace_root.is_absolute():
                msg = "EffectContract workspace_root must be an absolute path"
                raise WorkflowValidationError(msg)
            # The descriptor hashes this identity, so a malformed value would
            # still produce a well-formed-looking ``EffectId`` that attributes
            # the effect to no real run or contract. Mirror the shape rule the
            # snapshot store and contract ledger already enforce.
            if not is_sha256_digest(effect_contract.ir_sha256):
                msg = (
                    "EffectContract ir_sha256 must be 'sha256:' plus 64 lowercase hex "
                    f"digits, got {effect_contract.ir_sha256!r}"
                )
                raise WorkflowValidationError(msg)
        # Trusted root resolution is host configuration, validated before any
        # run starts. A contract with subject providers must receive a config;
        # any supplied config must match the artifact's declarations exactly
        # (no missing or undeclared root ids). A config without a contract
        # cannot be validated, so it fails closed too.
        _validate_mediator_operation_shape(manifest)
        if contract is None:
            if host_config is not None:
                msg = "contract host configuration requires a contract manifest"
                raise WorkflowValidationError(msg)
        else:
            if not is_sha256_digest(contract.ir_sha256):
                msg = (
                    "contract ir_sha256 must be 'sha256:' plus 64 lowercase hex "
                    f"digits, got {contract.ir_sha256!r}"
                )
                raise WorkflowValidationError(msg)
            if _contract_requires_host_config(contract) and host_config is None:
                msg = (
                    "contract declares subject providers or effects; trusted host "
                    "configuration is required before a run starts"
                )
                raise WorkflowValidationError(msg)
            if host_config is not None:
                host_config.validate_for(contract)
            _validate_contract_roles(contract, manifest)
        # `fs.publish_snapshot` is a mediator operation recorded in the
        # workflow-level capabilities list for target preservation, not an
        # ordinary tool. It is exempt from the registry requirement only when
        # the contract actually declares a publication: a non-contract
        # artifact (or a contract without a publication role) must still
        # provide a registered handler like any other capability, otherwise
        # the reserved name would silently bypass the tool requirement
        # (review round 5).
        publication_declared = contract is not None and any(
            stage_spec.publish is not None for stage_spec in contract.stages
        )
        exempt_operations: frozenset[str] = (
            MEDIATOR_OPERATIONS if publication_declared else frozenset()
        )
        tools.require_capabilities(manifest.capabilities - exempt_operations)

        self._stage_map: dict[str, StageSpec] = {}
        for s in manifest.stages:
            if s.id in self._stage_map:
                msg = f"Workflow '{manifest.workflow_id}' has duplicate stage id '{s.id}'"
                raise WorkflowValidationError(msg)
            self._stage_map[s.id] = s

        if manifest.entry_stage_id not in self._stage_map:
            msg = (
                f"Workflow '{manifest.workflow_id}': "
                f"entry stage '{manifest.entry_stage_id}' not found"
            )
            raise WorkflowValidationError(msg)

        for exit_id in manifest.exit_stage_ids:
            if exit_id not in self._stage_map:
                msg = f"Workflow '{manifest.workflow_id}': exit stage '{exit_id}' not found"
                raise WorkflowValidationError(msg)

        for stage in manifest.stages:
            for t in stage.transitions:
                if t.to not in self._stage_map:
                    msg = (
                        f"Workflow '{manifest.workflow_id}': stage '{stage.id}' "
                        f"has transition to unknown stage '{t.to}'"
                    )
                    raise WorkflowValidationError(msg)

        self._exit_ids: frozenset[str] = manifest.exit_stage_ids
        self._policies_by_trigger: dict[str, list[PolicySpec]] = {}
        for p in manifest.policies:
            self._policies_by_trigger.setdefault(p.trigger.capability, []).append(p)

        # Build deterministic tool-selection plan: stage_id -> tool_name
        self._tool_for_stage: dict[str, str] = {}
        for s in manifest.stages:
            if s.execution.kind != "tool":
                continue
            self._tool_for_stage[s.id] = self._select_deterministic_tool(s)

        self._deterministic_executor = DeterministicStageExecutor(
            tools=tools,
            tool_for_stage=self._tool_for_stage,
        )

    def _select_deterministic_tool(self, stage: StageSpec) -> str:
        """Select the concrete tool for a deterministic stage.

        Returns the tool name.  Raises ``WorkflowValidationError`` if no
        tool matches or if multiple tools equally satisfy the stage.
        """
        exec_spec = stage.execution
        capability = exec_spec.capability or ""
        candidates: list[str] = []
        for t in self._tools.tools_for_capabilities({capability}):
            # Filter by input params: all exec args must be present in
            # the tool's non-defaulted params.
            exec_arg_names = set(exec_spec.args.keys())
            non_defaulted = _non_defaulted_tool_params(t)
            if not exec_arg_names.issuperset(non_defaulted - {"ctx"}):
                continue
            # Filter by output shape
            if tool_satisfies_stage_outputs(t.output_schema, stage.writes):
                candidates.append(t.name)

        if not candidates:
            msg = (
                f"Deterministic stage '{stage.id}' (capability '{capability}'): "
                f"no registered tool satisfies the required input params and output schema"
            )
            raise WorkflowValidationError(msg)
        if len(candidates) > 1:
            msg = (
                f"Deterministic stage '{stage.id}' (capability '{capability}'): "
                f"multiple tools equally satisfy the stage: {', '.join(candidates)}. "
                f"Register fewer matching tools for '{capability}', or declare "
                f"additional required stage outputs so only one tool matches."
            )
            raise WorkflowValidationError(msg)
        return candidates[0]

    def _coerce_path_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Coerce path-typed workflow inputs to plain ``Path`` values.

        This ensures that method dispatch in policy evaluation (e.g.
        ``contains``, ``eq``) sees `Path` values for path-typed inputs,
        matching the declared manifest types.  Path-typed inputs that
        arrive as strings (common from CLI/env) become ``Path`` objects, and
        any other path-like wrapper is rebuilt as a plain ``Path`` so a
        custom ``os.PathLike`` cannot smuggle runtime state (for example a
        snapshot handle) into a path-typed stage value.
        """
        if not inputs:
            return inputs
        input_types: dict[str, str] = {s.name: s.type for s in self._manifest.inputs}
        for k, v in inputs.items():
            if input_types.get(k) != "path" or not isinstance(v, (str, os.PathLike)):
                continue
            try:
                inputs[k] = _plain_path(cast("str | os.PathLike[str]", v))
            except (TypeError, ValueError) as exc:
                msg = f"workflow path input '{k}' is not a valid path: {exc}"
                raise WorkflowValidationError(msg) from exc
        return inputs

    # ------------------------------------------------------------------
    # Public execution
    # ------------------------------------------------------------------

    async def run(
        self,
        inputs: Mapping[str, Any],
        *,
        options: RunOptions | None = None,
        event_sink: WorkflowEventSink | None = None,
        trace_recorder: TraceRecorder | NoOpTraceRecorder | None = None,
    ) -> WorkflowResult:
        opts = options if options is not None else RunOptions()
        inputs = self._coerce_path_inputs(dict(inputs))
        # Opaque handles are runtime capabilities, not workflow values (spec
        # §8.3.1 step 2). Python annotations do not stop an untyped caller from
        # passing one, so the whole input tree is validated and rebuilt as
        # plain values before any trace record or stage runs, and before
        # ``stream()`` (which delegates here) can surface anything.
        normalized_inputs: dict[str, Any] = {}
        for raw_name, value in cast("dict[object, Any]", inputs).items():
            if not isinstance(raw_name, str):
                msg = (
                    f"workflow input name {raw_name!r} must be a string; workflow "
                    "inputs are JSON-shaped"
                )
                raise WorkflowValidationError(msg)
            key = str.__str__(raw_name)
            normalized_inputs[key] = _normalize_workflow_input(value, path=key)
        inputs = normalized_inputs
        stage_outputs: dict[str, dict[str, Any]] = {}
        current_id = self._manifest.entry_stage_id
        predecessor_id: str | None = None
        steps = 0
        run_id = uuid.uuid4().hex
        rec = resolve_recorder(trace_recorder)
        if self._bwrap is not None and any(
            tool.handler is run_shell.handler or tool.handler is run_check.handler
            for tool in self._tools.tools_for_capabilities({"os.shell"})
        ):
            await require_bwrap_available(self._bwrap, self._confinement, self._shell_grants)
        # Recover before building the store, emitting run_started, or scanning
        # any subject. Custom shell handlers can choose to use the launcher.
        confinement = (
            RunConfinement.start(self._confinement, self._shell_grants, self._bwrap)
            if self._live_shell
            else None
        )
        private_paths = self._confinement_private_paths(rec)
        contract_run = self._start_contract_run(run_id, rec)
        try:
            effects = (
                contract_run.effect_mediator
                if contract_run is not None
                else (
                    self._effect_contract.mediator_for(run_id)
                    if self._effect_contract is not None
                    else None
                )
            )
            rec.begin_run(self._manifest)
            # Vault-bound run inputs for taped replay (no-op unless replay).
            rec.record_run_inputs(inputs)
            # Trace observer does not count as a live sink, so provider
            # streaming stays gated on a real caller consumer. The observer
            # is invoked inside ``WorkflowEventEmitter.emit`` before the sink.
            if isinstance(rec, TraceRecorder):
                emitter = WorkflowEventEmitter(
                    run_id=run_id, sink=event_sink, observer=rec.observe_workflow_event
                )
            else:
                emitter = WorkflowEventEmitter(run_id=run_id, sink=event_sink)

            workflow_id = self._manifest.workflow_id
            run_metadata = {"workflow_id": workflow_id, "entry": current_id}
            if self._live_shell:
                run_metadata["confinement"] = self._confinement.policy
                if self._confinement.mode == "off" and not isinstance(rec, TraceRecorder):
                    print(  # noqa: T201 - host safety notice when no archive records the opt-out
                        f"nemoir: shell confinement is OFF for workflow {workflow_id} "
                        f"run {run_id} (host opt-out)",
                        file=sys.stderr,
                    )
            await emitter.emit("run_started", metadata=run_metadata)
        except BaseException as exc:
            # The run-scoped enforcement owns a scratch directory from the
            # moment it is built, but the run's own try/finally starts only
            # after initialization. A failing recorder or event sink must
            # close it here or the store leaks its scratch directory. The run
            # never started, so it has no terminal record: a ``commit_result``
            # attribute on the setup failure is cleared like any other
            # untrusted value (review round 15).
            _set_terminal_result(exc, None)
            if contract_run is not None:
                contract_run.close()
            raise
        # Set once the success path finalizes, so a finalization failure
        # itself never triggers a second terminal event/finalization below.
        finalized = False
        # The terminal result emitted by ``run_completed``; a recorder or
        # archive finalization failure after that point must still carry it
        # on the raised exception (review round 5).
        terminal_result: WorkflowResult | None = None
        # Per-iteration state the error handler reads: non-empty
        # ``admitted_slots`` proves admission succeeded before a failure (so
        # the terminal record is ``error``, not ``denied``), and
        # ``stage_effects`` holds any commit-bound dispatch the commit body
        # performed.
        admitted_slots: dict[str, AdmittedSubject] = {}
        stage_effects: tuple[EffectRecord, ...] = ()
        contract_stage: ContractStageSpec | None = None

        try:
            try:
                while True:
                    if steps >= opts.max_steps:
                        msg = (
                            f"Workflow '{self._manifest.workflow_id}' "
                            f"exceeded max_steps={opts.max_steps}"
                        )
                        raise MaxStepsExceededError(msg)  # noqa: TRY301

                    stage = self._require_stage(current_id)
                    readable = self._resolve_reads(stage, inputs, stage_outputs)
                    contract_stage = (
                        contract_run.stage(stage.id) if contract_run is not None else None
                    )
                    admitted_slots = {}
                    stage_effects = ()
                    session: VerifierSession | None = None
                    if contract_run is not None and contract_stage is not None:
                        # Admission runs before the commit body: a denied commit
                        # never executes the handler and terminates the run
                        # (spec §8.3.1 step 1). Every candidate handle is resolved
                        # from current accepted evidence, never from a workflow
                        # value.
                        if contract_stage.commit_requires:
                            # One atomic batch: the runtime resolves and
                            # validates every required class against current
                            # evidence before writing any admitted slot, so a
                            # later stale or handle denial leaves no partial
                            # admission (spec §8.3.1 step 2). A denial is left
                            # bare here: the run-level handler owns the terminal
                            # record and attaches it once for every denial.
                            admitted_slots.update(
                                contract_run.admit_batch(
                                    commit_stage=stage.id,
                                    predecessor=predecessor_id,
                                    binding=contract_stage.commit_binding,
                                )
                            )
                        if contract_stage.verifier_for is not None:
                            session = contract_run.enter_verifier(
                                contract_stage.verifier_for,
                                verifier_id=stage.id,
                                declared_outputs=tuple(w.name for w in stage.writes),
                            )
                    verifier_root = session.sandbox if session is not None else None
                    plan = (
                        self._make_confinement_plan(
                            contract_run, contract_stage, verifier_root, private_paths
                        )
                        if confinement is not None
                        else None
                    )
                    ctx = self._make_stage_context(
                        stage,
                        inputs,
                        readable,
                        opts,
                        emitter,
                        rec,
                        effects=effects,
                        verifier_root=verifier_root,
                        plan=plan,
                        confinement=confinement,
                        # Admitted slots are runtime-only capabilities for the
                        # commit body. Only a deterministic ``exec:`` handler
                        # may perform a commit-bound publication, so a model- or
                        # prompt-driven commit stage (logical-only) never sees
                        # them (spec §8.3.1 step 3). The exposed value is a
                        # frozen mapping of fresh copies: a handler can read its
                        # class's slot but shares no object with the runtime's
                        # private admission record, which is what the terminal
                        # ``CommitResult`` is built from.
                        admitted=(
                            MappingProxyType(
                                {
                                    class_id: dataclasses.replace(slot)
                                    for class_id, slot in admitted_slots.items()
                                }
                            )
                            if stage.execution.kind == "tool"
                            else {}
                        ),
                    )
                    visit_id = rec.begin_stage_visit(stage.id)
                    await emitter.emit("stage_started", stage_id=stage.id)
                    # ``preserves:`` check (version-bound artifacts): each
                    # preserved class's live subject is digested immediately
                    # before the body and again once the body, with every tool
                    # call it made, has returned. A change clears the class's
                    # evidence and stops the run with ``NIR-EC030`` before any
                    # outgoing edge is selected.
                    preserves_checked = contract_run is not None and contract_run.preserves_checked(
                        stage.id
                    )
                    try:
                        raw_output: Mapping[str, Any]
                        if preserves_checked and contract_run is not None:
                            contract_run.begin_preserves_check(stage.id)
                        try:
                            if (
                                contract_run is not None
                                and contract_stage is not None
                                and contract_stage.publish is not None
                            ):
                                # ``fs.publish_snapshot`` is the deterministic
                                # commit body: the mediator publishes the exact
                                # snapshot named by the admitted slot, and no
                                # model or tool handler runs (spec §8.3.1 step 4).
                                stage_effects = (contract_run.publish(stage_id=stage.id),)
                                raw_output = {}
                            elif stage.execution.kind == "tool":
                                raw_output = await self._deterministic_executor.execute(ctx)
                            else:
                                raw_output = await self._stage_executor.execute(ctx)
                            if confinement is not None:
                                confinement.require_quiescent()
                        except Exception as body_exc:
                            if (
                                preserves_checked
                                and contract_run is not None
                                and not (confinement and confinement.unsafe)
                            ):
                                # The body failed and the run stops with its
                                # own error; a preserved subject it changed
                                # before failing is still cleared and recorded,
                                # and the check's result is noted on the error.
                                try:
                                    contract_run.finish_preserves_check(stage.id)
                                except Exception as check_exc:
                                    body_exc.add_note(f"preserves check: {check_exc}")
                            raise
                        if preserves_checked and contract_run is not None:
                            contract_run.finish_preserves_check(stage.id)
                        # Checking and rebuilding are one pass over the captured
                        # value; the plain rebuild is then re-checked and used
                        # everywhere afterwards (evidence, stage context,
                        # events, and the terminal result), so a stateful
                        # container cannot present one value to validation and
                        # another to the rebuild.
                        normalized = self._normalize_output(stage, raw_output)
                        self._validate_output(stage, normalized)
                        if contract_run is not None and contract_stage is not None:
                            # Invalidation before verifier transfer, mirroring the
                            # frozen transfer order; a verifier cannot invalidate
                            # its own class (static rule, re-checked fail-closed).
                            if contract_stage.invalidates:
                                contract_run.invalidate(
                                    contract_stage.invalidates, stage_id=stage.id
                                )
                            if contract_stage.verifier_for is not None:
                                contract_run.complete_verifier(
                                    contract_stage.verifier_for,
                                    verifier_id=stage.id,
                                    session=session,
                                    outputs=normalized,
                                    declared_outputs=tuple(w.name for w in stage.writes),
                                )
                    finally:
                        # A failed verifier/session discards the sandbox and
                        # creates no evidence, so the class is never verified and
                        # no commit body can run (spec §8.2).
                        if session is not None:
                            session.close()
                    stage_outputs[stage.id] = normalized
                    steps += 1
                    await emitter.emit(
                        "stage_completed",
                        stage_id=stage.id,
                        output=dict(normalized),
                    )

                    if stage.id in self._exit_ids:
                        commit_result = None
                        if contract_run is not None:
                            if contract_stage is not None and contract_stage.commit_requires:
                                commit_result = contract_run.result(
                                    status="admitted", effects=stage_effects
                                )
                            else:
                                commit_result = contract_run.result(status="exited")
                        result = WorkflowResult(
                            output=normalized,
                            state=WorkflowState(
                                current_stage_id=stage.id,
                                stage_outputs=dict(stage_outputs),
                                steps=steps,
                            ),
                            commit_result=commit_result,
                        )
                        await emitter.emit("run_completed", result=result)
                        terminal_result = result
                        finalized = True
                        self._project_contract_records(contract_run, rec)
                        rec.finish_run("complete")
                        return result

                    selected = self._select_transition(stage, inputs, stage_outputs, rec, visit_id)
                    await emitter.emit(
                        "transition_selected",
                        stage_id=stage.id,
                        transition_to=selected.to,
                        metadata={"reason": selected.reason, "priority": selected.priority},
                    )
                    predecessor_id = stage.id
                    current_id = selected.to
            except Exception as exc:
                if finalized:
                    # The run completed and emitted its terminal result; only
                    # recorder/archive finalization failed. Keep the terminal
                    # record on the exception so the caller can still see the
                    # admitted commit and its effects.
                    _attach_terminal_result(exc, terminal_result)
                    raise
                # The terminal record is always rebuilt from runtime state.
                # A pre-existing ``commit_result`` attribute on a handler
                # exception is never trusted: a commit body can set one, and
                # the failed run must expose the runtime's record — or none at
                # all on a pre-admission fall-through — instead of the forged
                # value. Clearing first also covers a runtime without a
                # contract, which has no terminal-record channel at all
                # (review rounds 7 and 15).
                _set_terminal_result(exc, None)
                if contract_run is not None:
                    # Only an exception the runtime noted at one of its own
                    # boundaries may supply a terminal diagnostic or an outcome
                    # effect record. The contract exception types are public,
                    # so a handler can raise one of its own; the run-owned
                    # registry entry — never the type or its attributes — is
                    # the ownership proof (review round 8).
                    origin = contract_run.runtime_origin(exc)
                    if admitted_slots:
                        # Admission already succeeded, so the failure cannot be
                        # a denial: the terminal record is ``error`` and keeps
                        # the admitted classes (spec §8.3.1 step 7). Already-
                        # dispatched effects are preserved in order, and a
                        # publication failure (or a trace failure after a
                        # completed rename) appends the outcome effect record;
                        # every other post-admission failure uses the frozen
                        # commit-body code.
                        diagnostic = (
                            origin[0] if origin is not None else DIAGNOSTIC_COMMIT_BODY_FAILURE
                        )
                        terminal_effects: tuple[EffectRecord, ...] = stage_effects
                        if origin is not None and isinstance(origin[1], EffectRecord):
                            terminal_effects = (*stage_effects, origin[1])
                        # Attach the terminal record before the trace write: a
                        # sink that failed the commit body may fail the error
                        # decision too, and the original failure must keep its
                        # terminal record.
                        _set_terminal_result(
                            exc,
                            contract_run.result(
                                status="error", diagnostic=diagnostic, effects=terminal_effects
                            ),
                        )
                        if not contract_run.record_commit_error(
                            diagnostic=diagnostic,
                            binding=(
                                contract_stage.commit_binding
                                if contract_stage is not None
                                else None
                            ),
                            note_on=exc,
                        ):
                            # A class's error decision did not reach the
                            # archive ledger: the decision set is not provably
                            # complete, so finalization must refuse rather than
                            # write an archive missing an enforced decision
                            # (W2 P7 review round 15). The lost writes are
                            # already noted on the authoritative failure.
                            rec.mark_contract_records_incomplete()
                    elif isinstance(exc, ContractDeniedError) and origin is not None:
                        # A runtime-raised denial terminates the run and
                        # returns a terminal record (spec §8.3.1 step 7):
                        # snapshot creation or verifier-entry failures,
                        # effect-mediation denials, and admission denials. A
                        # handler-raised ``ContractDeniedError`` is unmarked,
                        # so it is never certified as a denial.
                        _set_terminal_result(
                            exc,
                            contract_run.result(status="denied", diagnostic=origin[0]),
                        )
                try:
                    rec.record_run_error(exc)
                except Exception as rec_exc:
                    # A recorder write failure must not replace the original
                    # failure and its terminal record; surface the lost write
                    # as a note instead (review rounds 7-8).
                    exc.add_note(f"recorder run-error write failed: {rec_exc!r}")
                try:
                    await emitter.emit(
                        "run_failed",
                        error=str(exc),
                        metadata={"reason": type(exc).__name__},
                    )
                except Exception as emit_exc:
                    # A failing event sink is reported as a note; the original
                    # failure and its terminal record stay authoritative
                    # (review round 8).
                    exc.add_note(f"run_failed event emission failed: {emit_exc!r}")
                try:
                    # A blocked finalization is loud as a note, never as a
                    # replacement that would drop the terminal record (review
                    # round 8).
                    self._project_contract_records(contract_run, rec)
                    rec.finish_run("failed")
                except Exception as finalize_exc:
                    exc.add_note(f"recorder run finalization failed: {finalize_exc!r}")
                raise
            except BaseException as exc:
                if finalized:
                    _attach_terminal_result(exc, terminal_result)
                    raise
                # Cancellation (or interpreter shutdown): finalize as interrupted
                # without emitting a live event, and never mask the original.
                # The run has no terminal record, so a handler-supplied
                # ``commit_result`` attribute is cleared (review round 15).
                _set_terminal_result(exc, None)
                with contextlib.suppress(Exception):
                    self._project_contract_records(contract_run, rec)
                    rec.finish_run("interrupted")
                raise
        finally:
            # Snapshots are run-scoped: the store is closed once the terminal
            # result is emitted (or the run terminates), invalidating every
            # handle it issued (spec §8.3.1 step 6).
            if contract_run is not None:
                contract_run.close()

    # ------------------------------------------------------------------
    # Read resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _project_contract_records(
        contract_run: ContractEnforcement | None,
        recorder: TraceRecorder | NoOpTraceRecorder,
    ) -> None:
        """Project the run's contract ledger into the archive, if both exist.

        Only the canonical :class:`ContractTrace` ledger is projected: a host
        that supplies a custom sink owns its own projection. A ledger whose
        contract IR does not match the archive provenance raises, so a
        mismatched archive is never finalized with foreign records.
        """
        if contract_run is None or not isinstance(recorder, TraceRecorder):
            return
        ledger = contract_run.ledger
        if ledger is not None and len(ledger):
            recorder.project_contract_trace(ledger)

    @staticmethod
    def _resolve_reads(
        stage: StageSpec,
        inputs: Mapping[str, Any],
        stage_outputs: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for read in stage.reads:
            key = _read_display_key(read.ref)
            value = _resolve_read_ref(read.ref, inputs, stage_outputs)
            if read.optional:
                result[key] = value
            else:
                if value is None:
                    msg = f"Stage '{stage.id}': required read '{key}' is not available"
                    raise DataUnavailableError(msg)
                result[key] = value
        return result

    # ------------------------------------------------------------------
    # Output validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_output(stage: StageSpec, output: Mapping[str, Any]) -> None:
        allowed_names = {w.name for w in stage.writes}
        for key in output:
            if key not in allowed_names:
                msg = f"Stage '{stage.id}' returned unknown output field '{key}'"
                raise StageOutputValidationError(msg)
        for write in stage.writes:
            val = output.get(write.name)
            if not write.optional and (
                write.name not in output or (val is None and write.type != "json")
            ):
                msg = f"Stage '{stage.id}' is missing required output field '{write.name}'"
                raise StageOutputValidationError(msg)
            if val is not None:
                _validate_write_type(val, write.type, write.name, stage.id)

    @staticmethod
    def _normalize_output(stage: StageSpec, output: Mapping[str, Any]) -> dict[str, Any]:
        """Check declared stage outputs and rebuild them as plain values.

        Checking and rebuilding are one pass over the captured value
        (``_normalize_write_value``), so a stateful container cannot present
        safe values to a checking pass and a runtime capability (for example a
        ``SnapshotHandle``) to the rebuild. Unknown fields are rejected here
        because the rebuild drops them, and the returned mapping is what the
        runtime uses everywhere afterwards: stage context, verifier evidence,
        events, and the terminal result. It also keeps the existing
        normalization of empty optional arrays to ``None``: LLMs often emit
        ``[]`` for optional array outputs when they mean "no items", and the
        runtime treats ``[]`` as a truthy value, which causes ``has_value``
        guards to fire when they shouldn't.
        """
        allowed_names = {w.name for w in stage.writes}
        for key in output:
            if key not in allowed_names:
                msg = f"Stage '{stage.id}' returned unknown output field '{key}'"
                raise StageOutputValidationError(msg)
        result: dict[str, Any] = {}
        for write in stage.writes:
            if write.name not in output:
                continue
            val = output[write.name]
            if val is None:
                result[write.name] = None
                continue
            normalized = _normalize_write_value(val, write.type, write.name, stage.id)
            if write.optional and write.type.endswith("[]") and normalized == []:
                normalized = None
            result[write.name] = normalized
        return result

    # ------------------------------------------------------------------
    # Transition evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _select_transition(
        stage: StageSpec,
        inputs: Mapping[str, Any],
        stage_outputs: Mapping[str, Mapping[str, Any]],
        recorder: TraceRecorder | NoOpTraceRecorder | None = None,
        stage_visit_id: str | None = None,
    ) -> TransitionSpec:
        rec = resolve_recorder(recorder)
        candidates: list[dict[str, Any]] = []
        sorted_transitions = sorted(stage.transitions, key=lambda t: t.priority)
        for trans in sorted_transitions:
            matched = WorkflowRuntime._evaluate_guard(trans.guard, inputs, stage_outputs)
            candidates.append(
                {
                    "to": trans.to,
                    "priority": trans.priority,
                    "reason": trans.reason,
                    "matched": bool(matched),
                }
            )
            if matched:
                if stage_visit_id:
                    rec.record_transition_evaluation(stage_visit_id, candidates)
                return trans
        msg = f"Stage '{stage.id}': no transition matched"
        raise NoTransitionMatchedError(msg)

    # ------------------------------------------------------------------
    # Guard evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _evaluate_guard(
        guard: GuardSpec,
        inputs: Mapping[str, Any],
        stage_outputs: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        if guard.kind == "always":
            return True
        if guard.kind == "has_value":
            return (
                guard.ref is not None
                and _resolve_guard_ref(guard.ref, inputs, stage_outputs) is not None
            )
        if guard.kind == "missing":
            return guard.ref is None or _resolve_guard_ref(guard.ref, inputs, stage_outputs) is None
        if guard.kind == "eq":
            if guard.left is None or guard.right is None:
                return False
            left_val = _eval_guard_expr(guard.left, inputs, stage_outputs)
            right_val = _eval_guard_expr(guard.right, inputs, stage_outputs)
            # §3.4 ordering-only rule — defensive (plan §8.4): runtime manifests
            # can bypass DSL/IR validation, so reject numeric operands here too.
            if _is_number_value(left_val) or _is_number_value(right_val):
                msg = (
                    "GuardSpec(kind='eq') does not support number operands; "
                    "use a compare predicate (>, >=, <, <=) or "
                    "`score - x > eps` for near-equality"
                )
                raise PolicyEvaluationError(msg)
            return left_val == right_val
        if guard.kind == "if":
            if guard.cond is None:
                return False
            result = _eval_guard_expr(guard.cond, inputs, stage_outputs)
            return bool(result)
        return False

    # ------------------------------------------------------------------
    # Stage context factory
    # ------------------------------------------------------------------

    def _start_contract_run(
        self, run_id: str, recorder: TraceRecorder | NoOpTraceRecorder
    ) -> ContractEnforcement | None:
        """Build the run's contract enforcement from the generated artifact.

        The trace sink is run-scoped and identity-checked before the store or
        mediator are built, so a foreign sink can never attribute this run's
        decisions to another run or contract IR. A legacy package (no required
        features) has no enforcement state.

        When tracing is enabled and the host supplied no sink factory, the
        runtime owns the canonical :class:`ContractTrace` ledger so the
        archive can carry the run's decisions: the archive is the user-visible
        evidence path, and the ledger is projected into it at finalization.
        """
        if self._contract is None or not self._contract.required_features:
            return None
        host_trace: ContractEventSink | None = None
        if self._contract_trace_factory is not None:
            host_trace = self._contract_trace_factory(run_id)
        # The archive owns its own canonical ledger independently of any host
        # sink, so a traced contract run can never produce an archive with no
        # contract decisions (review round 3).
        archive_trace: ContractTrace | None = (
            ContractTrace(run_id=run_id, ir_sha256=self._contract.ir_sha256)
            if isinstance(recorder, TraceRecorder)
            else None
        )
        require_trace_identity(host_trace, run_id=run_id, ir_sha256=self._contract.ir_sha256)
        require_trace_identity(archive_trace, run_id=run_id, ir_sha256=self._contract.ir_sha256)
        trace: ContractEventSink | None
        if host_trace is None:
            trace = archive_trace
        elif archive_trace is None:
            trace = host_trace
        else:
            trace = _CompositeContractSink(archive=archive_trace, host=host_trace)
        return ContractEnforcement(
            contract=self._contract,
            host_config=self._host_config,
            run_id=run_id,
            trace=trace,
            archive_trace=archive_trace,
            on_lost_decision=recorder.mark_contract_records_incomplete,
        )

    def _confinement_private_paths(
        self,
        recorder: TraceRecorder | NoOpTraceRecorder,
    ) -> tuple[Path, ...]:
        if not self._live_shell or self._confinement.mode == "off":
            return ()
        if not isinstance(recorder, TraceRecorder):
            return ()
        marker = recorder.partial_marker_path.absolute()
        roots = declared_exposed_roots(self._confinement, self._shell_grants)
        real_marker = marker.resolve()
        if any(
            marker.is_relative_to(root) or real_marker.is_relative_to(root.resolve())
            for root in roots
        ):
            # A host can put the final output inside a grant, but never a
            # live recorder marker. Decide before begin_run can create one.
            recorder.disable_partial_marker()
            return ()
        return (marker,)

    def _make_confinement_plan(
        self,
        contract_run: ContractEnforcement | None,
        stage: ContractStageSpec | None,
        verifier_root: Path | None,
        private_paths: tuple[Path, ...],
    ) -> StageConfinementPlan:
        if self._confinement.mode == "off":
            return StageConfinementPlan(self._confinement, self._shell_grants)
        destinations: tuple[Path, ...] = ()
        subjects: dict[str, tuple[SubjectProvider, Path]] = {}
        store = contract_run.store if contract_run is not None else None
        if self._host_config is not None and self._contract is not None:
            host = self._host_config
            effect_root = host.effect_workspace_root
            if effect_root is not None:
                destinations = tuple(
                    effect_root / _publish_destination(s.publish.path)
                    for s in self._contract.stages
                    if s.publish is not None
                )
            subjects = {
                p.provider_id: (p, resolve_provider_root(p, host.roots))
                for p in self._contract.subject_providers
            }
        verifier_for = stage.verifier_for if stage is not None else None
        return StageConfinementPlan(
            config=self._confinement,
            grants=self._shell_grants,
            destinations=destinations,
            verifier_sandbox=verifier_root,
            store_root=store.scratch_root if store is not None else None,
            is_verifier=verifier_for is not None,
            private_paths=private_paths,
            live_roots=self._shell_grants,
            other_subject_roots=tuple(
                root for cls, (_, root) in subjects.items() if cls != verifier_for
            ),
            preserved=tuple(subjects[cls] for cls in stage.preserves if cls in subjects)
            if stage is not None
            else (),
        )

    def _make_stage_context(
        self,
        stage: StageSpec,
        inputs: Mapping[str, Any],
        readable: Mapping[str, Any],
        options: RunOptions,
        emitter: WorkflowEventEmitter,
        recorder: TraceRecorder | NoOpTraceRecorder | None = None,
        *,
        effects: EffectMediator | None = None,
        verifier_root: Path | None = None,
        admitted: Mapping[str, AdmittedSubject] | None = None,
        plan: StageConfinementPlan | None = None,
        confinement: RunConfinement | None = None,
    ) -> StageContext:
        return StageContext(
            workflow_id=self._manifest.workflow_id,
            stage=stage,
            inputs=inputs,
            readable_context=readable,
            allowed_capabilities=stage.requires,
            options=options,
            call_tool=self._make_tool_caller(
                stage,
                inputs,
                options,
                emitter,
                recorder,
                effects=effects,
                verifier_root=verifier_root,
                admitted=admitted,
                plan=plan,
                confinement=confinement,
            ),
            event_emitter=emitter,
            trace_recorder=recorder,
            verifier_root=verifier_root,
            admitted=admitted if admitted is not None else {},
        )

    def _make_tool_caller(
        self,
        stage: StageSpec,
        inputs: Mapping[str, Any],
        run_opts: RunOptions,
        emitter: WorkflowEventEmitter,
        recorder: TraceRecorder | NoOpTraceRecorder | None = None,
        *,
        effects: EffectMediator | None = None,
        verifier_root: Path | None = None,
        admitted: Mapping[str, AdmittedSubject] | None = None,
        plan: StageConfinementPlan | None = None,
        confinement: RunConfinement | None = None,
    ) -> Callable[..., Awaitable[Any]]:
        async def call_tool(
            capability: str,
            args: Mapping[str, Any],
            *,
            tool_name: str | None = None,
        ) -> Any:
            return await self._enforce_and_call(
                stage,
                capability,
                args,
                inputs,
                run_opts,
                emitter,
                recorder,
                tool_name=tool_name,
                effects=effects,
                verifier_root=verifier_root,
                admitted=admitted,
                plan=plan,
                confinement=confinement,
            )

        return call_tool

    # ------------------------------------------------------------------
    # Policy enforcement + tool call
    # ------------------------------------------------------------------

    async def _enforce_and_call(
        self,
        stage: StageSpec,
        capability: str,
        args: Mapping[str, Any],
        inputs: Mapping[str, Any],
        run_opts: RunOptions,
        emitter: WorkflowEventEmitter,
        recorder: TraceRecorder | NoOpTraceRecorder | None = None,
        *,
        tool_name: str | None = None,
        effects: EffectMediator | None = None,
        verifier_root: Path | None = None,
        admitted: Mapping[str, AdmittedSubject] | None = None,
        plan: StageConfinementPlan | None = None,
        confinement: RunConfinement | None = None,
    ) -> Any:
        if capability not in stage.requires:
            msg = f"capability '{capability}' is not available in stage '{stage.id}'"
            raise MissingCapabilityError(msg)
        return await self._enforce_and_call_with_policies(
            capability,
            args,
            inputs,
            stage,
            allow_before=True,
            run_opts=run_opts,
            emitter=emitter,
            recorder=recorder,
            tool_name=tool_name,
            effects=effects,
            verifier_root=verifier_root,
            admitted=admitted,
            plan=plan,
            confinement=confinement,
        )

    async def _enforce_policy_call(
        self,
        capability: str,
        args: Mapping[str, Any],
        inputs: Mapping[str, Any],
        stage: StageSpec,
        run_opts: RunOptions,
        emitter: WorkflowEventEmitter,
        recorder: TraceRecorder | NoOpTraceRecorder | None = None,
        *,
        verifier_root: Path | None,
        plan: StageConfinementPlan | None,
        confinement: RunConfinement | None,
    ) -> Any:
        return await self._enforce_and_call_with_policies(
            capability,
            args,
            inputs,
            stage,
            allow_before=False,
            run_opts=run_opts,
            emitter=emitter,
            recorder=recorder,
            verifier_root=verifier_root,
            plan=plan,
            confinement=confinement,
        )

    @staticmethod
    def _record_permit_outcomes(
        permits: list[tuple[ApprovalPermit, PreparedEffect]],
        effects: EffectMediator | None,
        *,
        stage_id: str,
        outcome: str,
        error: str | None = None,
        note_on: BaseException | None = None,
        recorder: TraceRecorder | NoOpTraceRecorder | None = None,
    ) -> None:
        """Record the external outcome for every consumed permit.

        A consumed permit must always end with an ``effect_result`` record, or
        the archive cannot tell a failed handler from a handler that never ran
        (review round 5). Every permit is attempted even when an earlier write
        fails: aborting the loop left later permits with a ``consumed``
        dispatch decision and no external outcome, and a composite sink can
        already have written the earlier outcome to the archive ledger before
        its host half raised. When the archive ledger did not append a
        permit's outcome, the run's archive is marked incomplete so
        ``finish_run`` refuses to finalize a decision set that may be missing
        an outcome (W2 P7 review round 13).

        ``note_on`` marks an already-authoritative failure: a trace write
        failure then becomes a note on it instead of replacing it, while a
        success-path write failure still fails the run closed.
        """
        if not permits or effects is None:
            return
        failures: list[BaseException] = []
        for permit, confirmed in permits:
            before = effects.contract_record_count
            try:
                effects.record_dispatch_result(
                    stage_id=stage_id,
                    policy_id=confirmed.descriptor.policy_id,
                    effect_id=permit.effect_id,
                    permit_id=permit.permit_id,
                    outcome=outcome,
                    error=error,
                )
            except BaseException as trace_exc:
                # ``BaseException`` (cancellation, interpreter shutdown) must
                # not abort the loop either: the remaining permits still need
                # their outcomes, or the archive must refuse to finalize
                # (W2 P7 review round 14).
                failures.append(trace_exc)
                if (
                    before is not None
                    and effects.contract_record_count == before
                    and recorder is not None
                ):
                    # The archive ledger did not append the outcome, so the
                    # record set is not provably complete: refuse to finalize
                    # an archive that may be missing an enforced decision.
                    recorder.mark_contract_records_incomplete()
                if note_on is not None:
                    note_on.add_note(f"contract trace effect-result write failed: {trace_exc!r}")
        if failures and note_on is None:
            raise failures[0]

    async def _enforce_and_call_with_policies(
        self,
        capability: str,
        args: Mapping[str, Any],
        inputs: Mapping[str, Any],
        stage: StageSpec,
        *,
        allow_before: bool,
        run_opts: RunOptions,
        emitter: WorkflowEventEmitter,
        recorder: TraceRecorder | NoOpTraceRecorder | None = None,
        tool_name: str | None = None,
        effects: EffectMediator | None = None,
        verifier_root: Path | None = None,
        admitted: Mapping[str, AdmittedSubject] | None = None,
        plan: StageConfinementPlan | None = None,
        confinement: RunConfinement | None = None,
    ) -> Any:
        rec = resolve_recorder(recorder)
        policies = self._policies_by_trigger.get(capability, [])

        for policy in policies:
            if policy.kind == "deny" and policy.condition is not None:
                bound_args = self._bind_trigger_args(
                    policy.trigger, args, policy_id=policy.id, capability=capability
                )
                taped_outcome = rec.consume_taped_policy(policy.id)
                if taped_outcome is not None:
                    # Taped replay: reproduce the recorded outcome instead of
                    # re-evaluating the expression against scrubbed fixture
                    # arguments (path-scoped policies would wrongly deny
                    # opaque refs/placeholders). Order and milestones match
                    # the live run exactly; an exhausted tape falls through
                    # to live evaluation below and diverges honestly.
                    denied = taped_outcome == "denied"
                    await emitter.emit(
                        "policy_checked",
                        stage_id=stage.id,
                        capability=capability,
                        metadata={
                            "policy_id": policy.id,
                            "policy_kind": "deny",
                            "denied": denied,
                        },
                    )
                    rec.record_policy_evaluation(
                        None, policy.id, bound_args, "denied" if denied else "allowed"
                    )
                    if denied:
                        await emitter.emit(
                            "policy_denied",
                            stage_id=stage.id,
                            capability=capability,
                            error=f"Policy '{policy.id}' denied capability '{capability}'",
                            metadata={"policy_id": policy.id},
                        )
                        msg = f"Policy '{policy.id}' denied capability '{capability}'"
                        raise PolicyDeniedError(msg)
                    continue
                try:
                    denied = _eval_policy_expr(
                        policy.condition,
                        inputs,
                        bound_args,
                        policy_id=policy.id,
                        capability=capability,
                    )
                except DataUnavailableError as e:
                    await emitter.emit(
                        "policy_checked",
                        stage_id=stage.id,
                        capability=capability,
                        metadata={
                            "policy_id": policy.id,
                            "policy_kind": "deny",
                            "denied": True,
                            "error": str(e),
                        },
                    )
                    rec.record_policy_evaluation(None, policy.id, bound_args, "denied")
                    msg = (
                        f"Policy '{policy.id}': condition evaluation failed "
                        f"for capability '{capability}': {e}"
                    )
                    raise PolicyEvaluationError(msg) from e
                await emitter.emit(
                    "policy_checked",
                    stage_id=stage.id,
                    capability=capability,
                    metadata={
                        "policy_id": policy.id,
                        "policy_kind": "deny",
                        "denied": denied,
                    },
                )
                rec.record_policy_evaluation(
                    None, policy.id, bound_args, "denied" if denied else "allowed"
                )
                if denied:
                    await emitter.emit(
                        "policy_denied",
                        stage_id=stage.id,
                        capability=capability,
                        error=f"Policy '{policy.id}' denied capability '{capability}'",
                        metadata={"policy_id": policy.id},
                    )
                    msg = f"Policy '{policy.id}' denied capability '{capability}'"
                    raise PolicyDeniedError(msg)

        # A descriptor-bound policy collects one permit per confirmation and
        # consumes them immediately before the dispatch below. ``NIR-EC015``
        # denials surface as ``ContractDeniedError`` before the handler runs.
        #
        # Resolve the tool that will actually be dispatched so the mediator can
        # bind the canonical mediated operation (spec §8.5): ``ToolRegistry.call``
        # uses the named tool when given one and the first registered tool for
        # the capability otherwise, so resolve it the same way here.
        dispatch_tool: Tool | None = None
        if effects is not None:
            dispatch_tool = (
                self._tools.get_by_name(tool_name)
                if tool_name is not None
                else self._tools.get(capability)
            )
        pending_permits: list[tuple[ApprovalPermit, PreparedEffect]] = []
        for policy in policies:
            if policy.kind == "before" and allow_before:
                bound_args = self._bind_trigger_args(
                    policy.trigger, args, policy_id=policy.id, capability=capability
                )
                prepared: PreparedEffect | None = None
                if effects is not None:
                    # A generated artifact resolves operations from its own closed
                    # ``effect_profiles`` set, not the wider released catalog
                    # (spec §8.4); a host-configured W1 mediator keeps the global
                    # catalog. Either way the capability must be covered before a
                    # confirmation can be descriptor-bound.
                    has_profile = effects.capability_has_profile(capability)
                    requires_confirmation = any(
                        req.capability == "user.confirm" for req in policy.requires
                    )
                    if requires_confirmation:
                        if not has_profile:
                            # ``version_bound_subjects/v1`` requires every
                            # governed confirmation to be descriptor-bound.
                            # Falling back to boolean confirmation for an
                            # uncovered capability would be a silent downgrade
                            # (spec §8.5, ``NIR-EC018``).
                            effects.deny_missing_profile(
                                stage_id=stage.id, capability=capability, policy_id=policy.id
                            )
                        # Build the descriptor from the concrete mediated
                        # arguments before any confirmation is requested.
                        # Build the descriptor from the concrete mediated
                        # arguments and the dispatching tool's identity and
                        # declared parameter set before any confirmation is
                        # requested.
                        prepared = effects.prepare(
                            stage_id=stage.id,
                            capability=capability,
                            args=args,
                            policy_id=policy.id,
                            tool_id=dispatch_tool.name if dispatch_tool is not None else None,
                            tool_params=(
                                tuple(dispatch_tool.input_schema)
                                if dispatch_tool is not None
                                else None
                            ),
                            tool_defaults=(
                                dispatch_tool.param_defaults if dispatch_tool is not None else None
                            ),
                        )
                if emitter.has_sink or emitter.has_observer:
                    required_caps = [req.capability for req in policy.requires]
                    await emitter.emit(
                        "policy_checked",
                        stage_id=stage.id,
                        capability=capability,
                        metadata={
                            "policy_id": policy.id,
                            "policy_kind": "before",
                            "required_capabilities": required_caps,
                        },
                    )
                for req in policy.requires:
                    req_args = self._resolve_required_args(
                        req, inputs, bound_args, policy_id=policy.id, capability=capability
                    )
                    if req.capability == "user.confirm" and prepared is not None:
                        req_args = {"message": prepared.display}
                    elif not req_args and req.capability == "user.confirm":
                        req_args = {"message": f"Allow policy-required call before {capability}?"}
                    self._check_required_args_present(
                        req.capability, req_args, policy_id=policy.id, capability=capability
                    )
                    result = await self._enforce_policy_call(
                        req.capability,
                        req_args,
                        inputs,
                        stage,
                        run_opts,
                        emitter,
                        rec,
                        verifier_root=verifier_root,
                        plan=plan,
                        confinement=confinement,
                    )
                    if req.capability == "user.confirm" and result is False:
                        await emitter.emit(
                            "policy_denied",
                            stage_id=stage.id,
                            capability=capability,
                            error=f"user.confirm returned False for policy '{policy.id}'",
                            metadata={"policy_id": policy.id},
                        )
                        rec.record_policy_evaluation(None, policy.id, bound_args, "denied")
                        msg = (
                            f"Policy '{policy.id}': user.confirm returned False, "
                            f"blocking capability '{capability}'"
                        )
                        denial = PolicyDeniedError(msg)
                        if prepared is not None and effects is not None:
                            # The ledger must show the confirmation decision, not
                            # just the prepared descriptor (spec §8.7). The
                            # denial is constructed first so a failed record
                            # write stays a note on it and the archive refuses
                            # finalization (review round 18).
                            effects.confirmation_denied(
                                prepared, reason="user_declined", note_on=denial
                            )
                        raise denial
                    if (
                        req.capability == "user.confirm"
                        and prepared is not None
                        and effects is not None
                    ):
                        if result is not True:
                            await emitter.emit(
                                "policy_denied",
                                stage_id=stage.id,
                                capability=capability,
                                error=f"user.confirm did not approve policy '{policy.id}'",
                                metadata={"policy_id": policy.id},
                            )
                            rec.record_policy_evaluation(None, policy.id, bound_args, "denied")
                            msg = (
                                f"Policy '{policy.id}': user.confirm did not approve, "
                                f"blocking capability '{capability}'"
                            )
                            denial = PolicyDeniedError(msg)
                            effects.confirmation_denied(
                                prepared, reason="invalid_result", note_on=denial
                            )
                            raise denial
                        pending_permits.append((effects.issue_permit(prepared), prepared))
                rec.record_policy_evaluation(None, policy.id, bound_args, "allowed")

        # Consume the confirmed descriptors before any tool-call event is
        # emitted: an ``NIR-EC015`` denial must not look like a started call.
        # Consumption also fixes the dispatch arguments in canonical form, so
        # nothing after this point can change the mediated effect (spec §8.5).
        tool_args = dict(args)
        try:
            if pending_permits:
                if effects is None:  # pragma: no cover - permits imply a mediator
                    msg = "descriptor-bound confirmation requires an effect mediator"
                    raise WorkflowValidationError(  # noqa: TRY301 - narrows effects for the loop
                        msg
                    )
                for permit, confirmed in pending_permits:
                    dispatch_prepared = effects.prepare(
                        stage_id=stage.id,
                        capability=capability,
                        args=args,
                        policy_id=confirmed.descriptor.policy_id,
                        tool_id=dispatch_tool.name if dispatch_tool is not None else None,
                        tool_params=(
                            tuple(dispatch_tool.input_schema) if dispatch_tool is not None else None
                        ),
                        tool_defaults=(
                            dispatch_tool.param_defaults if dispatch_tool is not None else None
                        ),
                        profile=confirmed.profile,
                    )
                    effects.consume(permit, dispatch_prepared)
                    tool_args = effects.dispatch_args(dispatch_prepared, tool_args)

            # Emit tool_call_started before the handler runs.
            # Prefer the caller-provided tool_name; fall back to the first
            # registered tool for the capability.
            if tool_name is not None:
                resolved_name = tool_name
            else:
                tool_obj = self._tools.get(capability)
                resolved_name = tool_obj.name if tool_obj else capability
            # Assign the trace tool-call id before the live event so the
            # recorder can attribute the observed event deterministically.
            tool_call_id = rec.begin_tool_call(stage.id)
            await emitter.emit(
                "tool_call_started",
                stage_id=stage.id,
                capability=capability,
                tool_name=resolved_name,
                args=dict(tool_args),
            )
        except BaseException as exc:
            # Any failure between consumption and the handler (a trace sink
            # refusing the dispatch record, a recorder failure, a cancelled
            # ``tool_call_started``) leaves the handler uninvoked. Every permit
            # the mediator actually consumed — including one whose own
            # ``consume`` marked it consumed and then failed while recording
            # the dispatch decision — still gets a distinct ``not_dispatched``
            # outcome, and the original failure stays authoritative
            # (review round 6).
            self._record_permit_outcomes(
                [pair for pair in pending_permits if pair[0].consumed],
                effects,
                stage_id=stage.id,
                outcome="failed",
                error="not_dispatched",
                note_on=exc,
                recorder=rec,
            )
            raise

        mode = None
        launcher = None
        if capability == "os.shell" and plan is not None and confinement is not None:
            mode = CallModeRecord(opted_out=plan.config.mode == "off")
            launcher = confinement.launcher(plan, mode)
        ctx = ToolContext(
            workflow_id=self._manifest.workflow_id,
            stage_id=stage.id,
            inputs=inputs,
            metadata=run_opts.metadata,
            verifier_root=verifier_root,
            verifier_stage=_is_verifier_stage(self._contract, stage.id),
            admitted=admitted if admitted is not None else {},
            launcher=launcher,
        )
        try:
            try:
                with bind_shell_call(mode):
                    try:
                        result = await self._tools.call(
                            capability, tool_args, ctx, tool_name=tool_name
                        )
                    finally:
                        if launcher is not None:
                            await launcher.aclose()
            except Exception as handler_error:
                terminal = mode.terminal_error if mode is not None else None
                if terminal is not None and terminal is not handler_error:
                    raise terminal from handler_error
                raise
            if mode is not None:
                terminal = mode.terminal_error
                if mode.incomplete_launches and mode.denial is None:
                    launch = "unconfined" if mode.opted_out else "confined"
                    message = f"{launch} launch was interrupted before it produced a result"
                    if terminal is not None:
                        # Keep diagnostics from known non-denial failures (e.g. cleanup).
                        message = f"{message}: {terminal.message}"
                    raise ConfinementError(message) from terminal  # noqa: TRY301
                if terminal is not None:
                    raise terminal  # noqa: TRY301
        except Exception as exc:
            # The handler failed after the permits were consumed: record the
            # external outcome first, without letting a trace failure replace
            # the original failure, whose denial/error record stays
            # authoritative (mirrors the denial trace convention). The outcome
            # is known the moment the handler raises, and a later recorder
            # failure must not be able to drop it (review round 3).
            self._record_permit_outcomes(
                pending_permits,
                effects,
                stage_id=stage.id,
                outcome="failed",
                error=stable_error(exc)[0],
                note_on=exc,
                recorder=rec,
            )
            try:
                rec.record_tool_error(tool_call_id, exc)
            except Exception as rec_exc:
                # The handler error is the run's authoritative failure; a
                # recorder failure is secondary and must not replace it
                # (review round 3).
                exc.add_note(f"recorder tool-error write failed: {rec_exc!r}")
            try:
                await emitter.emit(
                    "tool_call_failed",
                    stage_id=stage.id,
                    capability=capability,
                    tool_name=resolved_name,
                    error=str(_active_exception()),
                    metadata={"confinement": mode.mode} if mode is not None else {},
                )
            except asyncio.CancelledError:
                raise
            except BaseException as event_exc:
                if mode is None or (mode.terminal_error is None and not mode.incomplete_launches):
                    raise
                exc.add_note(f"tool_call_failed event emission failed: {event_exc!r}")
            raise
        except BaseException as exc:
            # The handler was dispatched and then the run was cancelled or
            # otherwise interrupted: its outcome is failed with the stable
            # error category, never ``not_dispatched``. The outcome is
            # recorded without replacing the original exception (review
            # round 6).
            taxonomy = tool_error_taxonomy(exc)
            self._record_permit_outcomes(
                pending_permits,
                effects,
                stage_id=stage.id,
                outcome="failed",
                error=stable_error(exc)[0],  # preserve the existing permit ledger taxonomy
                note_on=exc,
                recorder=rec,
            )
            if mode is not None:
                # Revocation and teardown precede observation, even on cancellation.
                try:
                    rec.record_tool_error(tool_call_id, exc, taxonomy=taxonomy)
                except BaseException as rec_exc:
                    exc.add_note(f"recorder interrupted-tool write failed: {rec_exc!r}")
                try:
                    await emitter.emit(
                        "tool_call_failed",
                        stage_id=stage.id,
                        capability=capability,
                        tool_name=resolved_name,
                        error="Interrupted shell call",
                        metadata={"error_type": taxonomy[1], "confinement": mode.mode},
                    )
                except BaseException as event_exc:
                    exc.add_note(f"interrupted-tool event failed: {event_exc!r}")
            raise
        # ``effect_dispatch`` recorded the mediation decision (consumed); this
        # records the external handler outcome separately, so the archive
        # cannot read ``consumed`` as handler success (spec §8.7). The handler
        # has already returned, so the outcome is known: record it before the
        # generic tool-result event, because a later recorder failure must not
        # be able to drop an external success from the archive (review round 1).
        self._record_permit_outcomes(
            pending_permits,
            effects,
            stage_id=stage.id,
            outcome="succeeded",
            recorder=rec,
        )
        rec.record_tool_result(tool_call_id, result, args=dict(tool_args))
        completed_metadata = {"result_preview": _safe_result_preview(result)}
        if mode is not None:
            completed_metadata["confinement"] = mode.mode
        await emitter.emit(
            "tool_call_completed",
            stage_id=stage.id,
            capability=capability,
            tool_name=resolved_name,
            metadata=completed_metadata,
        )
        return result

    @staticmethod
    def _bind_trigger_args(
        trigger: TriggerSpec,
        args: Mapping[str, Any],
        *,
        policy_id: str,
        capability: str,
    ) -> dict[str, Any]:
        bound: dict[str, Any] = {}
        spec = CAPABILITY_CATALOG.get(capability)
        bound_types: dict[str, CapabilityParamType] = (
            {p.name: p.type for p in spec.required_params} if spec else {}
        )
        for bound_var, arg_name in trigger.bind.items():
            if arg_name not in args:
                msg = (
                    f"Policy '{policy_id}': trigger-bound argument '{arg_name}' "
                    f"is missing from capability '{capability}' call args"
                )
                raise PolicyEvaluationError(msg)
            val = args[arg_name]
            if bound_types.get(arg_name) == CapabilityParamType.PATH and isinstance(val, str):
                val = Path(val)
            bound[bound_var] = val
        return bound

    @staticmethod
    def _resolve_required_args(
        req: RequiredCapabilitySpec,
        inputs: Mapping[str, Any],
        bound_args: Mapping[str, Any],
        *,
        policy_id: str,
        capability: str,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for arg_name, ref in req.args.items():
            result[arg_name] = _resolve_policy_ref(
                ref, inputs, bound_args, policy_id=policy_id, capability=capability
            )
        return result

    @staticmethod
    def _check_required_args_present(
        req_capability: str,
        req_args: Mapping[str, Any],
        *,
        policy_id: str,
        capability: str,
    ) -> None:
        spec = CAPABILITY_CATALOG.get(req_capability)
        if spec is None:
            msg = (
                f"Policy '{policy_id}': required capability '{req_capability}' "
                f"is not in the catalog"
            )
            raise PolicyEvaluationError(msg)
        for param in spec.required_params:
            # Optional catalog params need not be bound in policies.
            if not param.required:
                continue
            if param.name not in req_args or req_args[param.name] is None:
                msg = (
                    f"Policy '{policy_id}': required capability '{req_capability}' "
                    f"is missing catalog-required argument '{param.name}' "
                    f"for original capability '{capability}'"
                )
                raise PolicyEvaluationError(msg)

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    async def stream(
        self,
        inputs: Mapping[str, Any],
        *,
        options: RunOptions | None = None,
        trace_recorder: TraceRecorder | NoOpTraceRecorder | None = None,
    ) -> AsyncIterator[WorkflowEvent]:
        queue: asyncio.Queue[WorkflowEvent | _RunDone] = asyncio.Queue()

        async def sink(event: WorkflowEvent) -> None:
            await queue.put(event)

        async def run_task() -> None:
            try:
                await self.run(
                    inputs, options=options, event_sink=sink, trace_recorder=trace_recorder
                )
            except BaseException as exc:
                await queue.put(_RunDone(error=exc))
            else:
                await queue.put(_RunDone(error=None))

        task = asyncio.create_task(run_task())
        try:
            while True:
                item = await queue.get()
                if isinstance(item, _RunDone):
                    if item.error is not None:
                        raise item.error  # noqa: TRY301
                    return
                yield item
        except (asyncio.CancelledError, GeneratorExit):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            raise
        except BaseException:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            raise

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_stage(self, stage_id: str) -> StageSpec:
        stage = self._stage_map.get(stage_id)
        if stage is None:
            msg = f"Stage '{stage_id}' not found in manifest"
            raise WorkflowValidationError(msg)
        return stage


# ---------------------------------------------------------------------------
# Read resolution helpers
# ---------------------------------------------------------------------------


# The ordinary ``pathlib`` value classes. A custom ``os.PathLike`` or a
# ``Path`` subclass defined outside ``pathlib`` can carry arbitrary state
# (including a snapshot handle), so the workflow-input check accepts only these
# exact classes; ``_coerce_path_inputs`` rebuilds path-typed inputs as plain
# ``Path`` values first.
_PLAIN_PATH_TYPES: tuple[type, ...] = (
    Path,
    PurePath,
    PurePosixPath,
    PureWindowsPath,
    PosixPath,
    WindowsPath,
)


# Sentinel for ``_plain_leaf``: ``None`` is a valid plain value, so a distinct
# object marks "not a JSON scalar".
_MISSING: object = object()


def _plain_str(value: object) -> str:
    """Return the plain ``str`` value of a (possibly subclassed) string.

    Calling the base descriptor directly bypasses an overridden ``__str__``
    that could return the wrapper (and its attributes) instead of a plain
    string. Callers validate the type first; the guard keeps this total.
    """
    if not isinstance(value, str):  # pragma: no cover - callers validate first
        msg = f"expected a string, got {type(value).__name__}"
        raise TypeError(msg)
    return str.__str__(value)


def _plain_leaf(value: Any) -> Any:
    """Return a plain JSON scalar for ``value``, or ``_MISSING``.

    Exact primitives cannot carry attributes and are returned unchanged. A
    subclass is rebuilt through the base type's own implementation; calling
    the base descriptor directly also bypasses an overridden ``__str__``/
    ``__int__``/``__float__`` that could otherwise return the wrapper itself.
    This strips hidden runtime state — a ``str`` subclass holding a
    ``SnapshotHandle``, for example — before the value enters stage, model, or
    trace context.
    """
    if value is None or type(value) is bool:
        return value
    if type(value) is str or type(value) is int or type(value) is float:
        return value
    if isinstance(value, str):
        return _plain_str(value)
    if isinstance(value, int):
        return int.__int__(value)
    if isinstance(value, float):
        return float.__float__(value)
    return _MISSING


def _plain_path(value: str | os.PathLike[str]) -> Path:
    """Rebuild an accepted path value as a plain concrete path.

    ``Path`` stores the string it was constructed from, so a path built from a
    ``str`` subclass keeps that wrapper (and any attributes) in its internal
    raw parts. Forcing the ``os.fspath`` result through ``str.__str__`` strips
    the wrapper before the plain path is built.
    """
    return Path(_plain_str(os.fspath(value)))


def _normalize_workflow_input(value: Any, *, path: str, _seen: set[int] | None = None) -> Any:
    """Validate a workflow input tree and rebuild it with plain values.

    A handle has no DSL or JSON form and must never enter readable, model, or
    stage-output context (spec §8.3.1 step 2). Mappings, lists, and tuples are
    walked recursively; sets and frozensets are rejected because the input
    tree is JSON-shaped and an unordered set has no canonical form. Scalars
    must be JSON-representable too: non-finite numbers and lone-surrogate
    strings are refused at every depth (values and mapping keys) because the
    shared RFC 8785 canonicalizer rejects them. Mapping keys must be strings
    for the same reason, so a handle cannot hide as a key either. Container
    identities are tracked so a cyclic value fails as a controlled validation
    error instead of a ``RecursionError``. Every accepted value is rebuilt as
    a plain value (``_plain_leaf``/``_plain_path``), so a ``str``, ``Path``,
    or container subclass cannot carry hidden state into stage context.
    """
    if isinstance(value, SnapshotHandle):
        msg = (
            f"workflow input '{path}' contains an OpaqueSnapshotHandle; snapshot "
            "handles are runtime-only capabilities and cannot be workflow values"
        )
        raise WorkflowValidationError(msg)
    if type(value) in _PLAIN_PATH_TYPES:
        return _plain_path(value)
    leaf = _plain_leaf(value)
    if leaf is not _MISSING:
        if isinstance(leaf, float) and not math.isfinite(leaf):
            msg = (
                f"workflow input '{path}' is a non-finite number; workflow "
                "inputs are JSON-shaped and JCS rejects non-finite numbers"
            )
            raise WorkflowValidationError(msg)
        if isinstance(leaf, str) and not _check_string_utf8(leaf):
            msg = (
                f"workflow input '{path}' contains invalid Unicode (lone "
                "surrogate); workflow inputs are JSON-shaped"
            )
            raise WorkflowValidationError(msg)
        return leaf
    if isinstance(value, (set, frozenset)):
        kind = "frozenset" if isinstance(value, frozenset) else "set"
        msg = (
            f"workflow input '{path}' is a {kind}; workflow "
            "inputs are JSON-shaped, and an unordered set has no canonical form"
        )
        raise WorkflowValidationError(msg)
    seen: set[int] = _seen if _seen is not None else set()
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        container_id = id(mapping)
        if container_id in seen:
            msg = f"workflow input '{path}' contains a cyclic mapping"
            raise WorkflowValidationError(msg)
        seen.add(container_id)
        try:
            normalized: dict[str, Any] = {}
            for key, item in mapping.items():
                if not isinstance(key, str):
                    msg = (
                        f"workflow input '{path}' has a non-string mapping key "
                        f"({type(key).__name__}); workflow inputs are JSON-shaped"
                    )
                    raise WorkflowValidationError(msg)
                key_str = _plain_str(key)
                if not _check_string_utf8(key_str):
                    msg = (
                        f"workflow input '{path}' has a mapping key containing "
                        "invalid Unicode (lone surrogate); workflow inputs are "
                        "JSON-shaped"
                    )
                    raise WorkflowValidationError(msg)
                normalized[key_str] = _normalize_workflow_input(
                    item, path=f"{path}.{key_str}", _seen=seen
                )
            return normalized
        finally:
            seen.discard(container_id)
    if isinstance(value, (list, tuple)):
        sequence = cast("Iterable[object]", value)
        container_id = id(sequence)
        if container_id in seen:
            msg = f"workflow input '{path}' contains a cyclic sequence"
            raise WorkflowValidationError(msg)
        seen.add(container_id)
        try:
            items = [
                _normalize_workflow_input(item, path=f"{path}[{index}]", _seen=seen)
                for index, item in enumerate(sequence)
            ]
        finally:
            seen.discard(container_id)
        return items if isinstance(value, list) else tuple(items)
    # The input tree is JSON-shaped (plus ordinary ``pathlib`` paths), so any
    # other leaf is a runtime capability object the compiler never described.
    # ``AdmittedSubject`` is the sharp case: it carries the evidence-named
    # snapshot handle, so accepting it would hand a model- or prompt-driven
    # stage the opaque token the input check exists to exclude. A custom
    # ``os.PathLike`` (or a ``Path`` subclass defined outside ``pathlib``) is
    # refused for the same reason: it can carry arbitrary state, including a
    # handle, while passing an ``os.PathLike`` check. Path-typed inputs are
    # canonicalized to plain ``Path`` values by ``_coerce_path_inputs`` before
    # this check runs.
    msg = (
        f"workflow input '{path}' has non-JSON-shaped type {type(value).__name__}; "
        "workflow inputs may contain only JSON values, ordinary pathlib paths, "
        "and their containers, so a runtime capability object cannot enter "
        "stage or model context"
    )
    raise WorkflowValidationError(msg)


def _normalize_json_value(value: Any, *, field_name: str, stage_id: str) -> Any:
    """Check a JSON output value and rebuild it as plain values in one pass.

    Each container is iterated exactly once, so a stateful ``list``/``dict``
    subclass cannot yield safe values to a checking pass and a different value
    (for example a ``SnapshotHandle``) to a rebuilding pass. Non-finite
    numbers, invalid Unicode, non-string keys, and any leaf that is not a JSON
    value are rejected instead of passed through.
    """
    leaf = _plain_leaf(value)
    if leaf is not _MISSING:
        if isinstance(leaf, str) and not _check_string_utf8(leaf):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': "
                "string contains invalid Unicode (lone surrogate)"
            )
            raise StageOutputValidationError(msg)
        if isinstance(leaf, float) and not math.isfinite(leaf):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': "
                f"expected JSON-safe value, got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        return leaf
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        normalized: dict[str, Any] = {}
        for key, item in mapping.items():
            if not isinstance(key, str) or not _check_string_utf8(key):
                msg = (
                    f"Stage '{stage_id}' output field '{field_name}': "
                    f"expected JSON-safe value, got {type(key).__name__}"
                )
                raise StageOutputValidationError(msg)
            normalized[_plain_str(key)] = _normalize_json_value(
                item, field_name=field_name, stage_id=stage_id
            )
        return normalized
    if isinstance(value, (list, tuple)):
        sequence = cast("list[object] | tuple[object, ...]", value)
        items = [
            _normalize_json_value(item, field_name=field_name, stage_id=stage_id)
            for item in sequence
        ]
        return items if isinstance(value, list) else tuple(items)
    msg = (
        f"Stage '{stage_id}' output field '{field_name}': "
        f"expected JSON-safe value, got {type(value).__name__}"
    )
    raise StageOutputValidationError(msg)


def _normalize_write_value(value: Any, write_type: str, field_name: str, stage_id: str) -> Any:
    """Check one stage output value and rebuild it as a plain value.

    Type checking and rebuilding happen in the same pass, and every container
    is iterated exactly once, so a stateful subclass cannot present one value
    to a checking pass and another to the rebuild. Accepted values are plain;
    wrong or unrecognized values raise ``StageOutputValidationError`` with the
    same wording as ``_validate_write_type``.
    """
    if write_type == "string":
        if not isinstance(value, str):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected str, "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        plain = _plain_str(value)
        if not _check_string_utf8(plain):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': "
                "string contains invalid Unicode (lone surrogate)"
            )
            raise StageOutputValidationError(msg)
        return plain
    if write_type == "bool":
        if type(value) is not bool:
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected bool, "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        return value
    if write_type == "path":
        if not isinstance(value, Path):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected Path, "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        try:
            return _plain_path(value)
        except (TypeError, ValueError) as exc:
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': "
                f"expected Path, got {type(value).__name__} ({exc})"
            )
            raise StageOutputValidationError(msg) from exc
    if write_type == "string[]":
        if not isinstance(value, list):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected list[str], "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        items: list[str] = []
        for item in cast("list[object]", value):
            if not isinstance(item, str):
                msg = (
                    f"Stage '{stage_id}' output field '{field_name}': expected list[str] "
                    f"but contains non-string elements"
                )
                raise StageOutputValidationError(msg)
            plain = _plain_str(item)
            if not _check_string_utf8(plain):
                msg = (
                    f"Stage '{stage_id}' output field '{field_name}': "
                    "string contains invalid Unicode (lone surrogate)"
                )
                raise StageOutputValidationError(msg)
            items.append(plain)
        return items
    if write_type == "number":
        # accept int/float, reject bool (bool subclasses int)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected int/float (number), "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        if type(value) is int or type(value) is float:
            plain = value
        elif isinstance(value, int):
            plain = int.__int__(value)
        else:
            plain = float.__float__(value)
        # The output value is canonicalized (RFC 8785) for stage context,
        # events, terminal results, and verifier evidence; JCS rejects
        # non-finite numbers, so the boundary must refuse them here instead of
        # letting a raw ``ValueError`` escape from canonicalization later.
        if isinstance(plain, float) and not math.isfinite(plain):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': "
                f"expected finite number, got {plain!r}"
            )
            raise StageOutputValidationError(msg)
        return plain
    if write_type == "json":
        return _normalize_json_value(value, field_name=field_name, stage_id=stage_id)
    msg = f"Stage '{stage_id}' output field '{field_name}': unsupported type '{write_type}'"
    raise StageOutputValidationError(msg)


def _resolve_read_ref(
    ref: RefSpec,
    inputs: Mapping[str, Any],
    stage_outputs: Mapping[str, Mapping[str, Any]],
) -> Any:
    if ref.kind == "input":
        return inputs.get(ref.name) if ref.name is not None else None
    if ref.kind == "node_output":
        if ref.node is None or ref.field is None:
            return None
        node = stage_outputs.get(ref.node)
        if node is None:
            return None
        return node.get(ref.field)
    if ref.kind == "bound":
        msg = f"Read refs bound variable '{ref.name}' which is policy-local only"
        raise DataUnavailableError(msg)
    return None


def _resolve_guard_ref(
    ref: RefSpec,
    inputs: Mapping[str, Any],
    stage_outputs: Mapping[str, Mapping[str, Any]],
) -> Any:
    if ref.kind == "bound":
        msg = f"Guard refs bound variable '{ref.name}' which is policy-local only"
        raise DataUnavailableError(msg)
    return _resolve_read_ref(ref, inputs, stage_outputs)


def _resolve_policy_ref(
    ref: RefSpec,
    inputs: Mapping[str, Any],
    bound_args: Mapping[str, Any],
    *,
    policy_id: str,
    capability: str,
) -> Any:
    if ref.kind == "input":
        if ref.name is None or ref.name not in inputs:
            msg = (
                f"Policy '{policy_id}' for capability '{capability}': "
                f"input ref '{ref.name}' is not provided"
            )
            raise PolicyEvaluationError(msg)
        return inputs[ref.name]
    if ref.kind == "bound":
        if ref.name is None or ref.name not in bound_args:
            msg = (
                f"Policy '{policy_id}' for capability '{capability}': "
                f"bound ref '{ref.name}' could not be resolved"
            )
            raise PolicyEvaluationError(msg)
        return bound_args[ref.name]
    if ref.kind == "node_output":
        msg = (
            f"Policy '{policy_id}' for capability '{capability}': "
            f"refs node_output '{ref.node}.{ref.field}' which is not allowed"
        )
        raise PolicyEvaluationError(msg)
    return None


def _read_display_key(ref: RefSpec) -> str:
    if ref.kind == "input":
        return f"input.{ref.name}"
    if ref.kind == "node_output":
        return f"{ref.node}.{ref.field}"
    return f"unknown.{ref.name}"


# ---------------------------------------------------------------------------
# Write type validation
# ---------------------------------------------------------------------------


def tool_satisfies_stage_outputs(
    tool_output_schema: Mapping[str, type] | None, writes: tuple[WriteSpec, ...]
) -> bool:
    """Check whether a tool's output schema satisfies a stage's write requirements."""
    if tool_output_schema is None:
        return all(w.optional for w in writes)
    for w in writes:
        if w.optional:
            continue
        if w.name not in tool_output_schema:
            return False
        field_type = tool_output_schema[w.name]
        if not _type_satisfies_write(field_type, w.type):
            return False
    return True


def _type_satisfies_write(py_type: type, write_type: str) -> bool:
    """Check whether a Python type is compatible with a NemoIR write type."""
    if write_type == "string":
        return py_type is str
    if write_type == "bool":
        return py_type is bool
    if write_type == "path":
        return py_type in (str, Path)
    if write_type == "number":
        # accept int/float; bool is rejected because type(True) is bool, not int
        return py_type in (int, float)
    if write_type == "string[]":
        origin = get_origin(py_type)
        if origin is list:
            return True
        return py_type is list
    if write_type == "json":
        # Accept any JSON-serializable Python type.
        return py_type in (dict, list, str, int, float, bool, type(None), Any)
    return False


def _non_defaulted_tool_params(tool: Tool) -> frozenset[str]:
    """Return the set of tool params that have no default value."""
    required: set[str] = set()
    sig = inspect.signature(tool.handler)
    for name in tool.input_schema:
        if name == "ctx":
            continue
        param = sig.parameters.get(name)
        if param is not None and param.default is inspect.Parameter.empty:
            required.add(name)
    return frozenset(required)


def _validate_json_safe(value: Any, field_name: str, stage_id: str) -> None:
    """Recursively validate a JSON-safe value — rejects set, bytes, etc."""
    if not _is_json_safe_value(value):
        msg = (
            f"Stage '{stage_id}' output field '{field_name}': "
            f"expected JSON-safe value, got {type(value).__name__}"
        )
        raise StageOutputValidationError(msg)


def _check_string_utf8(value: str) -> bool:
    """Return False if string contains lone surrogates (not valid UTF-8/I-JSON)."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_json_safe_value(value: Any) -> bool:
    """Recursively check that a value can round-trip through JSON."""
    if value is None:
        return True
    if isinstance(value, bool):
        return True
    if isinstance(value, str):
        return _check_string_utf8(value)
    if isinstance(value, (int, float)):
        return not isinstance(value, bool) and math.isfinite(value)
    if isinstance(value, (list, tuple)):
        values = cast("list[object] | tuple[object, ...]", value)
        return all(_is_json_safe_value(item) for item in values)
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return all(
            isinstance(k, str) and _check_string_utf8(k) and _is_json_safe_value(v)
            for k, v in mapping.items()
        )
    return False


def _validate_write_type(value: Any, write_type: str, field_name: str, stage_id: str) -> None:
    if write_type == "string":
        if not isinstance(value, str):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected str, "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        if not _check_string_utf8(value):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': "
                "string contains invalid Unicode (lone surrogate)"
            )
            raise StageOutputValidationError(msg)
    elif write_type == "bool":
        if not isinstance(value, bool):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected bool, "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
    elif write_type == "path":
        if not isinstance(value, Path):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected Path, "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
    elif write_type == "string[]":
        if not isinstance(value, list):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected list[str], "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        if not all(isinstance(v, str) for v in value):  # type: ignore[reportUnknownVariableType]
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected list[str] "
                f"but contains non-string elements"
            )
            raise StageOutputValidationError(msg)
        if not all(_check_string_utf8(v) for v in value):  # type: ignore[reportUnknownVariableType]
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': "
                "string contains invalid Unicode (lone surrogate)"
            )
            raise StageOutputValidationError(msg)
    elif write_type == "number":
        # accept int/float, reject bool (bool subclasses int)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': expected int/float (number), "
                f"got {type(value).__name__}"
            )
            raise StageOutputValidationError(msg)
        if isinstance(value, float) and not math.isfinite(value):
            msg = (
                f"Stage '{stage_id}' output field '{field_name}': "
                f"expected finite number, got {value!r}"
            )
            raise StageOutputValidationError(msg)
    elif write_type == "json":
        # Recursively validate JSON-safe values (no set, frozenset, bytes, etc.).
        _validate_json_safe(value, field_name, stage_id)
    else:
        msg = f"Stage '{stage_id}' output field '{field_name}': unsupported type '{write_type}'"
        raise StageOutputValidationError(msg)


# ---------------------------------------------------------------------------
# Expression evaluation helpers
# ---------------------------------------------------------------------------


def _eval_guard_expr(
    expr: ExprSpec,
    inputs: Mapping[str, Any],
    stage_outputs: Mapping[str, Mapping[str, Any]],
) -> Any:
    return _eval_expr_impl(
        expr,
        lambda r: _resolve_guard_ref(r, inputs, stage_outputs),
        lambda e: _eval_guard_expr(e, inputs, stage_outputs),
    )


def _eval_policy_expr(
    expr: ExprSpec,
    inputs: Mapping[str, Any],
    bound_args: Mapping[str, Any],
    *,
    policy_id: str,
    capability: str,
) -> Any:
    return _eval_expr_impl(
        expr,
        lambda r: _resolve_policy_ref(
            r, inputs, bound_args, policy_id=policy_id, capability=capability
        ),
        lambda e: _eval_policy_expr(
            e, inputs, bound_args, policy_id=policy_id, capability=capability
        ),
    )


def _eval_expr_impl(
    expr: ExprSpec,
    resolve: Callable[[RefSpec], Any],
    recurse: Callable[[ExprSpec], Any],
) -> Any:
    if expr.kind == "ref":
        if expr.ref is None:
            msg = "Ref expression has no ref"
            raise DataUnavailableError(msg)
        return resolve(expr.ref)
    if expr.kind == "literal":
        return expr.value
    if expr.kind == "not":
        if expr.expr is None:
            msg = "Not expression has no inner expr"
            raise DataUnavailableError(msg)
        inner = recurse(expr.expr)
        return not inner
    if expr.kind == "method_call":
        if expr.receiver is None:
            msg = "Method call has no receiver"
            raise DataUnavailableError(msg)
        receiver_val = recurse(expr.receiver)
        arg_vals = [recurse(a) for a in expr.args]
        return _eval_method_call(expr.method, receiver_val, arg_vals)
    if expr.kind == "and":
        return all(recurse(e) for e in expr.exprs)
    if expr.kind == "or":
        return any(recurse(e) for e in expr.exprs)
    if expr.kind == "compare":
        if expr.op is None or expr.left is None or expr.right is None:
            msg = "Compare expression missing op/left/right"
            raise DataUnavailableError(msg)
        # Defensive op check: accept only gt/gte/lt/lte
        if expr.op not in {"gt", "gte", "lt", "lte"}:
            msg = f"Unknown compare op '{expr.op}'; expected gt, gte, lt, or lte"
            raise PolicyEvaluationError(msg)
        left_val = recurse(expr.left)
        right_val = recurse(expr.right)
        # None propagation: fail-closed for guards
        if left_val is None or right_val is None:
            return False
        if expr.op == "gt":
            return left_val > right_val
        if expr.op == "gte":
            return left_val >= right_val
        if expr.op == "lt":
            return left_val < right_val
        if expr.op == "lte":
            return left_val <= right_val
        return False
    if expr.kind == "binop":
        if expr.op is None or expr.left is None or expr.right is None:
            msg = "Binop expression missing op/left/right"
            raise DataUnavailableError(msg)
        if expr.op not in {"add", "sub", "mul", "div"}:
            msg = f"Unknown binop '{expr.op}'; expected add, sub, mul, or div"
            raise PolicyEvaluationError(msg)
        left_val = recurse(expr.left)
        right_val = recurse(expr.right)
        # None propagation: return None (SQL-null-style → enclosing compare becomes False)
        if left_val is None or right_val is None:
            return None
        if expr.op == "add":
            return left_val + right_val
        if expr.op == "sub":
            return left_val - right_val
        if expr.op == "mul":
            return left_val * right_val
        if expr.op == "div":
            if right_val == 0:
                msg = "Division by zero in binop"
                raise PolicyEvaluationError(msg)
            return left_val / right_val
        return None
    msg = f"Unknown expression kind '{expr.kind}'"
    raise DataUnavailableError(msg)


def _eval_method_call(
    method: str | None,
    receiver_val: Any,
    arg_vals: list[Any],
) -> Any:
    if method == "contains":
        return _method_contains(receiver_val, arg_vals)
    if method == "eq":
        return _method_eq(receiver_val, arg_vals)
    if method == "starts_with":
        return _method_starts_with(receiver_val, arg_vals)
    msg = f"Unknown method '{method}'"
    raise DataUnavailableError(msg)


def _method_contains(receiver_val: Any, arg_vals: list[Any]) -> Any:
    # Plan §5: contains accepts exactly 1 argument.
    if len(arg_vals) != 1:
        msg = "contains() requires exactly 1 argument"
        raise DataUnavailableError(msg)
    target = arg_vals[0]

    if isinstance(receiver_val, str):
        # string.contains(string) — substring match.
        # string.contains(Path) is rejected (docs/dsl-and-ir.md §6); path-typed
        # inputs and bound args are coerced at the runtime boundary instead.
        if not isinstance(target, str):
            msg = f"string.contains() argument must be string, got {type(target).__name__}"
            raise DataUnavailableError(msg)
        return target in receiver_val

    if isinstance(receiver_val, Path):
        # Path.contains(Path|string) — path containment.
        if isinstance(target, str):
            target = Path(target)
        if isinstance(target, Path):
            try:
                cwd_resolved = receiver_val.resolve(strict=False)
                target_resolved = (
                    receiver_val / target if not target.is_absolute() else target
                ).resolve(strict=False)
            except (OSError, ValueError):
                return False
            else:
                return target_resolved == cwd_resolved or cwd_resolved in target_resolved.parents
        return False

    msg = f"contains() receiver must be Path or string, got {type(receiver_val).__name__}"
    raise DataUnavailableError(msg)


def _method_eq(receiver_val: Any, arg_vals: list[Any]) -> Any:
    if len(arg_vals) != 1:
        msg = "eq() requires exactly 1 argument"
        raise DataUnavailableError(msg)
    arg = arg_vals[0]
    # §3.4 ordering-only rule — defensive (plan §8.4): runtime manifests
    # can bypass DSL/IR validation, so reject numeric operands here too.
    if _is_number_value(receiver_val) or _is_number_value(arg):
        msg = (
            "eq() does not support number operands; use a compare predicate "
            "(>, >=, <, <=) or `score - x > eps` for near-equality"
        )
        raise PolicyEvaluationError(msg)
    return _eq(receiver_val, arg)


def _is_number_value(v: Any) -> bool:
    """True if `v` is a numeric value (int or float), excluding bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _method_starts_with(receiver_val: Any, arg_vals: list[Any]) -> Any:
    if len(arg_vals) != 1:
        msg = "starts_with() requires exactly 1 argument"
        raise DataUnavailableError(msg)
    if not isinstance(receiver_val, str):
        msg = f"starts_with() receiver must be string, got {type(receiver_val).__name__}"
        raise DataUnavailableError(msg)
    arg = arg_vals[0]
    if not isinstance(arg, str):
        msg = f"starts_with() argument must be string, got {type(arg).__name__}"
        raise DataUnavailableError(msg)
    return receiver_val.startswith(arg)


def _eq(a: Any, b: Any) -> bool:
    a_is_path = isinstance(a, Path)
    b_is_path = isinstance(b, Path)
    if a_is_path or b_is_path:
        # Plan §5.1: coerce string operands to Path, then
        # absolute → resolve(strict=False), relative → lexical normpath.
        a_p = Path(a) if not a_is_path else a
        b_p = Path(b) if not b_is_path else b
        if a_p.is_absolute() or b_p.is_absolute():
            return a_p.resolve(strict=False) == b_p.resolve(strict=False)
        # both relative: lexical normalized compare
        return os.path.normpath(str(a_p)) == os.path.normpath(str(b_p))
    # Both operands are strings (neither is a Path).  This branch is
    # only reached for genuinely string-typed receivers (e.g. `command`
    # from os.shell) — path-typed inputs and bound vars are coerced to
    # Path at the binding boundary (see _bind_trigger_args,
    # _coerce_path_inputs).  Raw equality is correct here because
    # path-normalising a shell command would be wrong.
    return a == b


# ---------------------------------------------------------------------------
# Streaming helpers (internal)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RunDone:
    """Sentinel pushed to the stream queue when a run finishes."""

    error: BaseException | None = None


# ---------------------------------------------------------------------------
# Event helpers (internal)
# ---------------------------------------------------------------------------


def _active_exception() -> str:
    """Return the current active exception as a string."""
    import sys  # noqa: PLC0415

    exc = sys.exc_info()[1]
    if exc is not None:
        return f"{type(exc).__name__}: {exc}"
    return "unknown"


_RESULT_PREVIEW_MAX_LEN = 200


def _safe_result_preview(value: Any) -> str | None:
    """Return a short, safe preview of a tool result for event metadata.

    Large results are truncated to avoid bloating events.
    """
    if value is None:
        return "null"
    if isinstance(value, str):
        if len(value) > _RESULT_PREVIEW_MAX_LEN:
            return value[:_RESULT_PREVIEW_MAX_LEN] + "..."
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, dict)):
        import json  # noqa: PLC0415

        s = json.dumps(value, default=str)
        if len(s) > _RESULT_PREVIEW_MAX_LEN:
            return s[:_RESULT_PREVIEW_MAX_LEN] + "..."
        return s
    return str(type(value).__name__)


# -- manifest-versus-IR binding (review 2, N2/B1) ------------------------------
#
# The generated ``_manifest.py`` is a literal transcription of the hashed
# ``workflow.json``. ``verify_manifest_matches_ir`` rebuilds that transcription
# from the IR and requires equality, so a hand edit of the stage graph, guards,
# exec arguments, ``requires``, policies, inputs, subject providers, effect
# profiles or confirmation bindings is refused before a run starts. It mirrors
# the Python backend's emitters (``translate.rs``) field by field.


def _ir_mapping(value: object, what: str) -> Any:
    # Typed ``Any``: the values read from it are only compared with the
    # generated manifest, never trusted; a wrong shape fails the comparison.
    if not isinstance(value, Mapping):
        msg = f"workflow.json {what} is not an object"
        raise WorkflowValidationError(msg)
    return cast("Mapping[str, Any]", value)


def _ir_list(value: object, what: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        msg = f"workflow.json {what} is not a list"
        raise WorkflowValidationError(msg)
    return cast("list[Any]", value)


def _ref_from_ir(value: object) -> RefSpec:
    ref = _ir_mapping(value, "ref")
    kind = ref.get("kind")
    if kind == "node_output":
        return RefSpec(kind="node_output", node=ref.get("node"), field=ref.get("field"))
    if kind in ("input", "bound"):
        return RefSpec(kind=kind, name=ref.get("name"))
    msg = f"workflow.json ref has unknown kind {kind!r}"
    raise WorkflowValidationError(msg)


def _expr_from_ir(value: object) -> ExprSpec:
    expr = _ir_mapping(value, "expression")
    kind = expr.get("kind")
    if kind == "ref":
        return ExprSpec(kind="ref", ref=_ref_from_ir(expr.get("ref")))
    if kind == "literal":
        return ExprSpec(kind="literal", type=expr.get("type"), value=expr.get("value"))
    if kind == "not":
        return ExprSpec(kind="not", expr=_expr_from_ir(expr.get("expr")))
    if kind == "method_call":
        return ExprSpec(
            kind="method_call",
            receiver=_expr_from_ir(expr.get("receiver")),
            method=expr.get("method"),
            args=tuple(_expr_from_ir(a) for a in _ir_list(expr.get("args"), "args")),
        )
    if kind in ("and", "or"):
        return ExprSpec(
            kind=kind,
            exprs=tuple(_expr_from_ir(e) for e in _ir_list(expr.get("exprs"), "exprs")),
        )
    if kind in ("compare", "binop"):
        return ExprSpec(
            kind=kind,
            op=expr.get("op"),
            left=_expr_from_ir(expr.get("left")),
            right=_expr_from_ir(expr.get("right")),
        )
    msg = f"workflow.json expression has unknown kind {kind!r}"
    raise WorkflowValidationError(msg)


def _guard_from_ir(value: object) -> GuardSpec:
    guard = _ir_mapping(value, "guard")
    kind = guard.get("kind")
    if kind == "always":
        return GuardSpec(kind="always")
    if kind in ("has_value", "missing"):
        return GuardSpec(kind=kind, ref=_ref_from_ir(guard.get("ref")))
    if kind == "eq":
        return GuardSpec(
            kind="eq",
            left=_expr_from_ir(guard.get("left")),
            right=_expr_from_ir(guard.get("right")),
        )
    if kind == "if":
        return GuardSpec(kind="if", cond=_expr_from_ir(guard.get("cond")))
    msg = f"workflow.json guard has unknown kind {kind!r}"
    raise WorkflowValidationError(msg)


def _stage_from_ir(value: object) -> StageSpec:
    node = _ir_mapping(value, "node")
    execution = _ir_mapping(node.get("execution") or {"kind": "model"}, "execution")
    if execution.get("kind") == "tool":
        args = _ir_mapping(execution.get("args") or {}, "execution args")
        exec_spec = StageExecutionSpec(
            kind="tool",
            capability=execution.get("capability"),
            args={str(name): _expr_from_ir(arg) for name, arg in args.items()},
        )
    else:
        # Model stages and `publish_snapshot` (carried by CONTRACT) both emit
        # the default execution in the released manifest shape.
        exec_spec = StageExecutionSpec()
    return StageSpec(
        id=node.get("id"),
        prompt=node.get("prompt"),
        reads=tuple(
            ReadSpec(ref=_ref_from_ir(r.get("ref")), optional=r.get("optional"))
            for r in (_ir_mapping(x, "read") for x in _ir_list(node.get("reads"), "reads"))
        ),
        writes=tuple(
            WriteSpec(name=w.get("name"), type=w.get("type"), optional=w.get("optional"))
            for w in (_ir_mapping(x, "write") for x in _ir_list(node.get("writes"), "writes"))
        ),
        requires=frozenset(
            _ir_mapping(c, "capability").get("capability")
            for c in _ir_list(node.get("requires"), "requires")
        ),
        transitions=tuple(
            TransitionSpec(
                to=t.get("to"),
                priority=t.get("priority"),
                reason=t.get("reason"),
                guard=_guard_from_ir(t.get("guard")),
            )
            for t in (
                _ir_mapping(x, "transition")
                for x in _ir_list(node.get("transitions"), "transitions")
            )
        ),
        execution=exec_spec,
    )


def _policy_from_ir(value: object) -> PolicySpec:
    policy = _ir_mapping(value, "policy")
    trigger = _ir_mapping(policy.get("trigger"), "policy trigger")
    bind = _ir_mapping(trigger.get("bind") or {}, "policy bind")
    requires: list[RequiredCapabilitySpec] = []
    for raw in _ir_list(policy.get("requires"), "policy requires"):
        req = _ir_mapping(raw, "policy requirement")
        req_args = _ir_mapping(req.get("args") or {}, "policy requirement args")
        requires.append(
            RequiredCapabilitySpec(
                capability=req.get("capability"),
                args={
                    str(k): _ref_from_ir(_ir_mapping(v, "policy arg").get("ref"))
                    for k, v in req_args.items()
                },
            )
        )
    condition = policy.get("condition")
    return PolicySpec(
        id=policy.get("id"),
        kind=policy.get("kind"),
        trigger=TriggerSpec(
            capability=trigger.get("capability"),
            bind={str(k): _ir_mapping(v, "bind arg").get("name") for k, v in bind.items()},
        ),
        requires=tuple(requires),
        condition=_expr_from_ir(condition) if condition is not None else None,
    )


def manifest_from_ir(workflow_json_text: str) -> WorkflowManifest:
    """The ``WorkflowManifest`` the Python backend emits for this IR."""
    try:
        value = parse_json_strict(workflow_json_text)
    except ValueError as exc:
        msg = f"workflow.json is not strict JSON: {exc}"
        raise WorkflowValidationError(msg) from exc
    ir = _ir_mapping(value, "root")
    workflow = _ir_mapping(ir.get("workflow"), "workflow")
    return WorkflowManifest(
        workflow_id=workflow.get("id"),
        entry_stage_id=workflow.get("entry"),
        exit_stage_ids=frozenset(_ir_list(workflow.get("exits"), "exits")),
        inputs=tuple(
            InputSpec(name=i.get("id"), type=i.get("type"))
            for i in (_ir_mapping(x, "input") for x in _ir_list(ir.get("inputs"), "inputs"))
        ),
        capabilities=frozenset(_ir_list(ir.get("capabilities"), "capabilities")),
        policies=tuple(_policy_from_ir(p) for p in _ir_list(ir.get("policies"), "policies")),
        stages=tuple(_stage_from_ir(n) for n in _ir_list(ir.get("nodes"), "nodes")),
    )


def verify_manifest_matches_ir(
    manifest: WorkflowManifest, contract: ContractSpec, workflow_json_text: str
) -> None:
    """Require the generated manifest to be the transcription of the hashed IR.

    ``verify_contract_matches_ir`` binds the contract *roles*; this binds the
    rest of what runs: the whole ``WorkflowManifest`` (stage graph, prompts,
    reads, writes, ``requires``, transitions and guards, exec capability and
    arguments, policies, inputs, capabilities) and the non-role parts of
    ``CONTRACT`` (subject providers, effect profiles, confirmation bindings).
    Raises :class:`WorkflowValidationError` naming the first difference.
    """
    expected = manifest_from_ir(workflow_json_text)
    for field_name in ("workflow_id", "entry_stage_id", "exit_stage_ids", "inputs", "capabilities"):
        if getattr(manifest, field_name) != getattr(expected, field_name):
            msg = f"generated manifest {field_name} does not match the hashed IR"
            raise WorkflowValidationError(msg)
    if manifest.policies != expected.policies:
        msg = "generated manifest policies do not match the hashed IR"
        raise WorkflowValidationError(msg)
    if len(manifest.stages) != len(expected.stages):
        msg = "generated manifest stages do not match the hashed IR"
        raise WorkflowValidationError(msg)
    for actual_stage, expected_stage in zip(manifest.stages, expected.stages, strict=True):
        if actual_stage != expected_stage:
            msg = (
                f"generated manifest stage '{actual_stage.id}' does not match the hashed IR "
                f"stage '{expected_stage.id}'"
            )
            raise WorkflowValidationError(msg)
    ir = _ir_mapping(parse_json_strict(workflow_json_text), "root")
    try:
        providers = tuple(
            SubjectProvider.from_ir_json(_ir_mapping(p, "subject provider"))
            for p in _ir_list(ir.get("subject_providers"), "subject_providers")
        )
    except Nm1Error as exc:
        msg = f"workflow.json subject provider is invalid: {exc}"
        raise WorkflowValidationError(msg) from exc
    if tuple(contract.subject_providers) != providers:
        msg = "contract subject_providers do not match the hashed IR"
        raise WorkflowValidationError(msg)
    profiles = tuple(
        EffectProfile(
            profile_id=p.get("profile_id"),
            capability=p.get("capability"),
            tool_id=p.get("tool_id"),
            protected_params=tuple(_ir_list(p.get("protected_params"), "protected_params")),
            canonicalizer_version=p.get("canonicalizer_version"),
            binding=p.get("binding"),
        )
        for p in (
            _ir_mapping(x, "effect profile")
            for x in _ir_list(ir.get("effect_profiles"), "effect_profiles")
        )
    )
    if tuple(contract.effect_profiles) != profiles:
        msg = "contract effect_profiles do not match the hashed IR"
        raise WorkflowValidationError(msg)
    confirmations: list[ContractPolicySpec] = []
    for raw in _ir_list(ir.get("policies"), "policies"):
        policy = _ir_mapping(raw, "policy")
        confirmation = policy.get("confirmation")
        if confirmation is None:
            continue
        conf = _ir_mapping(confirmation, "confirmation")
        confirmations.append(
            ContractPolicySpec(
                policy_id=policy.get("id"),
                confirmation=ConfirmationSpec(
                    binding=conf.get("binding"),
                    profile_ids=tuple(_ir_list(conf.get("profile_ids"), "profile_ids")),
                ),
            )
        )
    if tuple(contract.confirmations) != tuple(confirmations):
        msg = "contract confirmations do not match the hashed IR"
        raise WorkflowValidationError(msg)


def _is_verifier_stage(contract: ContractSpec | None, stage_id: str) -> bool:
    """Whether ``stage_id`` is a contract ``@verifier`` (review 2, N3/B2).

    Its official tools then never take a working directory from the workflow
    input ``cwd`` (see ``ToolContext.verifier_stage``).
    """
    if contract is None:
        return False
    return any(s.stage_id == stage_id and s.verifier_for is not None for s in contract.stages)
