from __future__ import annotations

import asyncio
import collections.abc
import contextlib
import dataclasses
import inspect
import math
import os
import uuid

# `Iterable`/`Mapping` are imported at runtime, not only for type checking:
# public dataclasses such as ``ContractHostConfig`` and ``StageExecutionSpec``
# use them in annotations, so ``typing.get_type_hints`` must be able to
# resolve them for downstream hosts.
from collections.abc import Iterable, Mapping  # noqa: TC003
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, get_origin

from nemoir_runtime.canonical import parse_json_strict, sha256_tag, to_canonical_bytes
from nemoir_runtime.capabilities import (
    CAPABILITY_CATALOG,
    CapabilityParamType,
    EffectProfile,
    has_effect_profile,
)
from nemoir_runtime.contract_trace import is_sha256_digest

# Imported at runtime, not only for type checking: ``ContractPolicySpec``
# exposes ``confirmation: ConfirmationSpec`` as public API, so
# ``typing.get_type_hints`` must be able to resolve it. ``effects`` does not
# import this module, so there is no cycle.
from nemoir_runtime.effects import ConfirmationSpec  # noqa: TC001
from nemoir_runtime.errors import (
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
from nemoir_runtime.subjects import SubjectProvider, resolve_provider_root
from nemoir_runtime.tools import Tool, ToolContext, ToolRegistry
from nemoir_runtime.trace import (
    NoOpTraceRecorder,
    TraceRecorder,
    resolve_recorder,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from nemoir_runtime.effects import (
        ApprovalPermit,
        EffectContract,
        EffectMediator,
        PreparedEffect,
    )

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


def _contract_requires_effect_root(contract: ContractSpec) -> bool:
    """Whether the contract's effects need the trusted effect workspace root.

    Effect canonicalization and `fs.publish_snapshot` normalize their paths
    under that root, so a provider-less artifact whose confirmation policies
    synthesize effect profiles still needs it.
    """
    return bool(contract.effect_profiles) or any(
        stage.publish is not None for stage in contract.stages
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
    ) -> None:
        self._manifest = manifest
        self._tools = tools
        self._stage_executor = stage_executor
        self._effect_contract = effect_contract
        self._contract = contract
        self._host_config = host_config
        if effect_contract is not None:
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
        tools.require_capabilities(manifest.capabilities)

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
        """Coerce path-typed workflow inputs from str to Path.

        This ensures that method dispatch in policy evaluation (e.g.
        ``contains``, ``eq``) sees `Path` values for path-typed inputs,
        matching the declared manifest types.  Path-typed inputs that
        arrive as strings (common from CLI/env) become ``Path`` objects.
        """
        if not inputs:
            return inputs
        input_types: dict[str, str] = {s.name: s.type for s in self._manifest.inputs}
        for k, v in inputs.items():
            if input_types.get(k) == "path" and isinstance(v, str):
                inputs[k] = Path(v)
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
        stage_outputs: dict[str, dict[str, Any]] = {}
        current_id = self._manifest.entry_stage_id
        steps = 0
        run_id = uuid.uuid4().hex
        effects = (
            self._effect_contract.mediator_for(run_id)
            if self._effect_contract is not None
            else None
        )
        rec = resolve_recorder(trace_recorder)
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

        await emitter.emit(
            "run_started",
            metadata={"workflow_id": self._manifest.workflow_id, "entry": current_id},
        )
        # Set once the success path finalizes, so a finalization failure
        # itself never triggers a second terminal event/finalization below.
        finalized = False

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
                ctx = self._make_stage_context(
                    stage, inputs, readable, opts, emitter, rec, effects=effects
                )
                visit_id = rec.begin_stage_visit(stage.id)
                await emitter.emit("stage_started", stage_id=stage.id)
                if stage.execution.kind == "tool":
                    raw_output = await self._deterministic_executor.execute(ctx)
                else:
                    raw_output = await self._stage_executor.execute(ctx)
                self._validate_output(stage, raw_output)
                normalized = self._normalize_optional_empty_arrays(stage, raw_output)
                stage_outputs[stage.id] = normalized
                steps += 1
                await emitter.emit(
                    "stage_completed",
                    stage_id=stage.id,
                    output=dict(normalized),
                )

                if stage.id in self._exit_ids:
                    result = WorkflowResult(
                        output=raw_output,
                        state=WorkflowState(
                            current_stage_id=stage.id,
                            stage_outputs=dict(stage_outputs),
                            steps=steps,
                        ),
                    )
                    await emitter.emit("run_completed", result=result)
                    finalized = True
                    rec.finish_run("complete")
                    return result

                selected = self._select_transition(stage, inputs, stage_outputs, rec, visit_id)
                await emitter.emit(
                    "transition_selected",
                    stage_id=stage.id,
                    transition_to=selected.to,
                    metadata={"reason": selected.reason, "priority": selected.priority},
                )
                current_id = selected.to
        except Exception as exc:
            if finalized:
                raise
            rec.record_run_error(exc)
            await emitter.emit(
                "run_failed",
                error=str(exc),
                metadata={"reason": type(exc).__name__},
            )
            # A blocked finalization is loud: it chains onto the original error.
            rec.finish_run("failed")
            raise
        except BaseException:
            if finalized:
                raise
            # Cancellation (or interpreter shutdown): finalize as interrupted
            # without emitting a live event, and never mask the original.
            with contextlib.suppress(Exception):
                rec.finish_run("interrupted")
            raise

    # ------------------------------------------------------------------
    # Read resolution
    # ------------------------------------------------------------------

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
    def _normalize_optional_empty_arrays(
        stage: StageSpec,
        output: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Treat empty lists for optional array outputs as None.

        LLMs often emit ``[]`` for optional array outputs when they mean
        "no items".  The runtime treats ``[]`` as a truthy value, which
        causes ``has_value`` guards to fire when they shouldn't.  This
        normalizes empty optional arrays to ``None`` so that the
        ``has_value`` guard evaluates to ``False`` and the workflow
        proceeds correctly.
        """
        result = dict(output)
        for write in stage.writes:
            if not write.optional:
                continue
            if not write.type.endswith("[]"):
                continue
            val = result.get(write.name)
            if isinstance(val, list) and len(val) == 0:  # type: ignore[reportUnknownArgumentType]
                result[write.name] = None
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
    ) -> StageContext:
        return StageContext(
            workflow_id=self._manifest.workflow_id,
            stage=stage,
            inputs=inputs,
            readable_context=readable,
            allowed_capabilities=stage.requires,
            options=options,
            call_tool=self._make_tool_caller(
                stage, inputs, options, emitter, recorder, effects=effects
            ),
            event_emitter=emitter,
            trace_recorder=recorder,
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
        )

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
                    has_profile = has_effect_profile(capability)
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
                        req.capability, req_args, inputs, stage, run_opts, emitter, rec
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
                        if prepared is not None and effects is not None:
                            # The ledger must show the confirmation decision, not
                            # just the prepared descriptor (spec §8.7).
                            effects.confirmation_denied(prepared, reason="user_declined")
                        msg = (
                            f"Policy '{policy.id}': user.confirm returned False, "
                            f"blocking capability '{capability}'"
                        )
                        raise PolicyDeniedError(msg)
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
                            effects.confirmation_denied(prepared, reason="invalid_result")
                            msg = (
                                f"Policy '{policy.id}': user.confirm did not approve, "
                                f"blocking capability '{capability}'"
                            )
                            raise PolicyDeniedError(msg)
                        pending_permits.append((effects.issue_permit(prepared), prepared))
                rec.record_policy_evaluation(None, policy.id, bound_args, "allowed")

        # Consume the confirmed descriptors before any tool-call event is
        # emitted: an ``NIR-EC015`` denial must not look like a started call.
        # Consumption also fixes the dispatch arguments in canonical form, so
        # nothing after this point can change the mediated effect (spec §8.5).
        tool_args = dict(args)
        if pending_permits:
            if effects is None:  # pragma: no cover - permits imply a mediator
                msg = "descriptor-bound confirmation requires an effect mediator"
                raise WorkflowValidationError(msg)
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

        ctx = ToolContext(
            workflow_id=self._manifest.workflow_id,
            stage_id=stage.id,
            inputs=inputs,
            metadata=run_opts.metadata,
        )
        try:
            result = await self._tools.call(capability, tool_args, ctx, tool_name=tool_name)
        except Exception as exc:
            rec.record_tool_error(tool_call_id, exc)
            await emitter.emit(
                "tool_call_failed",
                stage_id=stage.id,
                capability=capability,
                tool_name=resolved_name,
                error=str(_active_exception()),
            )
            raise
        rec.record_tool_result(tool_call_id, result, args=dict(tool_args))
        await emitter.emit(
            "tool_call_completed",
            stage_id=stage.id,
            capability=capability,
            tool_name=resolved_name,
            metadata={"result_preview": _safe_result_preview(result)},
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
