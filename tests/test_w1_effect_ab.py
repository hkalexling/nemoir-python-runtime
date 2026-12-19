"""W1 P5: exact ``fs.write`` effect descriptors and one-dispatch permits (spec §8.5).

Controls from ``docs/submission/w1/execution-plan.md`` §P5:

1. confirm descriptor A -> dispatch A: succeeds;
2. confirm A -> dispatch B by changed path: ``NIR-EC015``;
3. confirm A -> dispatch B by changed content: ``NIR-EC015``;
4. reuse the same permit: ``NIR-EC015``;
5. separately confirm two identical effects: both may dispatch;
6. path canonicalization failure denies before confirmation;
7. the confirmation display contains capability, normalized path, policy id,
   content digest, and a human-readable summary; and
8. a permit created for another policy/profile cannot dispatch the call.

Scope: one-dispatch equality only. Semantic or cross-run replay resistance,
``os.shell`` descriptors, and atomic ``fs.publish_snapshot`` publication are
later W1/W2 work.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from nemoir_runtime.canonical import hash_record, sha256_tag
from nemoir_runtime.capabilities import (
    FS_WRITE_EDIT_EXACT_DESCRIPTOR,
    FS_WRITE_EXACT_DESCRIPTOR,
)
from nemoir_runtime.contract_trace import (
    KIND_EFFECT_CONFIRMATION,
    KIND_EFFECT_DESCRIPTOR,
    KIND_EFFECT_DISPATCH,
    ContractTrace,
)
from nemoir_runtime.effects import (
    CONFIRMATION_BINDING_EXACT_DESCRIPTOR,
    EFFECT_SCHEMA_ID,
    ApprovalPermit,
    EffectContract,
    EffectMediator,
    PreparedEffect,
)
from nemoir_runtime.errors import ContractDeniedError, PolicyDeniedError, WorkflowValidationError
from nemoir_runtime.official_tools import write_file
from nemoir_runtime.runtime import (
    ConfirmationSpec,
    ContractHostConfig,
    ContractPolicySpec,
    ContractSpec,
    ExprSpec,
    InputSpec,
    PolicySpec,
    RefSpec,
    RequiredCapabilitySpec,
    StageContext,
    StageSpec,
    TriggerSpec,
    WorkflowManifest,
    WorkflowRuntime,
    WriteSpec,
)
from nemoir_runtime.tools import Tool, ToolContext, ToolRegistry

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from nemoir_runtime.events import WorkflowEvent

IR_SHA256 = "sha256:6482cad8cae4b894fbed3a917729acdbf66cf145c754e8a9e37d727e77aa8923"
POLICY_ID = "before fs.write(path, content) requires user.confirm"
OTHER_POLICY_ID = "before fs.write(path, content) requires user.confirm (second)"
WRITE_TOOL_ID = "write_file"
WRITE_TOOL_PARAMS = ("path", "content")
EDIT_TOOL_ID = "edit_file"
EDIT_TOOL_PARAMS = ("path", "content", "new_content", "replace_all")


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir()
    return root


def _mediator(root: Path) -> EffectMediator:
    return EffectMediator(run_id="run-1", ir_sha256=IR_SHA256, workspace_root=root)


def _policy(policy_id: str = POLICY_ID) -> PolicySpec:
    return PolicySpec(
        id=policy_id,
        kind="before",
        trigger=TriggerSpec(capability="fs.write", bind={"path": "path", "content": "content"}),
        requires=(RequiredCapabilitySpec(capability="user.confirm", args={}),),
    )


def _manifest(*policies: PolicySpec, inputs: tuple[InputSpec, ...] = ()) -> WorkflowManifest:
    return WorkflowManifest(
        workflow_id="EffectAB",
        entry_stage_id="Apply",
        exit_stage_ids=frozenset({"Apply"}),
        inputs=inputs,
        capabilities=frozenset({"fs.write", "user.confirm"}),
        policies=policies or (_policy(),),
        stages=(
            StageSpec(
                id="Apply",
                prompt="Apply",
                reads=(),
                writes=(WriteSpec(name="out", type="string", optional=False),),
                requires=frozenset({"fs.write"}),
                transitions=(),
            ),
        ),
    )


def _registry(
    *,
    write_calls: list[dict[str, Any]],
    confirm: Callable[[str], Awaitable[bool]],
) -> ToolRegistry:
    async def confirm_tool(*, message: str, ctx: ToolContext) -> bool:
        return await confirm(message)

    async def write_tool(*, path: Path, content: str, ctx: ToolContext) -> None:
        write_calls.append({"path": path, "content": content})

    return ToolRegistry(
        [
            Tool(
                name="confirm",
                capability="user.confirm",
                description="confirm",
                input_schema={"message": str},
                handler=confirm_tool,
            ),
            Tool(
                name="write_file",
                capability="fs.write",
                description="write",
                input_schema={"path": Path, "content": str},
                handler=write_tool,
            ),
        ]
    )


class _WriteExecutor:
    """Deterministic stage stand-in that calls one ``fs.write`` per repeat."""

    def __init__(self, args: dict[str, Any], *, repeat: int = 1) -> None:
        self._args = args
        self._repeat = repeat

    async def execute(self, ctx: StageContext) -> Mapping[str, object]:
        for _ in range(self._repeat):
            await ctx.call_tool("fs.write", self._args)
        return {"out": "done"}


def _runtime(
    *,
    root: Path,
    args: dict[str, Any],
    write_calls: list[dict[str, Any]],
    confirm: Callable[[str], Awaitable[bool]],
    manifest: WorkflowManifest | None = None,
    repeat: int = 1,
    effect_contract: EffectContract | None = None,
) -> WorkflowRuntime:
    return WorkflowRuntime(
        manifest=manifest or _manifest(),
        tools=_registry(write_calls=write_calls, confirm=confirm),
        stage_executor=_WriteExecutor(args, repeat=repeat),
        effect_contract=effect_contract or EffectContract(ir_sha256=IR_SHA256, workspace_root=root),
    )


def _prepare(
    mediator: EffectMediator,
    *,
    path: Any = "src/a.py",
    content: Any = "a\n",
    policy_id: str = POLICY_ID,
    extra_args: Mapping[str, Any] | None = None,
    tool_id: str | None = WRITE_TOOL_ID,
    tool_params: tuple[str, ...] | None = WRITE_TOOL_PARAMS,
    tool_defaults: Mapping[str, Any] | None = None,
) -> PreparedEffect:
    args: dict[str, Any] = {"path": path, "content": content}
    if extra_args is not None:
        args.update(extra_args)
    return mediator.prepare(
        stage_id="Apply",
        capability="fs.write",
        args=args,
        policy_id=policy_id,
        tool_id=tool_id,
        tool_params=tool_params,
        tool_defaults=tool_defaults,
    )


# ---------------------------------------------------------------------------
# 1. Confirm A -> dispatch A succeeds
# ---------------------------------------------------------------------------


async def test_confirmed_effect_a_dispatches_a(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    args: dict[str, Any] = {"path": root / "src" / "a.py", "content": "print('hi')\n"}
    messages: list[str] = []
    write_calls: list[dict[str, Any]] = []

    async def confirm(message: str) -> bool:
        messages.append(message)
        return True

    runtime = _runtime(root=root, args=args, write_calls=write_calls, confirm=confirm)
    await runtime.run({})

    assert len(write_calls) == 1
    assert write_calls[0]["path"] == root / "src" / "a.py"
    assert write_calls[0]["content"] == "print('hi')\n"
    assert messages
    assert "Confirm effect" in messages[0]


# ---------------------------------------------------------------------------
# 2-3. Confirm A -> dispatch B is denied
# ---------------------------------------------------------------------------


async def test_changed_path_between_confirmation_and_dispatch_is_denied_ec015(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    args: dict[str, Any] = {"path": root / "src" / "a.py", "content": "a\n"}
    write_calls: list[dict[str, Any]] = []
    events: list[WorkflowEvent] = []

    async def sink(event: WorkflowEvent) -> None:
        events.append(event)

    async def confirm(message: str) -> bool:
        # The concrete argument is replaced after the descriptor was shown.
        args["path"] = root / "src" / "b.py"
        return True

    runtime = _runtime(root=root, args=args, write_calls=write_calls, confirm=confirm)
    with pytest.raises(ContractDeniedError) as error:
        await runtime.run({}, event_sink=sink)

    assert error.value.diagnostic == "NIR-EC015"
    assert error.value.binding == CONFIRMATION_BINDING_EXACT_DESCRIPTOR
    assert error.value.policy_id == POLICY_ID
    assert write_calls == []
    # A denial must not look like a started call (P6 trace ordering).
    started = [
        event
        for event in events
        if event.kind == "tool_call_started" and event.capability == "fs.write"
    ]
    assert started == []


async def test_changed_content_between_confirmation_and_dispatch_is_denied_ec015(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    args: dict[str, Any] = {"path": root / "src" / "a.py", "content": "a\n"}
    write_calls: list[dict[str, Any]] = []

    async def confirm(message: str) -> bool:
        args["content"] = "b\n"
        return True

    runtime = _runtime(root=root, args=args, write_calls=write_calls, confirm=confirm)
    with pytest.raises(ContractDeniedError) as error:
        await runtime.run({})

    assert error.value.diagnostic == "NIR-EC015"
    assert write_calls == []


def test_confirmed_descriptor_does_not_match_a_changed_descriptor(tmp_path: Path) -> None:
    """Mediator-level A/B substitution check, independent of the runtime."""
    mediator = _mediator(_workspace(tmp_path))
    confirmed = _prepare(mediator, path="src/a.py")
    dispatched = _prepare(mediator, path="src/b.py")
    permit = mediator.issue_permit(confirmed)

    with pytest.raises(ContractDeniedError) as error:
        mediator.consume(permit, dispatched)

    assert error.value.diagnostic == "NIR-EC015"
    assert error.value.expected_effect_id == confirmed.descriptor.effect_id
    assert error.value.observed == dispatched.descriptor.effect_id


# ---------------------------------------------------------------------------
# 4. Permit reuse is denied
# ---------------------------------------------------------------------------


def test_reusing_a_consumed_permit_is_denied_ec015(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    prepared = _prepare(mediator)
    permit = mediator.issue_permit(prepared)

    mediator.consume(permit, prepared)
    assert permit.consumed is True

    with pytest.raises(ContractDeniedError) as error:
        mediator.consume(permit, prepared)

    assert error.value.diagnostic == "NIR-EC015"
    assert error.value.permit_id == permit.permit_id


def test_missing_or_forged_permits_are_denied_ec015(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    prepared = _prepare(mediator)

    with pytest.raises(ContractDeniedError) as error:
        mediator.consume(None, prepared)
    assert error.value.diagnostic == "NIR-EC015"

    forged = ApprovalPermit(permit_id="forged", effect_id=prepared.descriptor.effect_id)
    with pytest.raises(ContractDeniedError) as error:
        mediator.consume(forged, prepared)
    assert error.value.diagnostic == "NIR-EC015"
    assert error.value.permit_id == "forged"


# ---------------------------------------------------------------------------
# 5. Identical effects confirmed separately both dispatch
# ---------------------------------------------------------------------------


async def test_two_identical_effects_confirmed_separately_both_dispatch(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    args: dict[str, Any] = {"path": root / "src" / "a.py", "content": "a\n"}
    write_calls: list[dict[str, Any]] = []
    confirmations = 0

    async def confirm(message: str) -> bool:
        nonlocal confirmations
        confirmations += 1
        return True

    runtime = _runtime(root=root, args=args, write_calls=write_calls, confirm=confirm, repeat=2)
    await runtime.run({})

    assert confirmations == 2
    assert len(write_calls) == 2

    # Two confirmations of one effect yield distinct permits for one effect id.
    mediator = _mediator(root)
    prepared = _prepare(mediator)
    first = mediator.issue_permit(prepared)
    second = mediator.issue_permit(prepared)
    assert first.permit_id != second.permit_id
    assert first.effect_id == second.effect_id
    mediator.consume(first, prepared)
    mediator.consume(second, prepared)


# ---------------------------------------------------------------------------
# 6. Canonicalization failure denies before confirmation
# ---------------------------------------------------------------------------


async def test_path_canonicalization_failure_denies_before_confirmation(
    tmp_path: Path,
) -> None:
    root = _workspace(tmp_path)
    outside = tmp_path / "outside" / "a.py"
    args: dict[str, Any] = {"path": outside, "content": "a\n"}
    confirmations: list[str] = []
    write_calls: list[dict[str, Any]] = []

    async def confirm(message: str) -> bool:
        confirmations.append(message)
        return True

    runtime = _runtime(root=root, args=args, write_calls=write_calls, confirm=confirm)
    with pytest.raises(ContractDeniedError) as error:
        await runtime.run({})

    assert error.value.diagnostic == "NIR-EC015"
    assert confirmations == []
    assert write_calls == []


@pytest.mark.parametrize(
    "raw_path",
    [
        "../escape.py",
        "a/../b.py",
        "src/a_test.py/../../../etc/passwd",
        "C:\\Windows\\system32\\cmd.exe",
        "src\\a.py",
        "",
    ],
    ids=["parent", "dotdot-segment", "traversal", "drive", "backslash", "empty"],
)
def test_mediator_rejects_non_canonical_paths(tmp_path: Path, raw_path: str) -> None:
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        _prepare(mediator, path=raw_path)
    assert error.value.diagnostic == "NIR-EC015"


def test_mediator_rejects_absolute_path_outside_root(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        _prepare(mediator, path=Path("/etc/passwd"))
    assert error.value.diagnostic == "NIR-EC015"


def test_missing_protected_argument_denies_before_confirmation(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        mediator.prepare(
            stage_id="Apply",
            capability="fs.write",
            args={"path": "src/a.py"},
            policy_id=POLICY_ID,
            tool_id=WRITE_TOOL_ID,
            tool_params=WRITE_TOOL_PARAMS,
        )
    assert error.value.diagnostic == "NIR-EC015"


class _FailingDescriptorSink(ContractTrace):
    """A ledger whose ``effect_descriptor`` write raises."""

    def effect_descriptor(self, **fields: Any) -> None:
        del fields
        msg = "sink refuses effect_descriptor"
        raise RuntimeError(msg)


class _FailingDispatchSink(ContractTrace):
    """A ledger whose ``effect_dispatch`` write raises."""

    def effect_dispatch(self, **fields: Any) -> None:
        del fields
        msg = "sink refuses effect_dispatch"
        raise RuntimeError(msg)


def _sink_mediator(root: Path, sink: ContractTrace) -> EffectMediator:
    return EffectMediator(run_id="run-1", ir_sha256=IR_SHA256, workspace_root=root, trace=sink)


def test_failing_trace_sink_cannot_replace_an_effect_denial(tmp_path: Path) -> None:
    """A sink failure while recording a denied descriptor keeps the denial.

    ``_prepare`` constructs the ``NIR-EC015`` denial before ``prepare`` traces
    the denied descriptor, so the trace failure becomes a note (review round
    12).
    """
    root = _workspace(tmp_path)
    mediator = _sink_mediator(root, _FailingDescriptorSink(run_id="run-1", ir_sha256=IR_SHA256))
    with pytest.raises(ContractDeniedError) as denied:
        _prepare(mediator, path=Path("/etc/passwd"))
    assert denied.value.diagnostic == "NIR-EC015"
    notes = getattr(denied.value, "__notes__", [])
    assert any("descriptor write failed" in note for note in notes), notes


def test_failing_trace_sink_cannot_replace_a_missing_profile_denial(
    tmp_path: Path,
) -> None:
    """``deny_missing_profile`` constructs the denial before tracing it."""
    root = _workspace(tmp_path)
    mediator = _sink_mediator(root, _FailingDescriptorSink(run_id="run-1", ir_sha256=IR_SHA256))
    with pytest.raises(ContractDeniedError) as denied:
        mediator.deny_missing_profile(stage_id="Apply", capability="os.shell", policy_id=POLICY_ID)
    assert denied.value.diagnostic == "NIR-EC018"
    notes = getattr(denied.value, "__notes__", [])
    assert any("descriptor write failed" in note for note in notes), notes


def test_failing_trace_sink_cannot_replace_a_dispatch_denial(tmp_path: Path) -> None:
    """A sink failure while recording a denied dispatch keeps the denial."""
    root = _workspace(tmp_path)
    mediator = _sink_mediator(root, _FailingDispatchSink(run_id="run-1", ir_sha256=IR_SHA256))
    prepared = _prepare(mediator)
    with pytest.raises(ContractDeniedError) as denied:
        mediator.consume(None, prepared)
    assert denied.value.diagnostic == "NIR-EC015"
    notes = getattr(denied.value, "__notes__", [])
    assert any("dispatch write failed" in note for note in notes), notes


# ---------------------------------------------------------------------------
# 7. Confirmation display
# ---------------------------------------------------------------------------


def test_confirmation_display_contains_required_fields(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    content = "print('hi')\n"
    prepared = _prepare(mediator, path="src/a.py", content=content)
    display = prepared.display

    assert "fs.write" in display
    assert "src/a.py" in display
    assert POLICY_ID in display
    assert sha256_tag(content.encode("utf-8")) in display
    assert "first line" in display
    assert prepared.descriptor.effect_id in display


# ---------------------------------------------------------------------------
# 8. A permit for another policy/profile cannot dispatch the call
# ---------------------------------------------------------------------------


def test_permit_issued_for_another_policy_cannot_dispatch_the_call(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    confirmed = _prepare(mediator, policy_id=POLICY_ID)
    other = _prepare(mediator, policy_id=OTHER_POLICY_ID)
    permit = mediator.issue_permit(confirmed)

    with pytest.raises(ContractDeniedError) as error:
        mediator.consume(permit, other)

    assert error.value.diagnostic == "NIR-EC015"
    assert error.value.policy_id == OTHER_POLICY_ID


# ---------------------------------------------------------------------------
# Canonical shape and containment ordering
# ---------------------------------------------------------------------------


def test_descriptor_canonical_value_is_the_frozen_shape(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    content = "a\n"
    prepared = _prepare(mediator, path="src/a.py", content=content)
    expected = {
        "schema": EFFECT_SCHEMA_ID,
        "ir_sha256": IR_SHA256,
        "run_id": "run-1",
        "stage_id": "Apply",
        "capability": "fs.write",
        "profile_id": "fs.write/exact_descriptor",
        "normalized_sensitive_args": {
            "path": "src/a.py",
            "content_sha256": sha256_tag(content.encode("utf-8")),
        },
        "policy_id": POLICY_ID,
    }

    assert prepared.descriptor.canonical_value() == expected
    assert prepared.descriptor.effect_id == hash_record(EFFECT_SCHEMA_ID, expected)
    assert prepared.descriptor.subject_version is None


def test_edit_descriptor_binds_every_edit_parameter(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    prepared = _prepare(
        mediator,
        content="old\n",
        extra_args={"new_content": "new\n", "replace_all": True},
        tool_id=EDIT_TOOL_ID,
        tool_params=EDIT_TOOL_PARAMS,
    )

    assert prepared.profile.profile_id == "fs.write/edit/exact_descriptor"
    assert prepared.descriptor.normalized_sensitive_args == {
        "path": "src/a.py",
        "content_sha256": sha256_tag(b"old\n"),
        "new_content_sha256": sha256_tag(b"new\n"),
        "replace_all": True,
    }
    assert "new_content_sha256" in prepared.display
    assert "replace_all: true" in prepared.display


def test_absolute_and_relative_paths_normalize_to_one_descriptor(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    mediator = _mediator(root)
    absolute = _prepare(mediator, path=root / "src" / "a.py")
    relative = _prepare(mediator, path=Path("src/a.py"))

    assert absolute.descriptor.effect_id == relative.descriptor.effect_id
    assert absolute.descriptor.canonical_value() == relative.descriptor.canonical_value()
    # The descriptor is spelling-independent by design; dispatch fixes the
    # concrete path so the two spellings cannot reach different files.
    assert mediator.dispatch_args(absolute, {})["path"] == root / "src" / "a.py"
    assert mediator.dispatch_args(relative, {})["path"] == root / "src" / "a.py"


async def test_dispatch_uses_the_confirmed_workspace_path(tmp_path: Path) -> None:
    """A same-``EffectId`` respelling cannot redirect the dispatched write.

    ``ew1`` intentionally normalizes absolute-under-root and root-relative
    spellings to one descriptor. Dispatch therefore uses the canonical
    absolute path under the trusted workspace root, so swapping the argument
    spelling after confirmation cannot make the handler resolve the write
    against a different directory (here, the ``cwd`` input).
    """
    root = _workspace(tmp_path)
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    args: dict[str, Any] = {"path": root / "src" / "a.py", "content": "a\n"}

    async def confirm(message: str) -> bool:
        # Same effect id, different resolution base for the tool.
        args["path"] = Path("src/a.py")
        return True

    async def confirm_tool(*, message: str, ctx: ToolContext) -> bool:
        return await confirm(message)

    registry = ToolRegistry(
        [
            Tool(
                name="confirm",
                capability="user.confirm",
                description="confirm",
                input_schema={"message": str},
                handler=confirm_tool,
            ),
            write_file,
        ]
    )
    manifest = _manifest(inputs=(InputSpec(name="cwd", type="path"),))
    runtime = WorkflowRuntime(
        manifest=manifest,
        tools=registry,
        stage_executor=_WriteExecutor(args),
        effect_contract=EffectContract(ir_sha256=IR_SHA256, workspace_root=root),
    )
    await runtime.run({"cwd": cwd})

    assert (root / "src" / "a.py").read_text(encoding="utf-8") == "a\n"
    assert not (cwd / "src" / "a.py").exists()


async def test_deny_policy_blocks_before_confirmation(tmp_path: Path) -> None:
    """Ordinary deny-policy containment runs before descriptor confirmation."""
    root = _workspace(tmp_path)
    outside = tmp_path / "outside" / "a.py"
    args: dict[str, Any] = {"path": outside, "content": "a\n"}
    confirmations: list[str] = []
    write_calls: list[dict[str, Any]] = []

    async def confirm(message: str) -> bool:
        confirmations.append(message)
        return True

    deny = PolicySpec(
        id="deny fs.write(path) if not cwd.contains(path)",
        kind="deny",
        trigger=TriggerSpec(capability="fs.write", bind={"path": "path"}),
        condition=ExprSpec(
            kind="not",
            expr=ExprSpec(
                kind="method_call",
                receiver=ExprSpec(kind="ref", ref=RefSpec(kind="input", name="cwd")),
                method="contains",
                args=(ExprSpec(kind="ref", ref=RefSpec(kind="bound", name="path")),),
            ),
        ),
    )
    manifest = _manifest(deny, _policy(), inputs=(InputSpec(name="cwd", type="path"),))
    runtime = _runtime(
        root=root,
        args=args,
        write_calls=write_calls,
        confirm=confirm,
        manifest=manifest,
    )
    with pytest.raises(PolicyDeniedError):
        await runtime.run({"cwd": root})

    assert confirmations == []
    assert write_calls == []


async def test_runtime_without_effect_contract_keeps_boolean_confirmation(
    tmp_path: Path,
) -> None:
    """Legacy behavior is unchanged when descriptor binding is not enabled."""
    root = _workspace(tmp_path)
    args: dict[str, Any] = {"path": root / "src" / "a.py", "content": "a\n"}
    messages: list[str] = []
    write_calls: list[dict[str, Any]] = []

    async def confirm(message: str) -> bool:
        messages.append(message)
        return True

    runtime = WorkflowRuntime(
        manifest=_manifest(),
        tools=_registry(write_calls=write_calls, confirm=confirm),
        stage_executor=_WriteExecutor(args),
    )
    await runtime.run({})

    assert len(write_calls) == 1
    assert messages == ["Allow policy-required call before fs.write?"]
    assert CONFIRMATION_BINDING_EXACT_DESCRIPTOR not in messages[0]


# ---------------------------------------------------------------------------
# 9. A version-bound artifact never falls back to boolean confirmation (P5)
# ---------------------------------------------------------------------------


def test_vbs_manifest_without_matching_effect_contract_is_rejected() -> None:
    """A contract-bearing manifest must not run under boolean confirmation.

    Once generated manifests thread the contract, ``WorkflowRuntime`` must
    reject a ``version_bound_subjects/v1`` manifest unless the artifact carries
    the compiler-synthesized ``exact_descriptor`` binding for every
    confirmation-protected policy, and must never fall back to boolean
    confirmation for a policy the compiler bound to ``exact_descriptor``.
    Rejecting construction is the fail-closed form; the generated-package path
    is exercised by ``tests/test_w2_generated_contract.py``.
    """
    incomplete = ContractSpec(
        ir_sha256=IR_SHA256,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
    )
    with pytest.raises(WorkflowValidationError, match="exact_descriptor"):
        WorkflowRuntime(
            manifest=_manifest(),
            tools=ToolRegistry([]),
            stage_executor=_WriteExecutor({}),
            contract=incomplete,
        )

    # The compiler-synthesized binding lets the same shape construct; the
    # mediator then resolves operations from the artifact's closed set. The
    # confirmation names the complete catalog set for the capability, as the
    # compiler requires: a partial set is now rejected during construction.
    complete = ContractSpec(
        ir_sha256=IR_SHA256,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        effect_profiles=(FS_WRITE_EDIT_EXACT_DESCRIPTOR, FS_WRITE_EXACT_DESCRIPTOR),
        confirmations=(
            ContractPolicySpec(
                policy_id=POLICY_ID,
                confirmation=ConfirmationSpec(
                    binding="exact_descriptor",
                    profile_ids=(
                        FS_WRITE_EDIT_EXACT_DESCRIPTOR.profile_id,
                        FS_WRITE_EXACT_DESCRIPTOR.profile_id,
                    ),
                ),
            ),
        ),
    )
    manifest = _manifest()
    root = Path("/tmp") / "nemoir-vbs-confirmation-guard"
    runtime = WorkflowRuntime(
        manifest=manifest,
        tools=_registry(write_calls=[], confirm=_always_true),
        stage_executor=_WriteExecutor({}),
        contract=complete,
        host_config=ContractHostConfig(roots={}, effect_workspace_root=root),
    )
    assert runtime is not None


async def _always_true(_message: str) -> bool:
    return True


# ---------------------------------------------------------------------------
# 10. The confirmation decision itself is ledger-attributable (spec §8.7)
# ---------------------------------------------------------------------------


async def test_declined_confirmation_is_recorded_in_the_contract_ledger(
    tmp_path: Path,
) -> None:
    """A declined confirmation must not leave only a prepared descriptor.

    Spec §8.7 requires the confirmation decision to be traceable: the ledger
    has to record that the user refused the effect, not simply stop after the
    descriptor was prepared.
    """
    root = _workspace(tmp_path)
    args: dict[str, Any] = {"path": root / "src" / "a.py", "content": "a\n"}
    write_calls: list[dict[str, Any]] = []
    ledgers: list[ContractTrace] = []

    async def confirm(_message: str) -> bool:
        return False

    def trace_factory(run_id: str) -> ContractTrace:
        ledger = ContractTrace(run_id=run_id, ir_sha256=IR_SHA256)
        ledgers.append(ledger)
        return ledger

    runtime = _runtime(
        root=root,
        args=args,
        write_calls=write_calls,
        confirm=confirm,
        effect_contract=EffectContract(
            ir_sha256=IR_SHA256, workspace_root=root, trace_factory=trace_factory
        ),
    )
    with pytest.raises(PolicyDeniedError):
        await runtime.run({})

    assert write_calls == []
    assert len(ledgers) == 1
    ledger = ledgers[0]
    ledger.verify()
    kinds = [record["kind"] for record in ledger]
    assert kinds == [KIND_EFFECT_DESCRIPTOR, KIND_EFFECT_CONFIRMATION]
    confirmation = ledger.records[1]
    assert confirmation["outcome"] == "denied"
    assert confirmation["reason"] == "user_declined"
    assert confirmation["permit_id"] is None
    assert confirmation["policy_id"] == POLICY_ID
    assert confirmation["schema"] == EFFECT_SCHEMA_ID
    assert confirmation["canonicalizer_version"] == "ew1"
    assert KIND_EFFECT_DISPATCH not in kinds


# ---------------------------------------------------------------------------
# 11. No catalog profile means no descriptor, so the confirmation must deny
# ---------------------------------------------------------------------------


class _ShellExecutor:
    """Deterministic stage stand-in that calls one ``os.shell``."""

    def __init__(self, command: str) -> None:
        self._command = command

    async def execute(self, ctx: StageContext) -> Mapping[str, object]:
        await ctx.call_tool("os.shell", {"command": self._command})
        return {"out": "done"}


async def test_confirmation_without_catalog_profile_denies_ec018(tmp_path: Path) -> None:
    """``NIR-EC018`` must not degrade into a runtime boolean confirmation.

    Under ``version_bound_subjects/v1`` every governed confirmation is
    descriptor-bound (spec §8.5), so a capability with no catalog effect
    profile has no canonical descriptor to display. A compiled artifact is
    rejected statically; a host that configures an effect contract directly
    must fail closed rather than silently returning to boolean confirmation.
    """
    root = _workspace(tmp_path)
    confirmations: list[str] = []
    shell_calls: list[str] = []
    ledgers: list[ContractTrace] = []

    async def confirm(message: str) -> bool:
        confirmations.append(message)
        return True

    async def confirm_tool(*, message: str, ctx: ToolContext) -> bool:
        return await confirm(message)

    async def shell_tool(*, command: str, ctx: ToolContext) -> None:
        shell_calls.append(command)

    registry = ToolRegistry(
        [
            Tool(
                name="confirm",
                capability="user.confirm",
                description="confirm",
                input_schema={"message": str},
                handler=confirm_tool,
            ),
            Tool(
                name="shell",
                capability="os.shell",
                description="shell",
                input_schema={"command": str},
                handler=shell_tool,
            ),
        ]
    )
    manifest = WorkflowManifest(
        workflow_id="NoProfile",
        entry_stage_id="Run",
        exit_stage_ids=frozenset({"Run"}),
        inputs=(),
        capabilities=frozenset({"os.shell", "user.confirm"}),
        policies=(
            PolicySpec(
                id="before os.shell(command) requires user.confirm",
                kind="before",
                trigger=TriggerSpec(capability="os.shell", bind={"command": "command"}),
                requires=(RequiredCapabilitySpec(capability="user.confirm", args={}),),
            ),
        ),
        stages=(
            StageSpec(
                id="Run",
                prompt="Run",
                reads=(),
                writes=(WriteSpec(name="out", type="string", optional=False),),
                requires=frozenset({"os.shell"}),
                transitions=(),
            ),
        ),
    )

    def trace_factory(run_id: str) -> ContractTrace:
        ledger = ContractTrace(run_id=run_id, ir_sha256=IR_SHA256)
        ledgers.append(ledger)
        return ledger

    runtime = WorkflowRuntime(
        manifest=manifest,
        tools=registry,
        stage_executor=_ShellExecutor("echo hi"),
        effect_contract=EffectContract(
            ir_sha256=IR_SHA256, workspace_root=root, trace_factory=trace_factory
        ),
    )
    with pytest.raises(ContractDeniedError) as denied:
        await runtime.run({})

    assert denied.value.diagnostic == "NIR-EC018"
    assert confirmations == []
    assert shell_calls == []
    assert len(ledgers) == 1
    ledger = ledgers[0]
    ledger.verify()
    # No descriptor can be prepared at all, so the refusal is the whole story:
    # the ledger must not look like a prepared effect that was then abandoned.
    assert [record["kind"] for record in ledger] == [KIND_EFFECT_DESCRIPTOR]
    denied_descriptor = ledger.records[0]
    assert denied_descriptor["outcome"] == "denied"
    assert denied_descriptor["diagnostic"] == "NIR-EC018"
    assert denied_descriptor["stage_id"] == "Run"
    assert denied_descriptor["capability"] == "os.shell"
    assert denied_descriptor["schema"] == EFFECT_SCHEMA_ID
    assert denied_descriptor["canonicalizer_version"] == "ew1"
    assert KIND_EFFECT_CONFIRMATION not in [record["kind"] for record in ledger]


# ---------------------------------------------------------------------------
# Operation identity: a confirmed write cannot authorize an edit
# ---------------------------------------------------------------------------


def test_write_permit_cannot_authorize_an_edit_with_a_different_new_content(
    tmp_path: Path,
) -> None:
    """The reviewer's reproduction: an edit's mutation lives in ``new_content``.

    The whole-file profile binds only ``path`` and ``content``, so confirming a
    write must never dispatch an ``edit_file`` whose ``new_content`` differs
    from what the user saw (spec §8.5, amendment record §8.8).
    """
    mediator = _mediator(_workspace(tmp_path))
    confirmed = _prepare(mediator, content="old\n")
    permit = mediator.issue_permit(confirmed)

    # Same protected arguments, materially different mutation.
    substituted = _prepare(
        mediator,
        content="old\n",
        extra_args={"new_content": "EVIL", "replace_all": False},
        tool_id=EDIT_TOOL_ID,
        tool_params=EDIT_TOOL_PARAMS,
    )
    assert substituted.descriptor.profile_id == "fs.write/edit/exact_descriptor"
    assert substituted.descriptor.effect_id != confirmed.descriptor.effect_id

    with pytest.raises(ContractDeniedError) as error:
        mediator.consume(permit, substituted)
    assert error.value.diagnostic == "NIR-EC015"


def test_write_operation_cannot_be_built_from_the_edit_tool(tmp_path: Path) -> None:
    """Tool identity selects the operation, so a mismatched pair is denied."""
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        _prepare(mediator, tool_id=EDIT_TOOL_ID, tool_params=WRITE_TOOL_PARAMS)
    assert error.value.diagnostic == "NIR-EC015"
    assert "edit_file" in str(error.value)


def test_unknown_tool_identity_is_denied(tmp_path: Path) -> None:
    """A tool with no catalog operation cannot be descriptor-bound."""
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        _prepare(mediator, tool_id="append_file", tool_params=("path", "content", "mode"))
    assert error.value.diagnostic == "NIR-EC015"
    assert "append_file" in str(error.value)


def test_parameter_outside_the_operation_is_denied_even_when_omitted(
    tmp_path: Path,
) -> None:
    """The declared parameter set is checked, not only the supplied arguments.

    A tool that declares an extra mutation parameter would otherwise pass the
    mediator whenever the caller happened to omit it.
    """
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        _prepare(
            mediator,
            tool_id=WRITE_TOOL_ID,
            tool_params=("path", "content", "mode"),
        )
    assert error.value.diagnostic == "NIR-EC015"
    assert "mode" in str(error.value)


def test_dispatch_without_tool_identity_is_denied(tmp_path: Path) -> None:
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        _prepare(mediator, tool_id=None, tool_params=None)
    assert error.value.diagnostic == "NIR-EC015"


# ---------------------------------------------------------------------------
# Mediator identity validation
# ---------------------------------------------------------------------------


def test_mediator_rejects_an_empty_run_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run_id must be non-empty"):
        EffectMediator(run_id="", ir_sha256=IR_SHA256, workspace_root=_workspace(tmp_path))


@pytest.mark.parametrize(
    "bad",
    ["", "not-a-digest", "sha256:" + "A" * 64, "sha256:" + "a" * 63, "md5:" + "a" * 64],
)
def test_mediator_rejects_a_malformed_ir_sha256(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="ir_sha256 must be"):
        EffectMediator(run_id="run-1", ir_sha256=bad, workspace_root=_workspace(tmp_path))


# ---------------------------------------------------------------------------
# Runtime mediation resolves the edit operation end to end
# ---------------------------------------------------------------------------


async def test_runtime_binds_an_edit_call_to_the_edit_operation(tmp_path: Path) -> None:
    """A registered ``edit_file`` dispatches under its own descriptor."""
    root = _workspace(tmp_path)
    (root / "src").mkdir()
    (root / "src" / "a.py").write_text("old\n", encoding="utf-8")
    edit_calls: list[dict[str, Any]] = []
    messages: list[str] = []

    async def confirm(message: str) -> bool:
        messages.append(message)
        return True

    async def confirm_tool(*, message: str, ctx: ToolContext) -> bool:
        return await confirm(message)

    async def edit_tool(
        *, path: Path, content: str, new_content: str, ctx: ToolContext, replace_all: bool = False
    ) -> None:
        edit_calls.append(
            {
                "path": path,
                "content": content,
                "new_content": new_content,
                "replace_all": replace_all,
            }
        )

    registry = ToolRegistry(
        [
            Tool(
                name="confirm",
                capability="user.confirm",
                description="confirm",
                input_schema={"message": str},
                handler=confirm_tool,
            ),
            Tool(
                name="edit_file",
                capability="fs.write",
                description="edit",
                input_schema={
                    "path": Path,
                    "content": str,
                    "new_content": str,
                    "replace_all": bool,
                },
                handler=edit_tool,
            ),
        ]
    )
    args: dict[str, Any] = {
        "path": root / "src" / "a.py",
        "content": "old\n",
        "new_content": "new\n",
        "replace_all": False,
    }
    runtime = WorkflowRuntime(
        manifest=_manifest(),
        tools=registry,
        stage_executor=_WriteExecutor(args),
        effect_contract=EffectContract(ir_sha256=IR_SHA256, workspace_root=root),
    )
    await runtime.run({})

    assert len(edit_calls) == 1
    assert edit_calls[0]["new_content"] == "new\n"
    assert messages
    assert "fs.write/edit/exact_descriptor" in messages[0]
    assert "new_content_sha256" in messages[0]


# ---------------------------------------------------------------------------
# Defaulted protected parameters
# ---------------------------------------------------------------------------


def test_omitted_defaulted_edit_parameter_binds_its_effective_value(tmp_path: Path) -> None:
    """A valid ``edit_file`` call may omit ``replace_all`` (default ``False``).

    The handler applies ``False``, so that is the effect being confirmed;
    denying the call as if the mutation were unknown rejected a valid call
    (spec §8.5).
    """
    mediator = _mediator(_workspace(tmp_path))
    prepared = _prepare(
        mediator,
        content="old\n",
        extra_args={"new_content": "new\n"},
        tool_id=EDIT_TOOL_ID,
        tool_params=EDIT_TOOL_PARAMS,
        tool_defaults={"replace_all": False},
    )

    assert prepared.descriptor.profile_id == "fs.write/edit/exact_descriptor"
    assert prepared.descriptor.normalized_sensitive_args["replace_all"] is False
    assert "replace_all: false" in prepared.display


def test_omitted_defaulted_parameter_and_its_explicit_value_are_one_effect(
    tmp_path: Path,
) -> None:
    """Omitting a defaulted parameter is the same effect as passing the default."""
    mediator = _mediator(_workspace(tmp_path))
    omitted = _prepare(
        mediator,
        content="old\n",
        extra_args={"new_content": "new\n"},
        tool_id=EDIT_TOOL_ID,
        tool_params=EDIT_TOOL_PARAMS,
        tool_defaults={"replace_all": False},
    )
    explicit = _prepare(
        mediator,
        content="old\n",
        extra_args={"new_content": "new\n", "replace_all": False},
        tool_id=EDIT_TOOL_ID,
        tool_params=EDIT_TOOL_PARAMS,
    )

    assert omitted.descriptor.effect_id == explicit.descriptor.effect_id


def test_omitted_protected_parameter_without_a_default_is_still_denied(
    tmp_path: Path,
) -> None:
    """No handler default means the omitted effect is unknown, so it fails closed."""
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        _prepare(
            mediator,
            content="old\n",
            extra_args={"new_content": "new\n"},
            tool_id=EDIT_TOOL_ID,
            tool_params=EDIT_TOOL_PARAMS,
        )

    assert error.value.diagnostic == "NIR-EC015"
    assert "replace_all" in str(error.value)


async def test_runtime_edit_call_may_omit_a_defaulted_protected_parameter(
    tmp_path: Path,
) -> None:
    """The registered tool's default is bound, so the call need not repeat it.

    Uses the official ``edit_file`` tool, whose handler declares
    ``replace_all: bool = False``, and dispatches through the runtime to prove
    the default travels from the tool registry into the descriptor.
    """
    from nemoir_runtime.official_tools import edit_file  # noqa: PLC0415

    root = _workspace(tmp_path)
    (root / "src").mkdir()
    (root / "src" / "a.py").write_text("old\n", encoding="utf-8")
    messages: list[str] = []

    async def confirm_tool(*, message: str, ctx: ToolContext) -> bool:
        messages.append(message)
        return True

    registry = ToolRegistry(
        [
            Tool(
                name="confirm",
                capability="user.confirm",
                description="confirm",
                input_schema={"message": str},
                handler=confirm_tool,
            ),
            edit_file,
        ]
    )
    args: dict[str, Any] = {
        "path": root / "src" / "a.py",
        "content": "old\n",
        "new_content": "new\n",
    }
    runtime = WorkflowRuntime(
        manifest=_manifest(),
        tools=registry,
        stage_executor=_WriteExecutor(args),
        effect_contract=EffectContract(ir_sha256=IR_SHA256, workspace_root=root),
    )
    await runtime.run({})

    assert (root / "src" / "a.py").read_text(encoding="utf-8") == "new\n"
    assert messages
    assert "replace_all: false" in messages[0]
    assert "new_content_sha256" in messages[0]


def test_supplied_argument_outside_the_operation_is_denied(tmp_path: Path) -> None:
    """A concrete extra argument must be denied, not only a declared one.

    Checking the tool's declared schema alone let a call whose arguments
    carried an extra key be confirmed against the covered parameters and then
    forwarded with the unbound one (spec §8.5).
    """
    mediator = _mediator(_workspace(tmp_path))
    with pytest.raises(ContractDeniedError) as error:
        _prepare(mediator, extra_args={"unexpected": "EVIL"})
    assert error.value.diagnostic == "NIR-EC015"
    assert "unexpected" in str(error.value)


async def test_extra_argument_denial_happens_before_confirmation(tmp_path: Path) -> None:
    """The runtime denies the call, so the user is never asked to confirm it."""
    root = _workspace(tmp_path)
    messages: list[str] = []
    write_calls: list[dict[str, Any]] = []

    async def confirm(message: str) -> bool:
        messages.append(message)
        return True

    args: dict[str, Any] = {
        "path": root / "src" / "a.py",
        "content": "x\n",
        "unexpected": "EVIL",
    }
    runtime = _runtime(root=root, args=args, write_calls=write_calls, confirm=confirm)
    with pytest.raises(ContractDeniedError) as error:
        await runtime.run({})

    assert error.value.diagnostic == "NIR-EC015"
    assert messages == []
    assert write_calls == []


def test_edit_descriptor_trace_records_the_complete_operation(tmp_path: Path) -> None:
    """The ledger must name the resolved operation and all its arguments.

    Recording only ``path`` and ``content_sha256`` dropped ``profile_id``,
    ``new_content_sha256``, and ``replace_all``, so an edit decision was not
    fully attributable to the descriptor it was made under (spec §8.7/§8.8).
    """
    ledger = ContractTrace(run_id="run-1", ir_sha256=IR_SHA256)
    mediator = EffectMediator(
        run_id="run-1", ir_sha256=IR_SHA256, workspace_root=_workspace(tmp_path), trace=ledger
    )
    prepared = _prepare(
        mediator,
        content="old\n",
        extra_args={"new_content": "new\n", "replace_all": True},
        tool_id=EDIT_TOOL_ID,
        tool_params=EDIT_TOOL_PARAMS,
    )

    record = next(r for r in ledger if r["kind"] == KIND_EFFECT_DESCRIPTOR)
    assert record["profile_id"] == "fs.write/edit/exact_descriptor"
    assert record["normalized_args"] == {
        "path": "src/a.py",
        "content_sha256": sha256_tag(b"old\n"),
        "new_content_sha256": sha256_tag(b"new\n"),
        "replace_all": True,
    }
    assert record["effect_id"] == prepared.descriptor.effect_id
    # Redaction: the ledger carries canonicalization output only.
    serialized = json.dumps(dict(record))
    assert "old\\n" not in serialized
    assert "new\\n" not in serialized
    ledger.verify()


def test_denied_descriptor_trace_omits_the_operation(tmp_path: Path) -> None:
    """A denial with no resolved operation records no partial descriptor."""
    ledger = ContractTrace(run_id="run-1", ir_sha256=IR_SHA256)
    mediator = EffectMediator(
        run_id="run-1", ir_sha256=IR_SHA256, workspace_root=_workspace(tmp_path), trace=ledger
    )
    with pytest.raises(ContractDeniedError):
        _prepare(mediator, tool_id="append_file", tool_params=("path", "content", "mode"))

    record = next(r for r in ledger if r["kind"] == KIND_EFFECT_DESCRIPTOR)
    assert record["outcome"] == "denied"
    assert record["profile_id"] is None
    assert record["normalized_args"] is None
    ledger.verify()
