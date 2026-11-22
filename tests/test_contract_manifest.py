"""Execution-contract manifest runtime tests (W2 P4).

These exercise the runtime types a generated contract manifest is built from
without invoking the compiler: no ``nemo`` binary, no generated package, and
no superproject checkout. They are deliberately kept out of
``test_generated_package.py``, which skips its whole module when the compiler
binary is absent, so the runtime repository's normal CI still runs this
coverage.

The canonical IR fixture is the vendored copy under ``tests/vectors/contract``
that ``docs/submission/fixtures/verify_sync.py`` keeps byte-identical to the
submission fixture and the compiler's copy.
"""

from __future__ import annotations

import dataclasses
import json
import typing
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast

import pytest  # type: ignore[import-untyped]

from nemoir_runtime import (
    FS_WRITE_EDIT_EXACT_DESCRIPTOR,
    FS_WRITE_EXACT_DESCRIPTOR,
    ConfirmationSpec,
    ContractHostConfig,
    ContractPolicySpec,
    ContractSpec,
    ContractStageSpec,
    DeterministicStageExecutor,
    ExprSpec,
    GuardSpec,
    PublishSnapshotSpec,
    SnapshotHandle,
    StageExecutionSpec,
    StageSpec,
    SubjectProvider,
    Tool,
    ToolContext,
    ToolRegistry,
    TransitionSpec,
    WorkflowManifest,
    WorkflowRuntime,
    WriteSpec,
    resolve_provider_root,
    verify_ir_sha256,
)
from nemoir_runtime.canonical import sha256_tag, to_canonical_bytes
from nemoir_runtime.errors import WorkflowValidationError

CONTRACT_IR_FIXTURE = (
    Path(__file__).resolve().parent / "vectors" / "contract" / "w1-canonical-ir.json"
)


def _frozen_provider() -> SubjectProvider:
    """The fixture's subject provider through the single runtime IR mapping."""
    ir = json.loads(CONTRACT_IR_FIXTURE.read_text(encoding="utf-8"))
    return SubjectProvider.from_ir_json(ir["subject_providers"][0])


def _contract_spec(ir_sha256: str, provider: SubjectProvider) -> ContractSpec:
    """Build the runtime contract shape the compiler emits for the fixture."""
    return ContractSpec(
        ir_sha256=ir_sha256,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(provider,),
        effect_profiles=(FS_WRITE_EDIT_EXACT_DESCRIPTOR, FS_WRITE_EXACT_DESCRIPTOR),
        stages=(
            ContractStageSpec(stage_id="Apply", invalidates=("candidate",)),
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding="snapshot_handle",
                publish=PublishSnapshotSpec(
                    path=ExprSpec(kind="literal", type="path", value="dist/candidate"),
                    subject="candidate",
                ),
            ),
        ),
        confirmations=(
            ContractPolicySpec(
                policy_id="before fs.write(path, content) requires user.confirm",
                confirmation=ConfirmationSpec(
                    binding="exact_descriptor",
                    profile_ids=(
                        "fs.write/edit/exact_descriptor",
                        "fs.write/exact_descriptor",
                    ),
                ),
            ),
        ),
    )


def _logical_contract_spec(ir_sha256: str, provider: SubjectProvider) -> ContractSpec:
    """The frozen fixture's contract without the publication operation.

    P5 enforced snapshot-bound logical commits; P6 adds atomic publication,
    so this remains the generated shape a logical-only artifact carries.
    """
    return ContractSpec(
        ir_sha256=ir_sha256,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(provider,),
        effect_profiles=(FS_WRITE_EDIT_EXACT_DESCRIPTOR, FS_WRITE_EXACT_DESCRIPTOR),
        stages=(
            ContractStageSpec(stage_id="Apply", invalidates=("candidate",)),
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding="snapshot_handle",
            ),
        ),
        confirmations=(
            ContractPolicySpec(
                policy_id="before fs.write(path, content) requires user.confirm",
                confirmation=ConfirmationSpec(
                    binding="exact_descriptor",
                    profile_ids=(
                        "fs.write/edit/exact_descriptor",
                        "fs.write/exact_descriptor",
                    ),
                ),
            ),
        ),
    )


def _base_manifest() -> WorkflowManifest:
    return WorkflowManifest(
        workflow_id="CandidateReview",
        entry_stage_id="Apply",
        exit_stage_ids=frozenset({"Accept"}),
        inputs=(),
        capabilities=frozenset({"os.shell"}),
        policies=(),
        stages=(
            StageSpec(
                id="Apply",
                prompt="",
                reads=(),
                writes=(),
                requires=frozenset(),
                transitions=(
                    TransitionSpec(
                        to="Evaluate",
                        priority=0,
                        reason="fallthrough",
                        guard=GuardSpec(kind="always"),
                    ),
                ),
            ),
            StageSpec(
                id="Evaluate",
                prompt="",
                reads=(),
                writes=(WriteSpec(name="passed", type="bool", optional=False),),
                requires=frozenset({"os.shell"}),
                transitions=(
                    TransitionSpec(
                        to="Accept",
                        priority=0,
                        reason="passed",
                        guard=GuardSpec(kind="always"),
                    ),
                ),
                execution=StageExecutionSpec(
                    kind="tool",
                    capability="os.shell",
                    args={"command": ExprSpec(kind="literal", type="string", value="./verify")},
                ),
            ),
            StageSpec(
                id="Accept",
                prompt="",
                reads=(),
                writes=(),
                requires=frozenset(),
                transitions=(),
            ),
        ),
    )


def _base_tools() -> ToolRegistry:
    """A registry satisfying the base manifest's deterministic verifier."""

    async def shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        return {"passed": True}

    return ToolRegistry(
        [
            Tool(
                name="shell",
                capability="os.shell",
                description="deterministic verifier",
                input_schema={"command": str},
                handler=shell,
                output_schema={"passed": bool},
            ),
        ]
    )


def test_verify_ir_sha256_rejects_tampering_and_malformed_digest() -> None:
    provider = _frozen_provider()
    valid_text = '{"b":2,"a":1}'
    digest = sha256_tag(to_canonical_bytes(json.loads(valid_text)))
    contract = _contract_spec(digest, provider)

    # Parsed-then-canonicalized: key order in the resource does not matter.
    assert verify_ir_sha256(contract, valid_text) == digest

    with pytest.raises(WorkflowValidationError, match="does not match"):
        verify_ir_sha256(contract, '{"b":2,"a":3}')

    # Strict parsing rejects duplicate keys instead of last-wins acceptance.
    with pytest.raises(WorkflowValidationError, match="strict JSON"):
        verify_ir_sha256(contract, '{"a":1,"a":2}')

    # Non-I-JSON constants are refused at parse time, not only by the later
    # canonicalization step.
    with pytest.raises(WorkflowValidationError, match="strict JSON"):
        verify_ir_sha256(contract, '{"a":NaN}')

    malformed = ContractSpec(ir_sha256="not-a-digest")
    with pytest.raises(WorkflowValidationError, match="sha256"):
        verify_ir_sha256(malformed, valid_text)


def test_contract_host_config_rejects_bad_root_mappings(tmp_path: Path) -> None:
    provider = _frozen_provider()
    contract = _contract_spec("sha256:" + "0" * 64, provider)

    # Relative roots are rejected at construction.
    with pytest.raises(WorkflowValidationError, match="absolute"):
        ContractHostConfig(roots={"workspace": Path("relative/root")})
    with pytest.raises(WorkflowValidationError, match="absolute"):
        ContractHostConfig(
            roots={"workspace": tmp_path},
            effect_workspace_root=Path("relative/effects"),
        )

    # Duplicate root ids are impossible in a mapping but must not be silently
    # collapsed when the host builds the config from pairs.
    with pytest.raises(WorkflowValidationError, match="duplicate"):
        ContractHostConfig.from_pairs([("workspace", tmp_path), ("workspace", tmp_path)])

    # A declared provider with no mapping fails before a run starts.
    with pytest.raises(WorkflowValidationError, match="does not map"):
        ContractHostConfig(roots={}).validate_for(contract)

    # A mapping the artifact never declared is host misconfiguration too.
    with pytest.raises(WorkflowValidationError, match="does not"):
        ContractHostConfig(roots={"workspace": tmp_path, "extra": tmp_path}).validate_for(contract)

    # A contract carrying effect profiles or a snapshot publication must
    # receive the trusted effect workspace root; a subject-only contract need
    # not.
    with pytest.raises(WorkflowValidationError, match="effect workspace root"):
        ContractHostConfig(roots={"workspace": tmp_path}).validate_for(contract)

    subject_only = ContractSpec(
        ir_sha256="sha256:" + "0" * 64,
        subject_providers=(provider,),
    )
    ContractHostConfig(roots={"workspace": tmp_path}).validate_for(subject_only)

    config = ContractHostConfig(roots={"workspace": tmp_path}, effect_workspace_root=tmp_path)
    config.validate_for(contract)
    assert resolve_provider_root(provider, config.roots) == tmp_path


def test_workflow_runtime_requires_host_config_for_contract_manifests(tmp_path: Path) -> None:
    provider = _frozen_provider()
    contract = _logical_contract_spec("sha256:" + "0" * 64, provider)
    manifest = _base_manifest()
    tools = _base_tools()
    executor = DeterministicStageExecutor(tools=tools, tool_for_stage={})

    with pytest.raises(WorkflowValidationError, match="host configuration"):
        WorkflowRuntime(manifest=manifest, tools=tools, stage_executor=executor, contract=contract)

    # Root mappings alone are not enough for an effect-bearing contract: the
    # trusted effect workspace root is required before a run starts.
    with pytest.raises(WorkflowValidationError, match="effect workspace root"):
        WorkflowRuntime(
            manifest=manifest,
            tools=tools,
            stage_executor=executor,
            contract=contract,
            host_config=ContractHostConfig(roots={"workspace": tmp_path}),
        )

    config = ContractHostConfig(
        roots={"workspace": tmp_path},
        effect_workspace_root=tmp_path,
    )
    runtime = WorkflowRuntime(
        manifest=manifest,
        tools=tools,
        stage_executor=executor,
        contract=contract,
        host_config=config,
    )
    assert runtime is not None

    # P6 implements the publication operation: a publication-bearing contract
    # is now accepted once the trusted effect workspace root is configured and
    # the manifest carries the compiler's mediator-operation shape (the same
    # rejection is gone from compiler target support).
    published_manifest = dataclasses.replace(
        manifest, capabilities=manifest.capabilities | {"fs.publish_snapshot"}
    )
    published = WorkflowRuntime(
        manifest=published_manifest,
        tools=tools,
        stage_executor=executor,
        contract=_contract_spec("sha256:" + "0" * 64, provider),
        host_config=config,
    )
    assert published is not None

    # A config without a contract cannot be validated and fails closed.
    with pytest.raises(WorkflowValidationError, match="requires a contract"):
        WorkflowRuntime(
            manifest=manifest,
            tools=tools,
            stage_executor=executor,
            host_config=config,
        )

    # A legacy package still constructs with no contract host configuration.
    WorkflowRuntime(manifest=manifest, tools=tools, stage_executor=executor)
    WorkflowRuntime(
        manifest=manifest,
        tools=tools,
        stage_executor=executor,
        contract=ContractSpec(ir_sha256="sha256:" + "0" * 64),
    )


def test_workflow_runtime_requires_host_config_for_effect_only_contracts(tmp_path: Path) -> None:
    """A provider-less contract still needs host configuration for its effects.

    The DSL permits an empty contract block (VBS selected) with a
    confirmation-protected ``fs.write`` policy, which synthesizes effect
    profiles without requiring a verification class or subject provider.
    Gating host configuration on providers alone would let such an artifact
    start without a trusted effect workspace root.
    """
    manifest = _base_manifest()
    tools = _base_tools()
    executor = DeterministicStageExecutor(tools=tools, tool_for_stage={})

    effect_only = ContractSpec(
        ir_sha256="sha256:" + "0" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        effect_profiles=(FS_WRITE_EXACT_DESCRIPTOR,),
    )
    with pytest.raises(WorkflowValidationError, match="host configuration"):
        WorkflowRuntime(
            manifest=manifest,
            tools=tools,
            stage_executor=executor,
            contract=effect_only,
        )

    publication_only = ContractSpec(
        ir_sha256="sha256:" + "0" * 64,
        stages=(
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding="snapshot_handle",
                publish=PublishSnapshotSpec(
                    path=ExprSpec(kind="literal", type="path", value="dist/candidate"),
                    subject="candidate",
                ),
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="host configuration"):
        WorkflowRuntime(
            manifest=manifest,
            tools=tools,
            stage_executor=executor,
            contract=publication_only,
        )

    # The trusted effect workspace root is the only configuration these need;
    # there are no provider roots to map.
    config = ContractHostConfig(roots={}, effect_workspace_root=tmp_path)
    WorkflowRuntime(
        manifest=manifest,
        tools=tools,
        stage_executor=executor,
        contract=effect_only,
        host_config=config,
    )
    # A publication-only artifact needs the effect root for the same reason,
    # but P5 cannot preserve the operation yet: the host configuration check
    # fires first, then the unimplemented-operation rejection (NIR-EC011).
    with pytest.raises(WorkflowValidationError, match=r"fs\.publish_snapshot"):
        WorkflowRuntime(
            manifest=manifest,
            tools=tools,
            stage_executor=executor,
            contract=publication_only,
            host_config=config,
        )

    # A provider-less, effect-free contract needs no host configuration.
    WorkflowRuntime(
        manifest=manifest,
        tools=tools,
        stage_executor=executor,
        contract=ContractSpec(
            ir_sha256="sha256:" + "0" * 64,
            required_features=("obligation_freshness/v1",),
        ),
    )


def test_contract_manifest_types_carry_role_fields_and_publication() -> None:
    """The runtime types preserve every compiler-emitted contract field."""
    provider = _frozen_provider()
    contract = _contract_spec("sha256:" + "0" * 64, provider)

    assert contract.required_features == (
        "obligation_freshness/v1",
        "version_bound_subjects/v1",
    )
    assert contract.subject_providers[0].root_id == "workspace"
    assert [profile.profile_id for profile in contract.effect_profiles] == [
        "fs.write/edit/exact_descriptor",
        "fs.write/exact_descriptor",
    ]
    assert contract.confirmations[0].confirmation.binding == "exact_descriptor"

    accept = next(stage for stage in contract.stages if stage.stage_id == "Accept")
    assert accept.commit_requires == ("candidate",)
    assert accept.commit_binding == "snapshot_handle"
    assert accept.publish is not None
    assert accept.publish.subject == "candidate"
    assert accept.publish.path.value == "dist/candidate"
    assert accept.verifier_for is None
    assert accept.invalidates == ()

    # The runtime-only handle type is never part of a contract value.
    def _contains_handle(value: Any) -> bool:
        if isinstance(value, SnapshotHandle):
            return True
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return any(_contains_handle(getattr(value, f.name)) for f in dataclasses.fields(value))
        if isinstance(value, (tuple, list)):
            sequence = cast("list[Any]", value)
            return any(_contains_handle(item) for item in sequence)
        if isinstance(value, dict):
            mapping = cast("dict[Any, Any]", value)
            return any(_contains_handle(item) for item in mapping.values())
        return False

    assert not _contains_handle(contract)


def test_public_contract_annotations_are_introspectable() -> None:
    """Public annotations resolve at runtime for downstream hosts.

    ``ConfirmationSpec``, ``Mapping``, and ``Iterable`` are runtime imports
    rather than ``TYPE_CHECKING``-only ones so ``typing.get_type_hints``
    works on every public contract dataclass, including
    ``ContractHostConfig`` and its ``from_pairs`` classmethod.
    """
    assert typing.get_type_hints(ContractPolicySpec)["confirmation"] is ConfirmationSpec

    host_hints = typing.get_type_hints(ContractHostConfig)
    assert typing.get_origin(host_hints["roots"]) is Mapping

    pairs_hints = typing.get_type_hints(ContractHostConfig.from_pairs)
    assert typing.get_origin(pairs_hints["pairs"]) is Iterable

    for contract_type in (ContractSpec, ContractStageSpec, PublishSnapshotSpec):
        assert typing.get_type_hints(contract_type)
