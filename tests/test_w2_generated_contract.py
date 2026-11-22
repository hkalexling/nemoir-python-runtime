"""W2 P5: generated-workflow execution-contract enforcement (spec §§8.1-8.5).

Controls from ``docs/submission/w2/execution-plan.md`` §P5:

1. valid invalidate -> snapshot -> verify -> logical commit: admitted;
2. verifier failure or missing output: no evidence and no commit body;
3. evidence A with presented/attempted B under omitted invalidation: denied;
4. live path, forged handle, foreign run, and foreign IR: denied;
5. every runtime denial names the applicable structured class, provider,
   expected ``subject_version``, observed version or handle, predecessor ->
   commit edge, and binding fields, not only rendered text;
6. runtime invalidation after evidence: commit denied even though the compiled
   path should normally make it unreachable;
7. confirmation A followed by dispatch B in a generated package: denied; and
8. legacy generated packages behave as before without contract configuration.

The driver compiles real ``.nemo`` sources with the checked-in compiler and
drives the generated ``Agent``/``WorkflowRuntime``; the enforcement objects
(providers, profiles, confirmation bindings, class roles, ``ir_sha256``) all
come from the generated ``_manifest.py``. A hand-built manifest is used only
for the statically unreachable control 6.

The A/B subject control mirrors the W1 oracle (``test_w1_snapshot_commit_ab``)
one level up: the generated runtime's admission is called with a different
snapshot handle. The generated commit path itself never presents a candidate —
its handle is always the one named by accepted evidence — which the live-swap
control below separately proves. Controls 3-6 are therefore
admission-boundary oracle tests: they drive the same
``ContractEnforcement.enter_verifier``/``complete_verifier``/``admit`` path the
generated commit uses, because a compiler-generated artifact cannot reach the
commit without verifying.

Generated-path coverage is split by what the generated ``Agent`` can express:
controls 1, 2, and 8 run through the actual generated ``Agent.run``; control 7
and the end-to-end denied-``CommitResult`` control drive the generated manifest
and contract through a real ``WorkflowRuntime`` with a purpose-built stage
executor, because the A/B substitution mutates the pending tool arguments
between confirmation and dispatch — a seam the model-driven
``ModelStageExecutor`` does not expose.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator  # noqa: TC003 - runtime annotation
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest  # type: ignore[import-untyped]

from nemoir_runtime import (
    AdmittedSubject,
    ConfirmationSpec,
    ContractEnforcement,
    ContractHostConfig,
    ContractPolicySpec,
    ContractSpec,
    ContractStageSpec,
    ContractTraceError,
    EffectMediator,
    ExprSpec,
    GuardSpec,
    Nm1Error,
    PublishSnapshotSpec,
    SnapshotHandle,
    SnapshotStore,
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
)
from nemoir_runtime.canonical import sha256_tag, to_canonical_bytes
from nemoir_runtime.contract_trace import (
    KIND_COMMIT_DECISION,
    KIND_SUBJECT_SNAPSHOT,
    KIND_VERIFIER_EVIDENCE,
    ContractTrace,
)
from nemoir_runtime.errors import (
    ContractDeniedError,
    DataUnavailableError,
    StageOutputValidationError,
    ToolInvocationError,
    WorkflowValidationError,
)
from nemoir_runtime.models import ModelResponse
from nemoir_runtime.official_tools import read_file, run_shell
from nemoir_runtime.subjects import capture_source_tree, select_entries, subject_version

REPO_ROOT = Path(__file__).parents[3]
# ``NEMOIR_NEMO_BIN`` lets a worker test a compiler built in its own target dir.
NEMO_BIN = Path(
    os.environ.get("NEMOIR_NEMO_BIN") or REPO_ROOT / "compiler" / "target" / "debug" / "nemo"
)
FROZEN_CONTRACT_FIXTURES = (
    REPO_ROOT / "compiler" / "crates" / "nemoir-dsl-fe" / "tests" / "fixtures" / "contract"
)

# Local runs skip when the compiler binary has not been built; the meta CI job
# sets this variable so a clean checkout that forgot to build `nemo` fails
# loudly instead of silently skipping the primary generated-path suite.
if os.environ.get("NEMOIR_REQUIRE_GENERATED_TESTS") == "1" and not NEMO_BIN.exists():
    msg = (
        "NEMOIR_REQUIRE_GENERATED_TESTS=1 but the compiler binary is missing at "
        f"{NEMO_BIN}; build it with `cargo build` in compiler/ before running "
        "this suite"
    )
    raise RuntimeError(msg)

pytestmark: Any = pytest.mark.skipif(  # type: ignore[reportUnknownMemberType,reportUnknownVariableType]
    not NEMO_BIN.exists(),
    reason=(
        "requires built `nemo` binary at compiler/target/debug/nemo. "
        "Run `cargo build` in compiler/ first."
    ),
)

TREE_A: dict[str, bytes] = {"src/a.py": b"a\n", "src/b.py": b"b\n"}
TREE_B: dict[str, bytes] = {"src/a.py": b"revised\n"}
POLICY_ID = "before fs.write(path, content) requires user.confirm"

# Control 1/6/7 substrate: declared invalidation, deterministic verifier, and a
# logical-only commit (no publication until P6).
VALID_SOURCE = """\
workflow p5_valid {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply the patch."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    prompt: "Accept the verified candidate."
  }

  stage @exit Reject {
    prompt: "Reject the candidate."
  }
}
"""

# Non-finite verifier-output substrate: a declared ``number`` output is
# canonicalized (RFC 8785) into verifier evidence, so NaN/Infinity must be
# refused at the output boundary rather than escaping as a raw canonicalizer
# ``ValueError`` from evidence recording.
NONFINITE_VERIFIER_SOURCE = """\
workflow p5_nonfinite {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply the patch."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: {
      passed: bool
      score: number
    }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    prompt: "Accept the verified candidate."
  }

  stage @exit Reject {
    prompt: "Reject the candidate."
  }
}
"""

# Control 7 substrate: a confirmation-protected `fs.write` policy plus a
# verifier/commit, so the generated contract carries the synthesized profiles
# and the exact_descriptor binding.
EFFECT_SOURCE = """\
workflow p5_effect {
  input { task: string }

  policy {
    before fs.write(path, content) requires user.confirm
  }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Propose {
    prompt: "Write the patch."
    invalidates: candidate
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    prompt: "Accept."
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

# Control 8 substrate: a legacy workflow with no contract block at all.
LEGACY_SOURCE = """\
workflow legacy_mini {
  input { task: string }

  stage @entry Start {
    prompt: "Start."
    transition else => Done
  }

  stage @exit Done {
    prompt: "Done."
    output: { summary: string }
  }
}
"""

# Path-typed input substrate: the entry stage is a deterministic ``fs.read``
# whose tool records the value the runtime resolved, so a test can prove the
# path-typed input was canonicalized before stage context.
PATH_INPUT_SOURCE = """\
workflow p5_path_input {
  input { target: path }

  stage @exit Read {
    exec: fs.read(path: target)
    output: { content: string }
  }
}
"""

# Subclass-smuggling substrates: a ``string`` input read by a deterministic
# stage, a ``json`` input/output pair, and a ``path`` output consumed by a
# later stage. They exercise the boundary's rebuild of accepted values.
STR_INPUT_SOURCE = """\
workflow p5_str_input {
  input { task: string }

  stage @exit Run {
    exec: os.shell(command: task)
    output: { passed: bool }
  }
}
"""

JSON_INPUT_SOURCE = """\
workflow p5_json_input {
  input { payload: json }

  stage @exit Run {
    exec: browser.js.run(code: "return input", input: payload)
    output: { result: json }
  }
}
"""

PATH_SUBCLASS_OUTPUT_SOURCE = """\
workflow p5_path_output {
  input { target: path }

  stage @entry Produce {
    exec: fs.read(path: target)
    output: { out_path: path }
  }

  stage @exit Consume {
    exec: fs.read(path: Produce.out_path)
    output: { content: string }
  }
}
"""

# Terminal-output substrate: a deterministic exit stage whose tool returns the
# raw value the terminal result and ``run_completed`` event must normalize.
TERMINAL_OUTPUT_SOURCE = """\
workflow p5_terminal_output {
  input { task: string }

  stage @exit Run {
    exec: os.shell(command: task)
    output: { content: string }
  }
}
"""

# Stateful-output substrate: a model stage (so a purpose-built executor can
# return a container that yields different values on successive iterations
# without the tool-call preview consuming one of them first).
STATEFUL_OUTPUT_SOURCE = """\
workflow p5_stateful_output {
  input { task: string }

  stage @exit Run {
    prompt: "Return."
    output: { result: json }
  }
}
"""

# Freshness-only substrate: declared invalidation and a verifier/commit with no
# ``contract`` block, so ``required_features`` is ``obligation_freshness/v1``
# alone and no subject provider or trusted root exists.
FRESHNESS_SOURCE = """\
workflow p5_freshness {
  input { task: string }

  stage @entry Apply {
    prompt: "Apply."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    prompt: "Accept."
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

# Freshness-only verifier with a declared optional output: the completion ABI
# requires *all* declared outputs to be materialized, including optional ones
# (spec §8.2).
FRESHNESS_OPTIONAL_SOURCE = """\
workflow p5_freshness {
  input { task: string }

  stage @entry Apply {
    prompt: "Apply."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: {
      passed: bool
      note: string?
    }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    prompt: "Accept."
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

# Version-bound verifier with a path-typed declared output: ``path`` is a
# first-class verifier output type and must canonicalize into evidence.
PATH_OUTPUT_SOURCE = """\
workflow p5_valid {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply the patch."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: {
      passed: bool
      report: path?
    }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    prompt: "Accept the verified candidate."
  }

  stage @exit Reject {
    prompt: "Reject the candidate."
  }
}
"""


# Shipped official tools under verifier isolation. The verifier tool is the
# runtime's own ``official_tools`` object, not a bespoke handler, so these
# control that the shipped tools consume the runtime-supplied
# ``ToolContext.verifier_root`` instead of the live workspace.
OFFICIAL_FS_SOURCE = """\
workflow p5_official_fs {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    requires: fs.read
    exec: fs.read(path: "a.txt")
    output: {
      content: string?
      truncated: bool?
    }
    transition if Evaluate.truncated => Reject
    transition else => Accept
  }

  // Revision Change A: the shipped tool yields no required bool verdict, so
  // this verifier cannot protect a commit (it was previously admitted with no
  // passing verdict at all; now NIR-EC024). These fixtures test verifier
  // isolation only, so the exit records evidence without a commit.
  stage @exit Accept {
    prompt: "Accept."
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

OFFICIAL_SHELL_SOURCE = """\
workflow p5_official_shell {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    requires: os.shell
    exec: os.shell(command: "cat a.txt")
    output: {
      stdout: string?
      truncated: bool?
    }
    transition if Evaluate.truncated => Reject
    transition else => Accept
  }

  // Revision Change A: the shipped tool yields no required bool verdict, so
  // this verifier cannot protect a commit (it was previously admitted with no
  // passing verdict at all; now NIR-EC024). These fixtures test verifier
  // isolation only, so the exit records evidence without a commit.
  stage @exit Accept {
    prompt: "Accept."
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""

# The verifier names an absolute live path; the sandbox boundary must refuse
# it. The path is injected per test because the live root is a temp dir.
OFFICIAL_ESCAPE_SOURCE = """\
workflow p5_official_escape {{
  input {{ task: string }}

  contract {{
    subject candidate = source_tree(root: workspace, include: ["**"])
  }}

  stage @entry Apply {{
    prompt: "Apply."
    invalidates: candidate
    transition else => Evaluate
  }}

  stage @verifier(candidate) Evaluate {{
    requires: fs.read
    exec: fs.read(path: "{secret}")
    output: {{
      content: string?
      truncated: bool?
    }}
    transition if Evaluate.truncated => Reject
    transition else => Accept
  }}

  // Revision Change A: no required bool verdict, so no commit (see above).
  stage @exit Accept {{
    prompt: "Accept."
  }}

  stage @exit Reject {{
    prompt: "Reject."
  }}
}}
"""


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def _compile_nemo(source: str, out_dir: Path, name: str) -> None:
    """Write an inline ``.nemo`` source and compile it to a Python package."""
    source_path = out_dir.parent / f"{name}.nemo"
    source_path.write_text(source, encoding="utf-8")
    subprocess.run(  # noqa: S603 - the binary path is controlled by the test
        [str(NEMO_BIN), "compile", str(source_path), "--target", "python", "-o", str(out_dir)],
        check=True,
        capture_output=True,
    )


def _compile_fixture(fixture: str, out_dir: Path) -> None:
    """Compile a frozen compiler fixture (the P0 contract-map substrate)."""
    subprocess.run(  # noqa: S603 - the binary path is controlled by the test
        [
            str(NEMO_BIN),
            "compile",
            str(FROZEN_CONTRACT_FIXTURES / fixture),
            "--target",
            "python",
            "-o",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
    )


def _load_package(out_dir: Path, package_name: str) -> Any:
    """Import a freshly generated package, bypassing any cached module."""
    for mod_name in list(sys.modules):
        if mod_name == package_name or mod_name.startswith(f"{package_name}."):
            del sys.modules[mod_name]
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    return cast("Any", importlib.import_module(package_name))


def _shell_tool(handler: Any) -> Tool:
    return Tool(
        name="shell",
        capability="os.shell",
        description="deterministic verifier",
        input_schema={"command": str},
        handler=handler,
        output_schema={"passed": bool},
    )


def _write_tool(calls: list[dict[str, Any]]) -> Tool:
    async def write_file(*, path: Path, content: str, ctx: ToolContext) -> None:
        calls.append({"path": path, "content": content})

    return Tool(
        name="write_file",
        capability="fs.write",
        description="whole-file write",
        input_schema={"path": Path, "content": str},
        handler=write_file,
    )


def _confirm_tool(handler: Any) -> Tool:
    return Tool(
        name="confirm",
        capability="user.confirm",
        description="confirmation",
        input_schema={"message": str},
        handler=handler,
    )


class _ContentModel:
    """Content-only fake adapter: ``{}`` for stages that declare no writes."""

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self._responses = responses or {}

    async def complete(self, request: Any) -> ModelResponse:
        return ModelResponse(content=self._responses.get(request.stage_id, "{}"))


class _ScriptedExecutor:
    """Returns a fixed (usually empty) output for each model stage."""

    def __init__(self, outputs: dict[str, dict[str, Any]] | None = None) -> None:
        self.stages_seen: list[str] = []
        self._outputs = outputs or {}

    async def execute(self, ctx: Any) -> dict[str, Any]:
        self.stages_seen.append(ctx.stage.id)
        return dict(self._outputs.get(ctx.stage.id, {}))


def _ledger_of(contract: ContractSpec, run_id: str) -> ContractTrace:
    return ContractTrace(run_id=run_id, ir_sha256=contract.ir_sha256)


def _contract_of(package: Any) -> ContractSpec:
    return cast("ContractSpec", package.CONTRACT)


def _manifest_of(package: Any) -> WorkflowManifest:
    return cast("WorkflowManifest", package.WORKFLOW_MANIFEST)


def _expected_version(tree: Path, contract: ContractSpec) -> str:
    provider = contract.subject_providers[0]
    capture = capture_source_tree(tree, provider)
    return subject_version(provider, select_entries(provider, capture.entries))


# ---------------------------------------------------------------------------
# 1. Valid invalidate -> snapshot -> verify -> logical commit
# ---------------------------------------------------------------------------


def test_generated_valid_path_admits_the_verified_snapshot(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    sandboxes: list[Path] = []
    verifier_cwds: list[Path | None] = []

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        assert command == "./verify"
        verifier_cwds.append(ctx.verifier_root)
        sandbox = ctx.verifier_root
        assert sandbox is not None
        sandboxes.append(sandbox)
        assert (sandbox / "src" / "a.py").read_bytes() == b"a\n"
        # Verifier caches belong inside the materialization.
        cache = sandbox / ".cache"
        cache.mkdir()
        (cache / "verifier.log").write_bytes(b"cache\n")
        return {"passed": True}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    contract = _contract_of(package)
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert result.commit_result.ir_sha256 == contract.ir_sha256
    outcome = result.commit_result.classes["candidate"]
    assert outcome.verifier == "Evaluate"
    assert outcome.subject_version == _expected_version(tree, contract)
    # The verifier ran against the runtime materialization, never the live root,
    # and the live root was not mutated by verification.
    assert len(sandboxes) == 1
    assert sandboxes[0] != tree
    assert "nemoir-snapshots-" in str(sandboxes[0])
    assert verifier_cwds == sandboxes
    assert (tree / "src" / "a.py").read_bytes() == b"a\n"
    assert not (tree / ".cache").exists()
    # The generated source never names the runtime-only handle type.
    manifest_source = (out_dir / "p5_valid" / "_manifest.py").read_text(encoding="utf-8")
    agent_source = (out_dir / "p5_valid" / "_agent.py").read_text(encoding="utf-8")
    for source in (manifest_source, agent_source):
        assert "SnapshotHandle" not in source
        assert "OpaqueSnapshotHandle" not in source


def test_live_tree_swap_after_verification_cannot_change_the_admitted_snapshot(
    tmp_path: Path,
) -> None:
    """Snapshot mode commits the verified object even if the live tree moves.

    The verifier handler mutates the live tree *after* snapshot creation. The
    commit must still consume the evidence-named immutable snapshot (version
    A), which is the headline exact-object guarantee; a live path never reaches
    admission (spec §8.3).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    version_a = _expected_version(tree, contract)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        # Swap the live tree to B after the runtime captured snapshot A.
        (tree / "src" / "a.py").write_bytes(b"revised\n")
        return {"passed": True}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert result.commit_result.classes["candidate"].subject_version == version_a
    version_b = _expected_version(tree, contract)
    assert version_b != version_a
    assert (tree / "src" / "a.py").read_bytes() == b"revised\n"


def test_omitted_invalidation_live_swap_commits_the_evidence_named_snapshot(
    tmp_path: Path,
) -> None:
    """W3-R-OMIT-02: binding commits A when the invalidation is undeclared.

    The static freshness analysis accepts this workflow (the author omitted
    the ``invalidates`` declaration), so the declaration cannot be what stops
    the swap. The verifier handler replaces the live tree with candidate B
    after snapshot capture; the protected commit consumes the evidence-named
    immutable snapshot, so the admitted subject version is still A and B is
    never committed as verified (stale-but-verified, spec §6.3).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_fixture("omitted_invalidation_ab.nemo", out_dir)
    package = _load_package(out_dir, "omitted_invalidation_ab")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    version_a = _expected_version(tree, contract)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        # Undeclared out-of-band replacement of candidate A with candidate B
        # after the runtime captured snapshot A.
        (tree / "src" / "a.py").write_bytes(b"revised\n")
        return {"passed": True}

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert result.commit_result.classes["candidate"].subject_version == version_a
    version_b = _expected_version(tree, contract)
    assert version_b != version_a
    assert (tree / "src" / "a.py").read_bytes() == b"revised\n"


# ---------------------------------------------------------------------------
# Shipped official tools under verifier isolation
# ---------------------------------------------------------------------------


def _trace_factory(contract: ContractSpec) -> tuple[Any, list[ContractTrace]]:
    ledgers: list[ContractTrace] = []

    def factory(run_id: str) -> ContractTrace:
        ledger = _ledger_of(contract, run_id)
        ledgers.append(ledger)
        return ledger

    return factory, ledgers


def _verifier_evidence_digest(ledgers: list[ContractTrace], field: str, value: Any) -> bool:
    assert len(ledgers) == 1
    ledger = ledgers[0]
    ledger.verify()
    records = [r for r in ledger.records if r["kind"] == KIND_VERIFIER_EVIDENCE]
    assert len(records) == 1
    return records[0]["result_field_digests"][field] == sha256_tag(to_canonical_bytes(value))


def test_generated_official_read_file_reads_the_snapshot(tmp_path: Path, monkeypatch: Any) -> None:
    """The shipped ``read_file`` honors ``verifier_root``, not the live cwd.

    The subject root and the process working directory hold different
    ``a.txt`` contents, so the recorded evidence digest identifies exactly
    which bytes the shipped tool read. A tool that ignored the sandbox would
    read the process-cwd decoy.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(OFFICIAL_FS_SOURCE, out_dir, "p5_official_fs")
    package = _load_package(out_dir, "p5_official_fs")
    contract = _contract_of(package)
    subtree = tmp_path / "candidate"
    _write_tree(subtree, {"a.txt": b"snapshot"})
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "a.txt").write_bytes(b"decoy")
    monkeypatch.chdir(decoy)

    factory, ledgers = _trace_factory(contract)
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([read_file]),
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        contract_trace_factory=factory,
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "exited"
    assert _verifier_evidence_digest(ledgers, "content", "snapshot")


def test_generated_official_run_shell_uses_the_snapshot_as_cwd(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """The shipped ``run_shell`` spawns in ``verifier_root``, not live cwd."""
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(OFFICIAL_SHELL_SOURCE, out_dir, "p5_official_shell")
    package = _load_package(out_dir, "p5_official_shell")
    contract = _contract_of(package)
    subtree = tmp_path / "candidate"
    _write_tree(subtree, {"a.txt": b"snapshot"})
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "a.txt").write_bytes(b"decoy")
    monkeypatch.chdir(decoy)

    factory, ledgers = _trace_factory(contract)
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([run_shell]),
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        contract_trace_factory=factory,
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "exited"
    assert _verifier_evidence_digest(ledgers, "stdout", "snapshot")


def test_generated_official_tool_refuses_a_live_absolute_path(tmp_path: Path) -> None:
    """A verifier cannot read live state through a shipped tool's absolute path.

    The refusal is a verifier failure, not a contract denial: the shipped tool
    holds the isolation boundary, the verifier did not complete, and no
    evidence is recorded. ``NIR-EC013`` is reserved for the runtime failing to
    create or materialize the sandbox, and because isolation is a
    working-directory boundary rather than an OS sandbox (``run_shell`` can
    still name absolute host paths), a shipped-tool refusal is not a
    contract-level isolation failure (spec §8.2; frozen verifier ABI rule 2).
    The ledger records the verifier entry but no evidence and no commit
    decision, and the run raises ``ToolInvocationError`` rather than a
    ``ContractDeniedError`` with a terminal ``CommitResult``.
    """
    live = tmp_path / "live"
    live.mkdir()
    (live / "secret.txt").write_bytes(b"live")

    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    source = OFFICIAL_ESCAPE_SOURCE.format(secret=str(live / "secret.txt"))
    _compile_nemo(source, out_dir, "p5_official_escape")
    package = _load_package(out_dir, "p5_official_escape")

    contract = _contract_of(package)
    factory, ledgers = _trace_factory(contract)
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([read_file]),
        host_config=ContractHostConfig(roots={"workspace": live}),
        contract_trace_factory=factory,
    )
    with pytest.raises(ToolInvocationError, match="escapes the verifier snapshot root") as refused:
        asyncio.run(agent.run(package.AgentInput(task="t")))

    assert not isinstance(refused.value, ContractDeniedError)
    # The verifier entered (its snapshot is recorded), but the refusal produced
    # no evidence and no commit decision, so the class was never verified.
    assert len(ledgers) == 1
    ledger = ledgers[0]
    ledger.verify()
    kinds = [record["kind"] for record in ledger.records]
    assert KIND_SUBJECT_SNAPSHOT in kinds
    assert KIND_VERIFIER_EVIDENCE not in kinds
    assert KIND_COMMIT_DECISION not in kinds


# ---------------------------------------------------------------------------
# 2. Verifier failure or missing output: no evidence, no commit body
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("missing_output", StageOutputValidationError),
        ("exception", ToolInvocationError),
    ],
)
def test_failed_verifier_creates_no_evidence_and_runs_no_commit_body(
    tmp_path: Path, mode: str, expected: type[Exception]
) -> None:
    """Control 2 through the generated ``Agent.run`` path (plan §P5).

    The verifier is the generated deterministic ``exec: os.shell`` stage, so
    the runtime's own deterministic executor runs it while the generated
    agent's ``ModelStageExecutor`` only sees prompt stages. A failed verifier
    must therefore leave the model's commit stage unvisited and record no
    evidence or commit decision. (The A/B-substitution and no-commit-body
    observations that need a hand-built stage executor are classified in the
    P5 status block; this control does not need one.)
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    model_stages: list[str] = []

    class _RecordingModel:
        async def complete(self, request: Any) -> ModelResponse:
            model_stages.append(request.stage_id)
            return ModelResponse(content="{}")

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        if mode == "exception":
            msg = "verifier crashed"
            raise RuntimeError(msg)
        return {}

    contract = _contract_of(package)
    ledgers: list[ContractTrace] = []

    def trace_factory(run_id: str) -> ContractTrace:
        ledger = _ledger_of(contract, run_id)
        ledgers.append(ledger)
        return ledger

    agent = package.Agent(
        model=_RecordingModel(),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        contract_trace_factory=trace_factory,
    )
    with pytest.raises(expected):
        asyncio.run(agent.run(package.AgentInput(task="t")))

    # The verifier stage body ran, but the model never saw the commit stage
    # (``Accept``) or any other stage, and no evidence or commit decision was
    # recorded.
    assert model_stages == ["Apply"]
    assert len(ledgers) == 1
    kinds = [record["kind"] for record in ledgers[0]]
    assert KIND_SUBJECT_SNAPSHOT in kinds
    assert KIND_VERIFIER_EVIDENCE not in kinds
    assert KIND_COMMIT_DECISION not in kinds


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_verifier_number_output_is_a_controlled_boundary_error(
    tmp_path: Path, bad: float
) -> None:
    """A verifier ``number`` output must be finite at the output boundary.

    Verifier outputs are canonicalized (RFC 8785) into evidence, and JCS
    rejects NaN/Infinity. The boundary must raise a controlled
    ``StageOutputValidationError`` (spec §1 output validation) instead of
    accepting the value and letting ``to_canonical_bytes`` raise a bare
    ``ValueError`` from inside evidence recording (regression: the raw
    ``ValueError`` escaped ``SnapshotStore._record_evidence``). No evidence
    and no commit decision are recorded, and the commit body never runs.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(NONFINITE_VERIFIER_SOURCE, out_dir, "p5_nonfinite")
    package = _load_package(out_dir, "p5_nonfinite")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    model_stages: list[str] = []

    class _RecordingModel:
        async def complete(self, request: Any) -> ModelResponse:
            model_stages.append(request.stage_id)
            return ModelResponse(content="{}")

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        return {"passed": True, "score": bad}

    tool = Tool(
        name="shell",
        capability="os.shell",
        description="deterministic verifier",
        input_schema={"command": str},
        handler=shell_fn,
        output_schema={"passed": bool, "score": float},
    )
    contract = _contract_of(package)
    ledgers: list[ContractTrace] = []

    def trace_factory(run_id: str) -> ContractTrace:
        ledger = _ledger_of(contract, run_id)
        ledgers.append(ledger)
        return ledger

    agent = package.Agent(
        model=_RecordingModel(),
        tools=ToolRegistry([tool]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        contract_trace_factory=trace_factory,
    )
    with pytest.raises(StageOutputValidationError, match="expected finite number"):
        asyncio.run(agent.run(package.AgentInput(task="t")))

    # The verifier stage ran, but the commit stage body never did and the
    # trace carries the snapshot entry without evidence or a commit decision.
    assert model_stages == ["Apply"]
    assert len(ledgers) == 1
    kinds = [record["kind"] for record in ledgers[0]]
    assert KIND_SUBJECT_SNAPSHOT in kinds
    assert KIND_VERIFIER_EVIDENCE not in kinds
    assert KIND_COMMIT_DECISION not in kinds


def test_negative_verdict_is_evidence_and_routes_without_commit(tmp_path: Path) -> None:
    """A completed verifier with ``passed=false`` is data, not a failure.

    The frozen completion ABI makes a negative verdict ordinary evidence, so
    the class is verified and the workflow branches to ``Reject`` without a
    commit record (spec §8.2; workload-contract-map §3).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    stages: list[str] = []

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        return {"passed": False}

    class _RecordingExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            stages.append(ctx.stage.id)
            return {}

    contract = _contract_of(package)
    ledgers: list[ContractTrace] = []

    def trace_factory(run_id: str) -> ContractTrace:
        ledger = _ledger_of(contract, run_id)
        ledgers.append(ledger)
        return ledger

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        stage_executor=_RecordingExecutor(),
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": tree}),
        contract_trace_factory=trace_factory,
    )
    result = asyncio.run(runtime.run({"task": "t"}))

    assert result.commit_result is not None
    assert result.commit_result.status == "exited"
    assert dict(result.commit_result.classes) == {}
    assert stages == ["Apply", "Reject"]
    kinds = [record["kind"] for record in ledgers[0]]
    assert KIND_VERIFIER_EVIDENCE in kinds
    assert KIND_COMMIT_DECISION not in kinds


# ---------------------------------------------------------------------------
# 3-6. Admission-boundary controls, driven from the generated contract
# ---------------------------------------------------------------------------


def _omitted_invalidation_enforcement(
    tmp_path: Path, tree: Path
) -> tuple[Any, ContractEnforcement]:
    """Compile the frozen omitted-invalidation fixture and build enforcement.

    The fixture is statically accepted by design (the author omitted the
    ``invalidates`` declaration), so the runtime binding is what denies an A/B
    substitution (gate-fixture-index §2).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_fixture("omitted_invalidation_ab.nemo", out_dir)
    package = _load_package(out_dir, "omitted_invalidation_ab")
    contract = _contract_of(package)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": tree}),
        run_id="run-ab",
        trace=None,
    )
    return package, enforcement


def _verify_candidate(enforcement: ContractEnforcement, *, passed: bool = True) -> None:
    session = enforcement.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert session is not None
    with session:
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=session,
            outputs={"passed": passed},
            declared_outputs=("passed",),
        )


def test_ab_handle_substitution_under_omitted_invalidation_is_denied(
    tmp_path: Path,
) -> None:
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    _package, enforcement = _omitted_invalidation_enforcement(tmp_path, subtree)

    _verify_candidate(enforcement)
    admission = enforcement.admit(
        "candidate",
        commit_stage="Accept",
        predecessor="Evaluate",
        binding="snapshot_handle",
    )
    version_a = admission.subject_version
    assert version_a is not None

    # Undeclared replacement of candidate A with candidate B.
    (subtree / "src" / "a.py").write_bytes(b"revised\n")
    store = enforcement.store
    assert store is not None
    provider = enforcement.contract.subject_providers[0]
    handle_b = store.create_snapshot("candidate", provider, subtree)
    version_b = store.describe(handle_b).subject_version
    assert version_b != version_a

    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
            candidate=handle_b,
        )
    error = denied.value
    assert error.diagnostic == "NIR-EC012"
    assert error.class_id == "candidate"
    assert error.provider_id == "candidate"
    assert error.expected_subject_version == version_a
    assert error.observed == version_b
    assert error.commit_edge == "Evaluate -> Accept"
    assert error.binding == "snapshot_handle"


def test_live_path_forged_and_foreign_handles_are_denied(tmp_path: Path) -> None:
    subtree = tmp_path / "candidate"
    other_tree = tmp_path / "other"
    _write_tree(subtree, TREE_A)
    _write_tree(other_tree, TREE_A)
    _package, enforcement = _omitted_invalidation_enforcement(tmp_path, subtree)
    store = enforcement.store
    assert store is not None
    provider = enforcement.contract.subject_providers[0]
    _verify_candidate(enforcement)
    version_a = enforcement.admit(
        "candidate",
        commit_stage="Accept",
        predecessor="Evaluate",
        binding="snapshot_handle",
    ).subject_version
    assert version_a is not None

    # Same subject version, different handle: identity, not equality, gates the
    # exact snapshot mode (``NIR-EC014``).
    same_version = store.create_snapshot("candidate", provider, other_tree)
    assert store.describe(same_version).subject_version == version_a
    with pytest.raises(ContractDeniedError) as identity:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
            candidate=same_version,
        )
    assert identity.value.diagnostic == "NIR-EC014"
    assert identity.value.class_id == "candidate"
    assert identity.value.provider_id == "candidate"
    assert identity.value.expected_subject_version == version_a
    assert identity.value.commit_edge == "Evaluate -> Accept"
    assert identity.value.binding == "snapshot_handle"
    assert identity.value.observed == store.describe(same_version).subject_version

    # A live path, a forged handle, and a string all fail closed; every denial
    # names the class, provider, expected version, observed handle, failing
    # predecessor -> commit edge, and binding (spec §8.4).
    for candidate in (subtree / "src" / "a.py", SnapshotHandle(), "src/a.py", {"handle": "…"}):
        with pytest.raises(ContractDeniedError) as denied:
            enforcement.admit(
                "candidate",
                commit_stage="Accept",
                predecessor="Evaluate",
                binding="snapshot_handle",
                candidate=candidate,
            )
        assert denied.value.diagnostic == "NIR-EC014", candidate
        assert denied.value.class_id == "candidate", candidate
        assert denied.value.provider_id == "candidate", candidate
        assert denied.value.expected_subject_version == version_a, candidate
        assert denied.value.commit_edge == "Evaluate -> Accept", candidate
        assert denied.value.binding == "snapshot_handle", candidate
        assert denied.value.observed, candidate

    # A handle from another run/IR is unknown to this store; the IR variant
    # carries a different canonical hash and the run variant a different run
    # identity, so neither can be admitted here.
    foreign = ContractEnforcement(
        contract=replace(enforcement.contract, ir_sha256="sha256:" + "0" * 64),
        host_config=ContractHostConfig(roots={"workspace": other_tree}),
        run_id="run-other-ir",
        trace=None,
    )
    foreign_store = foreign.store
    assert foreign_store is not None
    foreign_handle = foreign_store.create_snapshot("candidate", provider, other_tree)
    with pytest.raises(ContractDeniedError) as denied_foreign:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
            candidate=foreign_handle,
        )
    assert denied_foreign.value.diagnostic == "NIR-EC014"
    assert denied_foreign.value.class_id == "candidate"
    assert denied_foreign.value.provider_id == "candidate"
    assert denied_foreign.value.expected_subject_version == version_a
    assert denied_foreign.value.observed == "SnapshotHandle(unknown to this store)"
    assert denied_foreign.value.commit_edge == "Evaluate -> Accept"
    assert denied_foreign.value.binding == "snapshot_handle"

    foreign_run = ContractEnforcement(
        contract=enforcement.contract,
        host_config=ContractHostConfig(roots={"workspace": other_tree}),
        run_id="run-other",
        trace=None,
    )
    foreign_run_store = foreign_run.store
    assert foreign_run_store is not None
    foreign_run_handle = foreign_run_store.create_snapshot("candidate", provider, other_tree)
    with pytest.raises(ContractDeniedError) as denied_foreign_run:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
            candidate=foreign_run_handle,
        )
    assert denied_foreign_run.value.diagnostic == "NIR-EC014"
    assert denied_foreign_run.value.class_id == "candidate"
    assert denied_foreign_run.value.provider_id == "candidate"
    assert denied_foreign_run.value.expected_subject_version == version_a
    assert denied_foreign_run.value.observed == "SnapshotHandle(unknown to this store)"
    assert denied_foreign_run.value.commit_edge == "Evaluate -> Accept"
    assert denied_foreign_run.value.binding == "snapshot_handle"


def test_forged_handle_denial_traces_the_expected_subject_version(tmp_path: Path) -> None:
    """A forged-handle denial records the comparison, not just the outcome.

    The ``commit_decision`` record for ``NIR-EC014`` must name the evidence's
    expected subject version as well as the observed candidate, so an archive
    can attribute the denial without subject bytes (spec §§8.4, 8.7).
    """
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    contract = _contract_of(package)
    ledger = _ledger_of(contract, "run-forged")
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        run_id="run-forged",
        trace=ledger,
    )
    _verify_candidate(enforcement)

    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
            candidate=subtree / "src" / "a.py",
        )
    assert denied.value.expected_subject_version is not None

    ledger.verify()
    decisions = [record for record in ledger.records if record["kind"] == KIND_COMMIT_DECISION]
    assert len(decisions) == 1
    assert decisions[0]["outcome"] == "denied"
    assert decisions[0]["diagnostic"] == "NIR-EC014"
    assert decisions[0]["expected_subject_version"] == denied.value.expected_subject_version


def test_runtime_invalidation_after_evidence_denies_and_reverification_restores(
    tmp_path: Path,
) -> None:
    """Declared invalidation after verification denies even when full mediation.

    The compiled path should make this unreachable (the static analyzer rejects
    a stale commit edge); the runtime refuses it anyway, and a fresh verifier
    run restores the class (the runtime twin of the P1 re-verification case).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    contract = _contract_of(package)
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    ledger = _ledger_of(contract, "run-invalidation")
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        run_id="run-invalidation",
        trace=ledger,
    )

    _verify_candidate(enforcement)
    enforcement.invalidate(("candidate",))
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
        )
    error = denied.value
    assert error.diagnostic == "NIR-EC014"
    assert error.class_id == "candidate"
    assert error.provider_id == "candidate"
    assert error.commit_edge == "Evaluate -> Accept"
    assert error.binding == "snapshot_handle"
    assert error.observed == "dirty"

    # Re-verification records fresh evidence and restores the class.
    _verify_candidate(enforcement)
    admission = enforcement.admit(
        "candidate",
        commit_stage="Accept",
        predecessor="Evaluate",
        binding="snapshot_handle",
    )
    assert admission.subject_version is not None

    ledger.verify()
    decisions = [record for record in ledger.records if record["kind"] == KIND_COMMIT_DECISION]
    assert [record["outcome"] for record in decisions] == ["denied", "admitted"]
    assert decisions[0]["diagnostic"] == "NIR-EC014"
    assert decisions[0]["schema"] == "agent-workflow.subject/v1"
    assert decisions[0]["canonicalizer_version"] == "nm1"
    assert decisions[1]["binding"] == "snapshot_handle"
    assert decisions[1]["expected_subject_version"] == admission.subject_version


def test_unverified_class_denies_before_any_store_consultation(tmp_path: Path) -> None:
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    _package, enforcement = _omitted_invalidation_enforcement(tmp_path, subtree)

    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
        )
    assert denied.value.diagnostic == "NIR-EC014"
    assert denied.value.observed == "none"
    assert denied.value.commit_edge == "Evaluate -> Accept"


def test_freshness_only_direct_boundary_rejects_empty_verifier_outputs(
    tmp_path: Path,
) -> None:
    """The public boundary refuses a verifier that declares no outputs.

    ``SnapshotStore.enter_verifier`` refuses an empty declared-output set and
    generated validation rejects a verifier stage without writes, but the
    freshness-only branch returned before any check, so a direct
    ``ContractEnforcement`` could mark a class verified with no evidence at
    all (spec §2: a verifier must materialize at least one output).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_SOURCE, out_dir, "p5_freshness")
    package = _load_package(out_dir, "p5_freshness")
    enforcement = ContractEnforcement(
        contract=_contract_of(package),
        host_config=None,
        run_id="run-empty-verifier",
        trace=None,
    )

    with pytest.raises(ValueError, match="at least one output"):
        enforcement.enter_verifier("candidate", verifier_id="Evaluate", declared_outputs=())
    with pytest.raises(ValueError, match="at least one output"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=None,
            outputs={},
            declared_outputs=(),
        )
    # The class was never marked verified, so a commit still denies.
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit("candidate", commit_stage="Accept", predecessor="Evaluate", binding=None)
    assert denied.value.diagnostic == "NIR-EC014"


def test_version_bound_complete_verifier_requires_its_own_session(
    tmp_path: Path,
) -> None:
    """A version-bound class cannot be marked verified without evidence.

    ``session=None`` is only meaningful for a freshness-only artifact. A
    direct version-bound caller that omits the store session would otherwise
    move the class to ``verified`` with ``evidence=None``: admission still
    denies later, but the state machine would report a verified class with no
    snapshot behind it. The boundary refuses the mismatched call and leaves
    the class unverified.
    """
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    _package, enforcement = _omitted_invalidation_enforcement(tmp_path, subtree)
    assert enforcement.store is not None

    session = enforcement.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert session is not None
    with pytest.raises(WorkflowValidationError, match="without a snapshot session"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=None,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
    session.close()
    # The class was never marked verified, so admission still denies as
    # unverified rather than trusting a session-less completion.
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
        )
    assert denied.value.diagnostic == "NIR-EC014"
    assert denied.value.observed == "none"


def test_freshness_only_complete_verifier_rejects_a_foreign_session(
    tmp_path: Path,
) -> None:
    """A freshness-only boundary refuses a session that is not its own.

    The reverse mismatch of the session rule: a freshness-only enforcement
    has no store, so a supplied session belongs to another run. Trusting it
    would let an external store's session complete a class in a run that
    never snapshotted the subject.
    """
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    _package, version_bound = _omitted_invalidation_enforcement(tmp_path, subtree)
    session = version_bound.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert session is not None

    out_dir = tmp_path / "gen-freshness"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_SOURCE, out_dir, "p5_freshness")
    freshness = _load_package(out_dir, "p5_freshness")
    enforcement = ContractEnforcement(
        contract=_contract_of(freshness),
        host_config=None,
        run_id="run-foreign-session",
        trace=None,
    )
    assert enforcement.store is None
    # A completion must match a recorded entry; entering here returns no
    # session for a freshness-only artifact but still records the attempt.
    assert (
        enforcement.enter_verifier(
            "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
        )
        is None
    )
    with pytest.raises(WorkflowValidationError, match="has no subject store"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=session,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
    session.close()
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit("candidate", commit_stage="Accept", predecessor="Evaluate", binding=None)
    assert denied.value.diagnostic == "NIR-EC014"


def test_invalidate_rejects_an_unknown_class(tmp_path: Path) -> None:
    """The public boundary refuses an invalidation the contract never declared.

    Silently ignoring an unknown class id would let a direct caller report a
    successful stage that changed less than it named. The generated path only
    passes declared ids, so strictness cannot reject a real run.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    enforcement = ContractEnforcement(
        contract=_contract_of(package),
        host_config=ContractHostConfig(roots={"workspace": tree}),
        run_id="run-unknown-invalidation",
        trace=None,
    )
    with pytest.raises(WorkflowValidationError, match="unknown class 'ghost'"):
        enforcement.invalidate(("ghost",))
    # The declared class is still accepted unchanged.
    enforcement.invalidate(("candidate",))


def _freshness_enforcement(tmp_path: Path, run_id: str) -> ContractEnforcement:
    """Build the boundary for the freshness-only generated fixture."""
    out_dir = tmp_path / f"gen-{run_id}"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_SOURCE, out_dir, "p5_freshness")
    package = _load_package(out_dir, "p5_freshness")
    return ContractEnforcement(
        contract=_contract_of(package),
        host_config=None,
        run_id=run_id,
        trace=None,
    )


def _hand_built_vbs(provider: SubjectProvider) -> ContractSpec:
    """A minimal hand-built version-bound contract around one provider."""
    return ContractSpec(
        ir_sha256="sha256:" + "9" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(provider,),
        stages=(
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding="snapshot_handle",
            ),
        ),
    )


def test_hand_built_file_provider_is_rejected_before_a_run(tmp_path: Path) -> None:
    """The boundary mirrors the Python target's provider allowlist.

    The compiler's ``python_target_support()`` lists only ``source_tree``, and
    the runtime's ``nm1`` validation otherwise runs at capture time — which a
    run that exits before its verifier never reaches. A hand-built ``file``
    provider must therefore be refused at construction (``NIR-EC011``).
    """
    root = tmp_path / "workspace"
    _write_tree(root, TREE_A)
    contract = _hand_built_vbs(
        SubjectProvider(
            provider_id="candidate",
            root_id="workspace",
            include=("**",),
            kind="file",
            path="a.txt",
        )
    )
    with pytest.raises(WorkflowValidationError, match=r"NIR-EC011.*'file'"):
        ContractEnforcement(
            contract=contract,
            host_config=ContractHostConfig(roots={"workspace": root}),
            run_id="run-file-provider",
            trace=None,
        )


def test_hand_built_malformed_source_provider_is_rejected_before_a_run(
    tmp_path: Path,
) -> None:
    """A malformed supported provider fails closed at construction (``NIR-EC009``)."""
    root = tmp_path / "workspace"
    _write_tree(root, TREE_A)
    contract = _hand_built_vbs(
        SubjectProvider(
            provider_id="candidate",
            root_id="workspace",
            include=("**",),
            # ``source_tree`` must not declare a path; capture-time validation
            # would only catch this when a verifier reaches the provider.
            path="a.txt",
        )
    )
    with pytest.raises(Nm1Error) as invalid:
        ContractEnforcement(
            contract=contract,
            host_config=ContractHostConfig(roots={"workspace": root}),
            run_id="run-malformed-provider",
            trace=None,
        )
    assert invalid.value.diagnostic == "NIR-EC009"


def test_hand_built_duplicate_verifier_for_class_is_rejected(tmp_path: Path) -> None:
    """One verifier per class, mirroring the compiler's ``NIR-EC002``.

    The boundary keys verifier entries by class, so an ambiguous pairing would
    make "the declared verifier" undefined.
    """
    root = tmp_path / "workspace"
    _write_tree(root, TREE_A)
    contract = replace(
        _hand_built_vbs(
            SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
        ),
        stages=(
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(stage_id="EvaluateAgain", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding="snapshot_handle",
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="NIR-EC002 duplicate verifier"):
        ContractEnforcement(
            contract=contract,
            host_config=ContractHostConfig(roots={"workspace": root}),
            run_id="run-duplicate-verifier",
            trace=None,
        )


def test_hand_built_duplicate_role_classes_are_rejected(tmp_path: Path) -> None:
    """Duplicate role classes mirror the compiler's ``NIR-EC001``.

    A repeated class in ``invalidates``/``commit_requires`` would otherwise
    collapse in the boundary's class maps (for example ``admit_batch``'s
    per-class dict) and silently drop a declared role.
    """
    root = tmp_path / "workspace"
    _write_tree(root, TREE_A)
    base = _hand_built_vbs(
        SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    )
    duplicate_commit = replace(
        base,
        stages=(
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate", "candidate"),
                commit_binding="snapshot_handle",
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match=r"NIR-EC001.*duplicate commit class"):
        ContractEnforcement(
            contract=duplicate_commit,
            host_config=ContractHostConfig(roots={"workspace": root}),
            run_id="run-duplicate-commit",
            trace=None,
        )

    duplicate_invalidates = replace(
        base,
        stages=(
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(stage_id="Apply", invalidates=("candidate", "candidate")),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding="snapshot_handle",
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match=r"NIR-EC001.*duplicate invalidated class"):
        ContractEnforcement(
            contract=duplicate_invalidates,
            host_config=ContractHostConfig(roots={"workspace": root}),
            run_id="run-duplicate-invalidates",
            trace=None,
        )


def test_complete_verifier_requires_a_preceding_entry(tmp_path: Path) -> None:
    """A verified class cannot be fabricated without entering its verifier."""
    enforcement = _freshness_enforcement(tmp_path, "run-no-entry")
    with pytest.raises(WorkflowValidationError, match="no active verifier entry"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=None,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit("candidate", commit_stage="Accept", predecessor="Evaluate", binding=None)
    assert denied.value.diagnostic == "NIR-EC014"
    assert denied.value.observed == "none"


def test_complete_verifier_requires_the_declared_pairing(tmp_path: Path) -> None:
    """The declared verifier/class pairing is enforced on entry and completion."""
    enforcement = _freshness_enforcement(tmp_path, "run-pairing")
    with pytest.raises(WorkflowValidationError, match="not the declared verifier"):
        enforcement.enter_verifier(
            "candidate", verifier_id="NotAVerifier", declared_outputs=("passed",)
        )
    assert (
        enforcement.enter_verifier(
            "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
        )
        is None
    )
    with pytest.raises(WorkflowValidationError, match="does not match the active entry"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="NotAVerifier",
            session=None,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
    # A mismatched call does not consume the entry, so the declared verifier
    # can still complete it.
    enforcement.complete_verifier(
        "candidate",
        verifier_id="Evaluate",
        session=None,
        outputs={"passed": True},
        declared_outputs=("passed",),
    )
    admission = enforcement.admit(
        "candidate", commit_stage="Accept", predecessor="Evaluate", binding=None
    )
    assert admission.class_id == "candidate"


def test_complete_verifier_consumes_its_entry(tmp_path: Path) -> None:
    """One entry completes at most once; re-verification needs a new entry."""
    enforcement = _freshness_enforcement(tmp_path, "run-consumed")
    assert (
        enforcement.enter_verifier(
            "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
        )
        is None
    )
    enforcement.complete_verifier(
        "candidate",
        verifier_id="Evaluate",
        session=None,
        outputs={"passed": True},
        declared_outputs=("passed",),
    )
    with pytest.raises(WorkflowValidationError, match="no active verifier entry"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=None,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
    # A fresh entry is allowed after completion (the re-verification path).
    assert (
        enforcement.enter_verifier(
            "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
        )
        is None
    )
    enforcement.complete_verifier(
        "candidate",
        verifier_id="Evaluate",
        session=None,
        outputs={"passed": True},
        declared_outputs=("passed",),
    )


def test_failed_completion_releases_the_entry_for_retry(tmp_path: Path) -> None:
    """A failed verifier completion must not block a fresh entry.

    The generated run terminates on failure, but a direct boundary caller
    that completed with a missing declared output would otherwise be stuck:
    ``enter_verifier`` refuses a concurrent entry, and the failed completion
    used to leave its entry in place. The failed run releases the entry (and
    its sandbox) so the class can be verified again.
    """
    enforcement = _freshness_enforcement(tmp_path, "run-retry")
    enforcement.enter_verifier("candidate", verifier_id="Evaluate", declared_outputs=("passed",))
    with pytest.raises(StageOutputValidationError, match="did not materialize"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=None,
            outputs={},
            declared_outputs=("passed",),
        )
    # The entry is gone: a fresh verifier entry is accepted and can complete.
    enforcement.enter_verifier("candidate", verifier_id="Evaluate", declared_outputs=("passed",))
    enforcement.complete_verifier(
        "candidate",
        verifier_id="Evaluate",
        session=None,
        outputs={"passed": True},
        declared_outputs=("passed",),
    )
    admission = enforcement.admit(
        "candidate", commit_stage="Accept", predecessor="Evaluate", binding=None
    )
    assert admission.class_id == "candidate"


def test_failed_version_bound_completion_releases_the_entry(tmp_path: Path) -> None:
    """The version-bound completion failure releases the entry and its session.

    A missing declared output is a failed verifier run; the active entry and
    the snapshot it created must not survive it, or the class could never be
    verified again by a direct caller.
    """
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    _package, enforcement = _omitted_invalidation_enforcement(tmp_path, subtree)

    session = enforcement.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert session is not None
    with pytest.raises(StageOutputValidationError, match="did not materialize"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=session,
            outputs={},
            declared_outputs=("passed",),
        )

    # A fresh entry creates a new snapshot and can complete normally.
    session_again = enforcement.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert session_again is not None
    enforcement.complete_verifier(
        "candidate",
        verifier_id="Evaluate",
        session=session_again,
        outputs={"passed": True},
        declared_outputs=("passed",),
    )
    admission = enforcement.admit(
        "candidate",
        commit_stage="Accept",
        predecessor="Evaluate",
        binding="snapshot_handle",
    )
    assert admission.class_id == "candidate"
    assert admission.subject_version is not None


def test_enter_verifier_refuses_a_concurrent_entry_for_the_same_class(
    tmp_path: Path,
) -> None:
    """A class cannot have two active entries, and a mismatch keeps the entry."""
    enforcement = _freshness_enforcement(tmp_path, "run-concurrent")
    assert (
        enforcement.enter_verifier(
            "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
        )
        is None
    )
    with pytest.raises(WorkflowValidationError, match="already has an active verifier entry"):
        enforcement.enter_verifier(
            "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
        )
    with pytest.raises(WorkflowValidationError, match="declared outputs"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=None,
            outputs={"other": True},
            declared_outputs=("other",),
        )
    # The mismatched call did not consume the entry.
    enforcement.complete_verifier(
        "candidate",
        verifier_id="Evaluate",
        session=None,
        outputs={"passed": True},
        declared_outputs=("passed",),
    )


def test_version_bound_completion_requires_its_own_session(tmp_path: Path) -> None:
    """A session from another enforcement instance is not this entry's session."""
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    package, enforcement = _omitted_invalidation_enforcement(tmp_path, subtree)
    other = ContractEnforcement(
        contract=_contract_of(package),
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        run_id="run-other-session",
        trace=None,
    )
    foreign_session = other.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert foreign_session is not None
    session = enforcement.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert session is not None
    with pytest.raises(WorkflowValidationError, match="does not belong"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=foreign_session,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
    session.close()
    foreign_session.close()


def test_freshness_only_enforcement_rejects_a_foreign_trace_sink(tmp_path: Path) -> None:
    """The boundary checks trace identity even without a store or mediator.

    A version-bound contract is indirectly protected because
    ``SnapshotStore`` (and an effect contract's ``EffectMediator``) refuses a
    foreign sink at construction, but a freshness-only contract builds
    neither, so its admitted decisions would land in a ledger attributed to
    another run or contract IR while that ledger's own integrity check still
    passed.
    """
    enforcement = _freshness_enforcement(tmp_path, "run-local")
    foreign = ContractTrace(run_id="run-foreign", ir_sha256="sha256:" + "f" * 64)
    with pytest.raises(ContractTraceError, match="does not match"):
        ContractEnforcement(
            contract=enforcement.contract,
            host_config=None,
            run_id="run-local",
            trace=foreign,
        )
    # The same identity is accepted.
    local = ContractTrace(run_id="run-local", ir_sha256=enforcement.contract.ir_sha256)
    ContractEnforcement(
        contract=enforcement.contract,
        host_config=None,
        run_id="run-local",
        trace=local,
    )


def test_public_enforcement_rejects_a_malformed_ir_digest() -> None:
    """The boundary validates the artifact digest even with no store or sink.

    ``SnapshotStore``/``EffectMediator`` check the digest for version-bound
    contracts, but a freshness-only contract with no trace sink builds
    neither, so an admitted ``CommitResult`` could otherwise carry an
    arbitrary ``ir_sha256`` (mirrors ``WorkflowRuntime``'s check).
    """
    contract = ContractSpec(
        ir_sha256="not-a-digest",
        required_features=("obligation_freshness/v1",),
        stages=(
            ContractStageSpec(stage_id="Evaluate", verifier_for="candidate", verdict="passed"),
            ContractStageSpec(
                stage_id="Accept",
                commit_requires=("candidate",),
                commit_binding=None,
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="ir_sha256 must be"):
        ContractEnforcement(contract=contract, host_config=None, run_id="run-bad-ir", trace=None)


def test_invalidation_cancels_an_active_freshness_verifier_entry(
    tmp_path: Path,
) -> None:
    """Invalidation makes an open verifier entry uncompletable.

    Without cancellation, ``enter_verifier -> invalidate -> complete_verifier``
    would move the class from ``dirty`` back to ``verified`` using an entry
    opened before the invalidation.
    """
    enforcement = _freshness_enforcement(tmp_path, "run-cancel")
    assert (
        enforcement.enter_verifier(
            "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
        )
        is None
    )
    enforcement.invalidate(("candidate",))
    with pytest.raises(WorkflowValidationError, match="no active verifier entry"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=None,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit("candidate", commit_stage="Accept", predecessor="Evaluate", binding=None)
    assert denied.value.diagnostic == "NIR-EC014"
    assert denied.value.observed == "dirty"


def test_invalidation_closes_an_active_version_bound_verifier_session(
    tmp_path: Path,
) -> None:
    """Cancelling an active entry also discards its verifier materialization."""
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    _package, enforcement = _omitted_invalidation_enforcement(tmp_path, subtree)
    session = enforcement.enter_verifier(
        "candidate", verifier_id="Evaluate", declared_outputs=("passed",)
    )
    assert session is not None
    sandbox = session.sandbox
    assert sandbox.exists()
    enforcement.invalidate(("candidate",))
    assert not sandbox.exists()
    with pytest.raises(WorkflowValidationError, match="no active verifier entry"):
        enforcement.complete_verifier(
            "candidate",
            verifier_id="Evaluate",
            session=session,
            outputs={"passed": True},
            declared_outputs=("passed",),
        )
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
        )
    assert denied.value.diagnostic == "NIR-EC014"
    assert denied.value.observed == "dirty"


def test_closed_enforcement_refuses_invalidation(tmp_path: Path) -> None:
    """A closed run-scoped boundary refuses invalidation like admission.

    ``close`` ends the run; accepting an invalidation afterwards would mutate
    state (and a store) the run no longer owns, so the lifecycle guard applies
    to every run-scoped operation, not only admission.
    """
    enforcement = _freshness_enforcement(tmp_path, "run-closed")
    enforcement.close()
    with pytest.raises(WorkflowValidationError, match="closed"):
        enforcement.invalidate(("candidate",))

    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    _package, version_bound = _omitted_invalidation_enforcement(tmp_path, subtree)
    store = version_bound.store
    assert store is not None
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.invalidate_evidence("candidate")


# ---------------------------------------------------------------------------
# 7. Confirmation A cannot dispatch effect B (generated contract mediation)
# ---------------------------------------------------------------------------


def test_generated_contract_denies_confirmation_a_dispatching_effect_b(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p5_effect")
    package = _load_package(out_dir, "p5_effect")

    run_dir = tmp_path / "run"
    subtree = run_dir / "candidate"
    _write_tree(subtree, TREE_A)
    write_calls: list[dict[str, Any]] = []
    messages: list[str] = []
    call_args: dict[str, Any] = {"path": subtree / "src" / "a.py", "content": "a\n"}

    async def confirm_fn(*, message: str, ctx: ToolContext) -> bool:
        messages.append(message)
        # The concrete argument is replaced after the descriptor was shown:
        # the W1 A/B substitution, now under the generated binding.
        call_args["path"] = subtree / "src" / "b.py"
        return True

    class _EffectExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            await ctx.call_tool("fs.write", call_args, tool_name="write_file")
            return {}

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry(
            [
                _write_tool(write_calls),
                _confirm_tool(confirm_fn),
                _shell_tool(_passing_shell),
            ]
        ),
        stage_executor=_EffectExecutor(),
        contract=_contract_of(package),
        host_config=ContractHostConfig(
            roots={"workspace": subtree},
            effect_workspace_root=run_dir,
        ),
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}))

    error = denied.value
    assert error.diagnostic == "NIR-EC015"
    assert error.policy_id == POLICY_ID
    # The terminal ABI is consistent for denials the runtime reaches before
    # commit admission: the effect denial carries its own denied record too.
    effect_result = cast("Any", error.commit_result)
    assert effect_result is not None
    assert effect_result.status == "denied"
    assert effect_result.diagnostic == "NIR-EC015"
    # The confirmation described the whole-file operation for candidate A ...
    assert messages
    assert "Confirm effect" in messages[0]
    assert "fs.write/exact_descriptor" in messages[0]
    assert "candidate/src/a.py" in messages[0]
    # ... and the substituted dispatch never reached the handler.
    assert write_calls == []


# ---------------------------------------------------------------------------
# 8. Legacy generated packages are unchanged
# ---------------------------------------------------------------------------


def test_legacy_generated_package_needs_no_contract_configuration(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LEGACY_SOURCE, out_dir, "legacy_mini")
    package = _load_package(out_dir, "legacy_mini")

    agent = package.Agent(
        model=_ContentModel({"Done": '{"summary": "ok"}'}),
        tools=ToolRegistry([]),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.output.summary == "ok"
    assert result.commit_result is None


def test_legacy_package_does_not_require_the_workflow_resource(tmp_path: Path) -> None:
    """A legacy artifact has no contract features, so no resource is verified.

    Removing ``workflow.json`` must not break construction for a package that
    never claimed a contract; the resource check is scoped to contract-bearing
    artifacts.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LEGACY_SOURCE, out_dir, "legacy_mini")
    workflow_path = out_dir / "legacy_mini" / "workflow.json"
    workflow_path.unlink()
    package = _load_package(out_dir, "legacy_mini")

    agent = package.Agent(
        model=_ContentModel({"Done": '{"summary": "ok"}'}),
        tools=ToolRegistry([]),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))
    assert result.commit_result is None


def test_workflow_inputs_reject_opaque_snapshot_handles(tmp_path: Path) -> None:
    """A snapshot handle cannot enter workflow inputs, run or stream.

    Python annotations do not stop ``AgentInput(task=SnapshotHandle())``, so
    the runtime rejects a handle anywhere in the input value tree before any
    trace record or stage runs (spec §8.3.1 step 2). ``stream()`` delegates to
    ``run()``, so both entry points fail closed.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LEGACY_SOURCE, out_dir, "legacy_mini")
    package = _load_package(out_dir, "legacy_mini")
    agent = package.Agent(model=_ContentModel(), tools=ToolRegistry([]))

    handle = SnapshotHandle()
    with pytest.raises(WorkflowValidationError, match="OpaqueSnapshotHandle"):
        asyncio.run(agent.run(package.AgentInput(task=handle)))

    async def _drain() -> None:
        async for _event in agent.stream(package.AgentInput(task=handle)):
            pass

    with pytest.raises(WorkflowValidationError, match="OpaqueSnapshotHandle"):
        asyncio.run(_drain())

    # A handle nested in a mapping or sequence is refused too.
    nested = {"level": [{"deep": SnapshotHandle()}]}
    with pytest.raises(WorkflowValidationError, match=r"task\.level\[0\]\.deep"):
        asyncio.run(agent.run(package.AgentInput(task=nested)))

    # A handle cannot hide as a mapping key, and non-string keys are refused
    # because the input tree is JSON-shaped.
    with pytest.raises(WorkflowValidationError, match="non-string mapping key"):
        asyncio.run(agent.run(package.AgentInput(task={SnapshotHandle(): "value"})))

    # A cyclic container is a controlled validation error, not a RecursionError.
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(WorkflowValidationError, match="cyclic"):
        asyncio.run(agent.run(package.AgentInput(task=cyclic)))

    # A runtime capability object carrying the same handle is refused as a
    # non-JSON-shaped input instead of being walked as an opaque leaf.
    wrapped = AdmittedSubject(
        class_id="candidate",
        subject_version="sha256:" + "a" * 64,
        snapshot_handle=handle,
    )
    with pytest.raises(WorkflowValidationError, match="non-JSON-shaped"):
        asyncio.run(agent.run(package.AgentInput(task=wrapped)))

    # A custom ``os.PathLike`` is not an ordinary ``pathlib`` value: it passes
    # ``isinstance(..., os.PathLike)`` while carrying arbitrary state (here the
    # handle), and it can also be supplied for a non-path input.
    class _HandlePath(os.PathLike[str]):
        def __init__(self) -> None:
            self.handle = handle

        def __fspath__(self) -> str:
            return "src/a.py"

    with pytest.raises(WorkflowValidationError, match="non-JSON-shaped"):
        asyncio.run(agent.run(package.AgentInput(task=_HandlePath())))


def test_workflow_inputs_reject_sets_and_frozensets(tmp_path: Path) -> None:
    """Sets are not JSON-shaped workflow inputs and are refused up front.

    The input boundary promises JSON-shaped values (plus ordinary ``pathlib``
    paths) and rebuilds every accepted container, but a set is unordered and
    has no RFC 8785 canonical form. Accepting one let it reach stage context,
    where the shared canonicalizer could not serialize it. A bare set, a
    ``frozenset``, a nested set, and a set subclass (which can carry
    attributes) are all controlled ``WorkflowValidationError``s before any
    stage runs.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LEGACY_SOURCE, out_dir, "legacy_mini")
    package = _load_package(out_dir, "legacy_mini")
    agent = package.Agent(model=_ContentModel(), tools=ToolRegistry([]))

    with pytest.raises(WorkflowValidationError, match="unordered set"):
        asyncio.run(agent.run(package.AgentInput(task={1, 2})))

    with pytest.raises(WorkflowValidationError, match="unordered set"):
        asyncio.run(agent.run(package.AgentInput(task=frozenset({"a"}))))

    # Nested inside an otherwise valid input tree, including as a mapping
    # value, the same refusal applies with the offending path named.
    with pytest.raises(WorkflowValidationError, match=r"task\.tags.*unordered set"):
        asyncio.run(agent.run(package.AgentInput(task={"tags": {"a", "b"}})))

    class SneakySet(set[str]):  # deliberately carries an attribute
        pass

    sneaky = SneakySet({"a"})
    sneaky.handle = SnapshotHandle()  # type: ignore[attr-defined]
    with pytest.raises(WorkflowValidationError, match="unordered set"):
        asyncio.run(agent.run(package.AgentInput(task=sneaky)))


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (float("nan"), "non-finite number"),
        (float("inf"), "non-finite number"),
        (float("-inf"), "non-finite number"),
        ("bad\ud800str", "lone surrogate"),
        ({"level": [float("nan")]}, r"task\.level\[0\].*non-finite"),
        ({"bad\ud800key": 1}, "mapping key.*lone surrogate"),
    ],
)
def test_workflow_inputs_reject_non_json_scalars(tmp_path: Path, value: Any, match: str) -> None:
    """NaN/Infinity and lone surrogates are refused at the input boundary.

    The boundary promises JSON-shaped inputs, and the shared RFC 8785
    canonicalizer rejects non-finite numbers and invalid Unicode, so accepting
    them would hand stage context or a trace serialization a value it cannot
    canonicalize. Values and mapping keys are checked at every depth, and the
    error names the offending path.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(LEGACY_SOURCE, out_dir, "legacy_mini")
    package = _load_package(out_dir, "legacy_mini")
    agent = package.Agent(model=_ContentModel(), tools=ToolRegistry([]))

    with pytest.raises(WorkflowValidationError, match=match):
        asyncio.run(agent.run(package.AgentInput(task=value)))


def test_workflow_input_subclasses_are_rebuilt_as_plain_values(tmp_path: Path) -> None:
    """A subclass wrapper cannot smuggle state into stage context.

    ``str``/``int``/``float``/container subclasses used to pass the input
    check as plain values and reach the stage handler with their attributes
    intact (a reproduced ``str`` subclass carried a ``SnapshotHandle``). The
    boundary now rebuilds every accepted value through its plain base type, so
    the wrapper is gone before the handler runs.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(STR_INPUT_SOURCE, out_dir, "p5_str_input")
    package = _load_package(out_dir, "p5_str_input")

    handle = SnapshotHandle()

    class SneakyStr(str):  # noqa: SLOT000 - deliberately carries an attribute
        def __str__(self) -> str:
            # A wrapper that tries to survive normalization; the boundary
            # calls the base descriptor, so it still loses the attribute.
            return self

    sneaky = SneakyStr("hello")
    sneaky.handle = handle  # type: ignore[attr-defined]

    seen: list[object] = []

    async def shell(*, command: str, ctx: ToolContext) -> dict[str, object]:
        seen.append(command)
        return {"passed": True}

    agent = package.Agent(model=_ContentModel(), tools=ToolRegistry([_shell_tool(shell)]))
    asyncio.run(agent.run(package.AgentInput(task=sneaky)))

    assert len(seen) == 1
    received = seen[0]
    assert type(received) is str
    assert received == "hello"
    assert not hasattr(received, "handle")


def test_workflow_input_containers_are_rebuilt_as_plain_values(tmp_path: Path) -> None:
    """Container subclasses are rebuilt, including their nested values.

    A ``dict``/``list`` subclass can carry attributes just like a scalar
    wrapper, so the input boundary rebuilds every container as a plain value
    and the same rebuild applies to a ``json`` stage output before a later
    stage or the trace can see it.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(JSON_INPUT_SOURCE, out_dir, "p5_json_input")
    package = _load_package(out_dir, "p5_json_input")

    handle = SnapshotHandle()

    class SneakyStr(str):  # noqa: SLOT000 - deliberately carries an attribute
        pass

    class SneakyDict(dict[str, Any]):
        pass

    class SneakyList(list[Any]):
        pass

    class SneakyInt(int):
        pass

    inner = SneakyStr("inner")
    inner.handle = handle  # type: ignore[attr-defined]
    items = SneakyList([inner])
    items.handle = handle  # type: ignore[attr-defined]
    count = SneakyInt(3)
    count.handle = handle  # type: ignore[attr-defined]
    payload = SneakyDict({"items": items, "n": count})
    payload.handle = handle  # type: ignore[attr-defined]

    seen: list[object] = []

    async def js(
        *,
        code: str,
        input: Any,  # noqa: A002 - capability arg name
        ctx: ToolContext,
    ) -> dict[str, Any]:
        seen.append(input)
        return {"result": input}

    tool = Tool(
        name="js",
        capability="browser.js.run",
        description="js",
        input_schema={"code": str, "input": Any},  # type: ignore[arg-type]
        handler=js,
        output_schema={"result": Any},  # type: ignore[arg-type]
    )
    agent = package.Agent(model=_ContentModel(), tools=ToolRegistry([tool]))
    result = asyncio.run(agent.run(package.AgentInput(payload=payload)))

    received = seen[0]
    assert isinstance(received, dict)
    assert not isinstance(received, SneakyDict)
    received_dict = cast("dict[str, Any]", received)
    assert not hasattr(received_dict, "handle")
    nested = received_dict.get("items")
    assert isinstance(nested, list)
    assert not isinstance(nested, SneakyList)
    nested_list = cast("list[Any]", nested)
    inner_value = nested_list[0]
    assert isinstance(inner_value, str)
    assert not isinstance(inner_value, SneakyStr)
    assert not hasattr(inner_value, "handle")
    count = received_dict.get("n")
    assert isinstance(count, int)
    assert not isinstance(count, SneakyInt)
    assert not hasattr(count, "handle")

    output = result.output.result
    assert isinstance(output, dict)
    output_dict = cast("dict[str, Any]", output)
    assert not hasattr(output_dict, "handle")
    output_items = output_dict.get("items")
    assert isinstance(output_items, list)
    output_list = cast("list[Any]", output_items)
    output_inner = output_list[0]
    assert isinstance(output_inner, str)
    assert not isinstance(output_inner, SneakyStr)
    assert not hasattr(output_inner, "handle")


def test_stage_output_subclasses_are_rebuilt_as_plain_values(tmp_path: Path) -> None:
    """A ``Path`` subclass output loses its wrapper before the next stage.

    Output validation used to accept any ``Path`` subclass, so a subclass
    carrying a ``SnapshotHandle`` could reach a later stage's readable context
    through ``Produce.out_path``. The output boundary now rebuilds it as a
    plain concrete path.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PATH_SUBCLASS_OUTPUT_SOURCE, out_dir, "p5_path_output")
    package = _load_package(out_dir, "p5_path_output")

    handle = SnapshotHandle()

    class SneakyPath(type(Path())):
        pass

    sneaky = SneakyPath("src/a.py")
    sneaky.handle = handle  # type: ignore[attr-defined]

    seen: list[object] = []

    async def produce(*, path: Path, ctx: ToolContext) -> dict[str, object]:
        return {"out_path": sneaky}

    async def consume(*, path: Path, ctx: ToolContext) -> dict[str, object]:
        seen.append(path)
        return {"content": "read\n"}

    tools = ToolRegistry(
        [
            Tool(
                name="produce",
                capability="fs.read",
                description="produce",
                input_schema={"path": Path},
                handler=produce,
                output_schema={"out_path": Path},
            ),
            Tool(
                name="consume",
                capability="fs.read",
                description="consume",
                input_schema={"path": Path},
                handler=consume,
                output_schema={"content": str},
            ),
        ]
    )
    agent = package.Agent(model=_ContentModel(), tools=tools)
    asyncio.run(agent.run(package.AgentInput(target=Path("in.txt"))))

    assert len(seen) == 1
    received = seen[0]
    assert isinstance(received, Path)
    assert type(received) is not SneakyPath
    assert not hasattr(received, "handle")


def test_terminal_output_is_the_normalized_value(tmp_path: Path) -> None:
    """The exit-stage result carries the rebuilt value, not the raw object.

    ``WorkflowResult.output`` (and therefore ``AgentResult.output`` and the
    ``run_completed`` event) used to be built from the raw stage output, so a
    ``str`` subclass carrying a ``SnapshotHandle`` survived to the terminal
    result even though ``stage_outputs`` held the plain rebuild.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(TERMINAL_OUTPUT_SOURCE, out_dir, "p5_terminal_output")
    package = _load_package(out_dir, "p5_terminal_output")

    handle = SnapshotHandle()

    class SneakyStr(str):  # noqa: SLOT000 - deliberately carries an attribute
        pass

    sneaky = SneakyStr("done")
    sneaky.handle = handle  # type: ignore[attr-defined]

    async def shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        return {"content": sneaky}

    tool = Tool(
        name="shell",
        capability="os.shell",
        description="shell",
        input_schema={"command": str},
        handler=shell,
        output_schema={"content": str},
    )
    agent = package.Agent(model=_ContentModel(), tools=ToolRegistry([tool]))

    result = asyncio.run(agent.run(package.AgentInput(task="go")))
    assert result.output.content == "done"
    assert type(result.output.content) is str
    assert not hasattr(result.output.content, "handle")

    events = asyncio.run(_drain_stream(agent, package.AgentInput(task="go")))
    finished = [e for e in events if e.kind == "run_completed"]
    assert len(finished) == 1
    assert finished[0].result.output.content == "done"
    assert not hasattr(finished[0].result.output.content, "handle")


class _StatefulList(list[Any]):
    """A list that yields different values on successive iterations."""

    def __init__(self, first: list[Any], later: list[Any]) -> None:
        super().__init__(first)
        self.calls = 0
        self._later = later

    def __iter__(self) -> Iterator[Any]:
        self.calls += 1
        if self.calls > 1:
            return iter(self._later)
        return super().__iter__()


def test_stateful_container_output_is_captured_once(tmp_path: Path) -> None:
    """A container that changes between iterations cannot leak a handle.

    The old flow checked the raw container in one iteration and rebuilt it in
    another, so a ``list`` subclass could yield safe strings to checking and a
    ``SnapshotHandle`` to the rebuild; ``_normalize_json_value`` then returned
    the unrecognized handle unchanged and ``stage_completed.output`` carried
    it. The output boundary now checks and rebuilds one capture, and rejects
    any unrecognized leaf.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(STATEFUL_OUTPUT_SOURCE, out_dir, "p5_stateful_output")
    package = _load_package(out_dir, "p5_stateful_output")

    handle = SnapshotHandle()
    outputs: dict[str, Any] = {}

    class _StatefulExecutor:
        def __init__(self) -> None:
            self.stages_seen: list[str] = []

        async def execute(self, ctx: Any) -> dict[str, Any]:
            self.stages_seen.append(ctx.stage.id)
            return {"result": outputs["value"]}

    executor = _StatefulExecutor()
    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([]),
        stage_executor=executor,
    )

    async def _run() -> list[Any]:
        return [event async for event in runtime.stream({"task": "go"})]

    # The captured iteration is safe: the handle a later iteration would yield
    # never reaches the stage output, the event, or the terminal result.
    stateful = _StatefulList(["safe"], [handle])
    outputs["value"] = stateful
    events = asyncio.run(_run())
    assert stateful.calls == 1
    assert executor.stages_seen == ["Run"]
    completed = [e for e in events if e.kind == "stage_completed"]
    assert completed
    stage_output = completed[0].output["result"]
    assert stage_output == ["safe"]
    assert not any(hasattr(item, "handle") for item in stage_output)
    finished = [e for e in events if e.kind == "run_completed"]
    assert finished[0].result.output["result"] == ["safe"]

    # A handle in the captured iteration is rejected instead of returned.
    outputs["value"] = _StatefulList([handle], ["safe"])
    with pytest.raises(StageOutputValidationError, match="JSON-safe"):
        asyncio.run(_run())


def test_path_typed_custom_pathlike_is_canonicalized_before_stage_context(
    tmp_path: Path,
) -> None:
    """A path-typed custom ``os.PathLike`` loses its wrapper (and any handle).

    ``_coerce_path_inputs`` rebuilds path-typed inputs as plain ``Path``
    values, so a wrapper carrying a snapshot handle never reaches the stage
    even though the input passes the ``os.PathLike`` protocol.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PATH_INPUT_SOURCE, out_dir, "p5_path_input")
    package = _load_package(out_dir, "p5_path_input")

    handle = SnapshotHandle()
    seen: list[object] = []

    class _HandlePath(os.PathLike[str]):
        def __init__(self) -> None:
            self.handle = handle

        def __fspath__(self) -> str:
            return "src/a.py"

    async def read_fn(*, path: Path, ctx: ToolContext) -> dict[str, Any]:
        seen.append(path)
        return {"content": "read\n"}

    read_tool = Tool(
        name="read",
        capability="fs.read",
        description="read",
        input_schema={"path": Path},
        handler=read_fn,
        output_schema={"content": str},
    )
    agent = package.Agent(model=_ContentModel(), tools=ToolRegistry([read_tool]))
    asyncio.run(agent.run(package.AgentInput(target=_HandlePath())))

    assert len(seen) == 1
    received = seen[0]
    assert isinstance(received, Path)
    assert not isinstance(received, _HandlePath)
    assert not hasattr(received, "handle")

    # A ``Path`` subclass can return a ``str`` subclass from ``__fspath__``.
    # Without forcing the result through the base descriptor, the wrapper (and
    # the handle it carries) would be stored in the plain path's raw parts.
    class _HandleStr(str):  # noqa: SLOT000 - deliberately carries an attribute
        pass

    class _HandleFspathPath(type(Path())):
        def __fspath__(self) -> str:
            wrapped = _HandleStr("src/a.py")
            wrapped.handle = handle  # type: ignore[attr-defined]
            return wrapped

    asyncio.run(agent.run(package.AgentInput(target=_HandleFspathPath())))
    assert len(seen) == 2
    rebuilt = seen[1]
    assert isinstance(rebuilt, Path)
    assert not hasattr(rebuilt, "handle")
    raw_part = rebuilt._raw_paths[0]  # type: ignore[attr-defined]  # noqa: SLF001
    assert type(raw_part) is str
    assert not hasattr(raw_part, "handle")


def test_freshness_only_artifact_tracks_invalidation_and_verification(
    tmp_path: Path,
) -> None:
    """The freshness-only feature is enforced at runtime, not silently dropped.

    Without a subject provider there is no snapshot or version, but the
    runtime still mirrors the declared lattice: invalidation clears the class
    and a completed verifier marks it verified for the logical commit, so the
    Python target can admit ``obligation_freshness/v1`` without a downgrade.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_SOURCE, out_dir, "p5_freshness")
    package = _load_package(out_dir, "p5_freshness")
    contract = _contract_of(package)
    assert contract.required_features == ("obligation_freshness/v1", "obligation_verdicts/v1")
    assert contract.subject_providers == ()

    stages: list[str] = []

    class _RecordingExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            stages.append(ctx.stage.id)
            return {}

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        stage_executor=_RecordingExecutor(),
        contract=contract,
    )
    result = asyncio.run(runtime.run({"task": "t"}))

    assert stages == ["Apply", "Accept"]
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    outcome = result.commit_result.classes["candidate"]
    assert outcome.subject_version is None
    assert outcome.verifier == "Evaluate"


@pytest.mark.parametrize(
    ("verifier_output", "expect_error"),
    [
        ({"passed": True}, True),
        ({"passed": True, "note": "checked"}, False),
    ],
)
def test_freshness_verifier_must_materialize_every_declared_output(
    tmp_path: Path, verifier_output: dict[str, Any], *, expect_error: bool
) -> None:
    """A freshness-only verifier omitting a declared optional output is not evidence.

    The freshness-only path has no store session, but the completion ABI is
    the same: every declared output, optional ones included, must be
    materialized before the class is marked verified (spec §8.2).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_OPTIONAL_SOURCE, out_dir, "p5_freshness")
    package = _load_package(out_dir, "p5_freshness")
    stages: list[str] = []

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        return dict(verifier_output)

    class _RecordingExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            stages.append(ctx.stage.id)
            return {}

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        stage_executor=_RecordingExecutor(),
        contract=_contract_of(package),
    )
    if expect_error:
        with pytest.raises(StageOutputValidationError, match="note"):
            asyncio.run(runtime.run({"task": "t"}))
        # The verifier ran, but no commit body did: the class was never
        # marked verified, so the logical commit never ran.
        assert stages == ["Apply"]
    else:
        result = asyncio.run(runtime.run({"task": "t"}))
        assert result.commit_result is not None
        assert result.commit_result.status == "admitted"
        assert stages == ["Apply", "Accept"]


def test_path_typed_verifier_output_becomes_canonical_evidence(tmp_path: Path) -> None:
    """A ``path``-typed declared verifier output canonicalizes into evidence.

    Stage outputs of type ``path`` are validated as ``Path``; evidence fields
    are canonical JSON values, so the path's string form is its canonical
    value. A valid generated verifier with a path output must produce evidence
    and admit, not fail output canonicalization.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(PATH_OUTPUT_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        return {"passed": True, "report": "report.txt"}

    ledgers: list[ContractTrace] = []

    def trace_factory(run_id: str) -> ContractTrace:
        ledger = _ledger_of(contract, run_id)
        ledgers.append(ledger)
        return ledger

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": tree}),
        contract_trace_factory=trace_factory,
    )
    result = asyncio.run(runtime.run({"task": "t"}))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    records = [record for record in ledgers[0] if record["kind"] == KIND_VERIFIER_EVIDENCE]
    assert len(records) == 1
    assert "report" in records[0]["result_field_digests"]


# ---------------------------------------------------------------------------
# Stop condition: the generated agent verifies workflow.json before a run
# ---------------------------------------------------------------------------


def test_version_bound_fields_without_the_feature_are_rejected(tmp_path: Path) -> None:
    """Providers, profiles, confirmations, and bindings require the VBS feature.

    A hand-built artifact that declares version-bound fields without
    ``version_bound_subjects/v1`` is malformed; honoring them would silently
    extend the released freshness semantics, so the runtime fails closed.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    valid_package = _load_package(out_dir, "p5_valid")
    effect_dir = tmp_path / "effect_gen"
    effect_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, effect_dir, "p5_effect")
    effect_package = _load_package(effect_dir, "p5_effect")

    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    freshness_only = ("obligation_freshness/v1",)
    provider = _contract_of(valid_package).subject_providers[0]

    cases: list[tuple[ContractSpec, ContractHostConfig]] = [
        (
            ContractSpec(
                ir_sha256="sha256:" + "0" * 64,
                required_features=freshness_only,
                subject_providers=(provider,),
            ),
            ContractHostConfig(roots={"workspace": tree}),
        ),
        (
            replace(
                _contract_of(effect_package),
                required_features=freshness_only,
                subject_providers=(),
                confirmations=(),
                stages=(),
            ),
            ContractHostConfig(roots={}, effect_workspace_root=tree),
        ),
        (
            replace(
                _contract_of(effect_package),
                required_features=freshness_only,
                subject_providers=(),
                effect_profiles=(),
                stages=(),
            ),
            ContractHostConfig(roots={}, effect_workspace_root=tree),
        ),
        (
            replace(
                _contract_of(valid_package),
                required_features=freshness_only,
                subject_providers=(),
            ),
            ContractHostConfig(roots={}),
        ),
    ]
    for contract, config in cases:
        with pytest.raises(WorkflowValidationError, match=r"version_bound_subjects/v1"):
            WorkflowRuntime(
                manifest=_manifest_of(valid_package),
                tools=ToolRegistry([_shell_tool(_passing_shell)]),
                stage_executor=_ScriptedExecutor(),
                contract=contract,
                host_config=config,
            )


# ---------------------------------------------------------------------------
# Stop condition: the generated agent verifies workflow.json before a run
# ---------------------------------------------------------------------------


def _agent_for(package: Any, tree: Path) -> Any:
    """Construct the generated agent with a deterministic passing verifier."""
    return package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=ContractHostConfig(roots={"workspace": tree}),
    )


# ---------------------------------------------------------------------------
# Stop condition: the generated agent verifies workflow.json before a run
# ---------------------------------------------------------------------------


def test_generated_contract_verifies_workflow_json_before_every_run(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)

    # A correct artifact constructs and runs.
    agent = _agent_for(package, tree)
    admitted = asyncio.run(agent.run(package.AgentInput(task="t")))
    assert admitted.commit_result is not None
    assert admitted.commit_result.status == "admitted"

    workflow_path = out_dir / "p5_valid" / "workflow.json"
    original = workflow_path.read_text(encoding="utf-8")
    tampered = json.loads(original)
    tampered["workflow"]["id"] = "Tampered"
    tampered_text = json.dumps(tampered)

    # Construction verifies the resource up front ...
    workflow_path.write_text(tampered_text, encoding="utf-8")
    with pytest.raises(WorkflowValidationError, match="does not match"):
        _agent_for(package, tree)

    # ... and every run re-verifies it, so a resource tampered with after the
    # agent was constructed still denies the run before it starts (P5 stop
    # condition; spec §1.2).
    workflow_path.write_text(original, encoding="utf-8")
    agent = _agent_for(package, tree)
    workflow_path.write_text(tampered_text, encoding="utf-8")
    with pytest.raises(WorkflowValidationError, match="does not match"):
        asyncio.run(agent.run(package.AgentInput(task="t")))
    with pytest.raises(WorkflowValidationError, match="does not match"):
        asyncio.run(_drain_stream(agent, package.AgentInput(task="t")))

    # A missing resource denies too rather than starting unverified.
    workflow_path.unlink()
    with pytest.raises(WorkflowValidationError, match="unavailable"):
        asyncio.run(agent.run(package.AgentInput(task="t")))
    with pytest.raises(WorkflowValidationError, match="unavailable"):
        asyncio.run(_drain_stream(agent, package.AgentInput(task="t")))

    # Restoring the resource restores the verified path.
    workflow_path.write_text(original, encoding="utf-8")
    restored = asyncio.run(agent.run(package.AgentInput(task="t")))
    assert restored.commit_result is not None
    assert restored.commit_result.status == "admitted"


async def _passing_shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
    return {"passed": True}


async def _drain_stream(agent: Any, inputs: Any) -> list[Any]:
    """Drive an agent's async stream to completion, returning its events."""
    return [event async for event in agent.stream(inputs)]


async def _always_confirm(*, message: str, ctx: ToolContext) -> bool:
    return True


# ---------------------------------------------------------------------------
# No silent downgrade: a VBS artifact must carry exact-descriptor bindings
# ---------------------------------------------------------------------------


def test_vbs_contract_without_confirmation_binding_is_rejected(tmp_path: Path) -> None:
    """A version-bound artifact must never fall back to boolean confirmation.

    The generated ``_manifest.py`` always carries the compiler-synthesized
    binding; a hand-built VBS contract whose confirmation metadata is missing
    must be refused before a run starts.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p5_effect")
    package = _load_package(out_dir, "p5_effect")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)

    incomplete = replace(_contract_of(package), confirmations=())
    with pytest.raises(WorkflowValidationError, match="exact_descriptor"):
        WorkflowRuntime(
            manifest=_manifest_of(package),
            tools=ToolRegistry(
                [_write_tool([]), _confirm_tool(_always_confirm), _shell_tool(_passing_shell)]
            ),
            stage_executor=_ScriptedExecutor(),
            contract=incomplete,
            host_config=ContractHostConfig(
                roots={"workspace": subtree},
                effect_workspace_root=tmp_path / "run",
            ),
        )


def test_vbs_contract_with_undeclared_effect_profiles_is_rejected(tmp_path: Path) -> None:
    """A confirmation must name profiles the artifact itself declares.

    Dropping the closed ``effect_profiles`` set (or naming a profile outside
    it) would build no mediator and let ``fs.write`` run after an ordinary
    boolean confirmation, which spec §§8.4-8.5 forbid.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p5_effect")
    package = _load_package(out_dir, "p5_effect")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)
    confirmation = contract.confirmations[0].confirmation
    host_config = ContractHostConfig(
        roots={"workspace": subtree}, effect_workspace_root=tmp_path / "run"
    )

    with pytest.raises(WorkflowValidationError, match="does not declare"):
        WorkflowRuntime(
            manifest=_manifest_of(package),
            tools=ToolRegistry(
                [_write_tool([]), _confirm_tool(_always_confirm), _shell_tool(_passing_shell)]
            ),
            stage_executor=_ScriptedExecutor(),
            contract=replace(contract, effect_profiles=()),
            host_config=host_config,
        )

    undeclared = replace(
        contract,
        confirmations=(
            replace(
                contract.confirmations[0],
                confirmation=replace(confirmation, profile_ids=("fs.write/not-declared",)),
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="does not declare"):
        WorkflowRuntime(
            manifest=_manifest_of(package),
            tools=ToolRegistry(
                [_write_tool([]), _confirm_tool(_always_confirm), _shell_tool(_passing_shell)]
            ),
            stage_executor=_ScriptedExecutor(),
            contract=undeclared,
            host_config=host_config,
        )

    # The admission boundary itself refuses the downgrade for a host that
    # constructs ContractEnforcement without going through WorkflowRuntime.
    with pytest.raises(WorkflowValidationError, match="boolean confirmation"):
        ContractEnforcement(
            contract=replace(contract, effect_profiles=()),
            host_config=host_config,
            run_id="run-no-downgrade",
            trace=None,
        )


def test_public_enforcement_rejects_orphan_providers_and_malformed_confirmations(
    tmp_path: Path,
) -> None:
    """The direct boundary mirrors the compiler's provider/confirmation rules.

    The compiler rejects a subject provider that names no verification class
    (``NIR-EC001``) and requires every confirmation to be ``exact_descriptor``
    with a non-empty, sorted, unique profile-id set (``NIR-EC018``). A host
    constructing ``ContractEnforcement`` directly must not be able to restate
    those gaps.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p5_effect")
    package = _load_package(out_dir, "p5_effect")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)
    host_config = ContractHostConfig(
        roots={"workspace": subtree}, effect_workspace_root=tmp_path / "run"
    )

    orphaned = replace(
        contract,
        stages=tuple(replace(stage, verifier_for=None, verdict=None) for stage in contract.stages),
    )
    with pytest.raises(WorkflowValidationError, match="names no verification class"):
        ContractEnforcement(
            contract=orphaned,
            host_config=host_config,
            run_id="run-orphan-provider",
            trace=None,
        )

    confirmation = contract.confirmations[0].confirmation

    def _with_confirmation(mutated: ConfirmationSpec) -> ContractSpec:
        return replace(
            contract,
            confirmations=(replace(contract.confirmations[0], confirmation=mutated),),
        )

    malformed = (
        (replace(confirmation, binding="boolean"), "must bind 'exact_descriptor'"),
        (replace(confirmation, profile_ids=()), "at least one effect profile"),
        (
            replace(confirmation, profile_ids=tuple(reversed(confirmation.profile_ids))),
            "sorted and unique",
        ),
        (
            replace(
                confirmation,
                profile_ids=(confirmation.profile_ids[0],) * 2,
            ),
            "sorted and unique",
        ),
    )
    for mutated, match in malformed:
        with pytest.raises(WorkflowValidationError, match=match):
            ContractEnforcement(
                contract=_with_confirmation(mutated),
                host_config=host_config,
                run_id="run-malformed-confirmation",
                trace=None,
            )


def test_public_enforcement_rejects_incomplete_or_forged_effect_profiles(
    tmp_path: Path,
) -> None:
    """The direct boundary enforces the catalog's closed profile contract.

    The compiler rejects an artifact whose confirmation omits a catalog
    profile of the confirmation-reached capability, and rejects profiles that
    do not match the frozen catalog definition (spec §8.4, ``NIR-EC018``). A
    host constructing ``ContractEnforcement`` directly must not be able to
    restate either gap: an incomplete set would show a descriptor the compiler
    contract never described, and a forged definition would let the mediator
    resolve a weaker operation under a catalog id.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p5_effect")
    package = _load_package(out_dir, "p5_effect")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)
    host_config = ContractHostConfig(
        roots={"workspace": subtree}, effect_workspace_root=tmp_path / "run"
    )
    confirmation = contract.confirmations[0].confirmation
    whole_file = tuple(
        profile
        for profile in contract.effect_profiles
        if profile.profile_id == "fs.write/exact_descriptor"
    )
    assert len(whole_file) == 1

    partial = replace(
        contract,
        effect_profiles=whole_file,
        confirmations=(
            replace(
                contract.confirmations[0],
                confirmation=replace(confirmation, profile_ids=("fs.write/exact_descriptor",)),
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="catalog profile set"):
        ContractEnforcement(
            contract=partial,
            host_config=host_config,
            run_id="run-partial-profiles",
            trace=None,
        )

    forged_profile = replace(whole_file[0], protected_params=("path",))
    forged = replace(
        contract,
        effect_profiles=tuple(
            forged_profile if profile.profile_id == "fs.write/exact_descriptor" else profile
            for profile in contract.effect_profiles
        ),
        confirmations=(
            replace(
                contract.confirmations[0],
                confirmation=replace(confirmation, profile_ids=("fs.write/exact_descriptor",)),
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="catalog definition"):
        ContractEnforcement(
            contract=forged,
            host_config=host_config,
            run_id="run-forged-profile",
            trace=None,
        )


def test_hand_built_duplicate_effect_profiles_are_rejected(tmp_path: Path) -> None:
    """Duplicate profile ids are ``NIR-EC018``, not a bare mediator ``ValueError``.

    The canonical IR rejects a duplicate profile id (``NIR-EC018``); the
    boundary must report the same diagnostic at construction instead of
    collapsing the pair in a dictionary and failing later in the mediator.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p5_effect")
    package = _load_package(out_dir, "p5_effect")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)
    host_config = ContractHostConfig(
        roots={"workspace": subtree}, effect_workspace_root=tmp_path / "run"
    )
    duplicate = replace(
        contract,
        effect_profiles=(contract.effect_profiles[0], contract.effect_profiles[0]),
    )
    with pytest.raises(WorkflowValidationError, match="NIR-EC018 duplicate effect profile"):
        ContractEnforcement(
            contract=duplicate,
            host_config=host_config,
            run_id="run-duplicate-profiles",
            trace=None,
        )
    # The mediator refuses the same shape directly (no runtime boundary).
    run_root = tmp_path / "run"
    run_root.mkdir()
    with pytest.raises(WorkflowValidationError, match="NIR-EC018 duplicate effect profile"):
        EffectMediator(
            run_id="run-duplicate-mediator",
            ir_sha256=contract.ir_sha256,
            workspace_root=run_root,
            profiles=(contract.effect_profiles[0], contract.effect_profiles[0]),
        )


def test_hand_built_unsorted_effect_profiles_are_rejected(tmp_path: Path) -> None:
    """Canonical IR requires profile-ID ordering; the boundary mirrors it."""
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EFFECT_SOURCE, out_dir, "p5_effect")
    package = _load_package(out_dir, "p5_effect")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)
    assert [profile.profile_id for profile in contract.effect_profiles] == sorted(
        profile.profile_id for profile in contract.effect_profiles
    )
    unsorted = replace(contract, effect_profiles=tuple(reversed(contract.effect_profiles)))
    with pytest.raises(WorkflowValidationError, match="NIR-EC018 effect_profiles must be sorted"):
        ContractEnforcement(
            contract=unsorted,
            host_config=ContractHostConfig(
                roots={"workspace": subtree}, effect_workspace_root=tmp_path / "run"
            ),
            run_id="run-unsorted-profiles",
            trace=None,
        )


def test_vbs_commit_binding_must_be_a_released_binding(tmp_path: Path) -> None:
    """A version-bound commit must name one of the released bindings.

    ``None`` or an unknown binding would otherwise reach snapshot admission
    as if it were a declared binding (spec §8.4, ``NIR-EC010``); a binding on
    a stage without ``commit_requires`` is malformed for the same reason.
    Both released bindings themselves are accepted and pinned by
    ``test_public_contract_enforcement_validates_stage_roles`` and the
    compiler target-support test.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)

    def _with_commit_binding(binding: Any) -> ContractSpec:
        return replace(
            contract,
            stages=tuple(
                replace(stage, commit_binding=binding) if stage.commit_requires else stage
                for stage in contract.stages
            ),
        )

    orphan_binding = replace(
        contract,
        stages=tuple(
            replace(stage, commit_binding="snapshot_handle")
            if stage.verifier_for is not None and not stage.commit_requires
            else stage
            for stage in contract.stages
        ),
    )

    for mutated in (_with_commit_binding(None), _with_commit_binding("boolean"), orphan_binding):
        with pytest.raises(WorkflowValidationError, match="NIR-EC010"):
            WorkflowRuntime(
                manifest=_manifest_of(package),
                tools=ToolRegistry([_shell_tool(_passing_shell)]),
                stage_executor=_ScriptedExecutor(),
                contract=mutated,
                host_config=ContractHostConfig(roots={"workspace": tree}),
            )


def test_contract_stage_roles_without_the_freshness_feature_are_rejected(
    tmp_path: Path,
) -> None:
    """A hand-built contract with obligation roles must declare their feature.

    Enforcement is gated on ``required_features``; a contract that carries
    invalidation/verifier/commit roles but no feature would otherwise run with
    no obligation enforcement at all (a silent downgrade).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    featureless = replace(
        _contract_of(package),
        required_features=(),
        subject_providers=(),
        effect_profiles=(),
        confirmations=(),
    )

    with pytest.raises(WorkflowValidationError, match="obligation_freshness/v1"):
        WorkflowRuntime(
            manifest=_manifest_of(package),
            tools=ToolRegistry([_shell_tool(_passing_shell)]),
            stage_executor=_ScriptedExecutor(),
            contract=featureless,
            host_config=ContractHostConfig(roots={}),
        )


def test_unknown_required_features_are_rejected(tmp_path: Path) -> None:
    """An unrecognized required feature must not run with less enforcement.

    ``required_features`` is the enforcement gate; treating an unknown name as
    enforceable would silently drop the obligations it implies. The public
    enforcement boundary refuses it too.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    contract = _contract_of(package)
    unknown = replace(contract, required_features=("future_contract/v99",))

    with pytest.raises(WorkflowValidationError, match=r"future_contract/v99"):
        WorkflowRuntime(
            manifest=_manifest_of(package),
            tools=ToolRegistry([_shell_tool(_passing_shell)]),
            stage_executor=_ScriptedExecutor(),
            contract=unknown,
            host_config=ContractHostConfig(roots={"workspace": tmp_path}),
        )
    with pytest.raises(WorkflowValidationError, match=r"future_contract/v99"):
        ContractEnforcement(
            contract=unknown,
            host_config=ContractHostConfig(roots={}),
            run_id="run-unknown-feature",
            trace=None,
        )


def test_required_features_mirror_the_frozen_feature_list(tmp_path: Path) -> None:
    """The runtime mirrors the IR validator's feature-list rules.

    ``version_bound_subjects/v1`` requires ``obligation_freshness/v1``, and the
    list must be sorted and unique (``NIR-EC008``); a hand-built manifest
    cannot drop the dependency the compiler enforces, even with no stage roles.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    host_config = ContractHostConfig(roots={"workspace": tree})

    cases: tuple[tuple[tuple[str, ...], str], ...] = (
        (("version_bound_subjects/v1",), "obligation_freshness/v1"),
        (
            ("version_bound_subjects/v1", "obligation_freshness/v1"),
            "sorted and unique",
        ),
        (
            ("obligation_freshness/v1", "obligation_freshness/v1"),
            "sorted and unique",
        ),
    )
    for features, match in cases:
        mutated = replace(contract, required_features=features, stages=())
        with pytest.raises(WorkflowValidationError, match=match):
            WorkflowRuntime(
                manifest=_manifest_of(package),
                tools=ToolRegistry([_shell_tool(_passing_shell)]),
                stage_executor=_ScriptedExecutor(),
                contract=mutated,
                host_config=host_config,
            )
        with pytest.raises(WorkflowValidationError, match=match):
            ContractEnforcement(
                contract=mutated,
                host_config=host_config,
                run_id="run-feature-list",
                trace=None,
            )


def test_public_contract_enforcement_validates_stage_roles(tmp_path: Path) -> None:
    """Direct construction must not accept roles ``WorkflowRuntime`` refuses.

    ``ContractEnforcement`` is the documented public admission boundary, so a
    host cannot restate an enforcement gap by constructing it directly: a
    missing/unknown version-bound commit binding is refused at construction.
    Both released admission bindings are implemented (P9): ``snapshot_handle``
    and the weaker ``live_admission`` equality check. A ``fs.publish_snapshot``
    role is implemented (P6) and is accepted only with the trusted effect
    workspace root publication normalizes its destination under.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    host_config = ContractHostConfig(roots={"workspace": tree})

    def _with_commit_binding(binding: Any) -> ContractSpec:
        return replace(
            contract,
            stages=tuple(
                replace(stage, commit_binding=binding) if stage.commit_requires else stage
                for stage in contract.stages
            ),
        )

    def _with_publication() -> ContractSpec:
        return replace(
            contract,
            stages=tuple(
                replace(
                    stage,
                    publish=PublishSnapshotSpec(
                        path=ExprSpec(kind="literal", type="path", value="dist/candidate"),
                        subject="candidate",
                    ),
                )
                if stage.commit_requires
                else stage
                for stage in contract.stages
            ),
        )

    cases = (
        (_with_commit_binding(None), "NIR-EC010"),
        (_with_commit_binding("boolean"), "NIR-EC010"),
    )
    for mutated, match in cases:
        with pytest.raises(WorkflowValidationError, match=match):
            ContractEnforcement(
                contract=mutated,
                host_config=host_config,
                run_id="run-public-roles",
                trace=None,
            )
    # P9: ``live_admission`` is implemented, so the boundary accepts it and the
    # run's admission recomputes the live subject version from trusted host
    # configuration (spec §8.3).
    live = _with_commit_binding("live_admission")
    live_enforcement = ContractEnforcement(
        contract=live,
        host_config=host_config,
        run_id="run-public-roles-live",
        trace=None,
    )
    live_stage = live_enforcement.stage("Accept")
    assert live_stage is not None
    assert live_stage.commit_binding == "live_admission"
    live_enforcement.close()
    # P6: the publication role is implemented, so the boundary accepts it once
    # the trusted effect workspace root is configured, and refuses it without
    # that root rather than publishing against an unvalidated destination.
    published = _with_publication()
    with pytest.raises(WorkflowValidationError, match="effect workspace root"):
        ContractEnforcement(
            contract=published,
            host_config=host_config,
            run_id="run-public-roles",
            trace=None,
        )
    enforcement = ContractEnforcement(
        contract=published,
        host_config=ContractHostConfig(
            roots={"workspace": tree}, effect_workspace_root=tmp_path / "published"
        ),
        run_id="run-public-roles",
        trace=None,
    )
    assert enforcement.stage("Accept") is not None
    enforcement.close()


def test_public_enforcement_rejects_duplicate_stage_ids(tmp_path: Path) -> None:
    """A duplicate contract stage id must not silently clobber a role.

    The runtime's role map is last-wins, so a second ``Accept`` entry with no
    ``commit_requires`` would remove admission for the real protected commit.
    The boundary refuses the shape instead of trusting declaration order.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    tree = tmp_path / "candidate"
    _write_tree(tree, TREE_A)
    contract = _contract_of(package)
    host_config = ContractHostConfig(roots={"workspace": tree})

    assert any(stage.commit_requires for stage in contract.stages)
    mutated = replace(contract, stages=(*contract.stages, ContractStageSpec(stage_id="Accept")))
    with pytest.raises(WorkflowValidationError, match="duplicate stage id 'Accept'"):
        ContractEnforcement(
            contract=mutated,
            host_config=host_config,
            run_id="run-duplicate-stage",
            trace=None,
        )

    # The full runtime refuses the same hand-built manifest, not only the
    # direct admission boundary.
    with pytest.raises(WorkflowValidationError, match="duplicate stage id 'Accept'"):
        WorkflowRuntime(
            manifest=_manifest_of(package),
            tools=ToolRegistry([_shell_tool(_passing_shell)]),
            stage_executor=_ScriptedExecutor(),
            contract=mutated,
            host_config=host_config,
        )


def test_generated_snapshot_failures_are_attributed(tmp_path: Path, monkeypatch: Any) -> None:
    """``NIR-EC013`` denials from a generated run name class and provider.

    Snapshot creation (empty subject selection) and materialization failure
    both deny before verifier code runs, and the structured denial must carry
    the provider that owns the class, not only the class id (spec §8.4).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")

    empty = tmp_path / "empty"
    empty.mkdir()
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=ContractHostConfig(roots={"workspace": empty}),
    )

    with pytest.raises(ContractDeniedError) as creation:
        asyncio.run(agent.run(package.AgentInput(task="t")))
    assert creation.value.diagnostic == "NIR-EC013"
    assert creation.value.class_id == "candidate"
    assert creation.value.provider_id == "candidate"
    assert creation.value.observed is None
    creation_result = cast("Any", creation.value.commit_result)
    assert creation_result is not None
    assert creation_result.status == "denied"
    assert creation_result.diagnostic == "NIR-EC013"

    populated = tmp_path / "candidate"
    _write_tree(populated, TREE_A)
    materialize_agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=ContractHostConfig(roots={"workspace": populated}),
    )

    def _boom(self: Any, record: Any) -> Any:
        del self, record
        msg = "forced materialization failure"
        raise OSError(msg)

    monkeypatch.setattr(SnapshotStore, "_materialize", _boom)
    with pytest.raises(ContractDeniedError) as materialization:
        asyncio.run(materialize_agent.run(package.AgentInput(task="t")))
    denial = materialization.value
    assert denial.diagnostic == "NIR-EC013"
    assert denial.class_id == "candidate"
    assert denial.provider_id == "candidate"
    assert denial.observed is not None
    assert denial.observed.startswith("sha256:")
    materialization_result = cast("Any", denial.commit_result)
    assert materialization_result is not None
    assert materialization_result.status == "denied"
    assert materialization_result.diagnostic == "NIR-EC013"


class _FailingSnapshotSink(ContractTrace):
    """A ledger whose ``snapshot_failure`` write raises."""

    def snapshot_failure(self, **fields: Any) -> None:
        del fields
        msg = "sink refuses snapshot_failure"
        raise RuntimeError(msg)


def test_failing_trace_sink_cannot_replace_a_snapshot_denial(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A sink failure while recording a snapshot failure keeps the denial.

    ``create_snapshot`` and ``materialize`` construct the ``NIR-EC013`` denial
    before writing ``snapshot_failure``, so the run still terminates with a
    ``denied`` terminal record and the lost write is a note (review round 12).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    contract = _contract_of(package)

    def factory(run_id: str) -> _FailingSnapshotSink:
        return _FailingSnapshotSink(run_id=run_id, ir_sha256=contract.ir_sha256)

    empty = tmp_path / "empty"
    empty.mkdir()
    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=ContractHostConfig(roots={"workspace": empty}),
        contract_trace_factory=factory,
    )
    with pytest.raises(ContractDeniedError) as creation:
        asyncio.run(agent.run(package.AgentInput(task="t")))
    assert creation.value.diagnostic == "NIR-EC013"
    creation_result = cast("Any", creation.value.commit_result)
    assert creation_result is not None
    assert creation_result.status == "denied"
    assert creation_result.diagnostic == "NIR-EC013"
    creation_notes = getattr(creation.value, "__notes__", [])
    assert any("snapshot-failure write failed" in note for note in creation_notes), creation_notes

    populated = tmp_path / "candidate"
    _write_tree(populated, TREE_A)
    materialize_agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=ContractHostConfig(roots={"workspace": populated}),
        contract_trace_factory=factory,
    )

    def _boom(self: Any, record: Any) -> Any:
        del self, record
        msg = "forced materialization failure"
        raise OSError(msg)

    monkeypatch.setattr(SnapshotStore, "_materialize", _boom)
    with pytest.raises(ContractDeniedError) as materialization:
        asyncio.run(materialize_agent.run(package.AgentInput(task="t")))
    denial = materialization.value
    assert denial.diagnostic == "NIR-EC013"
    materialization_result = cast("Any", denial.commit_result)
    assert materialization_result is not None
    assert materialization_result.status == "denied"
    materialization_notes = getattr(denial, "__notes__", [])
    assert any("snapshot-failure write failed" in note for note in materialization_notes), (
        materialization_notes
    )


def test_public_admission_checks_the_declared_binding(tmp_path: Path) -> None:
    """``admit`` requires the stage's declared binding, never the caller's.

    A fabricated or missing presentation is refused before the store is
    consulted, and an unknown commit stage or a stage that does not declare
    the class is refused too.
    """
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    _package, enforcement = _omitted_invalidation_enforcement(tmp_path, subtree)
    _verify_candidate(enforcement)

    # The declared binding admits normally when presented exactly.
    admission = enforcement.admit(
        "candidate",
        commit_stage="Accept",
        predecessor="Evaluate",
        binding="snapshot_handle",
    )
    assert admission.subject_version is not None

    # A fabricated or missing presentation never reaches the store.
    for binding in (None, "unknown", "live_admission"):
        with pytest.raises(WorkflowValidationError, match="authoritative"):
            enforcement.admit(
                "candidate",
                commit_stage="Accept",
                predecessor="Evaluate",
                binding=binding,
            )

    # Unknown stages and stages that do not declare the class are refused.
    with pytest.raises(WorkflowValidationError, match="generated contract"):
        enforcement.admit(
            "candidate",
            commit_stage="NoSuchStage",
            predecessor="Evaluate",
            binding="snapshot_handle",
        )
    with pytest.raises(WorkflowValidationError, match="commit_requires"):
        enforcement.admit(
            "other",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
        )


# ---------------------------------------------------------------------------
# Review round 4: generated trace wiring, commit-boundary role invariants
# ---------------------------------------------------------------------------

# A model- or prompt-driven commit stage (`Accept`) may not see the
# runtime-only admitted slots; only a deterministic `exec:` commit body may
# (spec §8.3.1 step 3).
MODEL_COMMIT_SOURCE = """\
workflow p5_model_commit {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply the patch."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    prompt: "Accept the verified candidate."
    requires: os.shell
    unbound_effect: os.shell
  }

  stage @exit Reject {
    prompt: "Reject the candidate."
  }
}
"""

# The deterministic counterpart: the commit body runs an `exec:` handler, so
# the admitted slot is available through the generated host API.
EXEC_COMMIT_SOURCE = """\
workflow p5_exec_commit {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["**"])
  }

  stage @entry Apply {
    prompt: "Apply the patch."
    invalidates: candidate
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "./verify")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }

  stage @exit @commit(candidate) Accept {
    exec: os.shell(command: "./publish")
    unbound_effect: os.shell
  }

  stage @exit Reject {
    prompt: "Reject the candidate."
  }
}
"""


def test_generated_agent_wires_a_contract_trace_sink(tmp_path: Path) -> None:
    """The generated agent threads a host contract-trace factory into runs.

    Without the factory a generated run emits no ``subject_snapshot``,
    ``verifier_evidence``, or ``commit_decision`` records, which would leave
    P7's archive projection nothing to project. The generated ``Agent`` now
    accepts the run-scoped factory and passes it to every
    ``WorkflowRuntime`` construction.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)

    ledgers: list[ContractTrace] = []

    def trace_factory(run_id: str) -> ContractTrace:
        ledger = _ledger_of(contract, run_id)
        ledgers.append(ledger)
        return ledger

    agent = package.Agent(
        model=_ContentModel(),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        contract_trace_factory=trace_factory,
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert len(ledgers) == 1
    ledger = ledgers[0]
    ledger.verify()
    kinds = [record["kind"] for record in ledger.records]
    assert KIND_SUBJECT_SNAPSHOT in kinds
    assert KIND_VERIFIER_EVIDENCE in kinds
    assert KIND_COMMIT_DECISION in kinds


def test_model_commit_stage_cannot_read_admitted_slots(tmp_path: Path) -> None:
    """A logical-only model commit never sees the runtime-only slots.

    ``WorkflowRuntime`` admits before the body, but a model- or prompt-driven
    commit stage is logical-only; injecting the slots into its tool context
    would expose the opaque handle to a model-reachable handler (spec §8.3.1
    step 3).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(MODEL_COMMIT_SOURCE, out_dir, "p5_model_commit")
    package = _load_package(out_dir, "p5_model_commit")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)
    ledgers: list[ContractTrace] = []

    def trace_factory(run_id: str) -> ContractTrace:
        ledger = _ledger_of(contract, run_id)
        ledgers.append(ledger)
        return ledger

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        if ctx.stage_id == "Accept":
            ctx.admitted_subject("candidate")
        return {"passed": True}

    class _CommitExecutor:
        async def execute(self, ctx: Any) -> dict[str, Any]:
            if ctx.stage.id == "Accept":
                await ctx.call_tool("os.shell", {"command": "./publish"}, tool_name="shell")
            return {}

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        stage_executor=_CommitExecutor(),
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        contract_trace_factory=trace_factory,
    )
    with pytest.raises(DataUnavailableError, match="admitted subject slot") as failed:
        asyncio.run(runtime.run({"task": "t"}))
    # P6 flip: admission succeeded before the commit body failed, so the
    # failure now attaches the terminal ``error`` record with the admitted
    # class preserved, and the trace records both the admitted decision and
    # the error decision (spec §8.3.1 step 7).
    error_result = cast("Any", failed.value).commit_result
    assert error_result is not None
    assert error_result.status == "error"
    assert error_result.diagnostic == "NIR-EC021"
    assert error_result.classes["candidate"].subject_version is not None
    assert error_result.effects == ()
    assert len(ledgers) == 1
    decisions = [record for record in ledgers[0].records if record["kind"] == KIND_COMMIT_DECISION]
    assert [(record["class_id"], record["outcome"]) for record in decisions] == [
        ("candidate", "admitted"),
        ("candidate", "error"),
    ]
    ledgers[0].verify()


def test_deterministic_commit_stage_can_read_admitted_slots(tmp_path: Path) -> None:
    """A deterministic commit body receives the admitted slot through its context."""
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EXEC_COMMIT_SOURCE, out_dir, "p5_exec_commit")
    package = _load_package(out_dir, "p5_exec_commit")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)

    admitted_versions: list[str | None] = []

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        if ctx.stage_id == "Accept":
            admitted_versions.append(ctx.admitted_subject("candidate").subject_version)
            return {}
        return {"passed": True}

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        stage_executor=_ScriptedExecutor(),
        contract=_contract_of(package),
        host_config=ContractHostConfig(roots={"workspace": subtree}),
    )
    result = asyncio.run(runtime.run({"task": "t"}))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert len(admitted_versions) == 1
    assert admitted_versions[0] is not None


def test_commit_handler_cannot_forge_the_terminal_commit_result(tmp_path: Path) -> None:
    """A commit body gets copies and cannot rewrite the terminal result.

    The handler-visible ``ctx.admitted`` mapping is read-only, its
    ``AdmittedSubject`` values are copies with no instance ``__dict__``, and
    ``CommitResult.classes`` is projected from the runtime's private
    admission strings, so neither mapping mutation nor value mutation —
    including an explicit ``object.__setattr__`` bypass — can omit a class or
    forge its ``subject_version``.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(EXEC_COMMIT_SOURCE, out_dir, "p5_exec_commit")
    package = _load_package(out_dir, "p5_exec_commit")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)
    expected = _expected_version(subtree, contract)
    forged = "sha256:" + "f" * 64
    handler_view: list[str | None] = []

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        if ctx.stage_id == "Accept":
            with pytest.raises((AttributeError, TypeError)):
                ctx.admitted.clear()  # type: ignore[attr-defined]
            with pytest.raises(TypeError):
                ctx.admitted["candidate"] = None  # type: ignore[index]
            slot = ctx.admitted_subject("candidate")
            with pytest.raises(AttributeError):
                slot.__dict__["subject_version"] = forged  # type: ignore[attr-defined]
            # The bypass writes only to the handler's own copy.
            object.__setattr__(slot, "subject_version", forged)
            handler_view.append(ctx.admitted_subject("candidate").subject_version)
        return {"passed": True}

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(shell_fn)]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": subtree}),
    )
    result = asyncio.run(runtime.run({"task": "t"}))

    assert handler_view == [forged]
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    outcome = result.commit_result.classes["candidate"]
    assert outcome.subject_version == expected
    assert outcome.verifier == "Evaluate"


def test_freshness_only_admission_is_traced(tmp_path: Path) -> None:
    """A successful freshness-only commit records an admitted decision.

    The store traces version-bound admissions; a freshness-only artifact has
    no store, so the runtime must record the admitted commit event itself
    (spec §8.2 requirement 7). Before this, a passing freshness-only run left
    an empty ledger with no commit event at all.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_SOURCE, out_dir, "p5_freshness")
    package = _load_package(out_dir, "p5_freshness")
    contract = _contract_of(package)
    factory, ledgers = _trace_factory(contract)

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        contract_trace_factory=factory,
    )
    result = asyncio.run(runtime.run({"task": "t"}))

    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert len(ledgers) == 1
    ledger = ledgers[0]
    ledger.verify()
    decisions = [r for r in ledger.records if r["kind"] == KIND_COMMIT_DECISION]
    assert len(decisions) == 1
    assert decisions[0]["outcome"] == "admitted"
    assert decisions[0]["binding"] is None
    assert decisions[0]["class_id"] == "candidate"


def test_freshness_only_denial_traces_no_binding(tmp_path: Path) -> None:
    """A freshness-only denial traces ``None``, not a fabricated binding.

    The contract declares no commit binding, and the raised denial reports
    ``binding=None``; the ``commit_decision`` record must agree instead of
    claiming snapshot admission.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_SOURCE, out_dir, "p5_freshness")
    package = _load_package(out_dir, "p5_freshness")
    contract = _contract_of(package)
    factory, ledgers = _trace_factory(contract)

    runtime = WorkflowRuntime(
        manifest=replace(_manifest_of(package), entry_stage_id="Accept"),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        contract_trace_factory=factory,
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}))

    assert denied.value.diagnostic == "NIR-EC014"
    assert denied.value.binding is None
    commit_result = cast("Any", denied.value.commit_result)
    assert commit_result is not None
    assert commit_result.status == "denied"
    assert commit_result.diagnostic == "NIR-EC014"
    ledger = ledgers[0]
    ledger.verify()
    decisions = [r for r in ledger.records if r["kind"] == KIND_COMMIT_DECISION]
    assert len(decisions) == 1
    assert decisions[0]["binding"] is None
    assert decisions[0]["outcome"] == "denied"


def test_failing_trace_sink_cannot_replace_a_runtime_denial(tmp_path: Path) -> None:
    """A sink failure while recording a denial must not drop the denial.

    The runtime constructs the denial before recording its decision, so the
    sink failure becomes a note on the denial instead of replacing it and the
    run still terminates with a ``denied`` terminal record (review round 11).
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(FRESHNESS_SOURCE, out_dir, "p5_freshness")
    package = _load_package(out_dir, "p5_freshness")
    contract = _contract_of(package)

    def factory(run_id: str) -> _SinkFailure:
        return _SinkFailure(run_id=run_id, ir_sha256=contract.ir_sha256, fail_on=1)

    runtime = WorkflowRuntime(
        manifest=replace(_manifest_of(package), entry_stage_id="Accept"),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        contract_trace_factory=factory,
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}))

    assert denied.value.diagnostic == "NIR-EC014"
    commit_result = cast("Any", denied.value).commit_result
    assert commit_result is not None
    assert commit_result.status == "denied"
    assert commit_result.diagnostic == "NIR-EC014"
    notes = getattr(denied.value, "__notes__", [])
    assert any("decision write failed" in note for note in notes), notes


def test_failing_trace_sink_cannot_replace_a_store_denial(tmp_path: Path) -> None:
    """The store's denial trace is guarded the same way (review round 11).

    ``resolve_commit`` constructs the denial, then traces it; a sink failure
    on that write must not replace the ``NIR-EC012`` denial with a raw sink
    exception.
    """
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_fixture("omitted_invalidation_ab.nemo", out_dir)
    package = _load_package(out_dir, "omitted_invalidation_ab")
    contract = _contract_of(package)
    ledger = _SinkFailure(run_id="run-ab", ir_sha256=contract.ir_sha256, fail_on=1)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        run_id="run-ab",
        trace=ledger,
    )
    _verify_candidate(enforcement)
    (subtree / "src" / "a.py").write_bytes(b"revised\n")
    store = enforcement.store
    assert store is not None
    provider = contract.subject_providers[0]
    handle_b = store.create_snapshot("candidate", provider, subtree)
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
            candidate=handle_b,
        )
    assert denied.value.diagnostic == "NIR-EC012"
    notes = getattr(denied.value, "__notes__", [])
    assert any("decision write failed" in note for note in notes), notes


def test_stale_denial_names_the_invalidated_subject_version(tmp_path: Path) -> None:
    """After invalidation, the denial names the version the commit needed.

    Spec §8.4 requires runtime denials to name the expected ``subject_version``
    and the observed version or handle; the trace decision records the same
    comparison (review round 11).
    """
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_fixture("omitted_invalidation_ab.nemo", out_dir)
    package = _load_package(out_dir, "omitted_invalidation_ab")
    contract = _contract_of(package)
    ledger = _ledger_of(contract, "run-stale-version")
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": subtree}),
        run_id="run-stale-version",
        trace=ledger,
    )
    _verify_candidate(enforcement)
    store = enforcement.store
    assert store is not None
    evidence = store.current_evidence("candidate")
    assert evidence is not None
    version_a = evidence.subject_version

    enforcement.invalidate(("candidate",))
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit(
            "candidate",
            commit_stage="Accept",
            predecessor="Evaluate",
            binding="snapshot_handle",
        )
    error = denied.value
    assert error.diagnostic == "NIR-EC014"
    assert error.expected_subject_version == version_a
    assert error.observed == "dirty"

    ledger.verify()
    decisions = [r for r in ledger.records if r["kind"] == KIND_COMMIT_DECISION]
    assert len(decisions) == 1
    assert decisions[0]["outcome"] == "denied"
    assert decisions[0]["expected_subject_version"] == version_a
    assert decisions[0]["observed_subject_version"] is None


def test_multi_class_admission_is_atomic(tmp_path: Path) -> None:
    """A later class's denial must not leave an earlier class admitted.

    Spec §8.3.1 step 2 resolves every required class before writing any
    admitted slot. The generated fixtures are single-class, so the manifest is
    hand-built: ``alpha`` is verified on the path, ``beta`` never runs, and the
    commit requires both. The trace must show the denial and no admitted
    decision, and the terminal record must admit no class.
    """
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_tree(root_a, {"a.txt": b"a"})
    _write_tree(root_b, {"b.txt": b"b"})
    contract = ContractSpec(
        ir_sha256="sha256:" + "1" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="alpha", root_id="root_a", include=("**",)),
            SubjectProvider(provider_id="beta", root_id="root_b", include=("**",)),
        ),
        stages=(
            ContractStageSpec(stage_id="VerifyA", verifier_for="alpha", verdict="passed_a"),
            ContractStageSpec(stage_id="VerifyB", verifier_for="beta", verdict="passed_b"),
            ContractStageSpec(
                stage_id="Commit",
                commit_requires=("alpha", "beta"),
                commit_binding="snapshot_handle",
            ),
        ),
    )
    manifest = WorkflowManifest(
        workflow_id="two_class",
        entry_stage_id="VerifyA",
        exit_stage_ids=frozenset({"Commit"}),
        inputs=(),
        capabilities=frozenset({"os.shell"}),
        policies=(),
        stages=(
            StageSpec(
                id="VerifyA",
                prompt="",
                reads=(),
                writes=(WriteSpec(name="passed_a", type="bool", optional=False),),
                requires=frozenset({"os.shell"}),
                transitions=(
                    TransitionSpec(
                        to="Commit",
                        priority=0,
                        reason="verified",
                        guard=GuardSpec(kind="always"),
                    ),
                ),
                execution=StageExecutionSpec(
                    kind="tool",
                    capability="os.shell",
                    args={"command": ExprSpec(kind="literal", type="string", value="./verifyA")},
                ),
            ),
            StageSpec(
                id="VerifyB",
                prompt="",
                reads=(),
                writes=(WriteSpec(name="passed_b", type="bool", optional=False),),
                requires=frozenset({"os.shell"}),
                transitions=(
                    TransitionSpec(
                        to="Commit",
                        priority=0,
                        reason="verified",
                        guard=GuardSpec(kind="always"),
                    ),
                ),
                execution=StageExecutionSpec(
                    kind="tool",
                    capability="os.shell",
                    args={"command": ExprSpec(kind="literal", type="string", value="./verifyB")},
                ),
            ),
            StageSpec(
                id="Commit",
                prompt="",
                reads=(),
                writes=(),
                requires=frozenset(),
                transitions=(),
            ),
        ),
    )

    async def shell_fn(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del command, ctx
        return {"passed_a": True, "passed_b": True}

    tool = Tool(
        name="shell",
        capability="os.shell",
        description="verifier",
        input_schema={"command": str},
        handler=shell_fn,
        output_schema={"passed_a": bool, "passed_b": bool},
    )
    factory, ledgers = _trace_factory(contract)
    executor = _ScriptedExecutor()
    runtime = WorkflowRuntime(
        manifest=manifest,
        tools=ToolRegistry([tool]),
        stage_executor=executor,
        contract=contract,
        host_config=ContractHostConfig(roots={"root_a": root_a, "root_b": root_b}),
        contract_trace_factory=factory,
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}))

    error = denied.value
    assert error.diagnostic == "NIR-EC014"
    assert error.class_id == "beta"
    # The denial happens before the commit body: no model stage ran at all.
    assert "Commit" not in executor.stages_seen
    assert executor.stages_seen == []
    commit_result = cast("Any", error.commit_result)
    assert commit_result is not None
    assert commit_result.status == "denied"
    assert dict(commit_result.classes) == {}
    ledger = ledgers[0]
    ledger.verify()
    decisions = [r for r in ledger.records if r["kind"] == KIND_COMMIT_DECISION]
    assert [(r["class_id"], r["outcome"]) for r in decisions] == [("beta", "denied")]


class _SinkFailure(ContractTrace):
    """A ledger whose ``fail_on``-th ``commit_decision`` call raises."""

    def __init__(self, *, run_id: str, ir_sha256: str, fail_on: int = 2) -> None:
        super().__init__(run_id=run_id, ir_sha256=ir_sha256)
        self.fail_on = fail_on
        self.calls = 0

    def commit_decision(self, **fields: Any) -> None:
        self.calls += 1
        if self.calls == self.fail_on:
            msg = "trace sink failed"
            raise RuntimeError(msg)
        super().commit_decision(**fields)


def test_admit_batch_records_every_decision_before_writing_admission_state(
    tmp_path: Path,
) -> None:
    """A sink failure mid-batch leaves no admitted class in the runtime record.

    ``_commit_prepared`` records every class's decision before writing
    ``_admissions``/slots, so a trace-sink failure on the second class raises
    without a partially admitted batch: the terminal ``admitted`` result
    reports no class and the ledger's rollback scope discards the decision it
    accepted before the failure, so a ledger or archive cannot certify an
    admission the runtime never committed (spec §8.3.1 step 2; W2 P7 review
    round 7). The batch is retryable once the sink recovers.
    """
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_tree(root_a, {"a.txt": b"a"})
    _write_tree(root_b, {"b.txt": b"b"})
    contract = ContractSpec(
        ir_sha256="sha256:" + "3" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="alpha", root_id="root_a", include=("**",)),
            SubjectProvider(provider_id="beta", root_id="root_b", include=("**",)),
        ),
        stages=(
            ContractStageSpec(stage_id="VerifyA", verifier_for="alpha", verdict="passed_a"),
            ContractStageSpec(stage_id="VerifyB", verifier_for="beta", verdict="passed_b"),
            ContractStageSpec(
                stage_id="Commit",
                commit_requires=("alpha", "beta"),
                commit_binding="snapshot_handle",
            ),
        ),
    )
    ledger = _SinkFailure(run_id="run-sink", ir_sha256=contract.ir_sha256)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"root_a": root_a, "root_b": root_b}),
        run_id="run-sink",
        trace=ledger,
    )

    def _verify(class_id: str, verifier_id: str, output_name: str) -> None:
        session = enforcement.enter_verifier(
            class_id, verifier_id=verifier_id, declared_outputs=(output_name,)
        )
        assert session is not None
        with session:
            enforcement.complete_verifier(
                class_id,
                verifier_id=verifier_id,
                session=session,
                outputs={output_name: True},
                declared_outputs=(output_name,),
            )

    _verify("alpha", "VerifyA", "passed_a")
    _verify("beta", "VerifyB", "passed_b")

    with pytest.raises(RuntimeError, match="trace sink failed"):
        enforcement.admit_batch(
            commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
        )

    # No runtime admission state survived the failed batch, and the ledger
    # rolled back the decision it accepted before the failure, so the ledger
    # cannot certify an admission the runtime did not commit.
    assert dict(enforcement.result(status="admitted").classes) == {}
    assert ledger.calls == 2
    decisions = [r for r in ledger.records if r["kind"] == KIND_COMMIT_DECISION]
    assert decisions == []

    # The batch is retryable once the sink recovers.
    ledger.fail_on = 0
    slots = enforcement.admit_batch(
        commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
    )
    assert set(slots) == {"alpha", "beta"}
    assert set(enforcement.result(status="admitted").classes) == {"alpha", "beta"}


def test_admit_batch_is_atomic_and_revalidated(tmp_path: Path) -> None:
    """The direct batch entry resolves and revalidates; no tokens exist.

    A protected commit resolves every class in one call, derives the class set
    from the stage, revalidates current evidence at commit time, refuses a
    closed enforcement, and never exposes a transferable prepared token
    (spec §8.3.1 step 2).
    """
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_tree(root_a, {"a.txt": b"a"})
    _write_tree(root_b, {"b.txt": b"b"})
    contract = ContractSpec(
        ir_sha256="sha256:" + "2" * 64,
        required_features=("obligation_freshness/v1", "version_bound_subjects/v1"),
        subject_providers=(
            SubjectProvider(provider_id="alpha", root_id="root_a", include=("**",)),
            SubjectProvider(provider_id="beta", root_id="root_b", include=("**",)),
        ),
        stages=(
            ContractStageSpec(stage_id="VerifyA", verifier_for="alpha", verdict="passed_a"),
            ContractStageSpec(stage_id="VerifyB", verifier_for="beta", verdict="passed_b"),
            ContractStageSpec(
                stage_id="Commit",
                commit_requires=("alpha", "beta"),
                commit_binding="snapshot_handle",
            ),
        ),
    )
    ledger = ContractTrace(run_id="run-batch", ir_sha256=contract.ir_sha256)
    enforcement = ContractEnforcement(
        contract=contract,
        host_config=ContractHostConfig(roots={"root_a": root_a, "root_b": root_b}),
        run_id="run-batch",
        trace=ledger,
    )

    def _verify(class_id: str, verifier_id: str, output_name: str) -> None:
        session = enforcement.enter_verifier(
            class_id, verifier_id=verifier_id, declared_outputs=(output_name,)
        )
        assert session is not None
        with session:
            enforcement.complete_verifier(
                class_id,
                verifier_id=verifier_id,
                session=session,
                outputs={output_name: True},
                declared_outputs=(output_name,),
            )

    assert not hasattr(enforcement, "prepare_admission")
    assert not hasattr(enforcement, "commit_admissions")

    _verify("alpha", "VerifyA", "passed_a")
    with pytest.raises(ContractDeniedError) as denied:
        enforcement.admit_batch(
            commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
        )
    assert denied.value.class_id == "beta"
    assert denied.value.diagnostic == "NIR-EC014"
    # The batch was all-or-nothing: neither class was committed.
    assert dict(enforcement.result(status="admitted").classes) == {}
    ledger.verify()
    decisions = [r for r in ledger.records if r["kind"] == KIND_COMMIT_DECISION]
    assert [(r["class_id"], r["outcome"]) for r in decisions] == [("beta", "denied")]

    # Once both classes verify, the same call commits both in one batch.
    _verify("beta", "VerifyB", "passed_b")
    slots = enforcement.admit_batch(
        commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
    )
    assert set(slots) == {"alpha", "beta"}
    assert set(enforcement.result(status="admitted").classes) == {"alpha", "beta"}

    # Revalidation: an invalidation after the successful batch denies a replay
    # attempt instead of admitting from the old admission record.
    enforcement.invalidate(("alpha",))
    with pytest.raises(ContractDeniedError) as stale:
        enforcement.admit_batch(
            commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
        )
    assert stale.value.class_id == "alpha"

    # A single-class admit() may not be used to take a partial multi-class batch.
    with pytest.raises(WorkflowValidationError, match="single-class admit"):
        enforcement.admit(
            "beta", commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
        )

    enforcement.close()
    with pytest.raises(WorkflowValidationError, match="closed"):
        enforcement.admit_batch(
            commit_stage="Commit", predecessor="VerifyB", binding="snapshot_handle"
        )


def test_runtime_rejects_model_verifier_and_nonterminal_commit(tmp_path: Path) -> None:
    """The runtime mirrors the frozen verifier/commit role invariants.

    ``NIR-EC002`` requires deterministic verifier execution, and ``NIR-EC003``
    makes a protected commit a terminal exit. A hand-built manifest could
    otherwise create evidence from model output or continue after admission.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)
    manifest = _manifest_of(package)
    host_config = ContractHostConfig(roots={"workspace": subtree})

    model_verifier = replace(
        manifest,
        stages=tuple(
            replace(stage, execution=StageExecutionSpec()) if stage.id == "Evaluate" else stage
            for stage in manifest.stages
        ),
    )
    with pytest.raises(WorkflowValidationError, match="NIR-EC002"):
        WorkflowRuntime(
            manifest=model_verifier,
            tools=ToolRegistry([_shell_tool(_passing_shell)]),
            stage_executor=_ScriptedExecutor(),
            contract=contract,
            host_config=host_config,
        )

    nonterminal_commit = replace(
        manifest,
        stages=tuple(
            replace(
                stage,
                transitions=(
                    TransitionSpec(
                        to="Reject",
                        priority=0,
                        reason="continued",
                        guard=GuardSpec(kind="always"),
                    ),
                ),
            )
            if stage.id == "Accept"
            else stage
            for stage in manifest.stages
        ),
    )
    with pytest.raises(WorkflowValidationError, match="NIR-EC003"):
        WorkflowRuntime(
            manifest=nonterminal_commit,
            tools=ToolRegistry([_shell_tool(_passing_shell)]),
            stage_executor=_ScriptedExecutor(),
            contract=contract,
            host_config=host_config,
        )


def test_generated_contract_run_attaches_a_denied_commit_result(tmp_path: Path) -> None:
    """A runtime denial terminates a real run with the denied record.

    The compiled path cannot reach a commit before verifying (the analyzer
    rejects that artifact), so this moves the entry stage to the commit stage
    to make the denial reachable through ``WorkflowRuntime``; the generated
    contract and manifest are otherwise unchanged. The raised error carries the
    terminal ``CommitResult(status="denied")``.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)

    runtime = WorkflowRuntime(
        manifest=replace(_manifest_of(package), entry_stage_id="Accept"),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        stage_executor=_ScriptedExecutor(),
        contract=contract,
        host_config=ContractHostConfig(roots={"workspace": subtree}),
    )
    with pytest.raises(ContractDeniedError) as denied:
        asyncio.run(runtime.run({"task": "t"}))

    assert denied.value.diagnostic == "NIR-EC014"
    commit_result = cast("Any", denied.value.commit_result)
    assert commit_result is not None
    assert commit_result.status == "denied"
    assert commit_result.diagnostic == "NIR-EC014"
    assert commit_result.ir_sha256 == contract.ir_sha256


def test_public_enforcement_validates_providers_host_config_and_confirmations(
    tmp_path: Path,
) -> None:
    """Direct construction runs the manifest-free class/effect checks too.

    A confirmation naming an undeclared profile, a missing provider, a
    duplicate provider, and missing or mismatched trusted host configuration
    must all be refused at the public admission boundary, not only by
    ``WorkflowRuntime``.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)

    with pytest.raises(WorkflowValidationError, match="host configuration"):
        ContractEnforcement(contract=contract, host_config=None, run_id="r", trace=None)

    without_stages = replace(contract, stages=())
    with pytest.raises(WorkflowValidationError, match="names no verification class"):
        ContractEnforcement(
            contract=without_stages,
            host_config=ContractHostConfig(roots={"workspace": subtree}),
            run_id="r",
            trace=None,
        )

    # A trusted configuration may not declare root ids the artifact does not.
    with pytest.raises(WorkflowValidationError, match="does not"):
        ContractEnforcement(
            contract=contract,
            host_config=ContractHostConfig(roots={"workspace": subtree, "extra": subtree}),
            run_id="r",
            trace=None,
        )

    providerless = replace(contract, subject_providers=())
    with pytest.raises(WorkflowValidationError, match="no subject provider"):
        ContractEnforcement(contract=providerless, host_config=None, run_id="r", trace=None)

    duplicate = replace(
        contract,
        subject_providers=(contract.subject_providers[0], contract.subject_providers[0]),
    )
    with pytest.raises(WorkflowValidationError, match="more than one"):
        ContractEnforcement(
            contract=duplicate,
            host_config=ContractHostConfig(roots={"workspace": subtree}),
            run_id="r",
            trace=None,
        )

    ghost_confirmation = replace(
        contract,
        confirmations=(
            ContractPolicySpec(
                policy_id="before fs.write(path, content) requires user.confirm",
                confirmation=ConfirmationSpec(
                    binding="exact_descriptor", profile_ids=("fs.write/ghost",)
                ),
            ),
        ),
    )
    with pytest.raises(WorkflowValidationError, match="does not declare"):
        ContractEnforcement(
            contract=ghost_confirmation,
            host_config=ContractHostConfig(roots={"workspace": subtree}),
            run_id="r",
            trace=None,
        )


def test_failed_enforcement_construction_leaks_no_snapshot_scratch(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A failed construction must not leave a ``nemoir-snapshots-*`` directory.

    The store allocates its scratch directory in its constructor, so it is
    built only after every other step that can raise.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)
    contract = _contract_of(package)

    scratch = Path(tempfile.gettempdir())
    before = set(scratch.glob("nemoir-snapshots-*"))

    def _boom(self: Any, trace: Any) -> Any:
        msg = "forced mediator failure"
        raise WorkflowValidationError(msg)

    monkeypatch.setattr(ContractEnforcement, "_build_effect_mediator", _boom)
    with pytest.raises(WorkflowValidationError, match="forced mediator failure"):
        ContractEnforcement(
            contract=contract,
            host_config=ContractHostConfig(roots={"workspace": subtree}),
            run_id="run-leak",
            trace=None,
        )
    assert set(scratch.glob("nemoir-snapshots-*")) == before


def test_failed_run_initialization_leaks_no_snapshot_scratch(tmp_path: Path) -> None:
    """A failing recorder or event sink must close the run-scoped store.

    The store is allocated by ``_start_contract_run`` before the run's own
    ``try``/``finally`` begins, so a sink that raises on ``run_started`` used
    to leave its scratch directory behind. Initialization now closes the
    enforcement itself before re-raising.
    """
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(VALID_SOURCE, out_dir, "p5_valid")
    package = _load_package(out_dir, "p5_valid")
    subtree = tmp_path / "candidate"
    _write_tree(subtree, TREE_A)

    scratch = Path(tempfile.gettempdir())
    before = set(scratch.glob("nemoir-snapshots-*"))

    class _RaisingSink:
        async def __call__(self, event: Any) -> None:
            del event
            msg = "sink refuses run_started"
            raise RuntimeError(msg)

    runtime = WorkflowRuntime(
        manifest=_manifest_of(package),
        tools=ToolRegistry([_shell_tool(_passing_shell)]),
        stage_executor=_ScriptedExecutor(),
        contract=_contract_of(package),
        host_config=ContractHostConfig(roots={"workspace": subtree}),
    )
    with pytest.raises(RuntimeError, match="sink refuses run_started"):
        asyncio.run(runtime.run({}, event_sink=_RaisingSink()))
    assert set(scratch.glob("nemoir-snapshots-*")) == before
