"""Review 2 fixes at the runtime boundary (N2/B1, N3/B2), built from the reviewer's probes.

- N2/B1 (probes P4b, P4d): the generated ``_load_contract`` decides whether a
  package is contract-bearing from ``workflow.json`` and a compiler-set flag in
  ``_agent.py``, not from ``_manifest.py``, and compares the whole
  ``WORKFLOW_MANIFEST`` (stage graph, guards, exec arguments, ``requires``,
  policies, inputs) and the non-role parts of ``CONTRACT`` with the hashed IR.
  A hand edit of the generated manifest is refused before a run starts.
- N3/B2 (probe P3): a verifier stage's official tools never take their working
  directory from the workflow input ``cwd``. Without a snapshot they use the
  host process working directory.

Each test fails on the pre-fix runtime/compiler (status/compiler-freeze.md).
"""

from __future__ import annotations

import asyncio
import importlib
import re
import sys
from typing import TYPE_CHECKING, Any

import pytest  # type: ignore[import-untyped]

from nemoir_runtime import (
    ContractHostConfig,
    ToolContext,
    ToolRegistry,
    WorkflowValidationError,
    manifest_from_ir,
    verify_manifest_matches_ir,
)
from nemoir_runtime.official_tools import read_file, run_check, run_shell, write_file

from .test_w2_generated_contract import (
    NEMO_BIN,
    _compile_nemo,  # type: ignore[reportPrivateUsage]
    _load_package,  # type: ignore[reportPrivateUsage]
    _write_tree,  # type: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark: Any = pytest.mark.skipif(  # type: ignore[reportUnknownMemberType,reportUnknownVariableType]
    not NEMO_BIN.exists(), reason="requires built `nemo` binary"
)

CONTRACT_BLOCK = (
    'contract { subject candidate = source_tree(root: workspace, include: ["src/**"]) }'
)

BODY = """\
  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "grep -q good src/a.py")
    output: { passed: bool }
    transition if Evaluate.passed => Accept
    transition else => Reject
  }
"""

SNAPSHOT_SOURCE = f"""\
workflow r2_snap {{
  input {{ task: string }}
  policy {{
    before fs.write(path) requires fs.read(path)
  }}
  {CONTRACT_BLOCK}
{BODY}
  stage @exit @commit(candidate) Accept {{
    binding: snapshot_handle
    exec: fs.publish_snapshot(path: "dist/candidate", subject: candidate)
  }}

  stage @exit Reject {{ prompt: "Reject." }}
}}
"""

FRESHNESS_SOURCE = f"""\
workflow r2_fo {{
  input {{ task: string cwd: path }}
{BODY}
  stage @exit @commit(candidate) Accept {{ prompt: "ship" }}

  stage @exit Reject {{ prompt: "Reject." }}
}}
"""

GUARD = (
    'guard=GuardSpec(kind="if", cond=ExprSpec(kind="ref", '
    'ref=RefSpec(kind="node_output", node="Evaluate", field="passed")))'
)


class _EmptyModel:
    async def complete(self, request: Any) -> Any:
        from nemoir_runtime.models import ModelResponse  # noqa: PLC0415

        del request
        return ModelResponse(content="{}")


def _compile(tmp_path: Path, source: str, name: str) -> Path:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    _compile_nemo(source, out_dir, name)
    return out_dir


def _edit_manifest(out_dir: Path, name: str, edit: Callable[[str], str]) -> Any:
    path = out_dir / name / "_manifest.py"
    text = path.read_text(encoding="utf-8")
    new = edit(text)
    assert new != text, "the edit must change the generated manifest"
    path.write_text(new, encoding="utf-8")
    for cached in out_dir.rglob("__pycache__"):
        for pyc in cached.iterdir():
            pyc.unlink()
    for mod_name in list(sys.modules):
        if mod_name == name or mod_name.startswith(f"{name}."):
            del sys.modules[mod_name]
    importlib.invalidate_caches()
    return _load_package(out_dir, name)


# ---------------------------------------------------------------------------
# N2 / B1: the whole manifest is bound to the hashed IR
# ---------------------------------------------------------------------------


def test_unmodified_package_loads_and_manifest_equals_its_ir(tmp_path: Path) -> None:
    out_dir = _compile(tmp_path, SNAPSHOT_SOURCE, "r2_snap")
    package = _load_package(out_dir, "r2_snap")
    text = (out_dir / "r2_snap" / "workflow.json").read_text(encoding="utf-8")
    assert manifest_from_ir(text) == package.WORKFLOW_MANIFEST
    verify_manifest_matches_ir(package.WORKFLOW_MANIFEST, package.CONTRACT, text)
    assert package._agent._load_contract() is package.CONTRACT  # noqa: SLF001


def test_p4b_edited_verifier_command_is_refused(tmp_path: Path) -> None:
    out_dir = _compile(tmp_path, SNAPSHOT_SOURCE, "r2_snap")
    package = _edit_manifest(
        out_dir, "r2_snap", lambda t: t.replace('value="grep -q good src/a.py"', 'value="true"')
    )
    with pytest.raises(WorkflowValidationError, match="stage 'Evaluate' does not match"):
        package._agent._load_contract()  # noqa: SLF001
    # The generated Agent refuses at construction, before any run.
    with pytest.raises(WorkflowValidationError):
        package.Agent(model=_EmptyModel(), tools=ToolRegistry([run_check, write_file]))


def test_p4d_emptied_contract_is_refused(tmp_path: Path) -> None:
    """Emptying ``required_features`` no longer skips the checks (P4d)."""
    out_dir = _compile(tmp_path, SNAPSHOT_SOURCE, "r2_snap")

    def edit(text: str) -> str:
        text = re.sub(r"required_features=\([^)]*\)", "required_features=()", text)
        text = re.sub(
            r"    stages=\(\n(        ContractStageSpec.*\n)+    \),", "    stages=(),", text
        )
        return text.replace(GUARD, 'guard=GuardSpec(kind="always")')

    package = _edit_manifest(out_dir, "r2_snap", edit)
    with pytest.raises(WorkflowValidationError, match="required_features"):
        package._agent._load_contract()  # noqa: SLF001


def test_contract_bearing_package_without_workflow_json_is_refused(tmp_path: Path) -> None:
    out_dir = _compile(tmp_path, SNAPSHOT_SOURCE, "r2_snap")
    (out_dir / "r2_snap" / "workflow.json").unlink()
    package = _edit_manifest(
        out_dir,
        "r2_snap",
        lambda t: re.sub(r"required_features=\([^)]*\)", "required_features=()", t),
    )
    with pytest.raises(WorkflowValidationError, match=r"workflow\.json resource is unavailable"):
        package._agent._load_contract()  # noqa: SLF001


@pytest.mark.parametrize(
    ("label", "old", "new"),
    [
        ("guard", GUARD, 'guard=GuardSpec(kind="always")'),
        (
            "requires",
            'requires=frozenset({"fs.write"})',
            'requires=frozenset({"fs.write", "os.shell"})',
        ),
        (
            "policy",
            'PolicySpec(id="before fs.write(path) requires fs.read(path)", kind="before"',
            'PolicySpec(id="before fs.write(path) requires fs.read(path)", kind="deny"',
        ),
        ("transition target", 'TransitionSpec(to="Reject"', 'TransitionSpec(to="Accept"'),
        ("entry", 'entry_stage_id="Edit"', 'entry_stage_id="Evaluate"'),
        ("provider", 'include=("src/**",)', 'include=("docs/**",)'),
    ],
)
def test_any_manifest_edit_is_refused(tmp_path: Path, label: str, old: str, new: str) -> None:
    out_dir = _compile(tmp_path, SNAPSHOT_SOURCE, "r2_snap")
    package = _edit_manifest(out_dir, "r2_snap", lambda t: t.replace(old, new, 1))
    with pytest.raises(WorkflowValidationError, match=r"does not match the hashed IR|do not match"):
        package._agent._load_contract()  # noqa: SLF001
    del label


# ---------------------------------------------------------------------------
# N3 / B2: a verifier's official tools ignore the workflow input `cwd`
# ---------------------------------------------------------------------------


def test_p3_freshness_only_verifier_ignores_the_cwd_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same compiled package, same literal command: the input no longer chooses the tree."""
    out_dir = _compile(tmp_path, FRESHNESS_SOURCE, "r2_fo")
    package = _load_package(out_dir, "r2_fo")
    ws = tmp_path / "ws"
    _write_tree(ws, {"src/a.py": b"broken\n"})  # the tree the host runs in
    decoy = tmp_path / "decoy"
    _write_tree(decoy, {"src/a.py": b"good\n"})  # the tree the input points at
    monkeypatch.chdir(ws)
    agent = package.Agent(model=_EmptyModel(), tools=ToolRegistry([run_check, write_file]))
    statuses: list[str] = []
    for cwd in (ws, decoy):
        result = asyncio.run(agent.run(package.AgentInput(task="t", cwd=cwd)))
        assert result.commit_result is not None
        statuses.append(result.commit_result.status)
    # Before the fix: ("exited", "admitted").
    assert statuses == ["exited", "exited"]


def test_verifier_tools_ignore_the_cwd_input_and_others_keep_it(tmp_path: Path) -> None:
    host = tmp_path / "host"
    _write_tree(host, {"marker": b"host\n"})
    chosen = tmp_path / "chosen"
    _write_tree(chosen, {"marker": b"chosen\n"})
    inputs = {"cwd": str(chosen)}
    import os  # noqa: PLC0415

    old = os.getcwd()  # noqa: PTH109
    os.chdir(host)
    try:
        verifier = ToolContext(workflow_id="w", stage_id="V", inputs=inputs, verifier_stage=True)
        ordinary = ToolContext(workflow_id="w", stage_id="S", inputs=inputs)
        from pathlib import Path  # noqa: PLC0415

        v_read = asyncio.run(read_file.handler(path=Path("marker"), ctx=verifier))
        o_read = asyncio.run(read_file.handler(path=Path("marker"), ctx=ordinary))
        assert v_read.content == "host"
        assert o_read.content == "chosen"
        v_shell = asyncio.run(run_shell.handler(command="cat marker", ctx=verifier))
        o_shell = asyncio.run(run_shell.handler(command="cat marker", ctx=ordinary))
        assert v_shell.stdout == "host\n"
        assert o_shell.stdout == "chosen\n"
    finally:
        os.chdir(old)


def test_snapshot_verifier_still_runs_in_the_snapshot(tmp_path: Path) -> None:
    """The snapshot path is unchanged: the verifier root wins over any input."""
    out_dir = _compile(tmp_path, SNAPSHOT_SOURCE, "r2_snap")
    package = _load_package(out_dir, "r2_snap")
    ws = tmp_path / "ws"
    _write_tree(ws, {"src/a.py": b"good\n"})
    publish_root = tmp_path / "publish"
    publish_root.mkdir()
    agent = package.Agent(
        model=_EmptyModel(),
        tools=ToolRegistry([run_check, write_file, read_file]),
        host_config=ContractHostConfig(roots={"workspace": ws}, effect_workspace_root=publish_root),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    assert (publish_root / "dist" / "candidate" / "src" / "a.py").read_bytes() == b"good\n"
