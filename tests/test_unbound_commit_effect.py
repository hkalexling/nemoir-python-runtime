"""Phase 2 (unmediated-commit-effect rule) at the runtime boundary.

The compiler rejects a protected commit that writes through a raw
subject-writing capability unless the author acknowledges it with
``unbound_effect:`` (``NIR-EC028``). The acknowledgement adds no runtime
enforcement: admission is unchanged (fresh evidence and a true verdict), and the
body still runs after admission. It is carried by the hashed ``workflow.json``,
so ``verify_ir_sha256`` on the generated ``_load_contract`` path binds it, and
``verify_contract_matches_ir`` (which compares only enforced roles) needs no
new field. These tests pin both facts.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest  # type: ignore[import-untyped]

from nemoir_runtime import (
    ContractHostConfig,
    Tool,
    ToolContext,
    ToolRegistry,
    verify_contract_matches_ir,
    verify_ir_sha256,
)
from nemoir_runtime.errors import WorkflowValidationError
from nemoir_runtime.official_tools import write_file

from .test_w2_generated_contract import (
    NEMO_BIN,
    _compile_nemo,  # type: ignore[reportPrivateUsage]
    _contract_of,  # type: ignore[reportPrivateUsage]
    _load_package,  # type: ignore[reportPrivateUsage]
    _write_tree,  # type: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark: Any = pytest.mark.skipif(  # type: ignore[reportUnknownMemberType,reportUnknownVariableType]
    not NEMO_BIN.exists(), reason="requires built `nemo` binary"
)

SOURCE = """\
workflow p_unbound_commit {
  input { task: string }

  contract {
    subject candidate = source_tree(root: workspace, include: ["src/**"])
  }

  stage @entry Edit {
    prompt: "Edit."
    requires: fs.write
    transition else => Evaluate
  }

  stage @verifier(candidate) Evaluate {
    exec: os.shell(command: "check")
    output: { passed: bool }
    transition if Evaluate.passed => Commit
    transition else => Reject
  }

  stage @exit @commit(candidate) Commit {
    exec: os.shell(command: "git commit -am candidate")
UNBOUND
  }

  stage @exit Reject {
    prompt: "Reject."
  }
}
"""


class _EmptyModel:
    async def complete(self, request: Any) -> Any:
        from nemoir_runtime.models import ModelResponse  # noqa: PLC0415

        del request
        return ModelResponse(content="{}")


def _compile(tmp_path: Path, *, acknowledged: bool) -> Path:
    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    source = SOURCE.replace("UNBOUND", "    unbound_effect: os.shell" if acknowledged else "")
    _compile_nemo(source, out_dir, "p_unbound_commit")
    return out_dir


def test_unacknowledged_shell_commit_is_not_compiled(tmp_path: Path) -> None:
    import subprocess  # noqa: PLC0415

    with pytest.raises(subprocess.CalledProcessError) as info:
        _compile(tmp_path, acknowledged=False)
    assert b"NIR-EC028" in info.value.stderr


def test_acknowledged_shell_commit_loads_and_runs_the_body_after_admission(
    tmp_path: Path,
) -> None:
    out_dir = _compile(tmp_path, acknowledged=True)
    workflow_json = next(out_dir.rglob("workflow.json"))
    ir = json.loads(workflow_json.read_text(encoding="utf-8"))
    commit = next(node for node in ir["nodes"] if node["id"] == "Commit")
    assert commit["unbound_effect"] == ["os.shell"]
    assert all("unbound_effect" not in node for node in ir["nodes"] if node["id"] != "Commit")

    package = _load_package(out_dir, "p_unbound_commit")
    contract = _contract_of(package)
    # The generated binding checks pass with the field present.
    text = workflow_json.read_text(encoding="utf-8")
    verify_ir_sha256(contract, text)
    verify_contract_matches_ir(contract, text)

    commands: list[str] = []

    async def shell(*, command: str, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        commands.append(command)
        return {"passed": True}

    tool = Tool(
        name="shell",
        capability="os.shell",
        description="scripted shell",
        input_schema={"command": str},
        output_schema={"passed": bool},
        handler=shell,
    )
    ws = tmp_path / "ws"
    _write_tree(ws, {"src/a.py": b"good\n"})
    agent = package.Agent(
        model=_EmptyModel(),
        tools=ToolRegistry([tool, write_file]),
        host_config=ContractHostConfig(roots={"workspace": ws}, effect_workspace_root=ws),
    )
    result = asyncio.run(agent.run(package.AgentInput(task="t")))
    assert result.commit_result is not None
    assert result.commit_result.status == "admitted"
    # Admission happened first; the unbound body ran after it, unchanged.
    assert commands == ["check", "git commit -am candidate"]


def test_stripping_the_acknowledgement_from_workflow_json_is_refused(tmp_path: Path) -> None:
    out_dir = _compile(tmp_path, acknowledged=True)
    package = _load_package(out_dir, "p_unbound_commit")
    contract = _contract_of(package)
    workflow_json = next(out_dir.rglob("workflow.json"))
    ir = json.loads(workflow_json.read_text(encoding="utf-8"))
    for node in ir["nodes"]:
        node.pop("unbound_effect", None)
    stripped = json.dumps(ir)
    with pytest.raises(WorkflowValidationError, match="does not match the contract ir_sha256"):
        verify_ir_sha256(contract, stripped)
