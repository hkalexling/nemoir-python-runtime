"""Account for stale launchers and submissions that have not started."""

# Reuse the real-bwrap test harness and its private helpers.
# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from nemoir_runtime import ConfinementConfig
from nemoir_runtime.errors import ConfinementError
from nemoir_runtime.tools import ToolContext, ToolRegistry, tool

from .test_confinement_launch import _deadline, _shell_runtime
from .test_confinement_launch import require_bwrap as require_bwrap  # noqa: PLC0414

if TYPE_CHECKING:
    from pathlib import Path

    from nemoir_runtime.confine import ConfinedLauncher, LaunchResult

_INTERRUPTED = "confined launch was interrupted before it produced a result"


@pytest.fixture
def shell_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, ConfinementConfig]:
    ws = tmp_path / "workspace"
    ws.mkdir()
    monkeypatch.chdir(ws)
    return ws, ConfinementConfig(state_dir=tmp_path / "state")


async def test_saved_launcher_failure_is_charged_to_second_dispatch(
    shell_workspace: tuple[Path, ConfinementConfig],
) -> None:
    ws, config = shell_workspace
    saved: list[ConfinedLauncher] = []

    @tool(capability="os.shell", description="Reuse the first dispatch's launcher")
    async def shell_adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        if not saved:
            saved.append(ctx.launcher)
            return "saved without launching"
        assert ctx.launcher is not saved[0]
        with pytest.raises(ConfinementError, match="no longer active"):
            await saved[0].run(command, cwd=ws, deadline=_deadline())
        return "handled the refusal"

    runtime = _shell_runtime(ToolRegistry([shell_adapter]), config)
    await runtime.run({"command": "touch started"})
    with pytest.raises(ConfinementError, match=_INTERRUPTED):
        await runtime.run({"command": "touch started"})
    assert not (ws / "started").exists()


async def test_dispatch_fails_if_submission_is_cancelled_before_first_turn(
    shell_workspace: tuple[Path, ConfinementConfig],
) -> None:
    ws, config = shell_workspace

    @tool(capability="os.shell", description="Cancel a newly scheduled launch")
    async def shell_adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        task = asyncio.create_task(ctx.launcher.run(command, cwd=ws, deadline=_deadline()))
        task.cancel()  # No yield between scheduling and cancellation.
        with pytest.raises(asyncio.CancelledError):
            await task
        return "handled the cancellation"

    with pytest.raises(ConfinementError, match=_INTERRUPTED):
        await _shell_runtime(ToolRegistry([shell_adapter]), config).run(
            {"command": "touch started"}
        )
    assert not (ws / "started").exists()


async def test_dispatch_fails_if_handler_returns_before_submission_starts(
    shell_workspace: tuple[Path, ConfinementConfig],
) -> None:
    ws, config = shell_workspace
    scheduled: list[asyncio.Task[LaunchResult]] = []

    @tool(capability="os.shell", description="Leave a new trusted launch with no first turn")
    async def shell_adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        scheduled.append(
            asyncio.create_task(
                ctx.launcher.run_trusted(
                    ("/usr/bin/touch", "started"), cwd=ws, deadline=_deadline()
                )
            )
        )
        return command  # No yield before dispatch revokes the launcher.

    try:
        with pytest.raises(ConfinementError, match=_INTERRUPTED):
            await _shell_runtime(ToolRegistry([shell_adapter]), config).run({"command": "unused"})
    finally:
        for task in scheduled:
            with pytest.raises(ConfinementError, match="no longer active"):
                await task
    assert len(scheduled) == 1
    assert not (ws / "started").exists()


async def test_dispatch_completes_after_multiple_delivered_launches(
    shell_workspace: tuple[Path, ConfinementConfig],
) -> None:
    ws, config = shell_workspace

    @tool(capability="os.shell", description="Collect direct and scheduled launch results")
    async def shell_adapter(*, command: str, ctx: ToolContext) -> str:
        assert ctx.launcher is not None
        direct = await ctx.launcher.run(command, cwd=ws, deadline=_deadline())
        shell_task = asyncio.create_task(
            ctx.launcher.run("touch scheduled", cwd=ws, deadline=_deadline())
        )
        trusted_task = asyncio.create_task(
            ctx.launcher.run_trusted(("/usr/bin/touch", "trusted"), cwd=ws, deadline=_deadline())
        )
        scheduled, trusted = await asyncio.gather(shell_task, trusted_task)
        assert [direct.exit_code, scheduled.exit_code, trusted.exit_code] == [0, 0, 0]
        return "collected all results"

    await _shell_runtime(ToolRegistry([shell_adapter]), config).run({"command": "touch direct"})
    assert all((ws / name).is_file() for name in ("direct", "scheduled", "trusted"))
