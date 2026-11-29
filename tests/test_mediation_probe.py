"""Run the mediation probe (controls and scenarios S1-S9) through the generated Agent.

When the compiler is available, both modes run. Unusable bubblewrap fails
the confined case rather than skipping it or falling back to host execution.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).parents[3]
COMPILER = REPO_ROOT / "compiler"
NEMO_BIN = Path(os.environ.get("NEMOIR_NEMO_BIN") or COMPILER / "target" / "debug" / "nemo")
PROBE_DIR = Path(os.environ.get("NEMOIR_MEDIATION_PROBE_DIR") or COMPILER / "examples" / "mediation-probe")

if os.environ.get("NEMOIR_REQUIRE_GENERATED_TESTS") == "1" and not NEMO_BIN.exists():
    raise RuntimeError(
        "NEMOIR_REQUIRE_GENERATED_TESTS=1 but the compiler binary is missing at "
        f"{NEMO_BIN}; build it with `cargo build` in compiler/ before running this suite"
    )

requires_nemo = pytest.mark.skipif(
    not NEMO_BIN.exists(), reason="compiler binary not built (run `cargo build`)"
)


@requires_nemo
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("off", "bwrap"))
async def test_generated_mediation_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import nemoir_runtime

    script = PROBE_DIR / "probe.py"
    assert script.is_file(), f"mediation probe missing: {script}"
    monkeypatch.syspath_prepend(str(PROBE_DIR.resolve()))
    spec = importlib.util.spec_from_file_location("nemoir_mediation_probe_controls", script)
    assert spec is not None and spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    # Every assertion of EXPECTED_OUTCOMES[S][mode] runs inside run_controls.
    result = await probe.run_controls(NEMO_BIN, tmp_path / "fixtures", mode)
    assert result["runtime_interface"]["confined_ready"], result["runtime_interface"]
    assert result["runtime_source"] == nemoir_runtime.__file__

    checks = result["results"]
    assert list(result["expected_outcomes"]) == [f"S{i}" for i in range(1, 10)]
    run_label = {"off": "off", "bwrap": "bwrap"}[mode]
    call_label = {"off": "unconfined", "bwrap": "bwrap"}[mode]
    for row in checks:
        assert row["run"]["label"] == run_label, row["label"]
    assert [row["commit_status"] for row in checks if row["scenario"] == "S1"] == ["admitted"] * 2
    assert [row["commit_status"] for row in checks if row["scenario"] is None] == ["exited"] * 2
    (s3_seeded,) = [row for row in checks if row["scenario"] == "S3-seeded"]
    (s5,) = [row for row in checks if row["scenario"] == "S5"]
    assert s3_seeded["diagnostic"] == probe.CONTROL_DIAGNOSTICS["S3-seeded"][mode]
    assert s5["diagnostic"] == probe.CONTROL_DIAGNOSTICS["S5"][mode]
    if mode == "bwrap":
        assert [c["label"] for c in s3_seeded["calls"]] == ["denied"]
        assert s5["shell_exit_codes"]["Tamper"] != 0  # write attempted and refused in the sandbox

    restored = {row["scenario"]: row for row in checks if row["label"].endswith("-restored")}
    assert sorted(restored) == ["S2", "S3", "S4", "S6", "S7", "S8", "S9"]
    for sid, row in restored.items():
        want = probe.EXPECTED_OUTCOMES[sid][mode]
        assert row["expected"] == want and row["script"] == probe.SCENARIOS[sid]["script"], sid
        assert (row["commit_status"], row["diagnostic"]) == (want["commit"], want["diagnostic"]), sid
        assert all(c["label"] == call_label for c in row["calls"]), (sid, row["calls"])
        assert all(s["via"] == "launcher" for s in row["shell"].values()), (sid, row["shell"])

    # The effect was really attempted: positively observed in off, refused inside the sandbox in bwrap.
    for sid, stage in (("S2", "Edit"), ("S3", "Edit"), ("S6", "Tamper")):
        shell = restored[sid]["shell"][stage]
        if mode == "off":
            assert shell["exit_code"] == 0, sid
        else:
            assert shell["exit_code"] != 0 and "Read-only file system" in shell["stderr"], (sid, shell)
    for sid in ("S4", "S7"):
        files = restored[sid]["workspace_files"]
        assert files["store-seen.txt"].strip() == ("visible" if mode == "off" else "absent"), sid
        (target,) = restored[sid]["store_targets"].values()
        assert target.endswith(restored[sid]["calls"][0]["before"]["store"]["root"]), sid
    if mode == "off":
        assert restored["S2"]["prepublication"][0]["destination_app"]["bytes_hex"] == probe.EVIL.hex()
        assert restored["S6"]["prepublication"][0]["destination_app"]["bytes_hex"] == probe.EVIL.hex()
        assert restored["S9"]["background"]["final"]["bytes_hex"] == probe.EVIL.hex()
    for sid in ("S8", "S9"):
        bg = restored[sid]["background"]
        assert bg["started_at_return"] is not None, sid
        if mode == "bwrap":
            assert bg["job_exit"] is None and bg["waited_s"] >= probe.BG_SETTLE_S, (sid, bg)
            assert probe.BG_SETTLE_S > 2 * probe.BG_JOB_DELAY_S
