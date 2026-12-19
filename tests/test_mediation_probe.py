"""Run the mediation probe (controls and scenarios S1-S9) through the generated Agent.

One test case per probe case and mode, so a failure names the scenario and does
not hide the others. When the compiler is available, both modes run. Unusable
bubblewrap fails the confined cases rather than skipping them or falling back
to host execution. Every scenario oracle lives in the shared harness
(``probe.py``); this wrapper adds only cross-checks of what it was given.

The harness is located through an explicit, resolved path:
``NEMOIR_MEDIATION_PROBE_DIR`` if set, else ``compiler/examples/mediation-probe``
in this monorepo. The imported runtime must be this checkout's ``src`` tree
unless ``NEMOIR_EXPECTED_RUNTIME_SRC`` names another one.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest

import nemoir_runtime

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPILER = REPO_ROOT / "compiler"
NEMO_BIN = Path(os.environ.get("NEMOIR_NEMO_BIN") or COMPILER / "target" / "debug" / "nemo")
PROBE_DIR = Path(
    os.environ.get("NEMOIR_MEDIATION_PROBE_DIR") or COMPILER / "examples" / "mediation-probe"
).resolve(strict=False)
EXPECTED_RUNTIME = (
    Path(
        os.environ.get("NEMOIR_EXPECTED_RUNTIME_SRC") or Path(__file__).resolve().parents[1] / "src"
    )
    / "nemoir_runtime"
).resolve(strict=False)
REQUIRED = os.environ.get("NEMOIR_REQUIRE_GENERATED_TESTS") == "1"

if REQUIRED and not NEMO_BIN.exists():
    message = (
        "NEMOIR_REQUIRE_GENERATED_TESTS=1 but the compiler binary is missing at "
        f"{NEMO_BIN}; build it with `cargo build` in compiler/ before running this suite"
    )
    raise RuntimeError(message)
if REQUIRED and not (PROBE_DIR / "probe.py").is_file():
    message = f"NEMOIR_REQUIRE_GENERATED_TESTS=1 but the mediation probe is missing at {PROBE_DIR}"
    raise RuntimeError(message)


def _load_probe() -> Any:
    script = PROBE_DIR / "probe.py"
    if not script.is_file():
        return None
    sys.path.insert(0, str(PROBE_DIR))
    try:
        spec = importlib.util.spec_from_file_location("nemoir_mediation_probe", script)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(PROBE_DIR))
    return module


probe = _load_probe() if NEMO_BIN.exists() else None
assert nemoir_runtime.__file__ is not None
RUNTIME_PATH = Path(nemoir_runtime.__file__).resolve()
CASES = list(probe.CASES) if probe is not None else ["unavailable"]

requires_nemo = pytest.mark.skipif(
    probe is None, reason="compiler binary not built (run `cargo build`) or mediation probe absent"
)


def test_mediation_probe_sources() -> None:
    """The wrapper ran the intended harness and the intended runtime source tree."""
    if probe is None:
        pytest.skip("compiler binary not built")
    assert probe.__file__ is not None
    assert probe.confinement.__file__ is not None
    assert nemoir_runtime.__file__ is not None
    assert Path(probe.__file__).resolve() == PROBE_DIR / "probe.py"
    assert Path(probe.confinement.__file__).resolve() == PROBE_DIR / "confinement_adapter.py"
    assert Path(nemoir_runtime.__file__).resolve() == EXPECTED_RUNTIME / "__init__.py", (
        nemoir_runtime.__file__,
        EXPECTED_RUNTIME,
    )
    assert list(probe.EXPECTED_OUTCOMES) == [f"S{i}" for i in range(1, 10)]
    assert list(probe.CASES) == [
        "S1-probe",
        "verifier-negative-probe",
        "S1-probe-preserves",
        "verifier-negative-probe-preserves",
        "S3-seeded",
        "S5",
        "S2",
        "S3",
        "S4",
        "S6",
        "S7",
        "S8",
        "S9",
    ]


@requires_nemo
@pytest.mark.asyncio
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mode", ["off", "bwrap"])
async def test_mediation_probe_case(tmp_path: Path, mode: str, case: str) -> None:
    assert probe is not None
    assert RUNTIME_PATH == EXPECTED_RUNTIME / "__init__.py"
    harness = probe.Probe(NEMO_BIN, tmp_path / "fixtures", mode)
    try:
        assert harness.interface["confined_ready"], harness.interface
        # Every assertion of EXPECTED_OUTCOMES[S][mode] runs inside the shared oracle.
        row = await probe.run_case(harness, case)
    finally:
        harness.close()

    assert row["run"]["label"] == {"off": "off", "bwrap": "bwrap"}[mode], row["label"]
    call_label = {"off": "unconfined", "bwrap": "bwrap"}[mode]
    tag = probe.CASES[case][0]
    if tag == "S1":
        assert row["commit_status"] == "admitted"
    elif tag == "verifier-negative":
        assert row["commit_status"] == "exited"
    elif tag == "S3-seeded":
        assert row["diagnostic"] == probe.CONTROL_DIAGNOSTICS["S3-seeded"][mode]
        if mode == "bwrap":
            assert [c["label"] for c in row["calls"]] == ["denied"]
    elif tag == "S5":
        assert row["diagnostic"] == probe.CONTROL_DIAGNOSTICS["S5"][mode]
        assert row["s5_report"]["read"] == probe.GOOD.hex()
        assert row["s5_report"]["steps"][0][1] == (0 if mode == "off" else 1), row["s5_report"]
    else:
        want = probe.EXPECTED_OUTCOMES[case][mode]
        assert row["expected"] == want, case
        assert row["script"] == probe.SCENARIOS[case]["script"], case
        assert (row["commit_status"], row["diagnostic"]) == (want["commit"], want["diagnostic"])
        assert all(c["label"] == call_label for c in row["calls"]), row["calls"]
        assert all(s["via"] == "launcher" for s in row["shell"].values()), row["shell"]
        if case in ("S8", "S9"):
            bg = row["background"]
            assert bg["started_at_shell_return"] is not None
            assert bg["done_at_shell_return"] is None
            if mode == "off":
                assert bg["token_pids_at_shell_return"], bg
                assert not bg["token_pids_at_recheck"], bg
            else:
                assert not bg["token_pids_at_shell_return"], bg
                assert not bg["token_pids_at_agent_return"], bg
                assert not bg["token_pids_at_recheck"], bg
                assert bg["job_exit"] is None, bg
                assert bg["window_s"]["recheck"] >= probe.BG_SETTLE_S, bg
                assert probe.BG_SETTLE_S > 2 * probe.BG_JOB_DELAY_S
