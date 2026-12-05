"""Fixed locations of the inference-time code and of the E_0 evaluation run.

Relay never edits AgenticDriving in place. The executor E_0 is defined by the
source snapshot frozen with the formal SparseDriveV2 + Opus5 run (0923, with
the six stop512 replacements already merged into its ``res/``), so every
failure we repair is traced back to the exact code that produced it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

RELAY_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("RELAY_ARTIFACTS", RELAY_ROOT / "artifacts"))
LIBRARY_ROOT = RELAY_ROOT / "library"        # installed library versions (v0000, v0001, ...)

AGENTICDRIVING_ROOT = Path(
    os.environ.get("AGENTICDRIVING_ROOT", "/data/jiageng/AgenticDriving-main")
)

E0_RUN = Path(
    os.environ.get(
        "RELAY_E0_RUN",
        AGENTICDRIVING_ROOT
        / "output/paper_experiments/01_main/fail2drive/sparsedrivev2_related_run"
        / "c5_sparsedrive_opus5_roadside_mask_full200_gpu01234567_sim180_0923_225409",
    )
)
# Code that produced the E_0 results (primitives.py / provider.py are identical
# to the working tree; orchestrator.py / hold.py are not).
E0_SOURCE = E0_RUN / "source_snapshot"
E0_CONFIG = E0_RUN / "config.yaml"

# Scripted Route 21 runs with 20 Hz CARLA telemetry under open-loop primitive
# commands (counter-steer 0.5 s vs 1.0 s); held out to validate the proxy.
RELAY_EXAMPLE = Path("/data2/jiageng/relay_example")
STAGED_RUNS = RELAY_EXAMPLE / "staged/runs"
STAGED_FINAL = RELAY_EXAMPLE / "staged/final"

CARLA_ROOT = Path(os.environ.get("CARLA_ROOT", "/data/jiageng/f2d_carla"))
FAIL2DRIVE_ROOT = Path(os.environ.get("FAIL2DRIVE_ROOT", "/data/jiageng/fail2drive"))


def use_e0_source() -> Path:
    """Put the E_0 source snapshot first on ``sys.path`` and return it."""
    root = str(E0_SOURCE)
    if root not in sys.path:
        sys.path.insert(0, root)
    return E0_SOURCE
