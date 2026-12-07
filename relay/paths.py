"""Fixed locations: the Relay repository, the inference-time harness, and the CARLA evaluation being improved.

Relay never edits AgenticDriving in place. Everything Relay learns comes from one CARLA evaluation run of a library
version (``EVAL_RUN``, id ``EVAL_ID``): its episodes are diagnosed (``relay.diagnose``), the failure events become the
cases rehearsed in the proxy, the proxy vehicle is calibrated on its logs, and the harness configuration it ran with
(``HARNESS_CONFIG``) is the one the proxy verifier and later CARLA confirmations use.  The default is E0000: library
v0000 on the hard-10 batch (SparseDriveV2 + Opus 5.5 medium), run on 2026-12-04.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

RELAY_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("RELAY_ARTIFACTS", RELAY_ROOT / "artifacts"))
LIBRARY_ROOT = RELAY_ROOT / "library"        # installed library versions (v0000, v0001, ...)

AGENTICDRIVING_ROOT = Path(
    os.environ.get("AGENTICDRIVING_ROOT", "/data/jiageng/AgenticDriving-main")
)

# The CARLA evaluation whose failures are being repaired, and its id in ledgers and case ids.
EVAL_RUN = Path(os.environ.get("RELAY_EVAL_RUN",
                               ARTIFACTS / "carla" / "v0000_sdv2_opus55med_hard10_1204_213930"))
EVAL_ID = os.environ.get("RELAY_EVAL_ID", "E0000")
# The harness config for new CARLA runs and for the proxy verifier. It must drive exactly like the evaluation's own
# frozen config (EVAL_RUN/config.yaml) and may differ from it only in output-layout keys (episode layout v2);
# tests/test_paths.py checks that.
HARNESS_CONFIG = Path(os.environ.get("RELAY_HARNESS_CONFIG", RELAY_ROOT / "configs" / "sparsedrivev2_opus55_medium_cli.yaml"))
LAYOUT_KEYS = {("carla", "flat_episode_dir"), ("carla", "predictions_dir"), ("carla", "predictions_format"),
               ("carla", "perception_telemetry_file"), ("carla", "perception_vlm_dir"),
               ("carla", "recording", "dir_name"),
               ("agenticdriving", "recovery_selector", "explain_dir_name"),
               ("agenticdriving", "recovery_selector", "select_dir_name"),
               ("agenticdriving", "semantic_takeover", "debug_dir_name"),
               ("agenticdriving", "stop_sign", "debug_dir_name")}

CARLA_ROOT = Path(os.environ.get("CARLA_ROOT", "/data/jiageng/f2d_carla"))
FAIL2DRIVE_ROOT = Path(os.environ.get("FAIL2DRIVE_ROOT", "/data/jiageng/fail2drive"))


def use_harness_source() -> Path:
    """Put the AgenticDriving tree the evaluation ran with first on ``sys.path`` and return it."""
    root = str(AGENTICDRIVING_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return AGENTICDRIVING_ROOT


def latest_diagnosis(run: Path = EVAL_RUN, eval_id: str = EVAL_ID) -> Optional[Path]:
    """The newest ``relay.diagnose`` output of ``run`` that has a ``failures.jsonl`` (None if there is none)."""
    hits = sorted((p for p in (Path(run) / "diagnosis").glob(f"{eval_id}_*") if (p / "failures.jsonl").exists()),
                  key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None
