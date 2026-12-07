"""The harness config used for new runs and the proxy drives exactly like the evaluation it continues."""
import pytest
import yaml

from relay.paths import EVAL_RUN, HARNESS_CONFIG, LAYOUT_KEYS


def _flat(d, prefix=()):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


@pytest.mark.skipif(not (EVAL_RUN / "config.yaml").exists(), reason="the evaluation run is not on this machine")
def test_harness_config_differs_from_the_evaluation_only_in_output_layout():
    frozen = _flat(yaml.safe_load((EVAL_RUN / "config.yaml").read_text()))
    current = _flat(yaml.safe_load(HARNESS_CONFIG.read_text()))
    differ = {k for k in set(frozen) | set(current) if frozen.get(k) != current.get(k)}
    assert differ <= LAYOUT_KEYS, sorted(differ - LAYOUT_KEYS)
    assert current[("carla", "flat_episode_dir")] is True
