from dataclasses import asdict
from pathlib import Path

import pytest

from mini_transformer.config import load_config

ROOT = Path(__file__).parents[1]

EXPERIMENTS = {
    "baseline": {},
    "layers_2": {"n_layer": 2},
    "layers_6": {"n_layer": 6},
    "embedding_128": {"n_embd": 128},
    "context_128": {"block_size": 128},
    "context_512": {"block_size": 512},
}


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiment_changes_only_its_own_variable(name):
    expected = asdict(load_config(ROOT / "configs/baseline.yaml"))
    expected["model"].update(EXPERIMENTS[name])

    actual = load_config(ROOT / f"experiments/configs/{name}.yaml")

    assert asdict(actual) == expected
