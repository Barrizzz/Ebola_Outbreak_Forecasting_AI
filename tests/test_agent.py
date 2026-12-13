"""Playing stored agents without PyTorch."""

import pickle
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from outbreak.agent import (
    ACTIONS,
    FEATURES,
    HIDDEN_LAYERS,
    TrainedAgent,
    read_checkpoint,
)
from outbreak.config import ROOT
from outbreak.sync import SKIP
from tests.test_policies import observe

CHECKPOINTS = sorted((ROOT / "models").glob("capacity_*/dqn_*.pt"))


@pytest.mark.parametrize(
    "path", CHECKPOINTS, ids=lambda path: f"{path.parent.name}/{path.stem}"
)
def test_every_stored_agent_loads_as_float32_layers(path):
    layers = TrainedAgent.load(path).layers
    first, second = HIDDEN_LAYERS
    assert [weight.shape for weight, _ in layers] == [
        (FEATURES, first),
        (first, second),
        (second, ACTIONS),
    ]
    assert all(w.dtype == b.dtype == np.float32 for w, b in layers)
    assert {"seed", "gamma"} <= set(read_checkpoint(path))


def test_a_stored_agent_keeps_to_the_daily_capacity():
    path = ROOT / "models" / "capacity_4" / "dqn_A_run0.pt"
    actions = TrainedAgent.load(path).act(observe([5, 1, 8, 2], daily_capacity=2))
    assert (actions != SKIP).sum() <= 2


def test_the_reader_refuses_anything_but_tensors_and_dictionaries(tmp_path):
    path = tmp_path / "bad.pt"
    with zipfile.ZipFile(path, "w") as archive:
        payload = pickle.dumps({"network": date(2020, 1, 1)}, protocol=2)
        archive.writestr("bad/data.pkl", payload)
    with pytest.raises(pickle.UnpicklingError, match="will not load"):
        read_checkpoint(path)


def test_the_dashboard_does_not_load_pytorch():
    code = (
        "import sys; sys.path.insert(0, 'app'); import runner; "
        "print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False"


def test_without_pytorch_an_agent_gives_the_same_values_as_with_it(tmp_path):
    pytest.importorskip("torch")
    from outbreak.dqn import DQNPolicy

    path = Path(tmp_path) / "agent.pt"
    DQNPolicy(seed=7).save(path)
    features = np.random.default_rng(0).random((29, FEATURES), dtype=np.float32)
    without = TrainedAgent.load(path).q_values(features)
    np.testing.assert_array_equal(without, DQNPolicy.load(path).q_values(features))
