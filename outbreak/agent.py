"""A trained sync agent, played without PyTorch.

Training the DQN needs PyTorch (`outbreak/dqn.py`). Playing a stored agent only needs its
weights: this module reads them from the checkpoint and computes the Q-values in NumPy
float32, the arithmetic the paper's agents were tested with. The dashboard plays agents
through it, so the dashboard runs without PyTorch installed.
"""

from __future__ import annotations

import collections
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

from outbreak.network import Level
from outbreak.policies import assign_slots
from outbreak.sync import INTERNET, SKIP, SMS, Observation

FEATURES = 15
ACTIONS = 3
HIDDEN_LAYERS = (64, 64)

Layers = list[tuple[np.ndarray, np.ndarray]]  # each linear layer's weight (in x out) and bias


def zone_features(observation: Observation) -> np.ndarray:
    """State of every zone, scaled to roughly 0..1."""
    zones = observation.age.size
    last7, prev7 = observation.seen_last7, observation.seen_prev7
    daily_capacity = (
        observation.daily_capacity if observation.daily_capacity is not None else zones
    )
    columns = [
        np.minimum(observation.age, 60) / 30.0,
        np.minimum(observation.age_full, 60) / 30.0,
        np.log1p(last7) / 5.0,
        np.log1p(prev7) / 5.0,
        (np.log1p(last7) - np.log1p(prev7)) / 3.0,
        np.log1p(observation.seen_total) / 8.0,
        *(observation.level == level for level in Level),
        observation.feasible[:, INTERNET],
        observation.feasible[:, SMS],
        np.full(zones, float(observation.server_up)),
        np.full(zones, float(observation.tree)),
        np.full(zones, float(observation.has_sms)),
        np.full(zones, daily_capacity / zones),
    ]
    return np.column_stack(columns).astype(np.float32)


def select_actions(
    q: np.ndarray, feasible: np.ndarray, daily_capacity: int | None
) -> np.ndarray:
    """Sync the zones whose best working channel gains most over skipping.

    Acting and building learning targets both use this, so the network learns the
    value of what it will really do.
    """
    sync_q = np.where(feasible[:, 1:], q[:, 1:], -np.inf)
    channels = 1 + np.argmax(sync_q, axis=1)
    gain = sync_q.max(axis=1) - q[:, SKIP]
    return assign_slots(gain, channels, np.isfinite(gain), daily_capacity)


def forward(layers: Layers, features: np.ndarray) -> np.ndarray:
    """Each zone's value of skip, internet and SMS: ReLU between layers, none after the last."""
    hidden = features
    for number, (weight, bias) in enumerate(layers, start=1):
        hidden = hidden @ weight + bias
        if number < len(layers):
            hidden = np.maximum(hidden, 0.0)
    return hidden


class TrainedAgent:
    """A stored DQN that chooses which zones sync each day; it does not learn."""

    def __init__(self, layers: Layers) -> None:
        self.layers = layers

    @classmethod
    def load(cls, path: Path) -> TrainedAgent:
        network = read_checkpoint(path)["network"]
        numbers = sorted({int(name.split(".")[0]) for name in network})
        layers = [
            (network[f"{n}.weight"].T.copy(), network[f"{n}.bias"].copy())
            for n in numbers
        ]
        return cls(layers)

    def q_values(self, features: np.ndarray) -> np.ndarray:
        return forward(self.layers, features)

    def act(self, observation: Observation) -> np.ndarray:
        q = self.q_values(zone_features(observation))
        return select_actions(q, observation.feasible, observation.daily_capacity)


def read_checkpoint(path: Path) -> dict:
    """What `torch.save` stored, with each tensor as a NumPy array, read without PyTorch.

    A checkpoint is a zip file. Its `data.pkl` pickles the saved dictionary and points
    to each tensor's bytes, which sit in `data/<key>`. Like `torch.load(weights_only=True)`,
    the reader rebuilds plain tensors and dictionaries and refuses anything else.
    """
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        root = names[0].split("/")[0]
        order = "<"
        if f"{root}/byteorder" in names:
            little = archive.read(f"{root}/byteorder").decode() == "little"
            order = "<" if little else ">"
        pickled = io.BytesIO(archive.read(f"{root}/data.pkl"))
        return _CheckpointReader(pickled, archive, root, order, path).load()


_STORAGE_TYPES = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


class _CheckpointReader(pickle.Unpickler):
    def __init__(
        self,
        file: io.BytesIO,
        archive: zipfile.ZipFile,
        root: str,
        order: str,
        path: Path,
    ) -> None:
        super().__init__(file)
        self.archive, self.root, self.order, self.path = archive, root, order, path

    def find_class(self, module: str, name: str):  # noqa: ANN201
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if module == "torch" and name in _STORAGE_TYPES:
            return np.dtype(_STORAGE_TYPES[name]).newbyteorder(self.order)
        raise pickle.UnpicklingError(f"{self.path}: will not load {module}.{name}")

    def persistent_load(self, pid: tuple) -> np.ndarray:
        kind, dtype, key, _device, count = pid
        if kind != "storage":
            raise pickle.UnpicklingError(f"{self.path}: unknown reference {kind!r}")
        raw = self.archive.read(f"{self.root}/data/{key}")
        return np.frombuffer(raw, dtype=dtype, count=count)


def _rebuild_tensor(
    storage: np.ndarray,
    offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    *_ignored: object,
) -> np.ndarray:
    """A tensor as a NumPy array in this machine's byte order, copied out of its storage."""
    view = np.lib.stride_tricks.as_strided(
        storage[offset:],
        shape=size,
        strides=[step * storage.itemsize for step in stride],
    )
    return view.astype(storage.dtype.newbyteorder("="), copy=True)
