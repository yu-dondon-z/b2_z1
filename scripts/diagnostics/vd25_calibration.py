"""Fixed plant and camera inputs for simulation. No historical camera or operator logs."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

DATA = json.loads(Path(__file__).with_suffix(".json").read_text())


def initial_pose():
    return SimpleNamespace(q=np.array([DATA["q"]]), command=np.array([DATA["command"]]))


def plane_fit():
    return np.array(DATA["v"]), np.array(DATA["w"]), DATA["dd"], np.array(DATA["correction"])


@lru_cache(None)
def setup():
    cameras = {k: np.array(v) for k, v in DATA["cameras"].items()}
    return None, cameras, None, np.asarray(DATA["T"])
