"""Independent CPU training replicas. Uses MuJoCo dynamics, a fitted camera model and a delay queue.
The fast simulator approximates the command chain. It is never used to certify the final policy.
"""

from pathlib import Path
import ctypes as ct
import os
import subprocess
from hashlib import sha256
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "outputs/vd25_split_20261222"
TRAIN = WORK / "training"
SNAP = TRAIN / "snapshots"
B = ROOT / "outputs/vd24_board/r5s_20261222/offline/vd24_pc4_20261222_r5s"
SCENES = ("end", "recent", "shorter", "longer", "lighter", "heavier")
LAYOUT = (
    "qpos qvel tmp ctrl force state inputs bias prior kp kd preview start q0 limits feet tube tcp".split()
)


def compile_cpp():
    path = Path(mj.__file__).parent
    assert mj.__version__ == "3.2.3"
    cpp = Path(__file__).resolve().with_name("arena.cpp")
    replay = cpp.parent.parent / "vd24_reference_replay.cpp"
    h = B / "native/reference_unfold.h"
    lib = path / "libmujoco.so.3.2.3"
    fn = (
        "env_"
        + sha256(cpp.read_bytes() + h.read_bytes() + replay.read_bytes() + lib.read_bytes()).hexdigest()[
            :12
        ]
        + ".so"
    )
    dest = TRAIN / fn
    if not dest.exists():
        tmp = dest.with_name(str(os.getpid()) + "_" + fn)
        subprocess.run(
            [
                "g++",
                "-Wall",
                "-O3",
                "-fopenmp",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-I" + str(path / "include"),
                "-I" + str(h.parent),
                str(cpp),
                str(replay),
                str(lib),
                "-Wl,-rpath," + str(path),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(dest)
    env = ct.CDLL(str(dest))
    I, P = ct.c_int, ct.c_void_p
    env.create_env.argtypes = [I]
    env.create_env.restype = P
    env.delete_env.argtypes = [P]
    env.submitted.argtypes = [P, I, P]
    env.initialize.argtypes = [P, I, I, P, P, I, P, P]
    env.simulate.argtypes = [P, I, I, P, P, P, P]
    for name in ("delete_env", "initialize", "simulate", "submitted"):
        getattr(env, name).restype = None
    return env


def pack(snap):
    data = np.concatenate([snap[k].ravel() for k in LAYOUT])
    assert data.shape == (284,) and np.isfinite(data).all()
    return data


def design(n, seed, training=1.0):
    """Build matched draws for all candidate policies including different camera ages and inertia."""
    rng = np.random.default_rng(seed)

    def un(a, b):
        return rng.uniform(a, b, n)

    k = rng.choice([0, 0, 0, 0, 1, 1, 2, 3, 3, 4, 5], size=n)
    lag = rng.integers(140, 201, size=n)
    period = rng.integers(125, 166, size=n)
    angles = np.deg2rad(un(-3.2, 3.2)) * training
    bias = un(-0.085, 0.085) * training
    x = np.linspace(-3.0, 8.0, 1101)[None, :]
    u = np.maximum(0.0, x - un(-0.9, 0.35)[:, None])
    freq = un(1.05, 2.1)[:, None]
    gain = rng.choice([-1.0, 1.0], size=n) * un(0.12, 0.37) * training * (un(0.0, 1.0) > 0.20)
    road = gain[:, None] * (1.0 - np.cos(u * freq)) / freq**2
    return dict(
        k=k,
        lag=lag,
        period=period,
        first=rng.integers(1, period + 1),
        delay=rng.integers(0, 9, size=n),
        arm=rng.integers(54, 69, size=n),
        mu=rng.choice([0.45, 0.7, 0.85, 1.0, 1.0, 1.0], size=n),
        angle=angles,
        bias=bias,
        road=road,
        noise=un(0.6, 1.45),
    )


def repeat(draw, count):
    return {k: np.concatenate([v] * count) for k, v in draw.items()}


def timings(draw, horizon, seed, noise):
    rng = np.random.default_rng(seed)
    n = len(draw["k"])
    exe = np.empty((horizon, n, 6), np.float32)
    edge = np.rint(rng.uniform(-0.60, 0.65, size=(horizon + 1, n)))
    edge[0] = 0
    exe[:, :, 0] = 10 + np.diff(edge, axis=0) + rng.binomial(1, 0.023, size=(horizon, n)) * 10
    exe[:, :, 1] = rng.integers(1, 5, size=(horizon, n))
    exe[:, :, 2:] = noise[rng.integers(len(noise), size=(horizon, n))] * draw["noise"][None, :, None]
    return exe


class Batch:
    def __init__(self, n, threads=12):
        self.N = n
        self.threads = max(1, min(n, threads))
        self.snap = [dict(np.load(SNAP / (name + ".npz"))) for name in SCENES]
        self.packed = np.stack(list(map(pack, self.snap)))
        self.library = compile_cpp()
        self.models = {}
        self.data = [mj.MjData(self.model(0, 1.0)) for i in range(n)]
        self.d = np.array([v._address for v in self.data], np.uintp)
        self.x = np.zeros((n, 77), np.float32)
        self.y = np.zeros((n, 36), np.float32)
        self.weights = np.load(TRAIN / "camera.npy")
        self.noise = np.load(TRAIN / "noise.npy")
        assert self.weights.shape == (4, 12) and self.noise.shape[1] == 4
        self.arena = self.library.create_env(n)

    def model(self, k, mu):
        key = (int(k), float(mu))
        if key not in self.models:
            m = mj.MjModel.from_binary_path(str(SNAP / (SCENES[k] + ".mjb")))
            s = self.snap[k]
            m.geom_friction[[int(s["floor"])] + s["feet"].tolist(), 0] = mu
            assert m.nq == 25 and m.nv == 24 and m.nu == 18 and m.opt.timestep == 0.002
            if self.models:
                ref = next(iter(self.models.values()))
                for a in (
                    "nbody",
                    "ngeom",
                    "nbuffer",
                    "narena",
                    "nM",
                    "nD",
                    "nsite",
                    "nplugin",
                    "nuser_body",
                    "nuserdata",
                ):
                    assert getattr(ref, a) == getattr(m, a), a
            self.models[key] = m
        return self.models[key]

    def reset(self, draw):
        self.y.fill(0.0)
        self.x.fill(0.0)
        k = draw["k"]
        assert k.shape == (self.N,)
        m = np.asarray([self.model(i, mu)._address for i, mu in zip(k, draw["mu"])], np.uintp)
        params = self.packed[k].copy()
        params[:, 1] += draw["bias"]
        a = draw["angle"] / 2
        w, x, y, z = params[:, 3:7].copy().T
        c, b = np.cos(a), np.sin(a)
        params[:, 3:7] = np.stack((w * c - z * b, x * c - y * b, y * c + x * b, z * c + w * b), axis=1)
        queue = np.stack([draw[v] for v in ("delay", "arm", "period", "lag", "first")], axis=-1)
        assert (queue >= 0).all() and (queue[:, :2] < 128).all()
        assert ((queue[:, 2] + queue[:, 3] + 25) < 512).all()
        assert ((queue[:, 4] > 0) & (queue[:, 4] <= queue[:, 2])).all()
        frame = np.broadcast_to(self.weights.reshape(1, -1), (self.N, self.weights.size))
        p = np.ascontiguousarray(np.column_stack((params, frame, draw["road"], queue)), np.float64)
        assert p.shape == (self.N, 284 + 48 + 1101 + 5) and np.isfinite(p).all()
        self.library.initialize(
            self.arena,
            self.N,
            self.threads,
            m.ctypes.data,
            self.d.ctypes.data,
            p.shape[1],
            p.ctypes.data,
            self.x.ctypes.data,
        )
        return self.x

    def step(self, act, ext):
        assert act.shape == (self.N, 18) and ext.shape == (self.N, 6)
        assert act.dtype == ext.dtype == np.float32 and act.flags.c_contiguous and ext.flags.c_contiguous
        self.library.simulate(
            self.arena,
            self.N,
            self.threads,
            act.ctypes.data,
            ext.ctypes.data,
            self.x.ctypes.data,
            self.y.ctypes.data,
        )
        return self.x, self.y

    def submitted(self, i):
        assert 0 <= i < self.N
        buf = np.empty((3, 18))
        self.library.submitted(self.arena, i, buf.ctypes.data)
        return buf

    def __del__(self):
        if getattr(self, "arena", None):
            self.library.delete_env(self.arena)
            self.arena = None


if __name__ == "__main__":
    e = Batch(8)
    d = design(8, 1)
    print(e.reset(d)[0, :16])
    print(e.step(e.x[:, 52:70].copy(), timings(d, 1, 22, e.noise)[0])[1][0])
