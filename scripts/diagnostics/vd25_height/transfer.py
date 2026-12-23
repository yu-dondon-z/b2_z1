"""Isolated simulation, applying registered dropout patterns to auxiliary depth only."""

import runpy
import sys
from unittest.mock import patch
import cv2
import numpy as np
from paths import OUT, HERE, digest, read, save
from rim_sensor import paper

MODES = ("pattern", "permuted", "defocus", "combined")
OPTICS = OUT / "optics"
META = OPTICS / "meta.json"


def warp(artifact, original, depth):
    # Place holes at the same relative height and within-row position on
    # the unperturbed paper. Leave background, numeric depth and RGB intact.
    mask, last = paper(original)
    y, x = np.nonzero(mask[: last + 1])
    line = mask[: last + 1]
    left = line.argmax(1)
    right = line.shape[1] - 1 - line[:, ::-1].argmax(1)
    source_rows = np.minimum((y + 0.5) * len(artifact) // len(line), len(artifact) - 1).astype(int)
    present = artifact != 0
    begin = present.argmax(1)
    end = present.shape[1] - 1 - present[:, ::-1].argmax(1)
    frac = (x - left[y] + 0.5) / (right[y] - left[y] + 1)
    cols = begin[source_rows] + np.floor((end[source_rows] - begin[source_rows] + 1) * frac).astype(int)
    src = artifact[source_rows, cols]
    # Tiny interior gaps in the colour segmentation have no depth label.
    # They are left unchanged, as are any already-invalid simulated pixels.
    live = (depth[y, x] > 0.15) & (depth[y, x] < 1.2) & np.isfinite(depth[y, x])
    return y[live], x[live], src[live] == 1


class Transfer:
    def __init__(self, index):
        a = read(META)
        assert a["library"] == digest(OPTICS / "library.npz")
        assert a["source"] == digest(HERE / "optical.py")
        with np.load(OPTICS / "library.npz", allow_pickle=False) as raw:
            self.items = {int(k): raw[k] for k in raw.files}
        self.sequences = a["sequences"]
        assert len(self.sequences) == 29 and list(self.items) == self.sequences
        self.sigmas = a["sigma_by_frame"]
        self.index = index
        self.history = []

    def apply(self, mode, seq, z, im, meta):
        assert mode in MODES and meta["sequence"] == seq
        key = self.sequences[(seq - 11 + 7 * self.index) % len(self.sequences)]
        record = dict(seq=seq, pattern=key, sigma=0.0, candidates=0, removed=0)
        depth = z
        if mode != "defocus":
            try:
                y, x, holes = warp(self.items[key], im, z)
            except ValueError:
                record["mask_missing"] = True
            else:
                n = int(holes.sum())
                if mode == "permuted":
                    rng = np.random.default_rng(512400 + seq + self.index * 500)
                    holes = rng.permutation(holes)
                assert holes.sum() == n
                depth = z.copy()
                depth[y[holes], x[holes]] = 0.0
                record.update(candidates=len(y), removed=n)
        image = im
        if mode in ("defocus", "combined"):
            record["sigma"] = self.sigmas[str(key)]
            image = cv2.GaussianBlur(im, (0, 0), record["sigma"])
        self.history.append(record)
        return depth, image, meta


if __name__ == "__main__":
    import trial, assist
    from campaign import folder

    tag, scene, i, off, group, mode, roads = sys.argv[1:]
    assert tag == "trim2" and group == "transfer_" + mode + "_trim2" and mode in MODES
    p = folder((tag, scene, int(i), int(off), group, mode, int(roads)))
    mapping = Transfer(int(i))
    previous = trial.identity

    def identity(*args):
        out = previous(*args)
        for name in ("transfer.py", "optical.py"):
            out["code"][name] = digest(HERE / name)
        out["optics"] = digest(META)
        return out

    with patch.object(assist, "perturb", mapping.apply), patch.object(trial, "identity", identity):
        runpy.run_path(str(HERE / "stabilized.py"), run_name="__main__")
    save(p / "transfer.json", mapping.history)
