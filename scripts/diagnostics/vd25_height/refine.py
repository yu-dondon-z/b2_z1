"""Compare the fixed offline local contour pass against the unchanged trim2."""

import runpy
import sys
from unittest.mock import patch
from paths import HERE, digest, save
from transfer import Transfer, META
from local_mask import correct

if __name__ == "__main__":
    import trial, assist
    from campaign import folder

    tag, scene, i, off, group, mode, roads = sys.argv[1:]
    assert tag == "trim2" and group == "refine_" + mode + "_trim2"
    assert mode in ("normal", "defocus", "combined")
    p = folder((tag, scene, int(i), int(off), group, mode, int(roads)))
    mapping = Transfer(int(i))
    previous = trial.identity

    def identity(*args):
        out = previous(*args)
        for name in ("transfer.py", "optical.py", "local_mask.py", "refine.py"):
            out["code"][name] = digest(HERE / name)
        out["optics"] = digest(META)
        return out

    def process(mode, seq, z, im, meta):
        if mode == "normal":
            mapping.history.append(dict(seq=seq, pattern=None, sigma=0.0, candidates=0, removed=0))
        else:
            z, im, meta = mapping.apply(mode, seq, z, im, meta)
        new, why = correct(im)
        mapping.history[-1]["decision"] = why
        return z, new, meta

    with patch.object(assist, "perturb", process), patch.object(trial, "identity", identity):
        runpy.run_path(str(HERE / "stabilized.py"), run_name="__main__")
    save(p / "transfer.json", mapping.history)
