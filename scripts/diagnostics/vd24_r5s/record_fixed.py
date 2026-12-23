"""Collect video poses only, checking all prior 468 decisions are reproduced."""

from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import json
import numpy as np
from closed import BUNDLE, load, sim, rig, vt, WORK
from screen import BUNDLE as original
from contact import observe
import archive


def main():
    version = sys.argv[1]
    assert version in ("original", "r5s")
    where = WORK / "review" / version
    where.mkdir(parents=True, exist_ok=True)
    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()

    def cpu_only(*args, **kw):
        return vt.sim.Pipeline("cpu", load_actor=False)

    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        with patch.object(rig.baseline.sim, "detector", cpu_only):
            pipe = sim.use_bundle(original)[0] if version == "original" else load(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        dest = WORK / "review"
        origin = archive.DEST
        (dest / "packets.json").write_bytes((origin / "packets.json").read_bytes())
        with patch.object(archive, "DEST", dest), observe(vt, where, True):
            archive.fixed(pipe, advance, version, 8, 0.70)
        f = where / "replay/packets_08_070_1.npz"
        with np.load(f) as a, np.load(origin / version / "replay" / f.name) as b:
            for k in a:
                np.testing.assert_array_equal(a[k], b[k])
            assert len(a["t"]) == 468
        info = json.loads(f.with_suffix(".json").read_text())
        (where / "summary.json").write_text(json.dumps(info, indent=1))
        print(version, "468 decisions verified", flush=True)


if __name__ == "__main__":
    main()
