"""Record an independent full-cycle repeat, without changing policy or camera timing."""

import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
import numpy as np
import cv2
from paths import B, OUT, read, save
import trial
from trial import ex
from contextlib import contextmanager
from paths import HERE, digest
from advanced import context


@contextmanager
def record_model(tag):
    if tag == "steady1":
        with context(tag):
            yield
        return
    import advanced
    from stabilized import Gated

    assert tag == "trim2"
    default = trial.identity

    def identity(*args):
        d = default(*args)
        for n in ("trim.py", "stabilized.py", "outline.py"):
            d["code"][n] = digest(HERE / n)
        d.update(clipped_width=True, signed_trim=True, lift_hysteresis=True)
        return d

    with patch.object(advanced, "weight", lambda _: OUT / "models/trim1"), patch.object(
        advanced, "Auxiliary", Gated
    ), patch.object(trial, "identity", identity), context(tag):
        yield


def repeat(group, index=4, tag="steady1"):
    trial.check()
    target = OUT / group / "end" / tag / "offset_+0" / f"long_{index:02d}"
    reference = OUT / ("pair_" + tag) / target.relative_to(OUT / group)
    assert not target.exists()
    pre = []
    frames = []
    default = ex.closed.vt.full.Plant

    class Record(default):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            pre.append(self)

    with TemporaryDirectory() as build, torch.inference_mode(), record_model(tag):
        pipe = ex.closed.load(B)
        advance = ex.closed.rig.baseline.replay.native_filter(build)
        import vd24_mount

        process = vd24_mount.FloorSession.process

        def snapshot(instance, packet_fn, fm, fi, rm, ri, depth, sensor):
            packet, meta = process(instance, packet_fn, fm, fi, rm, ri, depth, sensor)
            frames.append(
                dict(
                    t=rm["capture_timestamp"] - 10.0,
                    seq=rm["sequence"],
                    front=cv2.resize(fi, (320, 240), interpolation=cv2.INTER_AREA),
                    rear=cv2.resize(ri, (320, 240), interpolation=cv2.INTER_AREA),
                )
            )
            return packet, meta

        with patch.object(ex.closed.vt.full, "Plant", Record), patch.object(
            vd24_mount.FloorSession, "process", snapshot
        ):
            trial.run(pipe, advance, tag, "end", index, 0, group, "normal", 0)
    assert len(pre) == 1
    head = pre[0]
    info = read(target / "summary.json")
    assert info["events"] == read(reference / "summary.json")["events"]
    assert info["final_mode"] == "prone_hold" and not info["all_contacts"]
    q = np.asarray(head.frames)
    gap = np.asarray(head.gaps)
    assert len(gap) == len(q) == int(round(info["ready_at"] / 0.002))
    for name in ["qpos", "contacts", "velocity", "feet"]:
        with np.load(target / (name + ".npz")) as a, np.load(reference / (name + ".npz")) as b:
            assert set(a.files) == set(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
    np.savez_compressed(target / "preparation.npz", qpos=q, gap_mm=gap)
    np.savez_compressed(
        target / "cameras.npz", **{k: np.asarray([r[k] for r in frames]) for k in frames[0]}
    )
    save(
        target / "match.json",
        dict(
            reference=reference.relative_to(OUT),
            identical=True,
            pre_ticks=len(q),
            visual_frames=len(frames),
            gap=float(gap.min()),
        ),
    )
    print("match", q.shape, gap.min(), len(frames))


if __name__ == "__main__":
    if "--trim" in sys.argv:
        repeat("repeat_trim", tag="trim2")
    else:
        repeat(sys.argv[1] if len(sys.argv) > 1 else "repeat_full")
