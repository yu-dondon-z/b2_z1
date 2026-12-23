"""Capture registered sensor crops during a frozen line1 run. No policy feedback."""

from contextlib import contextmanager
from unittest.mock import patch
import json, sys
import numpy as np
from experiment import WORK, main


@contextmanager
def hook(destination):
    import vd24_mount

    destination.mkdir(parents=True, exist_ok=False)
    original = vd24_mount.FloorSession.process

    def sample(self, packet_fn, fm, fi, rm, ri, depth, sensor):
        packet, meta = original(self, packet_fn, fm, fi, rm, ri, depth, sensor)
        seq = int(meta["sequence"])
        if packet.get("valid") and seq >= 12:
            rear = packet["rear"]
            info = dict(meta=meta, plane=rear["ground_plane_b"], t=meta["capture_timestamp"])
            np.savez_compressed(
                destination / f"{seq:04d}.npz",
                meta=json.dumps(info, default=lambda x: x.tolist()),
                z=depth[:190, 120:520].copy(),
                image=ri[:190, 120:520].copy(),
            )
        return packet, meta

    with patch.object(vd24_mount.FloorSession, "process", sample):
        yield


if __name__ == "__main__":
    import experiment

    old = experiment.run_closed

    def collect(pipe, advance, tag, scene, i, offset, dest):
        with hook(WORK / "probes" / scene / str(i)):
            old(pipe, advance, tag, scene, i, offset, dest)

    with patch.object(experiment, "run_closed", collect):
        assert sys.argv[1] == "probe_closed"
        main()
