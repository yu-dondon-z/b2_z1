"""Exercise the packaged R5S registration gate through the full vision/control loop."""

import json
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from physical import run, WORK, sim, rig
from closed import BUNDLE, load, registered


@contextmanager
def inject(name):
    from vd24_mount import HoverCamera

    capture = HoverCamera.capture

    def probe(self, packet_fn, fm, fi, rm, ri, z, sensor, since):
        seq = rm["sequence"]
        if name == "missing_static":
            z = np.zeros_like(z)
        if name == "moving_static" and seq <= 10:
            sensor = dict(sensor, gyro_b=np.array([0.12, 0.0, 0.0]))
        if name == "arm_unsteady":
            rates = np.asarray(sensor["qd"]).copy()
            rates[8] = 0.16
            sensor = dict(sensor, qd=rates)
        if name == "old_static":
            sensor = dict(sensor, b2_receipt=rm["capture_timestamp"] - 0.05)
        if name == "verification_depth" and seq == 6:
            z = z + 0.070
        if name == "missing_moving" and seq >= 25:
            z = np.zeros_like(z)
        if name == "misaligned" and seq >= 25:
            sensor = dict(sensor, gravity_b=np.array([0.1, 0.0, -np.sqrt(0.99)]))
        if name == "camera_reset" and seq >= 25:
            generation = int(rm["capture_generation"]) + 1
            fm = dict(fm, capture_generation=generation)
            rm = dict(rm, capture_generation=generation)
        try:
            return capture(self, packet_fn, fm, fi, rm, ri, z, sensor, since)
        except ValueError as exc:
            # Same lack of a usable pair as an invalid worker message.
            p = packet_fn(fm, fi, rm, ri, z)
            rear = dict(p["rear"], valid=False, reason=str(exc))
            return (
                dict(
                    p, valid=False, rear=rear, r5s_floor=dict(state="rejected", count=0, reason=str(exc))
                ),
                rm,
            )

    with patch.object(HoverCamera, "capture", probe):
        yield


def main():
    import sys

    sim.scenes.cv2.setNumThreads(1)
    sim.scenes.torch.set_num_threads(1)
    rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, sim.scenes.torch.inference_mode():
        pipe = load(BUNDLE)
        advance = rig.baseline.replay.native_filter(build)
        for name in sys.argv[1:]:
            dst = WORK / "faults"
            with inject(name):
                run(pipe, advance, name, "end", 0, dest=dst, mount=registered)
            folder = dst / "end" / name / "offset_+0/long_00"
            r = json.loads((folder / "registration.json").read_text())
            if name in ("misaligned", "missing_moving", "camera_reset"):
                data = json.loads((folder / "summary.json").read_text())
                assert r["calls"] > 0 and data["stop_s"] < 6.0 and data["stop_reason"] != "X"
                assert (
                    data["stop_completed"]
                    and not data["all_contacts"]
                    and data["final_mode"] == "prone_hold"
                )
                print("protected", name, data["stop_reason"], data["stop_s"])
            else:
                assert r["calls"] == 0 and (folder / "error.txt").exists()
                assert all(a.get("state") != "frozen" for a in r["frames"])
                print("refused", name, r["frames"][-1]["reason"])


if __name__ == "__main__":
    main()
