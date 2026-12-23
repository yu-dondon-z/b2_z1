"""Exercise a VD24 release with the existing offline MuJoCo rig and numbered camera inputs.

The robot control loop sees the original model, gains, stamps and geometry.
The test changes only a copy of rendered pixels before detector inference.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vd24_r5n"))
import simulation as rig


def run(pipe, advance, dest, job, kind, save):
    name, case, opts, fault = job
    if kind in ("long", "burst", "separate"):
        case = replace(case, stop_s=18.0)
    if kind not in ("clean", "missing"):
        name = name.replace("clean_", kind + "_")
    out = dest / name
    out.mkdir(parents=True, exist_ok=True)
    original = pipe.packet
    history = getattr(pipe.perception, "front_continuity", None)
    if history is not None:
        history.reset()
    rows = []
    wall = None
    if kind in ("wall", "burst", "separate"):
        src = (
            rig.ROOT / "outputs/vd24_board/r5p/live_k72i08i8_full/vision/pairs/00000159/front_latest.png"
        )
        wall = cv2.imread(str(src))
        assert wall is not None and wall.shape == (360, 640, 3)

    def numbered(fm, fi, rm, ri, z):
        seq = fm["sequence"]
        fm = dict(fm, source_frame_number=seq)
        rm = dict(rm, source_frame_number=seq)
        if save and 52 <= seq <= 55:
            (out / f"prior_{seq:03d}.json").write_text(
                json.dumps(dict(fm=fm, rm=rm), default=lambda v: v.tolist())
            )
            assert cv2.imwrite(str(out / f"scene_{seq:03d}.png"), fi)
        changed = False
        # Capture 1..10 covers the standing preview. Change the actual input
        # only during walking. This bypasses no geometry or command checks.
        if seq >= 16:
            if (kind == "wall" and seq in (16, 25)) or (
                kind in ("burst", "separate") and (40 <= seq <= 44 or 55 <= seq <= 56)
            ):
                # Keep the physical trajectory and wall pixels identical.
                # On some turns the full crop covers the projected tape.
                # A second condition ends the crop 20 rows higher.
                fi = cv2.convertScaleAbs(fi, alpha=0.27, beta=8)
                bottom = 272 if kind == "separate" else 292
                if case.road == "right":
                    fi[210:bottom, 174:276] = cv2.flip(wall[210:bottom, 364:466], 1)
                else:
                    fi[210:bottom, 364:466] = wall[210:bottom, 364:466]
                changed = True
            elif kind == "blackout":
                fi = np.zeros_like(fi)
                changed = True
            elif kind == "switch":
                direction = 1 if case.seed % 2 == 0 else -1
                fi = cv2.warpAffine(
                    fi,
                    np.float32([[1, 0, 55 * direction], [0, 1, 0]]),
                    (640, 360),
                    borderMode=cv2.BORDER_REPLICATE,
                )
                changed = True
        if changed:
            assert cv2.imwrite(str(out / f"input_{seq:03d}.png"), fi)
            (out / f"meta_{seq:03d}.json").write_text(json.dumps(fm, default=lambda v: v.tolist()))
        r = original(fm, fi, rm, ri, z)
        if changed:
            assert cv2.imwrite(
                str(out / f"mask_{seq:03d}.png"), pipe.perception.last_front_diagnostic_mask
            )
        f = r["front"]
        diag = f.get("front_filter") or {}
        state = list(history.history) if history is not None else []
        rows.append(
            dict(
                sequence=seq,
                input_sha=sha256(fi.tobytes()).hexdigest(),
                timestamp_type=type(fm["capture_timestamp"]).__name__,
                confirmed=history is not None
                and history is getattr(pipe.perception, "front_continuity", None),
                uv=f.get("waypoints_uv"),
                changed=changed,
                depth_valid=r["rear"]["valid"],
                valid=f["valid"],
                reason=f["reason"],
                history=[t.identity.seq for t in state],
                x=state[-1].x if state else None,
                angle=state[-1].angle if state else None,
                diag=diag,
            )
        )
        return r

    try:
        with patch.object(pipe, "packet", numbered):
            rig.run_case(pipe, advance, dest, (name, case, opts, fault), save)
    finally:
        (out / "inputs.json").write_text(json.dumps(rows, indent=1, allow_nan=False))
    summary = out / "summary.json"
    result = json.loads(summary.read_text())
    result.update(input_test=kind, changed_frames=[d["sequence"] for d in rows if d["changed"]])
    summary.write_text(json.dumps(result, indent=1, allow_nan=False))
    if history is not None:
        assert any(
            d["sequence"] >= 13 and len(d["history"]) == 3 for d in rows
        ), "missing paired image history in motion"
    if kind in ("blackout", "switch", "wall", "burst", "separate"):
        assert any(d["changed"] for d in rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("names", nargs="+")
    a.add_argument("--save", action="store_true")
    args = a.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rig.r5k_sim.verify_inputs()
    jobs = {job[0]: job for job in rig.matrix()}
    with TemporaryDirectory() as build, torch.inference_mode():
        pipe = rig.use_bundle(args.folder.resolve())
        advance = rig.baseline.replay.native_filter(build)
        for name in args.names:
            kind, idx = name.rsplit("_", 1)
            if kind not in (
                "clean",
                "missing",
                "blackout",
                "switch",
                "wall",
                "long",
                "burst",
                "separate",
            ):
                raise ValueError(name)
            key = ("missing_" if kind == "missing" else "clean_") + idx
            run(pipe, advance, args.dest, jobs[key], kind, args.save)
