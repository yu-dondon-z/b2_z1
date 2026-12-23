"""Second measurement of the end rim by sampling the circumference in world coordinates."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import mujoco as mj
from paths import BASE, OUT, read, save, table
import experiment as ex


def verify():
    angles = np.arange(512) * (2 * np.pi / 512)
    circle = 0.028 * np.column_stack([np.cos(angles), np.sin(angles)])
    groups = []
    # The recording rig keeps complete pose trajectories for cases 00, 04 and 09.
    with TemporaryDirectory() as tmp:
        for scene in ("end", "recent", "shorter", "longer", "heavier", "lighter"):
            model = ex.physical.kit.physical(ex.physical.scene(scene), Path(tmp))
            state = mj.MjData(model)
            tube = ex.physical.kit.TUBE
            np.testing.assert_allclose(model.geom(tube).size[:2], [0.028, 0.55])
            for root, tag in [(BASE, "line1"), (BASE, "depth1"), (OUT, "steady1")]:
                directory = root / f"pair_{tag}/{scene}/{tag}/offset_+0"
                for i in [0, 4, 9]:
                    p = directory / f"long_{i:02d}"
                    with np.load(p / "qpos.npz") as f:
                        q = f["qpos"]
                        assert float(f["fps"]) == 25.0
                    with np.load(p / "contacts.npz") as data:
                        t = data["t"][::4]
                        gap = data["gap"][::4]
                        tip = data["tip"][::4]
                    assert len(gap) == len(q) == len(t)
                    calc = np.empty(len(q))
                    check = np.empty_like(tip)
                    for j, pose in enumerate(q):
                        state.qpos[:] = pose
                        mj.mj_fwdPosition(model, state)
                        center = state.site("tool_tcp").xpos
                        check[j] = center
                        R = state.geom(tube).xmat.reshape(3, 3)
                        calc[j] = center[2] + np.min(circle @ R[2, :2])
                    # Only the actual work interval has the outlet lower than
                    # the other end. During folding the minimum can switch.
                    use = (t >= 0.0) & (t < read(p / "summary.json")["stop_s"])
                    mismatch = float(1000.0 * np.max(abs(check[use] - tip[use])))
                    err = float(1000.0 * np.max(abs(calc[use] - gap[use])))
                    assert err < 0.00054 and mismatch < 0.001, (p, err, mismatch)
                    groups.append(
                        dict(
                            model=tag,
                            scene=scene,
                            case=i,
                            poses=int(use.sum()),
                            tip_max_mm=mismatch,
                            rim_max_mm=err,
                        )
                    )
    result = dict(
        trials=len(groups),
        poses=sum(v["poses"] for v in groups),
        rim_max_mm=max(v["rim_max_mm"] for v in groups),
        center_max_mm=max(v["tip_max_mm"] for v in groups),
    )
    save(OUT / "geometry_check.json", result)
    table(OUT / "geometry_check.csv", groups)
    print(result)


if __name__ == "__main__":
    verify()
