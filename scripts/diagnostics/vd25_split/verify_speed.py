"""Check the Z1 speed feature contract, the frozen comparison actor and kinematics."""

import sys
import numpy as np
import torch
import json
from batch import Batch, design, timings, WORK, SNAP, mj
from speed import SpeedPolicy, Velocity, load, source, HISTORY, TUNE, matrices, bake_columns
from policy import LEGS, ARM, Split
from verify_split import compare_rig, exact_transfer


def kinematics():
    rng = np.random.default_rng(4498)
    snap = np.load(SNAP / "end.npz")
    m = mj.MjModel.from_binary_path(str(SNAP / "end.mjb"))
    sensor = Velocity(snap["q0"]).double()
    d = mj.MjData(m)
    order = np.array([0, 3, 6, 9, 1, 4, 7, 10, 12, 2, 5, 8, 11, 13, 14, 15, 16, 17])
    jac = np.empty((3, 24))
    worst = np.zeros(4)
    for i in range(100):
        d.qpos[:] = snap["qpos"]
        d.qpos[7:] += rng.uniform(-0.23, 0.23, 18)
        d.qvel[:] = rng.normal(0.0, 1.0, 24)
        mj.mj_forward(m, d)
        q = torch.from_numpy(d.qpos[7 + order][None, :])
        qd = torch.from_numpy(d.qvel[6 + order][None, :])
        foot, vf, w = sensor.feet(q, qd)
        tip, vt = sensor.nozzle(q, qd)
        R = d.body("base_link").xmat.reshape(3, 3)
        err = np.zeros(4)
        err[0] = np.max(abs((d.site_xpos[int(snap["tcp"])] - d.qpos[:3]) @ R - tip[0].numpy()))
        err[1] = np.max(abs((d.geom_xpos[snap["feet"]] - d.qpos[:3]) @ R - foot[0].numpy()))
        mj.mj_jacSite(m, d, jac, None, int(snap["tcp"]))
        err[2] = np.max(abs((jac[:, 6:] @ d.qvel[6:]) @ R - vt[0].numpy()))
        for ix, idx in enumerate(snap["feet"]):
            mj.mj_jacGeom(m, d, jac, None, int(idx))
            err[3] = max(err[3], np.max(abs((jac[:, 6:] @ d.qvel[6:]) @ R - vf[0, ix].numpy())))
        worst = np.maximum(worst, err)
    assert worst.max() < 1.0e-6, worst
    return worst.tolist()


def check_speed(tag):
    meta = source(tag)
    model = load(WORK / "models" / tag)
    off = load(WORK / "models" / (tag + "_off"))
    for k, weight in model.state_dict().items():
        assert torch.equal(weight, off.state_dict()[k]), k
    assert model.active and not off.active
    assert not model.randomize and model.fitted and off.fitted
    weights = model.state_dict()
    assert list(weights["actor.legs.0.weight"].shape) == [512, 63]
    assert list(weights["actor.arm.0.weight"].shape) == [512, 73]
    assert torch.linalg.matrix_rank(weights["actor.arm.0.weight"][:, 70:]) == 3
    assert not weights["actor.legs.0.weight"].data_ptr() == weights["actor.arm.0.weight"].data_ptr()
    b = Batch(20, 4)
    d = design(20, 468)
    e = timings(d, 275, 85, b.noise)
    x = b.reset(d)
    h = torch.zeros(20, HISTORY)
    parent = Split(meta["lateral_arm"]).set_weights(meta["weights"])
    tune = meta.get("tuned", np.zeros(TUNE))
    bake_columns(parent, tune)
    fit = SpeedPolicy(np.tile(meta["weights"], (20, 1)), meta["lateral_arm"], 20)
    arm_gain, leg_gain = matrices()
    coeff = torch.as_tensor(tune, dtype=torch.float32)
    fit.actor.leg_gain[0] = 1.0 + coeff @ leg_gain
    fit.actor.arm_gain[0] = 1.0 + coeff @ arm_gain
    fit.adapter[:] = torch.as_tensor(meta["speed_weights"])
    a0 = a1 = 0.0
    changed = 0
    saturated = 0
    for i in range(len(e)):
        t = torch.tensor(x)
        pair, next_h, report = model(t, h)
        muted, _, _ = off(t, h)
        expected, _ = parent(t, h[:, :12])
        candidate, _, _ = fit(t, h)
        a0 = max(a0, (expected - muted).abs().max().item())
        a1 = max(a1, (candidate - pair).abs().max().item())
        assert torch.equal(muted[:, :, LEGS], pair[:, :, LEGS])
        changed += int((muted[:, :, ARM] != pair[:, :, ARM]).any(2).sum())
        # Change tool pose, history of the tool, angular feedback of axes
        # 1/5/6, image tangent and velocity-loop state at the same time.
        alt = t.clone()
        alt[:, 3:10] += 0.025
        alt[:, 71:74] = torch.tensor([0.92, 0.392, 0.0])
        other = h.clone()
        other[:, [4, 5, 10, 11]] += 0.04
        other[:, 12:] += 0.1
        if meta["lateral_arm"] == 0.0:
            for s in (16, 34, 52):
                alt[:, [s + 8, s + 16, s + 17]] -= 0.1
        new, _, _ = model(alt, other)
        assert torch.equal(new[:, :, LEGS], pair[:, :, LEGS])
        for j in range(3):
            gains = report[:, 16:].clone()
            gains[:, j] += 0.05
            perturbed, _ = model.actor(torch.cat((t, gains), dim=1), h[:, :12])
            assert torch.equal(perturbed[:, :, LEGS], pair[:, :, LEGS])
            assert not torch.equal(perturbed[:, :, ARM], pair[:, :, ARM])
        assert report[:, 16].abs().max() <= 1.00001 and report[:, 17].abs().max() <= 1.00001
        assert report[:, 18].abs().max() <= 1.50001
        saturated += int((report[:, 17].abs() >= 0.9999).sum())
        for j in (74, 75, 76):
            invalid = t.clone()
            invalid[:, j] = {74: 0.81, 75: 0.051, 76: 0.0}[j]
            no, nh, nr = model(invalid, h)
            assert not nr[:, 16:].any() and not nh[:, 16].any()
            assert torch.equal(no, muted)
        if i > 5:
            expected_i = torch.pow(0.92, t[:, 75] / 0.02) * h[:, 16] + t[:, 75] * (
                report[:, 1] - report[:, 0]
            ).clamp(-0.25, 0.25)
            expected_i = torch.where(
                report[:, 15] > 0.5, expected_i.clamp(-0.05, 0.05), torch.zeros_like(expected_i)
            )
            torch.testing.assert_close(next_h[:, 16], expected_i, atol=1e-6, rtol=1e-6)
        h = next_h
        x, _ = b.step(model.combine(pair).contiguous().numpy(), e[i])
    assert a0 < 1.0e-4 and a1 < 1.0e-4 and changed > 2000, (a0, a1, changed)
    return dict(
        n=20 * len(e),
        changed_pairs=changed,
        leg_change=0.0,
        off_abs_max=a0,
        export_abs_max=a1,
        saturated=saturated,
        arm_columns_norm=weights["actor.arm.0.weight"][:, 70:].norm(dim=0).tolist(),
        invalid_tests=3 * 20 * len(e),
        leg_width=63,
        arm_width=73,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    from scores import m

    m.verify()
    with torch.inference_mode():
        report = dict(kinematic_max=kinematics(), rig=compare_rig(), transfer=exact_transfer())
        for tag in sys.argv[1:]:
            report[tag] = check_speed(tag)
    print(json.dumps(report, indent=1))
    (WORK / ("verify_speed_" + sys.argv[-1] + ".json")).write_text(json.dumps(report, indent=1))
