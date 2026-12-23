"""PI feedback contract, including isolation, state reset and zero transfer."""

import sys, json
import torch
import numpy as np
from line import PIActor, projection, LINE_STATE
from speed import source, load
from policy import WORK, LEGS, ARM
from verify_speed import kinematics
from batch import Batch, timings, design


def main(tag):
    active, speed_off, line_off, neither = [
        load(WORK / "models" / (tag + s)) for s in ("", "_off", "_noline", "_neither")
    ]
    parent = source(tag)["training"]["parent"]
    base = load(WORK / "models" / parent)
    a = active.state_dict()
    for alt in (speed_off, line_off, neither):
        assert all(torch.equal(w, alt.state_dict()[k]) for k, w in a.items())
    assert active.active and active.line_active and not speed_off.active and speed_off.line_active
    assert line_off.active and not line_off.line_active and not neither.active and not neither.line_active
    assert a["actor.arm.0.weight"].shape == (512, 81)
    assert a["actor.legs.0.weight"].shape == (512, 63)
    assert not active.randomize
    b = Batch(18, 4)
    d = design(18, 1150)
    x = b.reset(d)
    h = torch.zeros(18, LINE_STATE)
    h0 = torch.zeros(18, 17)
    model = PIActor(source(parent), 18)
    model.projection[:] = projection(torch.as_tensor(source(tag)["line_weights"])).expand(18, 8, 8)
    err = zero = 0.0
    sequence = timings(d, 257, 330, b.noise)
    changed = [0, 0]
    gaperr = []
    invalid = 0
    y = None
    features = np.zeros(11)
    for i, e in enumerate(sequence):
        z = torch.from_numpy(x)
        p, new, r = active(z, h)
        fit, _, _ = model(z, h)
        zero_out, _, _ = line_off(z, h)
        ref, h0, _ = base(z, h0)
        err = max(err, float(abs(p - fit).max()))
        zero = max(zero, float(abs(zero_out - ref).max()))
        alt = z.clone()
        alt[:, 3:10] += 0.013
        alt[:, 71:74] = torch.tensor([0.92, 0.392, 0.0])
        u = h.clone()
        u[:, 12:] += 0.033
        test, _, _ = active(alt, u)
        assert torch.equal(p[:, :, LEGS], test[:, :, LEGS])
        for m, ab in enumerate((speed_off, line_off)):
            a1, _, _ = ab(z, h)
            assert torch.equal(p[:, :, LEGS], a1[:, :, LEGS])
            changed[m] += int((p[:, :, ARM] != a1[:, :, ARM]).any(2).sum())
        if i % 16 == 0:
            for j in range(11):
                loop = r[:, 16:27].clone()
                loop[:, j] += 0.025
                probe, _ = active.actor(torch.cat((z, loop), dim=1), h[:, :12])
                assert torch.equal(p[:, :, LEGS], probe[:, :, LEGS])
                features[j] = max(features[j], float((p[:, :, ARM] - probe[:, :, ARM]).abs().max()))
        assert not torch.any(new[:, 17:20].abs() > 0.080001) and not torch.any(new[:, 16].abs() > 0.050001)
        for j in (74, 75, 76):
            bad = z.clone()
            bad[:, j] = {74: 0.81, 75: 0.05, 76: 0.0}[j]
            test, hb, r0 = active(bad, h)
            assert not torch.any(hb[:, 16:20]) and not torch.any(r0[:, 16:27])
            assert torch.equal(test, neither(z, h)[0])
            invalid += len(z)
        if i > 145 and y is not None:
            use = (d["k"] == 0) & (y[:, 0] == 0.0)
            gaperr.extend(abs(y[use, 4] - r[use, 27].numpy()))
        h = new
        x, y = b.step(active.combine(p).contiguous().numpy(), e)
    assert zero < 1e-4 and err < 1e-4 and min(changed) > 1000
    assert (features > 0).all(), features
    return dict(
        arm_width=81,
        leg_width=63,
        source=parent,
        observations=len(sequence) * 18,
        invalid_tests=invalid,
        max_arm_effect_per_channel=features.tolist(),
        changed_pairs=changed,
        leg_change=0.0,
        nominal_height_estimate_p95=float(np.percentile(gaperr, 95)),
        warmstart_abs_max=zero,
        export_abs_max=err,
        kinematic_errors=kinematics(),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(), torch.jit.optimized_execution(False):
        r = main(sys.argv[1])
    (WORK / ("verify_" + sys.argv[1] + ".json")).write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=1))
