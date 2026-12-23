"""Cross-check the split actors, archive invariants and training dynamics without a robot."""

import argparse
from tempfile import TemporaryDirectory
import numpy as np
import json
import torch
from batch import Batch, design, timings, WORK, B, mj
from policy import Split, digest, ARM, LEGS, MEM, ACTOR_HASH, deployment


def check_io(tag):
    folder = WORK / "models" / tag
    meta = json.loads((folder / "model.json").read_text())
    assert digest(B / "policy.pt") == ACTOR_HASH == meta["source_hash"]
    assert meta["simulation_only"] and not meta["live_entry_available"]
    assert not json.loads((B / "profile.json").read_text())["live_entry_available"]
    p = folder / "policy.pt"
    assert digest(p) == meta["sha256"]
    actor = torch.jit.load(str(p)).eval()
    assert actor.legs._modules["0"].weight.shape == (512, 63)
    assert actor.arm._modules["0"].weight.shape == (512, 70)
    rng = np.random.default_rng(7729)
    e = Batch(16, 4)
    d = design(e.N, 1909)
    x = e.reset(d)
    h = torch.zeros(e.N, MEM)
    z = Split(meta.get("lateral_arm", 1.0)).set_weights(meta["weights"])
    traces = timings(d, 200, 731, e.noise)
    err = 0.0
    changed = 0
    delta = 0.0
    for i in range(len(traces)):
        a = torch.from_numpy(x)
        both, h0 = actor(a, h)
        other = a.clone()
        other[:, 3:10] += torch.from_numpy(rng.uniform(-0.12, 0.12, size=(len(a), 7)).astype("f"))
        nh = h.clone()
        nh[:, 4] += 2.0
        nh[:, 10] -= 2.0
        alt, h1 = actor(other, nh)
        assert torch.equal(both[:, :, LEGS], alt[:, :, LEGS]), "tool target leaked to the leg actions"
        changed += int((both[:, :, ARM] != alt[:, :, ARM]).any(2).sum().item())
        delta = max(delta, float((both[:, :, ARM] - alt[:, :, ARM]).abs().max()))
        py, pyh = z(a, h)
        err = max(err, float((py - both).abs().max()), float((pyh - h0).abs().max()))
        h = h0
        x, y = e.step(actor.combine(both).contiguous().numpy(), traces[i])
    assert err < 1e-5 and changed > e.N * 10
    fn = deployment(folder)
    for invalid in (np.zeros(69), np.full(70, np.nan)):
        try:
            fn(None, invalid, None, 1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("bad input was accepted")
    return dict(
        sha256=digest(p),
        observations=e.N * len(traces),
        direct_leg_target_effect=0.0,
        arm_pairs_changed=changed,
        arm_max_change=delta,
        max_reloaded_abs=err,
    )


def exact_transfer():
    base = torch.jit.load(str(B / "policy.pt"), map_location="cpu").eval()
    model = Split()
    torch.manual_seed(579)
    x = 0.18 * torch.randn(500, 71)
    x[:, 0] = 0.2 * torch.rand(500)
    x[:, 1] = 0.0
    x[:, 2] = 0.08 * torch.randn(500)
    x[:, 3:10] = torch.tensor([-1.1, 0.0, -0.38, 0.01, -0.53, 0.0, 0.85])
    x[:, 4] = 0.08 * torch.rand(500) - 0.04
    x[:, 70] = torch.rand(500)
    pair, mem = model(x, torch.zeros(500, MEM))
    a = x[:, :70].clone()
    a[:, 0] *= 1.30
    a[:, 2] = (a[:, 2] * 1.10).clamp(-0.31, 0.31)
    a[:, 3:10] = torch.tensor([-1.12, 0.0, -0.40, 0.0, -0.5315, 0.0, 0.8470])
    b = x[:, :70].clone()
    b[:, 4] = (x[:, 4] + 0.018 * x[:, 70]).clamp(-0.08, 0.08)
    b[:, 5] += 0.182 * x[:, 70]
    import live_control as lc

    def twin(t):
        r = base(t)
        refl = torch.from_numpy(np.stack([lc.mirror_observation70(x) for x in t.numpy()]))
        assert torch.equal(refl, model.reflected(t))
        return torch.stack((r, base(refl)), 1)

    expected = twin(a)
    expected[:, :, ARM] = twin(b)[:, :, ARM]
    err = (expected - pair).abs().max().item()
    assert err < 1e-4
    return err


def compare_rig():
    # Independent controllers and MuJoCo states. Both receive the exact same commands.
    from experiment import closed
    from closed import vt

    batch = Batch(1, 1)
    draws = design(1, 85112, 0.0)
    for name, value in dict(k=0, mu=0.70, arm=60, delay=6).items():
        draws[name][:] = value
    x = batch.reset(draws)
    s = batch.snap[0]
    model = batch.model(0, 0.70)
    d = mj.MjData(model)
    d.qpos[:] = s["qpos"]
    d.qvel[:] = s["qvel"]
    d.qacc_warmstart[:] = s["tmp"]
    d.ctrl[:] = s["ctrl"]
    d.actuator_force[:] = s["force"]
    e = Split()
    h = torch.zeros(1, MEM)
    worst = 0.0
    queue = timings(draws, 195, 22, batch.noise)
    with TemporaryDirectory() as build:
        c = closed.rig.baseline.replay.native_filter(build)
        rig = vt.Rig(
            vt.Case(delay_ms=12, lag_ms=120, friction=0.7),
            c,
            model,
            d,
            s["state"].copy(),
            s["inputs"].copy(),
            s["bias"].copy(),
        )
        rig.active = (s["prior"][LEGS], s["kp"][LEGS], s["kd"][LEGS])
        for i in range(len(queue)):
            a, h = e(torch.from_numpy(x), h)
            x, y = batch.step(e.combine(a).contiguous().numpy(), queue[i])
            assert not y[0, 0], (i, y[0, 0])
            q, kp, kd = batch.submitted(0)
            rig.issue(dict(q=q, leg_kp=kp, leg_kd=kd))
            for _ in range(int(queue[i, 0, 0])):
                rig.physics()
            worst = max(worst, np.max(np.abs(batch.data[0].qpos - d.qpos)))
        assert worst < 1e-8, worst
        return dict(ticks=rig.tick, max_state_abs=worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    from scores import m

    m.verify()
    result = {}
    with torch.inference_mode():
        result["rig"] = compare_rig()
        result["transfer"] = exact_transfer()
        for tag in args.tags:
            result[tag] = check_io(tag)
    print(json.dumps(result, indent=1))
    (WORK / ("verify_" + args.tags[-1] + ".json")).write_text(json.dumps(result, indent=1))
