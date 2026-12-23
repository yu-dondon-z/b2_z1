"""Isolated offline Z1-only candidate without auxiliary sleeve measurement."""

from contextlib import contextmanager, nullcontext
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import torch
from paths import OUT, HERE, B, S, digest, save
import trial
from trial import ex, Dispatch, with_speed


@contextmanager
def model(tag, log):
    import vd24_mount as mount

    assert tag == "hold1"
    fn = Dispatch(OUT / "models" / tag)
    assert fn.depth is None
    with patch.object(mount, "paired_actions", fn), with_speed(ex.closed.vt, fn, log):
        yield


def fixed(pipe, advance):
    dest = OUT / "fixed_compare"
    dest.mkdir(exist_ok=True, parents=True)
    packet = S / "archive/packets.json"
    if not (dest / "packets.json").exists():
        (dest / "packets.json").write_bytes(packet.read_bytes())
    assert digest(dest / "packets.json") == digest(packet)
    for delay in (0, 4, 8, 12, 16):
        for mu in (0.45, 0.70, 1.0):
            stem = f"{delay:02d}_{int(round(mu*100)):03d}"
            log = dest / "hold1/sensor" / ("velocity_" + stem)
            assert not log.with_suffix(".npz").exists()
            with patch.object(ex.archive, "DEST", dest), model("hold1", log):
                ex.archive.fixed(pipe, advance, "hold1", delay, mu)


def run(pipe, advance, tag, scene, i, off, group, mode, roads):
    assert tag == "hold1" and (mode == "normal" or mode.startswith("fault_")) and group.isidentifier()
    entry = trial.identity(tag, scene, i, off, group, mode, roads)
    entry.update(actor=digest(OUT / "models" / tag / "policy.pt"), weights=tag, check_width=False)
    for name in ("blind.py", "neutral.py", "residual.py"):
        entry["code"][name] = digest(HERE / name)
    if mode.startswith("fault_"):
        from faults import inject
    with patch.object(ex, "model", model), inject(mode[6:]) if mode.startswith("fault_") else nullcontext():
        ex.run_closed(pipe, advance, tag, scene, i, off, OUT / group)
    p = OUT / group / scene / tag / f"offset_{off:+d}" / f"long_{i:02d}"
    save(p / "experiment.json", entry)


if __name__ == "__main__":
    trial.check()
    is_fixed = sys.argv[1:] == ["fixed"]

    def cpu_only(*args, **kwargs):
        return ex.closed.vt.sim.Pipeline("cpu", load_actor=False)

    with TemporaryDirectory() as build, torch.inference_mode():
        with patch.object(ex.closed.rig.baseline.sim, "detector", cpu_only) if is_fixed else nullcontext():
            pipe = ex.closed.load(B)
        advance = ex.closed.rig.baseline.replay.native_filter(build)
        if is_fixed:
            fixed(pipe, advance)
        else:
            tag, scene, i, off, group, mode, roads = sys.argv[1:]
            run(pipe, advance, tag, scene, int(i), int(off), group, mode, int(roads))
