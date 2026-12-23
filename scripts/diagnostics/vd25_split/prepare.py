"""Prepare standing snapshots with the real offline preview. Never load device transport."""

from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import sys
import os
import numpy as np
import torch
import mujoco as mj
from experiment import WORK, B, ACTOR_HASH, sha, closed, physical, ARM, LEGS
from closed import vt


class Ready(Exception):
    pass


def collect(pipe, advance, name):
    old = vt.engine_for
    created = []

    def create(*a, **kw):
        engine = old(*a, **kw)
        created.append(engine)
        return engine

    def capture(case, advance, model, data, state, inputs, bias):
        e = created[-1]
        assert e.balance.ready and e.mode == "ready"
        assert model.nq == 25 and model.nv == 24 and model.nu == 18 and model.opt.timestep == 0.002
        assert (np.array(ARM) == vt.ARM).all() and (np.array(LEGS) == vt.LEGS).all()
        idx = np.asarray([model.actuator(n + "_motor").id for n in pipe.cfg["joint_names"]])
        assert idx[ARM].tolist() == list(range(12, 18))
        assert idx[LEGS].tolist() == [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]
        assert [model.joint(n).qposadr[0] for n in pipe.cfg["joint_names"]] == (idx + 7).tolist()
        sensor = dict(q=data.qpos[idx + 7], qd=data.qvel[idx + 6])
        initial = pipe.tool.pose(sensor["q"][ARM])
        from vd5_visual_control import quaternion_from_matrix

        quat = quaternion_from_matrix(initial[1])
        if quat[3] < 0:
            quat = -quat
        args = dict(
            qpos=data.qpos.copy(),
            qvel=data.qvel.copy(),
            tmp=data.qacc_warmstart.copy(),
            ctrl=data.ctrl.copy(),
            force=data.actuator_force.copy(),
            state=state.copy(),
            inputs=inputs.copy(),
            bias=bias.copy(),
            prior=e.s.target.copy(),
            kp=e.s.kp.copy(),
            kd=e.s.kd.copy(),
            preview=e.balance.offset.copy(),
            start=np.r_[initial[0], quat],
            q0=pipe.q0.copy(),
            limits=e.bounds.copy(),
            feet=[model.geom(leg + "_foot_collision_0").id for leg in ("FL", "FR", "RL", "RR")],
            floor=model.geom("tape_ground_contact").id,
            tube=model.geom("link06_collision_0").id,
            tcp=model.site("tool_tcp").id,
            time=data.time,
        )
        out = WORK / "training" / "snapshots"
        out.mkdir(exist_ok=True, parents=True)
        np.savez(out / (name + ".npz"), **args)
        mj.mj_saveModel(model, str(out / (name + ".mjb")), None)
        print("snapshot", name, args["start"], args["preview"], args["kp"], len(args["inputs"]))
        raise Ready()

    with TemporaryDirectory() as dest:
        with patch.object(vt, "engine_for", create), patch.object(vt, "Rig", capture):
            try:
                physical.run(pipe, advance, "reference", name, 0, dest=Path(dest), mount=closed.registered)
            except Ready:
                return
            raise RuntimeError("failed to obtain a frozen preview")


if __name__ == "__main__":
    os.environ["R5S_CONTACTS"] = "0"
    assert sha(B / "policy.pt") == ACTOR_HASH
    closed.sim.scenes.cv2.setNumThreads(1)
    torch.set_num_threads(1)
    closed.rig.r5k_sim.verify_inputs()
    with TemporaryDirectory() as build, torch.inference_mode():
        pipe = closed.load(B)
        advance = closed.rig.baseline.replay.native_filter(build)
        for tag in sys.argv[1:]:
            collect(pipe, advance, tag)
