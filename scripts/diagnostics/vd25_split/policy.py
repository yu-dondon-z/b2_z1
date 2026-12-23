"""VD25 split transfer with trainable, bounded residuals. Offline experiments only."""

from hashlib import sha256
from typing import Tuple
import json
import torch
from torch import nn
import numpy as np
from batch import WORK, B

ACTOR_HASH = "12b3d637642529b85a41ce5676d09e815a2e1ed1f1b94d8d56addce9386f26c8"
ARM = [8, 13, 14, 15, 16, 17]
LEGS = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
SWAP = [1, 0, 3, 2, 5, 4, 7, 6, 8, 10, 9, 12, 11, 13, 14, 15, 16, 17]
SIGN = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0]
N_LEG = 16
N_ARM = 22
D = N_LEG + N_ARM
MEM = 12


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def branch(state, legs):
    n = 63 if legs else 70
    net = nn.Sequential(
        nn.Linear(n, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 12 if legs else 6),
    )
    pars = dict(state)
    if legs:
        w = state["0.weight"]
        # Fold a neutral work pose into the leg bias, removing those seven columns entirely.
        pose = torch.tensor([-1.120, 0.0, -0.400, 0.0, -0.5315, 0.0, 0.8470])
        pars["0.bias"] = state["0.bias"] + w[:, 3:10] @ pose
        pars["0.weight"] = torch.cat((w[:, :3], w[:, 10:]), 1)
    for v in ("weight", "bias"):
        key = "6." + v
        pars[key] = state[key][LEGS if legs else ARM]
    net.load_state_dict(pars)
    return net.eval().requires_grad_(False)


class Split(nn.Module):
    def __init__(self, lateral_arm=1.0, speed=False, pi=False):
        super().__init__()
        assert digest(B / "policy.pt") == ACTOR_HASH
        par = torch.jit.load(str(B / "policy.pt"), map_location="cpu").state_dict()
        self.legs = branch(par, True)
        self.arm = branch(par, False)
        self.speed = bool(speed)
        self.pi = bool(pi)
        self.register_buffer("line_sign", torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0]))
        if speed:
            base = self.arm[0]
            extended = nn.Linear(81 if pi else 73, base.out_features).requires_grad_(False)
            extended.weight[:, :70].copy_(base.weight)
            extended.bias.copy_(base.bias)
            extended.weight[:, 70:].zero_()
            self.arm[0] = extended
        self.register_buffer("index", torch.tensor(np.argsort(LEGS + ARM)))
        self.register_buffer("swap", torch.tensor(SWAP))
        self.register_buffer("sign", torch.tensor(SIGN))
        self.register_buffer(
            "reflect", torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
        )
        self.register_buffer("imu", torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]))
        self.register_buffer("gait", torch.zeros((1, 16)))
        self.register_buffer("tool", torch.zeros((1, 22)))
        # Gate only the direct arm yaw/roll paths into the leg branch. All encoder,
        # safety and Z1 signals remain unfiltered everywhere else.
        joint_mask = torch.ones((1, 63))
        for shift in (9, 27, 45):
            joint_mask[:, [shift + j for j in (8, 16, 17)]] = float(lateral_arm)
        self.register_buffer("joint_mask", joint_mask)
        self.register_buffer("arm_gain", torch.ones((1, 70)))
        self.register_buffer("leg_gain", torch.ones((1, 63)))

    def set_weights(self, values):
        p = torch.as_tensor(values, dtype=torch.float32, device=self.sign.device).reshape(-1, D)
        assert torch.isfinite(p).all() and p.abs().max() <= 4.0
        self.gait = p[:, :N_LEG].contiguous()
        self.tool = p[:, N_LEG:].contiguous()
        return self

    def reflected(self, obs: torch.Tensor) -> torch.Tensor:
        body = obs[:, :10] * self.reflect
        # Choose the quaternion sign nearest the source, as in VD24 mirror_observation70.
        q = body[:, 6:10]
        q = torch.where((q * obs[:, 6:10]).sum(1, keepdim=True) < 0.0, -q, q)
        joints = obs[:, 16:70].reshape(-1, 3, 18).index_select(2, self.swap) * self.sign
        return torch.cat((body[:, :6], q, obs[:, 10:16] * self.imu, joints.flatten(1)), 1)

    @torch.jit.export
    def combine(self, pair: torch.Tensor) -> torch.Tensor:
        return 0.5 * (pair[:, 0] + pair[:, 1].index_select(1, self.swap) * self.sign)

    def features(self, x: torch.Tensor, h: torch.Tensor):
        obs = x[:, :70]
        b = x[:, 70]
        # Separate history channels. Only the arm uses the stored y target.
        # Initialization from zero is part of the model, also used at each new entry.
        s = torch.stack((obs[:, 2], obs[:, 12] * 5.0, obs[:, 14], obs[:, 13], obs[:, 4], obs[:, 24]), 1)
        f = h[:, :6] + 0.11 * (s - h[:, :6])
        l = h[:, 6:] + 0.027 * (s - h[:, 6:])
        hist = torch.cat((f, l), 1)
        gate = (obs[:, 0] * 5.0).clamp(0.0, 1.0)
        # Low-dimensional velocity corrections and joint residuals have left-right symmetry.
        w = self.gait
        vel = obs[:, 0] * (1.30 + 0.065 * w[:, 0]) + 0.01 * gate * w[:, 1] * (f[:, 3] + 0.065) * 30.0
        yaw = (
            obs[:, 2] * (1.10 + 0.35 * w[:, 2])
            + 0.43 * w[:, 3] * (f[:, 0] - l[:, 0])
            + 0.17 * w[:, 4] * (f[:, 1] - l[:, 1])
        )
        side = 0.25 * w[:, 5] * f[:, 0] + 0.14 * w[:, 6] * l[:, 0] + 0.008 * w[:, 7] * gate
        vx = vel.clamp(-0.30, 0.30)
        vy = side.clamp(-0.055, 0.055)
        wz = yaw.clamp(-0.31, 0.31)
        reg = self.reflected(obs)
        leg_in = torch.cat(
            (
                torch.cat((vx, vx))[:, None],
                torch.cat((vy, -vy))[:, None],
                torch.cat((wz, -wz))[:, None],
                torch.cat((obs[:, 10:], reg[:, 10:]), 0),
            ),
            1,
        )
        encoded = leg_in * self.joint_mask * self.leg_gain
        for i, layer in enumerate(self.legs):
            if i != 6:
                encoded = layer(encoded)
        legs = self.legs[6](encoded).reshape(2, -1, 12).transpose(0, 1)
        # In the reflected branch the constant side bias needs the opposite sign.
        hf = 0.020 * w[:, 8] * gate
        hr = 0.020 * w[:, 9] * gate
        tf = 0.048 * w[:, 10] * gate
        tr = 0.048 * w[:, 11] * gate
        cf = 0.060 * w[:, 12] * gate
        cr = 0.060 * w[:, 13] * gate
        offset = torch.stack((hf, -hf, hr, -hr, tf, tf, tr, tr, cf, cf, cr, cr), 1)
        legs = legs + offset[:, None, :].clamp(-0.13, 0.13)
        # Increase/decrease damping from the measured joint velocities.
        vel_fb = leg_in[:, 27:45].reshape(2, -1, 18).transpose(0, 1)
        legs = (
            legs
            - torch.cat(
                (
                    vel_fb[:, :, :8] * w[:, 14:15].view(-1, 1, 1),
                    vel_fb[:, :, 9:13] * w[:, 15:16].view(-1, 1, 1),
                ),
                2,
            ).clamp(-0.16, 0.16)
            * 0.24
        )
        u = self.tool
        arm_obs = obs.clone()
        arm_obs[:, 4] = (obs[:, 4] + b * (0.018 + 0.006 * u[:, 0])).clamp(-0.08, 0.08)
        arm_obs[:, 5] = obs[:, 5] + b * (0.182 + 0.012 * u[:, 1]).clamp(0.153, 0.215)
        armpair = torch.cat((arm_obs, self.reflected(arm_obs)), 0)
        arm_encoded = armpair * self.arm_gain
        if self.speed:
            speed = x[:, 77:80]
            arm_encoded = torch.cat((arm_encoded, torch.cat((speed, speed), 0)), 1)
            if self.pi:
                line = x[:, 80:88]
                arm_encoded = torch.cat((arm_encoded, torch.cat((line, line * self.line_sign), 0)), 1)
        for i, layer in enumerate(self.arm):
            if i != 6:
                arm_encoded = layer(arm_encoded)
        action = self.arm[6](arm_encoded).reshape(2, -1, 6).transpose(0, 1)
        # Trainable feedback on the shoulder and wrist. Body yaw, rear error and their histories
        # are causal. The actor never receives a world pose, ground truth seam or real tip position.
        dy = (
            0.16 * u[:, 2] * obs[:, 4]
            + 0.5 * u[:, 3] * (f[:, 4] - l[:, 4])
            + 0.23 * u[:, 4] * (obs[:, 4] - f[:, 4])
            + 0.27 * u[:, 5] * f[:, 0]
            + 0.22 * u[:, 6] * l[:, 0]
            + 0.21 * u[:, 7] * f[:, 1]
            + 0.15 * u[:, 8] * l[:, 1]
            + 0.12 * u[:, 9] * f[:, 5]
            + 0.24 * u[:, 10] * (obs[:, 24] - l[:, 5])
            + 0.31 * u[:, 11] * f[:, 2]
            + 0.006 * u[:, 12]
            + 0.22 * u[:, 13] * (obs[:, 2] - f[:, 0])
        )
        dz = (
            0.34 * u[:, 14] * (obs[:, 5] + 0.395)
            + 0.34 * u[:, 15] * (obs[:, 13] - f[:, 3])
            + 0.28 * u[:, 16] * (f[:, 3] + 0.069)
            + 0.25 * u[:, 17] * (obs[:, 65] - obs[:, 29] * 4.0)
            + 0.008 * u[:, 18]
        )
        v = 0.014 * u[:, 19] * gate
        lift = (dz * gate).clamp(-0.05, 0.05)
        reach = (dy * gate).clamp(-0.07, 0.07)
        correction = (
            torch.stack(
                (
                    reach,
                    lift + v,
                    0.5 * lift - 0.65 * v,
                    0.008 * u[:, 20] * gate,
                    0.24 * reach,
                    0.008 * u[:, 21] * gate,
                ),
                1,
            )
            * 4.0
        )
        reflected = correction.clone()
        reflected[:, 0] = -correction[:, 0]
        reflected[:, 4:] = -correction[:, 4:]
        action = action + torch.stack((correction, reflected), 1)
        return torch.cat((legs, action), 2).index_select(2, self.index), hist, encoded, arm_encoded, leg_in

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pair, hist, _, _, _ = self.features(x, h)
        return pair, hist


def save_policy(tag, weights, provenance, lateral_arm=1.0):
    path = WORK / "models" / tag
    assert tag.isidentifier()
    path.mkdir(exist_ok=False, parents=True)
    actor = Split(lateral_arm).set_weights(weights).eval()
    model = torch.jit.script(actor)
    model.save(str(path / "policy.pt"))
    meta = dict(
        version=tag,
        simulation_only=True,
        live_entry_available=False,
        source_hash=ACTOR_HASH,
        sha256=digest(path / "policy.pt"),
        weights=np.asarray(weights).tolist(),
        lateral_arm=float(lateral_arm),
        state_dim=MEM,
        leg_branch=[63, 512, 256, 128, 12],
        arm_branch=[70, 512, 256, 128, 6],
        training=provenance,
    )
    (path / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return path


def deployment(path):
    """R5S camera and safety harness passes one measured observation per actor tick.
    This adapter deliberately requires the offline model metadata and a new instance per trial.
    """
    meta = json.loads((path / "model.json").read_text())
    if (
        not meta["simulation_only"]
        or meta["live_entry_available"]
        or meta["source_hash"] != ACTOR_HASH
        or meta["sha256"] != digest(path / "policy.pt")
    ):
        raise ValueError("Invalid offline split experiment")
    model = torch.jit.load(str(path / "policy.pt"), map_location="cpu").eval()
    mem = torch.zeros(1, meta["state_dim"])

    def dispatch(infer, obs, mirror, blend, *extra):
        nonlocal mem
        if not 0.0 <= blend <= 1.0 or np.shape(obs) != (70,) or not np.isfinite(obs).all():
            raise ValueError("invalid split input")
        x = torch.from_numpy(np.r_[np.asarray(obs, dtype=np.float32), np.float32(blend)].reshape(1, 71))
        with torch.inference_mode():
            pair, mem = model(x, mem)
        a = pair[0].numpy()
        if a.shape != (2, 18) or not np.isfinite(a).all():
            raise ValueError("invalid split output")
        return a

    return dispatch
