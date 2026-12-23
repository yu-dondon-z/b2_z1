"""Onboard-only B2 and Z1 velocity estimate, plus the three VF4-style channels.

This model uses the *nominal* fixture for every scene. No ground height, load
cell, simulated pose, true tube length or privileged velocity is an argument.
"""

import torch
from torch import nn


class Velocity(nn.Module):
    def __init__(self, q0):
        super().__init__()
        self.register_buffer("q0", torch.as_tensor(q0, dtype=torch.float32).view(1, 18))
        self.register_buffer(
            "hip",
            torch.tensor(
                [[0.3285, 0.072, 0.0], [0.3285, -0.072, 0.0], [-0.3285, 0.072, 0.0], [-0.3285, -0.072, 0.0]]
            ),
        )
        self.register_buffer("side", torch.tensor([0.119643, -0.119643, 0.119643, -0.119730]))
        self.register_buffer("z", torch.tensor([[0.0, 0.0, 1.0]]))

    @torch.jit.export
    def feet(self, q: torch.Tensor, qd: torch.Tensor):
        a, u, v = q[:, :4], q[:, 4:8], q[:, 9:13] + q[:, 4:8]
        da, du, dv = qd[:, :4], qd[:, 4:8], qd[:, 9:13] + qd[:, 4:8]
        ca, sa = torch.cos(a), torch.sin(a)
        cu, su, cv, sv = torch.cos(u), torch.sin(u), torch.cos(v), torch.sin(v)
        x = -0.35 * (su + sv)
        h = -0.35 * (cu + cv)
        y = self.side * ca - h * sa
        z = self.side * sa + h * ca
        f = torch.stack([x, y, z], dim=2) + self.hip
        dx = -0.35 * (cu * du + cv * dv)
        dh = 0.35 * (su * du + sv * dv)
        df = torch.stack([dx, -z * da - sa * dh, y * da + ca * dh], dim=2)
        omega = torch.stack([da, ca * dv, sa * dv], dim=2)
        return f, df, omega

    @torch.jit.export
    def arm_kinematics(self, q: torch.Tensor, qd: torch.Tensor):
        # URDF joint0 has a pi yaw. J2 through J4 rotate about parallel Y axes.
        a = q[:, 8:9]
        x1 = torch.cat((-torch.cos(a), -torch.sin(a), torch.zeros_like(a)), dim=1)
        y1 = torch.cat((torch.sin(a), -torch.cos(a), torch.zeros_like(a)), dim=1)
        z1 = self.z.expand_as(x1)
        a2 = q[:, 13:14]
        a3 = a2 + q[:, 14:15]
        a4 = a3 + q[:, 15:16]
        a5 = q[:, 16:17]
        a6 = q[:, 17:18]
        x2 = x1 * torch.cos(a2) - z1 * torch.sin(a2)
        x3 = x1 * torch.cos(a3) - z1 * torch.sin(a3)
        z3 = x1 * torch.sin(a3) + z1 * torch.cos(a3)
        x4 = x1 * torch.cos(a4) - z1 * torch.sin(a4)
        z4 = x1 * torch.sin(a4) + z1 * torch.cos(a4)
        x5 = x4 * torch.cos(a5) + y1 * torch.sin(a5)
        y5 = y1 * torch.cos(a5) - x4 * torch.sin(a5)
        y6 = y5 * torch.cos(a6) + z4 * torch.sin(a6)
        z6 = z4 * torch.cos(a6) - y5 * torch.sin(a6)
        p2 = 0.1935 * z1
        p3 = p2 - 0.35 * x2
        p4 = p3 + 0.218 * x3 + 0.057 * z3
        p5 = p4 + 0.070 * x4
        p6 = p5 + 0.0492 * x5
        tip = p6 + 0.774 * x5 + 0.025 * y6 - 0.262 * z6
        v = torch.cross(z1, tip - p2, dim=1) * qd[:, 8:9]
        v += torch.cross(
            y1, (tip - p2) * qd[:, 13:14] + (tip - p3) * qd[:, 14:15] + (tip - p4) * qd[:, 15:16], dim=1
        )
        v += torch.cross(z4, tip - p5, dim=1) * qd[:, 16:17]
        v += torch.cross(x5, tip - p6, dim=1) * qd[:, 17:18]
        axis = 0.91323240843 * x5 + 0.02617694831 * y6 - 0.40659726459 * z6
        return tip, v, axis

    @torch.jit.export
    def nozzle(self, q: torch.Tensor, qd: torch.Tensor):
        p, v, _ = self.arm_kinematics(q, qd)
        return p, v

    @torch.jit.export
    def estimate(self, obs: torch.Tensor):
        q, qd = obs[:, 16:34] + self.q0, obs[:, 34:52] * 20.0
        up, gyro = -obs[:, 13:16], obs[:, 10:13] * 5.0
        p, v, w = self.feet(q, qd)
        # No force/GT contact input. Estimate support continuously from relative
        # foot height. Rolling contact radius is that of the B2 collision sphere.
        candidate = -v - torch.cross(gyro[:, None, :].expand_as(p), p, dim=2)
        candidate += 0.032 * torch.cross(w + gyro[:, None, :], up[:, None, :].expand_as(w), dim=2)
        h = (p * up[:, None, :]).sum(2)
        dh = h - h.min(1, keepdim=True).values
        strength = torch.exp(-dh / 0.004)
        mean = (candidate * strength.unsqueeze(2)).sum(1) / strength.sum(1, keepdim=True)
        score = ((candidate - mean.unsqueeze(1)) ** 2).sum(2)
        weights = (strength / (1.0 + score / 0.0121)).clamp_min(1.0e-8)
        base = (candidate * weights.unsqueeze(2)).sum(1) / weights.sum(1, keepdim=True)
        tip, arm, axis = self.arm_kinematics(q, qd)
        arm = arm + torch.cross(gyro, tip, dim=1)
        support_height = 0.029 - (h.topk(2, dim=1, largest=False).values.mean(1, keepdim=True))
        cos_axis = (axis * up).sum(1, keepdim=True)
        gap = (
            support_height
            + (tip * up).sum(1, keepdim=True)
            - 0.028 * torch.sqrt((1.0 - cos_axis**2).clamp(0.0, 1.0))
        )
        return base, arm, tip, gyro, up, strength.sum(1), gap

    def forward(self, x: torch.Tensor, state: torch.Tensor):
        # x: observation(70), blend, tangent(3), capture age, sample dt, valid flag.
        measured, arm, tip, gyro, up, support, gap = self.estimate(x)
        age = x[:, 74:75]
        dt = x[:, 75:76]
        ok = (dt > 0.0) & (dt < 0.05) & (age >= 0.0) & (age <= 0.8) & (x[:, 76:77] > 0.5)
        dt = dt.clamp(0.001, 0.049)
        # Signed tangent estimated from the accepted *rear image*. Limit yaw
        # transport over the packet age. No preview of any future tangent.
        t = x[:, 71:74]
        t = torch.where(t[:, :1] < 0.0, -t, t)
        vertical_rate = (gyro * up).sum(1, keepdim=True)
        smooth = state[:, 3:4] + (1.0 - torch.exp(-dt / 0.14)) * (vertical_rate - state[:, 3:4])
        correction = (smooth * age).clamp(-0.25, 0.25)
        t = t * torch.cos(correction) - torch.cross(up, t, dim=1) * torch.sin(correction)
        t = t - up * (t * up).sum(1, keepdim=True)
        norm = torch.sqrt((t * t).sum(1, keepdim=True))
        t = t / norm.clamp_min(1.0e-6)
        alpha = 1.0 - torch.exp(-75.398223686 * dt)
        base = state[:, :3] + alpha * (measured - state[:, :3])
        velocity_base = base
        if x.size(1) == 81:
            # Exogenous errors are not accumulated in the filter's clean state.
            velocity_base = base * x[:, 77:78] + x[:, 78:81]
        velocity = ((velocity_base + arm) * t).sum(1, keepdim=True)
        target = torch.sqrt(x[:, :1] ** 2 + x[:, 1:2] ** 2)
        ok = (
            ok
            & (norm > 0.40)
            & (t[:, :1] > 0.5)
            & (support[:, None] > 1.12)
            & (velocity.abs() < 1.20)
            & (target > 0.01)
        )
        err = (target - velocity).clamp(-0.25, 0.25)
        integral = (torch.pow(0.92, dt / 0.020) * state[:, 4:5] + dt * err).clamp(-0.05, 0.05)
        integral = torch.where(ok, integral, torch.zeros_like(integral))
        stroke = ((tip[:, :1] + 0.85) / 0.10).clamp(-1.5, 1.5)
        features = torch.cat((4.0 * err, 20.0 * integral, stroke), 1) * ok.float()
        new_state = torch.cat((base, smooth, integral), dim=1)
        report = torch.cat((velocity, target, tip, t, base, arm, support[:, None], ok.float(), gap), 1)
        return features, new_state, report
