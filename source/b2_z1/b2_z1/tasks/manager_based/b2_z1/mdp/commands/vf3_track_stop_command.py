"""Dynamic start-stop-restart curve command generator for VF3 TrackStop (`track-stop`).

Extends VD22CurveCommand with:
  1. Initial pre-start stationary hold (0.0-1.2 s) + variable C2 quintic startup ramp (1.0-2.5 s)
     matching MuJoCo deployment's calm 4-foot stand -> smooth acceleration transition.
  2. Mid-episode C1 cubic smoothstep deceleration (0.8-1.8 s), 4-7 s four-foot stationary hold,
     and smooth re-acceleration (0.8-1.5 s) back onto the κ=1.0 curved weld seam.
"""
from __future__ import annotations

import torch

from ..vf3_stop_schedule import compute_start_stop_speed_scale
from .curve_velocity_command import CurveVelocityCommand
from .vd22_staged_command import VD22CurveCommand


class VF3TrackStopCurveCommand(VD22CurveCommand):
    """Curve velocity command with variable smooth startup and mid-episode decel -> stand -> restart."""

    def __init__(self, cfg, env):
        profile = getattr(env.cfg, "vf3_stage_profile", None) or env.cfg.vd22_stage_profile
        stop_cfg = profile.get("track_stop_schedule")
        if not isinstance(stop_cfg, dict):
            raise ValueError("VF3TrackStopCurveCommand requires vf3_stage_profile['track_stop_schedule'].")
        self._stop_cfg = stop_cfg
        n = env.num_envs
        dev = env.device
        self.start_hold_s = torch.zeros(n, dtype=torch.float32, device=dev)
        self.start_ramp_s = torch.full((n,), float(cfg.vd5_startup_duration_s), dtype=torch.float32, device=dev)
        self.has_stop_cycle = torch.zeros(n, dtype=torch.bool, device=dev)
        self.decel_start_s = torch.full((n,), 1.0e6, dtype=torch.float32, device=dev)
        self.decel_dur_s = torch.ones(n, dtype=torch.float32, device=dev)
        self.hold_dur_s = torch.zeros(n, dtype=torch.float32, device=dev)
        self.accel_dur_s = torch.ones(n, dtype=torch.float32, device=dev)
        # Optional deterministic override for evaluation scripts:
        # e.g. {"enabled": False} or {"enabled": True, "start_hold_s": 0.4, "start_ramp_s": 2.0, ...}
        self.eval_stop_override: dict | None = None

        super().__init__(cfg, env)
        self.metrics["vf3_stop_speed_scale"] = torch.ones(n, device=dev)
        self.metrics["vf3_stop_zero_cmd_fraction"] = torch.zeros(n, device=dev)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not ids.numel():
            return
        super()._resample_command(ids)

        k = len(ids)
        ov = self.eval_stop_override
        if ov is not None:
            self.is_standing_env[ids] = False
            self.start_hold_s[ids] = float(ov.get("start_hold_s", 0.0))
            self.start_ramp_s[ids] = float(ov.get("start_ramp_s", float(self.cfg.vd5_startup_duration_s)))
            if not ov.get("enabled", False):
                self.has_stop_cycle[ids] = False
                self.decel_start_s[ids] = 1.0e6
                self.decel_dur_s[ids] = 1.0
                self.hold_dur_s[ids] = 0.0
                self.accel_dur_s[ids] = 1.0
            else:
                self.has_stop_cycle[ids] = True
                self.decel_start_s[ids] = float(ov.get("decel_start_s", 8.0))
                self.decel_dur_s[ids] = float(ov.get("decel_dur_s", 1.1))
                self.hold_dur_s[ids] = float(ov.get("hold_dur_s", 5.0))
                self.accel_dur_s[ids] = float(ov.get("accel_dur_s", 1.0))
        else:
            sc = self._stop_cfg
            rng = torch.rand(k, 8, device=self.device)

            # Variable initial stationary hold + quintic startup ramp for non-standing envs.
            sh_prob = float(sc["start_hold_prob"])
            sh_lo, sh_hi = sc["start_hold_range_s"]
            sr_lo, sr_hi = sc["start_ramp_range_s"]
            use_start_hold = rng[:, 5] < sh_prob
            self.start_hold_s[ids] = torch.where(
                use_start_hold, sh_lo + (sh_hi - sh_lo) * rng[:, 6], torch.zeros(k, device=self.device)
            )
            self.start_ramp_s[ids] = sr_lo + (sr_hi - sr_lo) * rng[:, 7]

            # Mid-episode deceleration -> stationary hold -> smooth re-start cycle.
            prob = float(sc["stop_cycle_prob"])
            self.has_stop_cycle[ids] = (~self.is_standing_env[ids]) & (rng[:, 0] < prob)

            t0_lo, t0_hi = sc["decel_start_range_s"]
            dd_lo, dd_hi = sc["decel_duration_range_s"]
            hd_lo, hd_hi = sc["hold_duration_range_s"]
            ad_lo, ad_hi = sc["accel_duration_range_s"]

            self.decel_start_s[ids] = t0_lo + (t0_hi - t0_lo) * rng[:, 1]
            self.decel_dur_s[ids] = dd_lo + (dd_hi - dd_lo) * rng[:, 2]
            self.hold_dur_s[ids] = hd_lo + (hd_hi - hd_lo) * rng[:, 3]
            self.accel_dur_s[ids] = ad_lo + (ad_hi - ad_lo) * rng[:, 4]

        self._update_command(ids)

    def _update_command(self, env_ids=None):
        # Compute raw curve velocity directly from CurveVelocityCommand, then apply the
        # single unified startup + mid-episode stop/restart envelope (avoids double-ramping).
        CurveVelocityCommand._update_command(self, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        time_s = self._env.episode_length_buf[ids].to(torch.float32) * float(self._env.step_dt)
        speed_scale = compute_start_stop_speed_scale(
            time_s,
            self.start_hold_s[ids],
            self.start_ramp_s[ids],
            self.has_stop_cycle[ids],
            self.decel_start_s[ids],
            self.decel_dur_s[ids],
            self.hold_dur_s[ids],
            self.accel_dur_s[ids],
        )
        self.vel_command_b[ids] *= speed_scale.unsqueeze(-1)
        if "vf3_stop_speed_scale" in self.metrics:
            effective = torch.where(self.is_standing_env[ids], torch.zeros_like(speed_scale), speed_scale)
            self.metrics["vf3_stop_speed_scale"][ids] = effective
            cmd_speed = self.vel_command_b[ids, :2].norm(dim=-1)
            self.metrics["vf3_stop_zero_cmd_fraction"][ids] = (cmd_speed < 0.02).to(torch.float32)
