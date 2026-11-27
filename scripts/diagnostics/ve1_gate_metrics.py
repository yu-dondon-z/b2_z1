"""Pure-NumPy/Python 200 Hz gate metrics and pass/fail scoring for VE1 auto-progression.

Kept free of Isaac Lab imports so all gait, chassis-flatness, and sinusoidal sweep
phasor checks can be unit-tested directly on CPU.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

# Hard gate thresholds anchored to VE1's verified arm_small25_v3 model_1499.pt baseline
# (base_z p2p ~7-9 mm, pitch ~0.9 deg, roll ~0.4-0.5 deg, repeat=0%, err_p50 ~6-7 mm,
# beat_spacing 0.45-0.46, all4=0.41, foot lift 35-53 mm, locked J3/J5 <= 1.0 deg).
DEFAULT_GATE_THRESHOLDS: dict[str, tuple[float, float]] = {
    "resets": (0.0, 0.0),
    "mean_vx_mps": (0.175, 0.225),
    "last5s_vx_mps": (0.175, 0.225),
    "base_z_p2p_mm": (0.0, 16.0),
    "base_z_std_mm": (0.0, 3.5),
    "pitch_p2p_deg": (0.0, 2.0),
    "roll_p2p_deg": (0.0, 2.8),
    "repeat_fraction": (0.0, 0.08),
    "cadence_spread_hz": (0.0, 0.20),
    "beat_spacing_ratio": (0.38, 0.62),
    "min_foot_peak_mm": (20.0, 120.0),
    "all4_stance_fraction": (0.0, 0.60),
    "tcp_z_mean_mm": (32.0, 62.0),
    "tcp_err_p50_mm": (0.0, 20.0),
    "tcp_err_p95_mm": (0.0, 35.0),
    "locked_joint_p2p_deg": (0.0, 2.5),
    "min_rod_clearance_mm": (18.0, 500.0),
}

HOLD_EXTRA_THRESHOLDS: dict[str, tuple[float, float]] = {
    "roll_p2p_deg": (0.0, 1.8),
    "y_act_p2p_mm": (0.0, 20.0),
}

MOVE_PHASOR_THRESHOLDS: dict[str, tuple[float, float]] = {
    "move_amplitude_gain": (0.75, 1.25),
    "move_phase_lag_deg": (0.0, 25.0),
    "move_y_err_p50_mm": (0.0, 15.0),
}


def fit_sine_phasor(times_s: np.ndarray, values: np.ndarray, period_s: float) -> complex:
    """Fit ``a0 + s*sin(w*t) + c*cos(w*t)`` and return complex phasor ``s + 1j*c``."""
    t = np.asarray(times_s, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if t.size < 10 or period_s <= 0.0:
        return complex(float("nan"), float("nan"))
    omega = 2.0 * math.pi / float(period_s)
    phase = omega * t
    design = np.column_stack((np.ones_like(phase), np.sin(phase), np.cos(phase)))
    _, s, c = np.linalg.lstsq(design, y, rcond=None)[0]
    return complex(float(s), float(c))


def compute_rollout_metrics(
    *,
    physics_dt: float,
    step_dt: float,
    resets: int,
    base_z_m: np.ndarray,
    roll_deg: np.ndarray,
    pitch_deg: np.ndarray,
    foot_fz_n: np.ndarray,
    foot_z_m: np.ndarray,
    vx_mps: np.ndarray,
    tcp_z_m: np.ndarray,
    tcp_err_m: np.ndarray,
    y_act_m: np.ndarray,
    y_cmd_m: np.ndarray,
    arm_q_deg: np.ndarray,
    min_rod_clearance_m: float,
    mode: str,
    arm_period_s: float | None = None,
    contact_threshold_n: float = 15.0,
    foot_radius_m: float = 0.032,
    min_swing_s: float = 0.03,
) -> dict[str, Any]:
    """Compute scalar gait, chassis-flatness, TCP, and sweep-tracking metrics from steady-state arrays."""
    bz_mm = np.asarray(base_z_m, dtype=np.float64) * 1000.0
    roll = np.asarray(roll_deg, dtype=np.float64)
    pitch = np.asarray(pitch_deg, dtype=np.float64)
    fz = np.asarray(foot_fz_n, dtype=np.float64)
    foot_z_mm = np.asarray(foot_z_m, dtype=np.float64) * 1000.0
    vx = np.asarray(vx_mps, dtype=np.float64)
    tz_mm = np.asarray(tcp_z_m, dtype=np.float64) * 1000.0
    terr_mm = np.asarray(tcp_err_m, dtype=np.float64) * 1000.0
    ya_mm = np.asarray(y_act_m, dtype=np.float64) * 1000.0
    yc_mm = np.asarray(y_cmd_m, dtype=np.float64) * 1000.0
    aq = np.asarray(arm_q_deg, dtype=np.float64)

    duration_s = max(physics_dt, len(bz_mm) * float(physics_dt))
    contact = fz > float(contact_threshold_n)
    foot_r_mm = float(foot_radius_m) * 1000.0

    peaks: list[list[float]] = [[] for _ in range(4)]
    air_durs_ms: list[list[float]] = [[] for _ in range(4)]
    lift_times_s: list[list[float]] = [[] for _ in range(4)]
    step_seq: list[int] = []
    in_sw = [False] * 4
    sw_pk = [0.0] * 4
    sw_st = [0] * 4

    for k in range(1, len(contact)):
        for i in range(4):
            if contact[k - 1, i] and not contact[k, i]:
                in_sw[i] = True
                sw_pk[i] = float(foot_z_mm[k, i])
                sw_st[i] = k
                step_seq.append(i)
            elif in_sw[i]:
                if float(foot_z_mm[k, i]) > sw_pk[i]:
                    sw_pk[i] = float(foot_z_mm[k, i])
                if contact[k, i]:
                    dur_s = (k - sw_st[i]) * float(physics_dt)
                    if dur_s >= float(min_swing_s):
                        peaks[i].append(max(0.0, sw_pk[i] - foot_r_mm))
                        air_durs_ms[i].append(dur_s * 1000.0)
                        lift_times_s[i].append(sw_st[i] * float(physics_dt))
                    in_sw[i] = False

    pair_rep = [0, 0, 0, 0]
    last_front = None
    last_rear = None
    for fidx in step_seq:
        if fidx in (0, 1):
            if last_front == fidx:
                pair_rep[fidx] += 1
            last_front = fidx
        else:
            if last_rear == fidx:
                pair_rep[fidx] += 1
            last_rear = fidx

    ev = sorted([(t, 0) for t in lift_times_s[0]] + [(t, 1) for t in lift_times_s[1]])
    dt_01, dt_10 = [], []
    for idx in range(1, len(ev)):
        if ev[idx - 1][1] == 0 and ev[idx][1] == 1:
            dt_01.append((ev[idx][0] - ev[idx - 1][0]) * 1000.0)
        elif ev[idx - 1][1] == 1 and ev[idx][1] == 0:
            dt_10.append((ev[idx][0] - ev[idx - 1][0]) * 1000.0)

    m01 = float(np.median(dt_01)) if dt_01 else 0.0
    m10 = float(np.median(dt_10)) if dt_10 else 0.0
    beat_spacing_ratio = (m01 / (m01 + m10)) if (m01 + m10) > 1e-6 else 0.0

    cads = [len(peaks[i]) / duration_s for i in range(4)]
    pmeds = [float(np.median(peaks[i])) if peaks[i] else 0.0 for i in range(4)]
    ameds = [float(np.median(air_durs_ms[i])) if air_durs_ms[i] else 0.0 for i in range(4)]
    total_meaningful = sum(len(p) for p in peaks)
    repeat_fraction = float(sum(pair_rep)) / max(1, total_meaningful)

    diag_a = (~contact[:, 0]) & (~contact[:, 3]) & contact[:, 1] & contact[:, 2]
    diag_b = (~contact[:, 1]) & (~contact[:, 2]) & contact[:, 0] & contact[:, 3]
    all4 = contact.all(axis=1)

    last5s_n = max(1, int(round(5.0 / float(step_dt))))
    arm_p2p = (aq.max(axis=0) - aq.min(axis=0)) if aq.size else np.zeros(7)
    locked_p2p = float(max(arm_p2p[2], arm_p2p[4])) if len(arm_p2p) >= 5 else 0.0

    metrics: dict[str, Any] = {
        "mode": mode,
        "resets": float(resets),
        "mean_vx_mps": float(vx.mean()),
        "last5s_vx_mps": float(vx[-last5s_n:].mean()),
        "base_z_mean_mm": float(bz_mm.mean()),
        "base_z_p2p_mm": float(bz_mm.max() - bz_mm.min()),
        "base_z_std_mm": float(bz_mm.std()),
        "pitch_p2p_deg": float(pitch.max() - pitch.min()),
        "roll_p2p_deg": float(roll.max() - roll.min()),
        "repeat_steps": int(sum(pair_rep)),
        "repeat_fraction": float(repeat_fraction),
        "cadences_hz": [round(c, 3) for c in cads],
        "cadence_spread_hz": float(max(cads) - min(cads)),
        "beat_spacing_ms": [round(m01, 1), round(m10, 1)],
        "beat_spacing_ratio": float(beat_spacing_ratio),
        "foot_peak_med_mm": [round(p, 1) for p in pmeds],
        "min_foot_peak_mm": float(min(pmeds)),
        "foot_air_med_ms": [round(a, 1) for a in ameds],
        "all4_stance_fraction": float(all4.mean()),
        "diag_swing_fraction": float((diag_a | diag_b).mean()),
        "tcp_z_mean_mm": float(tz_mm.mean()),
        "tcp_z_p2p_mm": float(tz_mm.max() - tz_mm.min()),
        "tcp_err_p50_mm": float(np.median(terr_mm)),
        "tcp_err_p95_mm": float(np.percentile(terr_mm, 95)),
        "y_act_p2p_mm": float(ya_mm.max() - ya_mm.min()),
        "y_cmd_p2p_mm": float(yc_mm.max() - yc_mm.min()),
        "arm_p2p_deg": [round(float(x), 2) for x in arm_p2p],
        "locked_joint_p2p_deg": locked_p2p,
        "min_rod_clearance_mm": (
            float(min_rod_clearance_m * 1000.0) if math.isfinite(min_rod_clearance_m) else None
        ),
    }

    if mode == "move":
        y_err_mm = np.abs(ya_mm - yc_mm)
        metrics["move_y_err_p50_mm"] = float(np.median(y_err_mm))
        if arm_period_s is not None and arm_period_s > 0.0:
            t_ctrl = np.arange(len(ya_mm), dtype=np.float64) * float(step_dt)
            p_cmd = fit_sine_phasor(t_ctrl, yc_mm, arm_period_s)
            p_act = fit_sine_phasor(t_ctrl, ya_mm, arm_period_s)
            if abs(p_cmd) > 1e-3 and np.isfinite(p_cmd) and np.isfinite(p_act):
                ratio = p_act / p_cmd
                metrics["move_amplitude_gain"] = float(abs(ratio))
                metrics["move_phase_lag_deg"] = float(abs(np.angle(ratio, deg=True)))
            else:
                metrics["move_amplitude_gain"] = None
                metrics["move_phase_lag_deg"] = None

    return metrics


def score_rollout(
    metrics: dict[str, Any],
    *,
    require_move_phasor: bool = True,
    thresholds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Evaluate a single rollout's metrics against hard VE1 gate bounds."""
    bounds = dict(DEFAULT_GATE_THRESHOLDS)
    if metrics.get("mode") == "hold":
        bounds.update(HOLD_EXTRA_THRESHOLDS)
    elif metrics.get("mode") == "move" and require_move_phasor:
        bounds.update(MOVE_PHASOR_THRESHOLDS)
    if thresholds:
        bounds.update(thresholds)

    checks: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    for key, (lo, hi) in bounds.items():
        raw = metrics.get(key)
        val = float(raw) if raw is not None else float("nan")
        ok = bool(math.isfinite(val) and lo <= val <= hi)
        checks[key] = {
            "value": val if math.isfinite(val) else None,
            "range": [lo, hi],
            "ok": ok,
        }
        if not ok:
            failed.append(key)

    return {
        "pass": len(failed) == 0,
        "failed_checks": failed,
        "checks": checks,
        "metrics": metrics,
    }
