"""Damped proportional + bias-folded warm-start transfer from VE1 (73D/105D) to VF1 (74D/112D).

Because VE1's ``joint_pos_rel`` weights already provide implicit proprioceptive damping
around ``p_nom`` while ``ee_line_error`` supplies explicit closed-loop error ``P_target - P_tcp(q)``
plus 2D seam tangent and 3D bounded leaky integral state ``I_t``, scaling the transferred
positional columns by ``feedback_gain = 0.35`` avoids doubling loop gain under 25 Hz /
40-60 ms delayed sensing while preserving immediate signed vertical/lateral error-correction
and VE1's exact diagonal trot gait on iteration 0.
"""
from __future__ import annotations

import torch

from b2_z1.assets.vf1_contract import (
    CRITIC_OBS_DIM,
    LINE_ERROR_OBS_DIM,
    LINE_ERROR_OBS_SCALE,
    POLICY_OBS_DIM,
    VE1_NOMINAL_POSE_COMMAND_B,
)

VE1_ACTOR_DIM = 73
VE1_CRITIC_DIM = 105
DEFAULT_TRANSFER_FEEDBACK_GAIN = 0.35


def remap_ve1_to_vf1_state_dict(
    ve1_state_dict: dict[str, torch.Tensor],
    *,
    nominal_pose_b: tuple[float, ...] = VE1_NOMINAL_POSE_COMMAND_B,
    err_scale: float = LINE_ERROR_OBS_SCALE,
    feedback_gain: float = DEFAULT_TRANSFER_FEEDBACK_GAIN,
) -> dict[str, torch.Tensor]:
    """Remap a VE1 AMP_ActorCritic state_dict (73D actor / 105D critic) to VF1 (74D / 112D)."""
    if "actor.0.weight" not in ve1_state_dict or "critic.0.weight" not in ve1_state_dict:
        raise ValueError("VE1 -> VF1 transfer requires standard AMP_ActorCritic actor.0 / critic.0 weights.")
    if err_scale <= 0.0:
        raise ValueError("err_scale must be strictly positive.")
    if feedback_gain < 0.0:
        raise ValueError("feedback_gain must be nonnegative.")
    w_a = ve1_state_dict["actor.0.weight"]
    b_a = ve1_state_dict["actor.0.bias"]
    w_c = ve1_state_dict["critic.0.weight"]
    b_c = ve1_state_dict["critic.0.bias"]

    if w_a.shape[1] != VE1_ACTOR_DIM:
        raise ValueError(f"Expected VE1 actor input dim {VE1_ACTOR_DIM}, got {w_a.shape[1]}.")
    if w_c.shape[1] != VE1_CRITIC_DIM:
        raise ValueError(f"Expected VE1 critic input dim {VE1_CRITIC_DIM}, got {w_c.shape[1]}.")
    if len(nominal_pose_b) != 7:
        raise ValueError("nominal_pose_b must have 7 elements [x, y, z, qw, qx, qy, qz].")

    out = {k: v.clone() for k, v in ve1_state_dict.items()}
    c_nom = w_a.new_tensor(nominal_pose_b)
    prop_scale = float(feedback_gain) / float(err_scale)
    rest_start = 3 + LINE_ERROR_OBS_DIM  # 11
    priv_start = POLICY_OBS_DIM          # 74

    # Actor first layer:
    #   [vel(3), pose(7), rest(63)] (73D)
    # -> [vel(3), e_perp_h(3), t_xy_h(2)=0, I_perp_h(3)=0, rest(63)] (74D)
    new_w_a = w_a.new_zeros((w_a.shape[0], POLICY_OBS_DIM))
    new_w_a[:, 0:3] = w_a[:, 0:3]
    new_w_a[:, 3:6] = w_a[:, 3:6] * prop_scale
    # columns 6:11 (seam_tangent_xy_h + leaky integral I_t) start cleanly at zero
    new_w_a[:, rest_start:POLICY_OBS_DIM] = w_a[:, 10:VE1_ACTOR_DIM]
    new_b_a = b_a + w_a[:, 3:10] @ c_nom
    out["actor.0.weight"] = new_w_a
    out["actor.0.bias"] = new_b_a

    # Critic first layer:
    #   [vel(3), pose(7), rest(63), base_lin(3), effort(19), ext_f(3), ee_pose(7)] (105D)
    # -> [vel(3), e_perp_h(3), t_xy_h(2)=0, I_perp_h(3)=0, rest(63),
    #     base_lin(3), effort(19), ext_f(3), ee_pose(7), priv_line(6)=0] (112D)
    new_w_c = w_c.new_zeros((w_c.shape[0], CRITIC_OBS_DIM))
    new_w_c[:, 0:3] = w_c[:, 0:3]
    new_w_c[:, 3:6] = w_c[:, 3:6] * prop_scale
    new_w_c[:, rest_start:priv_start] = w_c[:, 10:VE1_ACTOR_DIM]
    new_w_c[:, priv_start : priv_start + 32] = w_c[:, VE1_ACTOR_DIM:VE1_CRITIC_DIM]
    new_b_c = b_c + w_c[:, 3:10] @ c_nom.to(dtype=w_c.dtype, device=w_c.device)
    out["critic.0.weight"] = new_w_c
    out["critic.0.bias"] = new_b_c
    return out
