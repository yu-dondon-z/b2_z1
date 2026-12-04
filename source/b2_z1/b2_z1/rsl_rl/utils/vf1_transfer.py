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


def remap_ve1_to_vf3_split_state_dict(
    ve1_state_dict: dict[str, torch.Tensor],
    *,
    nominal_pose_b: tuple[float, ...] = VE1_NOMINAL_POSE_COMMAND_B,
    err_scale: float = LINE_ERROR_OBS_SCALE,
    feedback_gain: float = DEFAULT_TRANSFER_FEEDBACK_GAIN,
) -> dict[str, torch.Tensor]:
    """Remap a VE1 unified AMP_ActorCritic (73D/105D) into a VF3 SplitLegArmActorCritic.

    - ``actor.leg_mlp`` (66 -> 12): bias-folds ``nominal_pose_b`` and drops ``ee_line_error``
      entirely, preserving VE1's exact balanced trot gait on iteration 0 with strictly zero
      sensitivity to line error (``d(a_leg)/d(ee_line_error) == 0``).
    - ``actor.arm_mlp`` (74 -> 7): bias-folds ``nominal_pose_b`` and transfers damped
      proportional ``e_perp_h`` columns (``feedback_gain / err_scale``), starting tangent and
      leaky integral columns at zero.
    - ``critic`` (112 -> 1): identical 105D -> 112D remap as VF1.
    """
    from b2_z1.rsl_rl.modules.amp_split_actor_critic import (
        VF3_ARM_ACTION_INDICES,
        VF3_LEG_ACTION_INDICES,
        VF3_LEG_OBS_INDICES,
        compute_scatter_order,
    )

    if "actor.0.weight" not in ve1_state_dict or "critic.0.weight" not in ve1_state_dict:
        raise ValueError("VE1 -> VF3 transfer requires standard AMP_ActorCritic actor.0 / critic.0 weights.")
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

    actor_layer_ids = sorted(
        int(k.split(".")[1])
        for k in ve1_state_dict
        if k.startswith("actor.") and k.endswith(".weight")
    )
    if len(actor_layer_ids) < 2 or actor_layer_ids[0] != 0:
        raise ValueError(f"Unexpected VE1 actor layer indices: {actor_layer_ids}")
    last_id = actor_layer_ids[-1]
    num_actions = ve1_state_dict[f"actor.{last_id}.weight"].shape[0]
    if num_actions != len(VF3_LEG_ACTION_INDICES) + len(VF3_ARM_ACTION_INDICES):
        raise ValueError(f"Expected 19-DOF VE1 actor output, got {num_actions}.")

    out: dict[str, torch.Tensor] = {
        k: v.clone() for k, v in ve1_state_dict.items() if not k.startswith("actor.")
    }
    c_nom = w_a.new_tensor(nominal_pose_b)
    prop_scale = float(feedback_gain) / float(err_scale)
    rest_start = 3 + LINE_ERROR_OBS_DIM  # 11
    priv_start = POLICY_OBS_DIM          # 74

    # Split actor index buffers
    scatter_order = compute_scatter_order(VF3_LEG_ACTION_INDICES, VF3_ARM_ACTION_INDICES, num_actions)
    out["actor.leg_obs_idx"] = torch.tensor(VF3_LEG_OBS_INDICES, dtype=torch.long, device=w_a.device)
    out["actor.scatter_order"] = torch.tensor(scatter_order, dtype=torch.long, device=w_a.device)

    # Leg MLP layer 0: [vel(3), rest(63)] -> 66D, bias-folded c_nom
    leg_w0 = w_a.new_zeros((w_a.shape[0], len(VF3_LEG_OBS_INDICES)))
    leg_w0[:, 0:3] = w_a[:, 0:3]
    leg_w0[:, 3:] = w_a[:, 10:VE1_ACTOR_DIM]
    folded_b0 = b_a + w_a[:, 3:10] @ c_nom
    out["actor.leg_mlp.0.weight"] = leg_w0
    out["actor.leg_mlp.0.bias"] = folded_b0.clone()

    # Arm MLP layer 0: [vel(3), e_perp_h(3)*prop_scale, t_xy_h(2)=0, I_perp_h(3)=0, rest(63)] -> 74D
    arm_w0 = w_a.new_zeros((w_a.shape[0], POLICY_OBS_DIM))
    arm_w0[:, 0:3] = w_a[:, 0:3]
    arm_w0[:, 3:6] = w_a[:, 3:6] * prop_scale
    arm_w0[:, rest_start:POLICY_OBS_DIM] = w_a[:, 10:VE1_ACTOR_DIM]
    out["actor.arm_mlp.0.weight"] = arm_w0
    out["actor.arm_mlp.0.bias"] = folded_b0.clone()

    # Hidden layers: exact clones into both branches
    for lid in actor_layer_ids[1:-1]:
        out[f"actor.leg_mlp.{lid}.weight"] = ve1_state_dict[f"actor.{lid}.weight"].clone()
        out[f"actor.leg_mlp.{lid}.bias"] = ve1_state_dict[f"actor.{lid}.bias"].clone()
        out[f"actor.arm_mlp.{lid}.weight"] = ve1_state_dict[f"actor.{lid}.weight"].clone()
        out[f"actor.arm_mlp.{lid}.bias"] = ve1_state_dict[f"actor.{lid}.bias"].clone()

    # Output layer: slice rows by articulation leg/arm joint indices
    leg_idx = list(VF3_LEG_ACTION_INDICES)
    arm_idx = list(VF3_ARM_ACTION_INDICES)
    out[f"actor.leg_mlp.{last_id}.weight"] = ve1_state_dict[f"actor.{last_id}.weight"][leg_idx].clone()
    out[f"actor.leg_mlp.{last_id}.bias"] = ve1_state_dict[f"actor.{last_id}.bias"][leg_idx].clone()
    out[f"actor.arm_mlp.{last_id}.weight"] = ve1_state_dict[f"actor.{last_id}.weight"][arm_idx].clone()
    out[f"actor.arm_mlp.{last_id}.bias"] = ve1_state_dict[f"actor.{last_id}.bias"][arm_idx].clone()

    # Critic first layer: identical 105D -> 112D remap as VF1
    new_w_c = w_c.new_zeros((w_c.shape[0], CRITIC_OBS_DIM))
    new_w_c[:, 0:3] = w_c[:, 0:3]
    new_w_c[:, 3:6] = w_c[:, 3:6] * prop_scale
    new_w_c[:, rest_start:priv_start] = w_c[:, 10:VE1_ACTOR_DIM]
    new_w_c[:, priv_start : priv_start + 32] = w_c[:, VE1_ACTOR_DIM:VE1_CRITIC_DIM]
    new_b_c = b_c + w_c[:, 3:10] @ c_nom.to(dtype=w_c.dtype, device=w_c.device)
    out["critic.0.weight"] = new_w_c
    out["critic.0.bias"] = new_b_c
    return out


def remap_vf3_to_vf4_state_dict(
    vf3_state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Losslessly expand a VF3 SplitLegArm state_dict (74D/112D) into VF4 (77D/117D).

    - ``actor.leg_mlp`` (66 -> 12): copied verbatim (physically isolated from [3:11] and [74:77]).
    - ``actor.arm_mlp.0.weight`` (512 x 74 -> 512 x 77): copies columns [0:74] verbatim and
      zero-initializes [74:77] (3-D onboard tangential speed obs).
    - ``critic.0.weight`` (512 x 112 -> 512 x 117): copies policy columns [0:74] -> [0:74],
      VF1 privileged columns [74:112] -> [77:115], and zero-initializes [74:77] & [115:117].
    On iteration 0, both actor and critic outputs match the source VF3 checkpoint identically.
    """
    from b2_z1.assets.vf4_contract import (
        CRITIC_OBS_DIM as VF4_CRITIC_DIM,
        POLICY_OBS_DIM as VF4_POLICY_DIM,
    )

    if "actor.leg_mlp.0.weight" not in vf3_state_dict or "actor.arm_mlp.0.weight" not in vf3_state_dict:
        raise ValueError("VF3 -> VF4 transfer requires SplitLegArmActor weights (actor.leg_mlp / actor.arm_mlp).")
    w_arm = vf3_state_dict["actor.arm_mlp.0.weight"]
    w_c = vf3_state_dict["critic.0.weight"]
    if w_arm.shape[1] != POLICY_OBS_DIM:
        raise ValueError(f"Expected VF3 arm_mlp input dim {POLICY_OBS_DIM}, got {w_arm.shape[1]}.")
    if w_c.shape[1] != CRITIC_OBS_DIM:
        raise ValueError(f"Expected VF3 critic input dim {CRITIC_OBS_DIM}, got {w_c.shape[1]}.")

    out = {k: v.clone() for k, v in vf3_state_dict.items()}

    new_w_arm = w_arm.new_zeros((w_arm.shape[0], VF4_POLICY_DIM))
    new_w_arm[:, :POLICY_OBS_DIM] = w_arm
    out["actor.arm_mlp.0.weight"] = new_w_arm

    new_w_c = w_c.new_zeros((w_c.shape[0], VF4_CRITIC_DIM))
    new_w_c[:, :POLICY_OBS_DIM] = w_c[:, :POLICY_OBS_DIM]
    new_w_c[:, VF4_POLICY_DIM : VF4_POLICY_DIM + (CRITIC_OBS_DIM - POLICY_OBS_DIM)] = w_c[:, POLICY_OBS_DIM:]
    out["critic.0.weight"] = new_w_c
    return out
