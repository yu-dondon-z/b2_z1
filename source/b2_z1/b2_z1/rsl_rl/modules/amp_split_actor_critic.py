"""Decoupled leg/arm actor-critic for VF3 closed-loop point-to-line control.

The external policy interface remains identical to VF1/VF2 (74-D policy obs -> 19-D joint
actions), so PPO, AMP, left/right mirror symmetry, TorchScript export, and MuJoCo vision
deployment remain drop-in compatible. Internally, the actor splits into two dedicated MLPs:

  - ``leg_mlp`` (66 -> 12): receives ``velocity_commands(3)`` + full 63-D proprioception
    (``base_ang_vel(3)``, ``projected_gravity(3)``, ``joint_pos_rel(19)``,
    ``joint_vel_rel(19)``, ``actions(19)``), physically excluding the 8-D ground-referenced
    ``ee_line_error`` slice ``[3:11]``. By construction,
    ``d(a_leg) / d(ee_line_error) == 0`` identically for all states and training iterations.
  - ``arm_mlp`` (74 -> 7): receives all 74-D observations (including the 8-D PI
    ``ee_line_error``) and outputs the 7 ROKAE AR5 arm joint targets.

Outputs are recombined into the exact PhysX 19-DOF articulation joint order via
``torch.index_select`` so ``torch.jit.trace`` exports cleanly without in-place scatter ops.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation

from .amp_actor_critic import AMP_ActorCritic

VF3_POLICY_OBS_DIM = 74
VF3_LINE_ERROR_SLICE = (3, 11)
VF3_LEG_OBS_INDICES: tuple[int, ...] = (0, 1, 2) + tuple(range(11, 74))
VF3_LEG_ACTION_INDICES: tuple[int, ...] = (0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13)
VF3_ARM_ACTION_INDICES: tuple[int, ...] = (4, 9, 14, 15, 16, 17, 18)


def compute_scatter_order(
    leg_action_indices: Sequence[int],
    arm_action_indices: Sequence[int],
    num_actions: int,
) -> tuple[int, ...]:
    """Return index_select permutation mapping ``cat(leg_act, arm_act)`` back to articulation order."""
    combined = tuple(int(i) for i in leg_action_indices) + tuple(int(i) for i in arm_action_indices)
    if len(combined) != num_actions or sorted(combined) != list(range(num_actions)):
        raise ValueError(
            f"leg_action_indices ({leg_action_indices}) and arm_action_indices ({arm_action_indices}) "
            f"must partition range({num_actions})."
        )
    pos_by_joint = {joint_idx: pos for pos, joint_idx in enumerate(combined)}
    return tuple(pos_by_joint[j] for j in range(num_actions))


def _build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    activation_name: str,
) -> nn.Sequential:
    if not hidden_dims:
        return nn.Sequential(nn.Linear(input_dim, output_dim))
    layers: list[nn.Module] = []
    layers.append(nn.Linear(input_dim, int(hidden_dims[0])))
    layers.append(resolve_nn_activation(activation_name))
    for layer_index in range(len(hidden_dims)):
        if layer_index == len(hidden_dims) - 1:
            layers.append(nn.Linear(int(hidden_dims[layer_index]), output_dim))
        else:
            layers.append(nn.Linear(int(hidden_dims[layer_index]), int(hidden_dims[layer_index + 1])))
            layers.append(resolve_nn_activation(activation_name))
    return nn.Sequential(*layers)


class SplitLegArmActor(nn.Module):
    """Dual-branch actor: leg MLP excludes ``ee_line_error``; arm MLP sees full 74-D obs."""

    def __init__(
        self,
        num_actor_obs: int,
        num_actions: int,
        actor_hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        leg_obs_indices: Sequence[int] = VF3_LEG_OBS_INDICES,
        leg_action_indices: Sequence[int] = VF3_LEG_ACTION_INDICES,
        arm_action_indices: Sequence[int] = VF3_ARM_ACTION_INDICES,
    ) -> None:
        super().__init__()
        leg_obs_tuple = tuple(int(i) for i in leg_obs_indices)
        leg_act_tuple = tuple(int(i) for i in leg_action_indices)
        arm_act_tuple = tuple(int(i) for i in arm_action_indices)

        if not leg_obs_tuple or len(set(leg_obs_tuple)) != len(leg_obs_tuple):
            raise ValueError("leg_obs_indices must be non-empty and unique.")
        if min(leg_obs_tuple) < 0 or max(leg_obs_tuple) >= num_actor_obs:
            raise ValueError(f"leg_obs_indices out of bounds for num_actor_obs={num_actor_obs}.")

        scatter_order = compute_scatter_order(leg_act_tuple, arm_act_tuple, num_actions)

        self.num_actor_obs = int(num_actor_obs)
        self.num_actions = int(num_actions)
        self.leg_obs_indices = leg_obs_tuple
        self.leg_action_indices = leg_act_tuple
        self.arm_action_indices = arm_act_tuple

        self.register_buffer("leg_obs_idx", torch.tensor(leg_obs_tuple, dtype=torch.long))
        self.register_buffer("scatter_order", torch.tensor(scatter_order, dtype=torch.long))

        self.leg_mlp = _build_mlp(len(leg_obs_tuple), actor_hidden_dims, len(leg_act_tuple), activation)
        self.arm_mlp = _build_mlp(num_actor_obs, actor_hidden_dims, len(arm_act_tuple), activation)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        leg_obs = torch.index_select(observations, dim=-1, index=self.leg_obs_idx)
        leg_actions = self.leg_mlp(leg_obs)
        arm_actions = self.arm_mlp(observations)
        combined = torch.cat((leg_actions, arm_actions), dim=-1)
        return torch.index_select(combined, dim=-1, index=self.scatter_order)


class AMP_SplitLegArmActorCritic(AMP_ActorCritic):
    """Drop-in AMP_ActorCritic using a physically decoupled leg(66->12) / arm(74->7) actor."""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        leg_obs_indices: Sequence[int] = VF3_LEG_OBS_INDICES,
        leg_action_indices: Sequence[int] = VF3_LEG_ACTION_INDICES,
        arm_action_indices: Sequence[int] = VF3_ARM_ACTION_INDICES,
        **kwargs,
    ):
        if kwargs:
            print(
                "AMP_SplitLegArmActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        nn.Module.__init__(self)

        self.actor = SplitLegArmActor(
            num_actor_obs=num_actor_obs,
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            activation=activation,
            leg_obs_indices=leg_obs_indices,
            leg_action_indices=leg_action_indices,
            arm_action_indices=arm_action_indices,
        )
        self.critic = _build_mlp(num_critic_obs, critic_hidden_dims, 1, activation)

        print(
            f"Split Actor Leg MLP ({len(self.actor.leg_obs_indices)}->{len(self.actor.leg_action_indices)}): "
            f"{self.actor.leg_mlp}"
        )
        print(
            f"Split Actor Arm MLP ({num_actor_obs}->{len(self.actor.arm_action_indices)}): "
            f"{self.actor.arm_mlp}"
        )
        print(f"Critic MLP ({num_critic_obs}->1): {self.critic}")

        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        self.distribution = None
        Normal.set_default_validate_args(False)
