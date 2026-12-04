# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import statistics
import tempfile
import time
import torch
from copy import deepcopy
from collections import deque

import rsl_rl
# from rsl_rl.algorithms import PPO, Distillation
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    EmpiricalNormalization,
    StudentTeacher,
    StudentTeacherRecurrent,
)
from rsl_rl.utils import store_code_state


from b2_z1.rsl_rl.algorithms import AMP_PPO
from rsl_rl.algorithms import PPO, Distillation
from b2_z1.rsl_rl.modules import AMP_ActorCritic, AMP_SplitLegArmActorCritic

from b2_z1.rsl_rl.networks import AMP_Discriminator
from b2_z1.rsl_rl.datasets import AMPLoader
from b2_z1.rsl_rl.utils import Normalizer
from b2_z1.rsl_rl.utils.curriculum_state import capture_curriculum_state, legacy_curriculum_state, restore_curriculum_state
from b2_z1.rsl_rl.utils.vd5_curriculum_state import capture_vd5_curriculum_state, restore_vd5_curriculum_state
from b2_z1.rsl_rl.utils.checkpoint_retention import CheckpointRetention
from b2_z1.rsl_rl.utils.amp_reward_metrics import METRIC_NAMES, reward_metrics
from b2_z1.rsl_rl.utils.vd18_tracking_metrics import TOTAL_NAMES, tracking_log_values
from b2_z1.rsl_rl.utils.vd19_tracking_metrics import NAMES as VD19_NAMES, log_values as vd19_log_values
from b2_z1.rsl_rl.utils.vd20_alignment_metrics import NAMES as VD20_NAMES, log_values as vd20_log_values


class AMP_OnPolicyRunner:
    """On-policy runner for training and evaluation."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = deepcopy(train_cfg)
        self.checkpoint_retention = CheckpointRetention(log_dir, self.cfg.get("keep_last_checkpoints", 0))
        self.alg_cfg = self.cfg["algorithm"]
        self.policy_cfg = self.cfg["policy"]
        self.device = device
        self.env = env

        self.amp_cfg = train_cfg["amp_cfg"]

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve training type depending on the algorithm
        if self.alg_cfg["class_name"] == "PPO":
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] == "Distillation":
            self.training_type = "distillation"
        elif self.alg_cfg["class_name"] == "AMP_PPO":
            self.training_type = "rl"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")

        # resolve dimensions of observations
        obs, extras = self.env.get_observations()
        num_obs = obs.shape[1]

        # resolve type of privileged observations
        if self.training_type == "rl":
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        # resolve dimensions of privileged observations
        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs

        # evaluate the policy class
        policy_class = eval(self.policy_cfg.pop("class_name"))
        policy: AMP_ActorCritic | ActorCritic | ActorCriticRecurrent | StudentTeacher | StudentTeacherRecurrent = policy_class(
            num_obs, num_privileged_obs, self.env.num_actions, **self.policy_cfg
        ).to(self.device)
        if isinstance(policy, AMP_SplitLegArmActorCritic):
            unwrapped = getattr(self.env, "unwrapped", None)
            action_manager = getattr(unwrapped, "action_manager", None)
            if action_manager is not None:
                from b2_z1.tasks.manager_based.b2_z1.mdp.ve1_symmetry import JOINT_NAMES

                action_term = action_manager.get_term("JointPositionAction")
                if tuple(action_term._joint_names) != JOINT_NAMES:
                    raise ValueError(
                        "AMP_SplitLegArmActorCritic requires exact B2+AR5 19-DOF joint ordering "
                        f"{JOINT_NAMES}, got {tuple(action_term._joint_names)}"
                    )


        amp_data = AMPLoader(
            device,
            time_between_frames=self.env.env.unwrapped.step_dt, # !self.env.dt,
            preload_transitions=log_dir is not None,
            num_preload_transitions=self.amp_cfg['amp_num_preload_transitions'],
            motion_files=self.amp_cfg["amp_motion_files"]
        )

        amp_normalizer = Normalizer(amp_data.observation_dim)

        discriminator = AMP_Discriminator(
            input_dim=amp_data.observation_dim * 2,
            amp_reward_coef=self.amp_cfg["amp_reward_coef"],
            hidden_layer_sizes=self.amp_cfg["amp_discr_hidden_dims"],
            device=self.device,
            task_reward_lerp=self.amp_cfg["amp_task_reward_lerp"]
        )




        # resolve dimension of rnd gated state
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # min_std = (
        #     torch.tensor(self.alg_cfg["min_normalized_std"], device=self.device) *
        #     (torch.abs(self.env.dof_pos_limits[:, 1] - self.env.dof_pos_limits[:, 0]))
        # )

        limits = self.env.unwrapped.scene["robot"].data.joint_pos_limits[0]
        up_limit, low_limit = limits[:, 1], limits[:, 0]

        min_std = (
            torch.tensor(self.amp_cfg["min_normalized_std"], device=self.device) *
            (up_limit - low_limit)
        )
        if min_std.numel() != self.env.num_actions:
            raise ValueError("min_normalized_std must contain one entry per robot action.")
        if extras["observations"]["amp_obs"].shape[-1] != amp_data.observation_dim:
            raise ValueError("AMP observation dimensions do not match the motion dataset.")



        # initialize algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        self.alg: AMP_PPO |PPO | Distillation = alg_class(
            policy, discriminator, amp_data, amp_normalizer, min_std,
            device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg
        )

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.privileged_obs_normalizer = EmpiricalNormalization(shape=[num_privileged_obs], until=1.0e8).to(
                self.device
            )
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

        # init storage and model
        self.alg.init_storage(
            self.training_type,
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_privileged_obs],
            [self.env.num_actions],
        )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.logger_type = self.cfg.get("logger", "tensorboard").lower()
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # check if teacher is loaded
        if self.training_type == "distillation" and not self.alg.policy.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        obs, extras = self.env.get_observations()
        privileged_obs = extras["observations"].get(self.privileged_obs_type, obs)
        obs, privileged_obs = obs.to(self.device), privileged_obs.to(self.device)

        amp_obs = self.env.get_amp_observations()
        amp_obs = amp_obs.to(self.device)

        self.train_mode()  # switch to train mode (for dropout for example)
        self.alg.discriminator.train()


        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
            # TODO: Do we need to synchronize empirical normalizers?
            #   Right now: No, because they all should converge to the same values "asymptotically".

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            amp_reward_accounting = torch.zeros(len(METRIC_NAMES), device=self.device)
            task_tracking_totals = torch.zeros(len(TOTAL_NAMES), device=self.device)
            track_vd18 = self.cfg.get("experiment_name") == "b2_z1_vd18_dense_tracking_amp"
            track_vd19 = self.cfg.get("experiment_name") == "b2_z1_vd19_clearance_heading_amp"
            if track_vd19:
                vd19_totals = torch.zeros(2 * len(VD19_NAMES), device=self.device)
            track_vd20 = self.cfg.get("experiment_name") in {
                "b2_z1_vd20_alignment_amp", "b2_z1_vd21_split_velocity_amp", "b2_z1_vd22_staged_amp",
            }
            if track_vd20:
                vd20_totals = torch.zeros(2 * len(VD20_NAMES), device=self.device)
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs, privileged_obs, amp_obs)
                    # Step the environment
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    if track_vd18:
                        # Produced by the TCP reward before autoreset, not a post-reset snapshot.
                        task_tracking_totals += self.env.unwrapped._vd18_tracking_sample.to(self.device)
                    if track_vd19:
                        vd19_totals += self.env.unwrapped._vd19_tracking_sample.to(self.device)
                    if track_vd20:
                        vd20_totals += self.env.unwrapped._vd20_alignment_sample.to(self.device)
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))

                    next_amp_obs = self.env.get_amp_observations()
                    next_amp_obs = next_amp_obs.to(self.device)

                    # Account for terminal states.
                    reset_env_ids = infos["reset_env_ids"]
                    terminal_amp_states = infos["terminal_amp_states"]
                    next_amp_obs_with_term = torch.clone(next_amp_obs)
                    next_amp_obs_with_term[reset_env_ids] = terminal_amp_states


                    # perform normalization
                    obs = self.obs_normalizer(obs)
                    if self.privileged_obs_type is not None:
                        privileged_obs = self.privileged_obs_normalizer(
                            infos["observations"][self.privileged_obs_type].to(self.device)
                        )
                    else:
                        privileged_obs = obs

                    task_rewards = rewards
                    rewards, amp_scores = self.alg.discriminator.predict_amp_reward(
                        amp_obs, next_amp_obs_with_term, task_rewards, normalizer=self.alg.amp_normalizer)
                    amp_reward_accounting += reward_metrics(
                        self.alg.discriminator, task_rewards, rewards, amp_scores)
                    amp_obs = torch.clone(next_amp_obs)

                    # process the step
                    self.alg.process_env_step(rewards, dones, infos, next_amp_obs_with_term)

                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # book keeping
                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        # -- common
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # compute returns
                if self.training_type == "rl":
                    self.alg.compute_returns(privileged_obs)

            # update policy
            loss_dict = self.alg.update()
            if self.cfg.get("experiment_name") in {
                "b2_ar5_ve1_staged_amp",
                "b2_ar5_vf1_closed_loop_amp",
                "b2_ar5_vf3_split_closed_loop_amp",
                "b2_ar5_vf4_constant_speed_amp",
            }:
                self._ve1_pin_locked_std()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and self.log_dir is not None and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # -- Policy
        for name, value in zip(METRIC_NAMES, locs["amp_reward_accounting"] / self.num_steps_per_env):
            self.writer.add_scalar(f"AMPReward/{name}_per_step", value.item(), locs["it"])
        if locs["track_vd18"]:
            for name, value in tracking_log_values(locs["task_tracking_totals"]).items():
                self.writer.add_scalar(f"TaskTracking/{name}", value.item(), locs["it"])
        if locs["track_vd19"]:
            for name, value in vd19_log_values(locs["vd19_totals"]).items():
                self.writer.add_scalar(f"VD19Tracking/{name}", value.item(), locs["it"])
        if locs["track_vd20"]:
            for name, value in vd20_log_values(locs["vd20_totals"]).items():
                self.writer.add_scalar(f"VD20Alignment/{name}", value.item(), locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # separate logging for intrinsic and extrinsic rewards
            if self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # everything else
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- Rewards
            if self.alg.rnd:
                log_string += (
                    f"""{'Mean extrinsic reward:':>{pad}} {statistics.mean(locs['erewbuffer']):.2f}\n"""
                    f"""{'Mean intrinsic reward:':>{pad}} {statistics.mean(locs['irewbuffer']):.2f}\n"""
                )
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime(
                "%H:%M:%S",
                time.gmtime(
                    self.tot_time / (locs['it'] - locs['start_iter'] + 1)
                    * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
                )
            )}\n"""
        )
        print(log_string)

    def _ve1_pin_locked_std(self, clamp_max: float | None = None):
        """Clamp VE1 transfer action noise std and pin locked zero-scale joints."""
        std = getattr(self.alg.policy, "std", None)
        if std is None:
            return
        from b2_z1.assets.ve1_contract import LOCKED_JOINT_STD

        locked = getattr(self, "_ve1_locked_indices", None)
        if locked is None:
            action = self.env.unwrapped.action_manager.get_term("JointPositionAction")
            scale = torch.as_tensor(action._scale, device=std.device)
            if scale.ndim >= 2:
                scale = scale[0]
            locked = (scale == 0.0).nonzero(as_tuple=True)[0].tolist() if scale.ndim == 1 else []
            self._ve1_locked_indices = locked
        with torch.no_grad():
            if clamp_max is not None:
                std.clamp_(min=LOCKED_JOINT_STD, max=clamp_max)
            if locked:
                std[locked] = LOCKED_JOINT_STD

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
            "discriminator_state_dict": self.alg.discriminator.state_dict(),
            "amp_normalizer_state_dict": {
                "mean": self.alg.amp_normalizer.mean,
                "var": self.alg.amp_normalizer.var,
                "count": self.alg.amp_normalizer.count,
            },
        }
        experiment_name = self.cfg.get("experiment_name")
        saved_dict["training_experiment_name"] = experiment_name
        if experiment_name == "b2_z1_vd22_staged_amp":
            from b2_z1.assets.vd22_contract import validate_environment

            cfg = self.env.unwrapped.cfg
            validate_environment(cfg)
            saved_dict.update(vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                              vd22_source_checkpoint=deepcopy(self.vd22_source_checkpoint),
                              **{name: deepcopy(getattr(cfg, name)) for name in (
                                  "vd22_stage_profile", "vd22_speed_profile", "vd21_speed_profile",
                                  "vd20_alignment_profile", "vd14_posture_profile", "vd13_mount_profile",
                                  "vd12_geometry_profile")})
        if experiment_name == "b2_ar5_ve1_staged_amp":
            from b2_z1.assets.ve1_contract import validate_environment as validate_ve1_environment

            cfg = self.env.unwrapped.cfg
            validate_ve1_environment(cfg)
            saved_dict.update(
                vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                ve1_source_checkpoint=deepcopy(getattr(self, "ve1_source_checkpoint", None)),
                **{name: deepcopy(getattr(cfg, name)) for name in (
                    "ve1_stage_profile", "ve1_speed_profile", "vd12_geometry_profile")},
            )
        if experiment_name == "b2_ar5_vf1_closed_loop_amp":
            from b2_z1.assets.vf1_contract import validate_environment as validate_vf1_environment

            cfg = self.env.unwrapped.cfg
            validate_vf1_environment(cfg)
            saved_dict.update(
                vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                vf1_source_checkpoint=deepcopy(getattr(self, "vf1_source_checkpoint", None)),
                **{name: deepcopy(getattr(cfg, name)) for name in (
                    "vf1_stage_profile", "vf1_speed_profile", "vd12_geometry_profile")},
            )
        if experiment_name == "b2_ar5_vf3_split_closed_loop_amp":
            from b2_z1.assets.vf3_contract import validate_environment as validate_vf3_environment

            cfg = self.env.unwrapped.cfg
            validate_vf3_environment(cfg)
            saved_dict.update(
                vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                vf3_source_checkpoint=deepcopy(getattr(self, "vf3_source_checkpoint", None)),
                **{name: deepcopy(getattr(cfg, name)) for name in (
                    "vf3_stage_profile", "vf3_speed_profile", "vd12_geometry_profile")},
            )
        if experiment_name == "b2_ar5_vf4_constant_speed_amp":
            from b2_z1.assets.vf4_contract import validate_environment as validate_vf4_environment

            cfg = self.env.unwrapped.cfg
            validate_vf4_environment(cfg)
            saved_dict.update(
                vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                vf4_source_checkpoint=deepcopy(getattr(self, "vf4_source_checkpoint", None)),
                **{name: deepcopy(getattr(cfg, name)) for name in (
                    "vf4_stage_profile", "vf4_speed_profile", "vd12_geometry_profile")},
            )
        if experiment_name in {"b2_z1_vd20_alignment_amp", "b2_z1_vd21_split_velocity_amp"}:
            if experiment_name == "b2_z1_vd21_split_velocity_amp":
                from b2_z1.assets.vd21_contract import validate_environment_profile
                saved_dict.update(
                    vd21_speed_profile=deepcopy(self.env.unwrapped.cfg.vd21_speed_profile),
                    vd21_parent_checkpoint=deepcopy(self.vd21_parent_checkpoint),
                )
            else:
                from b2_z1.assets.vd20_contract import validate_environment_profile
            validate_environment_profile(self.env.unwrapped.cfg)
            saved_dict.update(
                vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                vd20_alignment_profile=deepcopy(self.env.unwrapped.cfg.vd20_alignment_profile),
                vd14_posture_profile=deepcopy(self.env.unwrapped.cfg.vd14_posture_profile),
                vd13_mount_profile=deepcopy(self.env.unwrapped.cfg.vd13_mount_profile),
                vd12_geometry_profile=deepcopy(self.env.unwrapped.cfg.vd12_geometry_profile),
                vd20_parent_checkpoint=deepcopy(getattr(self, "vd20_parent_checkpoint", None)))
        if experiment_name == "b2_z1_vd19_clearance_heading_amp":
            from b2_z1.assets.vd19_contract import validate_environment_profile
            validate_environment_profile(self.env.unwrapped.cfg)
            saved_dict.update(
                vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                vd19_refinement_profile=deepcopy(self.env.unwrapped.cfg.vd19_refinement_profile),
                vd14_posture_profile=deepcopy(self.env.unwrapped.cfg.vd14_posture_profile),
                vd13_mount_profile=deepcopy(self.env.unwrapped.cfg.vd13_mount_profile),
                vd12_geometry_profile=deepcopy(self.env.unwrapped.cfg.vd12_geometry_profile),
                vd19_parent_checkpoint=deepcopy(getattr(self, "vd19_parent_checkpoint", None)))
        if experiment_name == "b2_z1_vd18_dense_tracking_amp":
            from b2_z1.assets.vd18_contract import validate_environment_profile
            validate_environment_profile(self.env.unwrapped.cfg)
            saved_dict.update(
                vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                vd18_tracking_profile=deepcopy(self.env.unwrapped.cfg.vd18_tracking_profile),
                vd13_mount_profile=deepcopy(self.env.unwrapped.cfg.vd13_mount_profile),
                vd12_geometry_profile=deepcopy(self.env.unwrapped.cfg.vd12_geometry_profile))
        if experiment_name == "b2_z1_vd17_amp_reference":
            from b2_z1.assets.vd17_contract import validate_environment_profile
            validate_environment_profile(self.env.unwrapped.cfg)
            saved_dict.update(
                vd5_curriculum_state=capture_vd5_curriculum_state(self.env),
                vd17_reference_profile=deepcopy(self.env.unwrapped.cfg.vd17_reference_profile),
                vd13_mount_profile=deepcopy(self.env.unwrapped.cfg.vd13_mount_profile),
                vd12_geometry_profile=deepcopy(self.env.unwrapped.cfg.vd12_geometry_profile))
        if experiment_name == "b2_z1_vd2_curve_amp":
            saved_dict["vd2_curriculum_state"] = capture_curriculum_state(self.env)
        elif experiment_name == "b2_z1_vd3_curve_amp":
            saved_dict["vd3_curriculum_state"] = capture_curriculum_state(self.env)
        elif experiment_name == "b2_z1_vd4_front_calibrated_amp":
            saved_dict["vd4_curriculum_state"] = capture_curriculum_state(self.env)
        elif experiment_name in {"b2_z1_vd5_world_seam_amp", "b2_z1_vd5_startup_amp", "b2_z1_vd6_smooth_amp", "b2_z1_vd7_tcp_amp", "b2_z1_vd8_roll_landing_amp", "b2_z1_vd9_physics_rate_amp", "b2_z1_vd10_hollow_gun_amp", "b2_z1_vd11_motion_quality_amp", "b2_z1_vd12_geometry_guard_amp", "b2_z1_vd13_mount75_amp", "b2_z1_vd14_posture_amp", "b2_z1_vd15_swing_rhythm_amp", "b2_z1_vd16_load_balance_amp"}:
            saved_dict["vd5_curriculum_state"] = capture_vd5_curriculum_state(self.env)
        if experiment_name in {"b2_z1_vd12_geometry_guard_amp", "b2_z1_vd13_mount75_amp", "b2_z1_vd14_posture_amp", "b2_z1_vd15_swing_rhythm_amp", "b2_z1_vd16_load_balance_amp"}:
            geometry_profile = getattr(self.env.unwrapped.cfg, "vd12_geometry_profile", None)
            if not isinstance(geometry_profile, dict) or not geometry_profile or "version" not in geometry_profile:
                raise ValueError("VD12 checkpoints require a declared geometry profile")
            saved_dict["vd12_geometry_profile"] = deepcopy(geometry_profile)
        if experiment_name in {'b2_z1_vd13_mount75_amp', 'b2_z1_vd14_posture_amp', 'b2_z1_vd15_swing_rhythm_amp', 'b2_z1_vd16_load_balance_amp'}:
            saved_dict['vd13_mount_profile'] = deepcopy(self.env.unwrapped.cfg.vd13_mount_profile)
        if experiment_name in {'b2_z1_vd14_posture_amp', 'b2_z1_vd15_swing_rhythm_amp', 'b2_z1_vd16_load_balance_amp'}:
            saved_dict['vd14_posture_profile'] = deepcopy(self.env.unwrapped.cfg.vd14_posture_profile)
        if experiment_name in {'b2_z1_vd15_swing_rhythm_amp', 'b2_z1_vd16_load_balance_amp'}:
            saved_dict['vd15_gait_profile'] = deepcopy(self.env.unwrapped.cfg.vd15_gait_profile)
        if experiment_name == 'b2_z1_vd16_load_balance_amp':
            saved_dict['vd16_balance_profile'] = deepcopy(self.env.unwrapped.cfg.vd16_balance_profile)
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()

        # save model
        # Publish a complete checkpoint before considering any retention deletions.
        existed_before = os.path.lexists(path)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(path)),
                                             prefix=".checkpoint_", suffix=".partial", delete=False) as temporary:
                temporary_path = temporary.name
            torch.save(saved_dict, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)

        # upload model to external logging service
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)
        self.checkpoint_retention.saved(path, existed_before=existed_before)

    def load(self, path: str, load_optimizer: bool = True, restore_curriculum: bool = False,
             legacy_curriculum=None, migrate_vd5_startup: bool = False, migrate_vd6: bool = False,
             migrate_vd7: bool = False, migrate_vd8: bool = False, migrate_vd9: bool = False,
             migrate_vd11: bool = False, migrate_vd12: bool = False, migrate_vd13: bool = False,
             migrate_vd14: bool = False, migrate_vd15: bool = False, migrate_vd16: bool = False,
             migrate_vd19: bool = False, migrate_vd20: bool = False, migrate_vd21: bool = False,
             migrate_vd22: bool = False):
        loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
        is_vd22 = self.cfg.get("experiment_name") == "b2_z1_vd22_staged_amp"
        if migrate_vd22 and not is_vd22:
            raise ValueError("VD22 transfer must target VD22")
        if is_vd22:
            from hashlib import sha256
            from pathlib import Path

            from b2_z1.assets.vd22_contract import validate_checkpoint

            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16, migrate_vd19, migrate_vd20, migrate_vd21)):
                raise ValueError("VD22 cannot use historical migration flags")
            digest = sha256(Path(path).read_bytes()).hexdigest() if migrate_vd22 else None
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg, transfer=migrate_vd22,
                                load_optimizer=load_optimizer, restore_curriculum=restore_curriculum, digest=digest)
            if migrate_vd22:
                self.vd22_source_checkpoint = dict(path=str(Path(path).resolve()), sha256=digest,
                                                   experiment=loaded_dict["training_experiment_name"],
                                                   stage=loaded_dict.get("vd22_stage_profile", {}).get("stage"),
                                                   iteration=loaded_dict["iter"])
            else:
                restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
                self.vd22_source_checkpoint = loaded_dict["vd22_source_checkpoint"]
            restore_curriculum = False
        is_ve1 = self.cfg.get("experiment_name") == "b2_ar5_ve1_staged_amp"
        if is_ve1:
            from hashlib import sha256
            from pathlib import Path

            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16, migrate_vd19, migrate_vd20,
                    migrate_vd21, migrate_vd22)):
                raise ValueError("VE1 cannot use historical VD migration flags")
            if loaded_dict.get("training_experiment_name") != "b2_ar5_ve1_staged_amp":
                raise ValueError(
                    f"VE1 requires a VE1 checkpoint, got {loaded_dict.get('training_experiment_name')!r}"
                )
            if restore_curriculum:
                if loaded_dict.get("ve1_stage_profile") != self.env.unwrapped.cfg.ve1_stage_profile:
                    raise ValueError("VE1 same-stage --resume requires matching ve1_stage_profile; use --ve1-from for stage transfer")
                restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
                self.ve1_source_checkpoint = loaded_dict.get("ve1_source_checkpoint")
                restore_curriculum = False
            else:
                self.ve1_source_checkpoint = dict(
                    path=str(Path(path).resolve()),
                    sha256=sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=loaded_dict["training_experiment_name"],
                    stage=(loaded_dict.get("ve1_stage_profile") or {}).get("stage_key"),
                    iteration=loaded_dict["iter"],
                )
        is_vf1 = self.cfg.get("experiment_name") == "b2_ar5_vf1_closed_loop_amp"
        vf1_from_ve1 = False
        if is_vf1:
            from hashlib import sha256
            from pathlib import Path

            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16, migrate_vd19, migrate_vd20,
                    migrate_vd21, migrate_vd22)):
                raise ValueError("VF1 cannot use historical VD migration flags")
            src_exp = loaded_dict.get("training_experiment_name")
            if src_exp not in {"b2_ar5_vf1_closed_loop_amp", "b2_ar5_ve1_staged_amp"}:
                raise ValueError(
                    f"VF1 requires a VF1 or VE1 checkpoint, got {src_exp!r}"
                )
            if src_exp == "b2_ar5_ve1_staged_amp":
                if load_optimizer or restore_curriculum:
                    raise ValueError(
                        "VE1 -> VF1 warm start requires --vf1-from (fresh optimizer, no curriculum restore)"
                    )
                vf1_from_ve1 = True
                self.vf1_source_checkpoint = dict(
                    path=str(Path(path).resolve()),
                    sha256=sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=src_exp,
                    stage=(loaded_dict.get("ve1_stage_profile") or {}).get("stage_key"),
                    iteration=loaded_dict["iter"],
                    transfer_mode="bias_folded_ve1_73d_to_vf1_74d",
                )
            elif restore_curriculum:
                if loaded_dict.get("vf1_stage_profile") != self.env.unwrapped.cfg.vf1_stage_profile:
                    raise ValueError(
                        "VF1 same-stage --resume requires matching vf1_stage_profile; use --vf1-from for stage transfer"
                    )
                restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
                self.vf1_source_checkpoint = loaded_dict.get("vf1_source_checkpoint")
                restore_curriculum = False
            else:
                self.vf1_source_checkpoint = dict(
                    path=str(Path(path).resolve()),
                    sha256=sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=src_exp,
                    stage=(loaded_dict.get("vf1_stage_profile") or {}).get("stage_key"),
                    iteration=loaded_dict["iter"],
                    transfer_mode="vf1_stage_transfer",
                )
        is_vf3 = self.cfg.get("experiment_name") == "b2_ar5_vf3_split_closed_loop_amp"
        vf3_from_ve1 = False
        if is_vf3:
            from hashlib import sha256
            from pathlib import Path

            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16, migrate_vd19, migrate_vd20,
                    migrate_vd21, migrate_vd22)):
                raise ValueError("VF3 cannot use historical VD migration flags")
            src_exp = loaded_dict.get("training_experiment_name")
            if src_exp not in {"b2_ar5_vf3_split_closed_loop_amp", "b2_ar5_ve1_staged_amp"}:
                raise ValueError(
                    f"VF3 requires a VF3 or VE1 checkpoint, got {src_exp!r}"
                )
            if src_exp == "b2_ar5_ve1_staged_amp":
                if load_optimizer or restore_curriculum:
                    raise ValueError(
                        "VE1 -> VF3 warm start requires --vf3-from (fresh optimizer, no curriculum restore)"
                    )
                vf3_from_ve1 = True
                self.vf3_source_checkpoint = dict(
                    path=str(Path(path).resolve()),
                    sha256=sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=src_exp,
                    stage=(loaded_dict.get("ve1_stage_profile") or {}).get("stage_key"),
                    iteration=loaded_dict["iter"],
                    transfer_mode="split_leg66_arm74_from_ve1_73d",
                )
            elif restore_curriculum:
                if loaded_dict.get("vf3_stage_profile") != self.env.unwrapped.cfg.vf3_stage_profile:
                    raise ValueError(
                        "VF3 same-stage --resume requires matching vf3_stage_profile; use --vf3-from for stage transfer"
                    )
                restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
                self.vf3_source_checkpoint = loaded_dict.get("vf3_source_checkpoint")
                restore_curriculum = False
            else:
                self.vf3_source_checkpoint = dict(
                    path=str(Path(path).resolve()),
                    sha256=sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=src_exp,
                    stage=(loaded_dict.get("vf3_stage_profile") or {}).get("stage_key"),
                    iteration=loaded_dict["iter"],
                    transfer_mode="vf3_stage_transfer",
                )
        is_vf4 = self.cfg.get("experiment_name") == "b2_ar5_vf4_constant_speed_amp"
        vf4_from_vf3 = False
        if is_vf4:
            from hashlib import sha256
            from pathlib import Path

            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16, migrate_vd19, migrate_vd20,
                    migrate_vd21, migrate_vd22)):
                raise ValueError("VF4 cannot use historical VD migration flags")
            src_exp = loaded_dict.get("training_experiment_name")
            if src_exp not in {"b2_ar5_vf4_constant_speed_amp", "b2_ar5_vf3_split_closed_loop_amp"}:
                raise ValueError(
                    f"VF4 requires a VF4 or VF3 checkpoint, got {src_exp!r}"
                )
            if src_exp == "b2_ar5_vf3_split_closed_loop_amp":
                if load_optimizer or restore_curriculum:
                    raise ValueError(
                        "VF3 -> VF4 warm start requires --vf4-from (fresh optimizer, no curriculum restore)"
                    )
                vf4_from_vf3 = True
                self.vf4_source_checkpoint = dict(
                    path=str(Path(path).resolve()),
                    sha256=sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=src_exp,
                    stage=(loaded_dict.get("vf3_stage_profile") or {}).get("stage_key"),
                    iteration=loaded_dict["iter"],
                    transfer_mode="split_leg66_arm77_from_vf3_74d",
                )
            elif restore_curriculum:
                if loaded_dict.get("vf4_stage_profile") != self.env.unwrapped.cfg.vf4_stage_profile:
                    raise ValueError(
                        "VF4 same-stage --resume requires matching vf4_stage_profile; use --vf4-from for stage transfer"
                    )
                restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
                self.vf4_source_checkpoint = loaded_dict.get("vf4_source_checkpoint")
                restore_curriculum = False
            else:
                self.vf4_source_checkpoint = dict(
                    path=str(Path(path).resolve()),
                    sha256=sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=src_exp,
                    stage=(loaded_dict.get("vf4_stage_profile") or {}).get("stage_key"),
                    iteration=loaded_dict["iter"],
                    transfer_mode="vf4_stage_transfer",
                )
        is_vd21 = self.cfg.get("experiment_name") == "b2_z1_vd21_split_velocity_amp"
        if migrate_vd21 and not is_vd21:
            raise ValueError("VD21 migration must target VD21")
        if is_vd21:
            import hashlib
            from pathlib import Path

            from b2_z1.assets.vd21_contract import validate_checkpoint

            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16, migrate_vd19, migrate_vd20)):
                raise ValueError("VD21 cannot use historical migration flags")
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest() if migrate_vd21 else None
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg, migration=migrate_vd21,
                                load_optimizer=load_optimizer, restore_curriculum=restore_curriculum,
                                source_sha256=digest)
            restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
            restore_curriculum = False
            if migrate_vd21:
                self.vd21_parent_checkpoint = dict(path=str(Path(path).resolve()), sha256=digest,
                    experiment=loaded_dict["training_experiment_name"], iteration=loaded_dict["iter"])
                self.vd20_parent_checkpoint = loaded_dict.get("vd20_parent_checkpoint")
            else:
                self.vd21_parent_checkpoint = loaded_dict["vd21_parent_checkpoint"]
                self.vd20_parent_checkpoint = loaded_dict.get("vd20_parent_checkpoint")
        is_vd20 = self.cfg.get("experiment_name") == "b2_z1_vd20_alignment_amp"
        if migrate_vd20 and not is_vd20:
            raise ValueError("VD20 migration must target VD20")
        if is_vd20:
            from b2_z1.assets.vd20_contract import validate_checkpoint
            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16, migrate_vd19)):
                raise ValueError("VD20 cannot use historical migration flags")
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg, migration=migrate_vd20,
                                load_optimizer=load_optimizer, restore_curriculum=restore_curriculum)
            restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
            restore_curriculum = False
            if migrate_vd20:
                import hashlib
                from pathlib import Path
                self.vd20_parent_checkpoint = dict(path=str(Path(path).resolve()),
                    sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=loaded_dict["training_experiment_name"], iteration=loaded_dict["iter"])
            else:
                self.vd20_parent_checkpoint = loaded_dict.get("vd20_parent_checkpoint")
        is_vd19 = self.cfg.get("experiment_name") == "b2_z1_vd19_clearance_heading_amp"
        if migrate_vd19 and not is_vd19:
            raise ValueError("VD19 migration must target VD19")
        if is_vd19:
            from b2_z1.assets.vd19_contract import validate_checkpoint
            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16)):
                raise ValueError("VD19 cannot use historical migration flags")
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg, migration=migrate_vd19,
                                load_optimizer=load_optimizer, restore_curriculum=restore_curriculum)
            restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
            restore_curriculum = False
            if migrate_vd19:
                import hashlib
                from pathlib import Path
                self.vd19_parent_checkpoint = dict(path=str(Path(path).resolve()),
                    sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                    experiment=loaded_dict["training_experiment_name"], iteration=loaded_dict["iter"])
            else:
                self.vd19_parent_checkpoint = loaded_dict.get("vd19_parent_checkpoint")
        if self.cfg.get("experiment_name") == "b2_z1_vd18_dense_tracking_amp":
            from b2_z1.assets.vd18_contract import validate_checkpoint
            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16)):
                raise ValueError("VD18 cannot use historical migration modes")
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg,
                                load_optimizer=load_optimizer, restore_curriculum=restore_curriculum)
            restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
            restore_curriculum = False
        if self.cfg.get("experiment_name") == "b2_z1_vd17_amp_reference":
            from b2_z1.assets.vd17_contract import validate_checkpoint
            if any((legacy_curriculum is not None, migrate_vd5_startup, migrate_vd6, migrate_vd7,
                    migrate_vd8, migrate_vd9, migrate_vd11, migrate_vd12, migrate_vd13,
                    migrate_vd14, migrate_vd15, migrate_vd16)):
                raise ValueError("VD17 cannot use historical migration modes")
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg, source_path=path,
                                load_optimizer=load_optimizer, restore_curriculum=restore_curriculum)
            if restore_curriculum:
                restore_vd5_curriculum_state(self.env, loaded_dict["vd5_curriculum_state"])
                # State already restored using the unchanged heavy-gun workflow.
                restore_curriculum = False
        is_vd6 = self.cfg.get('experiment_name') == 'b2_z1_vd6_smooth_amp'
        is_vd7 = self.cfg.get('experiment_name') == 'b2_z1_vd7_tcp_amp'
        is_vd8 = self.cfg.get('experiment_name') == 'b2_z1_vd8_roll_landing_amp'
        is_vd9 = self.cfg.get('experiment_name') == 'b2_z1_vd9_physics_rate_amp'
        is_vd11 = self.cfg.get('experiment_name') == 'b2_z1_vd11_motion_quality_amp'
        is_vd12 = self.cfg.get('experiment_name') == 'b2_z1_vd12_geometry_guard_amp'
        is_vd13 = self.cfg.get('experiment_name') == 'b2_z1_vd13_mount75_amp'
        is_vd14 = self.cfg.get('experiment_name') == 'b2_z1_vd14_posture_amp'
        is_vd15 = self.cfg.get('experiment_name') == 'b2_z1_vd15_swing_rhythm_amp'
        is_vd16 = self.cfg.get('experiment_name') == 'b2_z1_vd16_load_balance_amp'
        if migrate_vd16 and not is_vd16:
            raise ValueError('VD16 migration must target VD16')
        if is_vd16:
            if legacy_curriculum is not None or any((migrate_vd15, migrate_vd14, migrate_vd13,
                    migrate_vd12, migrate_vd11, migrate_vd9, migrate_vd8, migrate_vd7,
                    migrate_vd6, migrate_vd5_startup)):
                raise ValueError('VD16 cannot use legacy migration modes')
            from b2_z1.assets.vd16_contract import validate_checkpoint
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg.vd16_balance_profile,
                                self.env.unwrapped.cfg.vd15_gait_profile,
                                self.env.unwrapped.cfg.vd14_posture_profile,
                                self.env.unwrapped.cfg.vd13_mount_profile,
                                self.env.unwrapped.cfg.vd12_geometry_profile,
                                migration=migrate_vd16, load_optimizer=load_optimizer,
                                restore_curriculum=restore_curriculum)
        if migrate_vd15 and (not is_vd15 or legacy_curriculum is not None or any((
                migrate_vd14, migrate_vd13, migrate_vd12, migrate_vd11, migrate_vd9,
                migrate_vd8, migrate_vd7, migrate_vd6, migrate_vd5_startup))):
            raise ValueError('VD15 migration must be exclusive and target VD15')
        if is_vd15:
            if legacy_curriculum is not None or any((migrate_vd14, migrate_vd13, migrate_vd12,
                    migrate_vd11, migrate_vd9, migrate_vd8, migrate_vd7, migrate_vd6, migrate_vd5_startup)):
                raise ValueError('VD15 cannot use legacy migration modes')
            from b2_z1.assets.vd15_contract import validate_checkpoint
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg.vd15_gait_profile,
                                self.env.unwrapped.cfg.vd14_posture_profile,
                                self.env.unwrapped.cfg.vd13_mount_profile,
                                self.env.unwrapped.cfg.vd12_geometry_profile,
                                migration=migrate_vd15, load_optimizer=load_optimizer,
                                restore_curriculum=restore_curriculum)
        if migrate_vd14 and (not is_vd14 or legacy_curriculum is not None or any((
                migrate_vd13, migrate_vd12, migrate_vd11, migrate_vd9, migrate_vd8,
                migrate_vd7, migrate_vd6, migrate_vd5_startup))):
            raise ValueError('VD14 migration must be exclusive and target VD14')
        if is_vd14:
            if legacy_curriculum is not None or any((migrate_vd13, migrate_vd12, migrate_vd11,
                    migrate_vd9, migrate_vd8, migrate_vd7, migrate_vd6, migrate_vd5_startup)):
                raise ValueError('VD14 cannot use legacy migration modes')
            from b2_z1.assets.vd14_contract import validate_checkpoint
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg.vd14_posture_profile,
                                self.env.unwrapped.cfg.vd13_mount_profile,
                                self.env.unwrapped.cfg.vd12_geometry_profile,
                                migration=migrate_vd14, load_optimizer=load_optimizer,
                                restore_curriculum=restore_curriculum)
        if migrate_vd13 and (not is_vd13 or legacy_curriculum is not None or any((
                migrate_vd12, migrate_vd11, migrate_vd9, migrate_vd8, migrate_vd7, migrate_vd6, migrate_vd5_startup))):
            raise ValueError('VD13 migration must be exclusive and target VD13')
        if is_vd13:
            from b2_z1.assets.vd13_contract import validate_checkpoint
            validate_checkpoint(loaded_dict, self.env.unwrapped.cfg.vd13_mount_profile,
                                self.env.unwrapped.cfg.vd12_geometry_profile,
                                migration=migrate_vd13, load_optimizer=load_optimizer,
                                restore_curriculum=restore_curriculum)
        if migrate_vd12 and (not is_vd12 or load_optimizer or restore_curriculum
                             or legacy_curriculum is not None or migrate_vd11 or migrate_vd9
                             or migrate_vd8 or migrate_vd7 or migrate_vd6 or migrate_vd5_startup):
            raise ValueError('VD12 migration requires VD12, a fresh optimizer/curriculum and an exclusive VD11 source')
        if is_vd12:
            # Validate every new-version contract before changing curriculum,
            # policy, AMP, optimizer or iteration. A renamed VD11 checkpoint is
            # not a VD12 resume, even though its network dimensions agree.
            geometry_profile = getattr(self.env.unwrapped.cfg, 'vd12_geometry_profile', None)
            if not isinstance(geometry_profile, dict) or not geometry_profile or 'version' not in geometry_profile:
                raise ValueError('VD12 checkpoints require a declared geometry profile')
            required_experiment = ('b2_z1_vd11_motion_quality_amp' if migrate_vd12
                                   else 'b2_z1_vd12_geometry_guard_amp')
            if loaded_dict.get('training_experiment_name') != required_experiment:
                raise ValueError(f'VD12 load requires {required_experiment}; use --vd12-from only for VD11')
            if not migrate_vd12:
                if not restore_curriculum or not load_optimizer:
                    raise ValueError('VD12 same-version resume requires full curriculum restoration and optimizer restoration')
                if loaded_dict.get('vd12_geometry_profile') != geometry_profile:
                    raise ValueError('VD12 geometry profile differs or is missing; same-version resume refused')
            required_keys = {'model_state_dict', 'discriminator_state_dict', 'amp_normalizer_state_dict', 'iter', 'infos'}
            if load_optimizer:
                required_keys.add('optimizer_state_dict')
            missing = required_keys.difference(loaded_dict)
            amp_state = loaded_dict.get('amp_normalizer_state_dict')
            if (missing or loaded_dict.get('model_state_dict') is None
                    or loaded_dict.get('discriminator_state_dict') is None
                    or not isinstance(amp_state, dict)
                    or any(amp_state.get(key) is None for key in ('mean', 'var', 'count'))
                    or (load_optimizer and loaded_dict.get('optimizer_state_dict') is None)):
                raise ValueError('VD12 load requires a complete policy and AMP checkpoint, plus optimizer for resume')
            iteration = loaded_dict['iter']
            if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
                raise ValueError('VD12 checkpoint has an invalid learning iteration')
        if migrate_vd11 and (not restore_curriculum or load_optimizer or not is_vd11
                             or migrate_vd9 or migrate_vd8 or migrate_vd7
                             or migrate_vd6 or migrate_vd5_startup):
            raise ValueError('VD11 migration requires VD11, a fresh optimizer and exclusive curriculum restoration')
        if migrate_vd9 and (not restore_curriculum or not is_vd9 or migrate_vd8 or migrate_vd7
                            or migrate_vd6 or migrate_vd5_startup):
            raise ValueError('VD9 migration requires VD9 experiment and exclusive curriculum restoration')
        if migrate_vd8 and (not restore_curriculum or not is_vd8 or migrate_vd7 or migrate_vd6 or migrate_vd5_startup):
            raise ValueError('VD8 migration requires VD8 experiment and exclusive curriculum restoration')
        if migrate_vd7 and (not restore_curriculum or not is_vd7 or migrate_vd6 or migrate_vd5_startup):
            raise ValueError('VD7 migration requires VD7 experiment and exclusive curriculum restoration')
        if migrate_vd6 and (not restore_curriculum or not is_vd6 or migrate_vd5_startup):
            raise ValueError('VD6 migration requires the VD6 experiment and curriculum restoration')
        if migrate_vd5_startup and (not restore_curriculum
                or self.cfg.get("experiment_name") != "b2_z1_vd5_startup_amp"):
            raise ValueError("VD5 startup migration requires the startup experiment and curriculum restoration")
        if restore_curriculum:
            is_vd3 = self.cfg.get("experiment_name") == "b2_z1_vd3_curve_amp"
            is_vd4 = self.cfg.get("experiment_name") == "b2_z1_vd4_front_calibrated_amp"
            is_startup = self.cfg.get("experiment_name") == "b2_z1_vd5_startup_amp"
            is_vd10 = self.cfg.get("experiment_name") == "b2_z1_vd10_hollow_gun_amp"
            is_vd5 = self.cfg.get("experiment_name") in {"b2_z1_vd5_world_seam_amp", "b2_z1_vd5_startup_amp", "b2_z1_vd6_smooth_amp", "b2_z1_vd7_tcp_amp", "b2_z1_vd8_roll_landing_amp", "b2_z1_vd9_physics_rate_amp", "b2_z1_vd10_hollow_gun_amp", "b2_z1_vd11_motion_quality_amp", "b2_z1_vd12_geometry_guard_amp", "b2_z1_vd13_mount75_amp", "b2_z1_vd14_posture_amp", "b2_z1_vd15_swing_rhythm_amp", "b2_z1_vd16_load_balance_amp"}
            version = "VD5" if is_vd5 else "VD4" if is_vd4 else "VD3" if is_vd3 else "VD2"
            experiment = ("b2_z1_vd5_startup_amp" if is_startup and not migrate_vd5_startup else
                          "b2_z1_vd5_world_seam_amp" if is_vd5 else
                          "b2_z1_vd4_front_calibrated_amp" if is_vd4 else
                          "b2_z1_vd3_curve_amp" if is_vd3 else "b2_z1_vd2_curve_amp")
            if is_vd6:
                experiment = 'b2_z1_vd5_startup_amp' if migrate_vd6 else 'b2_z1_vd6_smooth_amp'
            if is_vd7:
                experiment = 'b2_z1_vd5_startup_amp' if migrate_vd7 else 'b2_z1_vd7_tcp_amp'
            if is_vd8:
                experiment = 'b2_z1_vd5_startup_amp' if migrate_vd8 else 'b2_z1_vd8_roll_landing_amp'
            if is_vd9:
                experiment = 'b2_z1_vd5_startup_amp' if migrate_vd9 else 'b2_z1_vd9_physics_rate_amp'
            if is_vd10:
                experiment = 'b2_z1_vd10_hollow_gun_amp'
            if is_vd11:
                experiment = 'b2_z1_vd10_hollow_gun_amp' if migrate_vd11 else 'b2_z1_vd11_motion_quality_amp'
            if is_vd12:
                experiment = 'b2_z1_vd12_geometry_guard_amp'
            if is_vd13:
                experiment = 'b2_z1_vd13_mount75_amp'
                version = 'VD13'
            if is_vd14:
                experiment = 'b2_z1_vd13_mount75_amp' if migrate_vd14 else 'b2_z1_vd14_posture_amp'
                version = 'VD14'
            if is_vd15:
                experiment = 'b2_z1_vd14_posture_amp' if migrate_vd15 else 'b2_z1_vd15_swing_rhythm_amp'
                version = 'VD15'
            if is_vd16:
                experiment = 'b2_z1_vd15_swing_rhythm_amp' if migrate_vd16 else 'b2_z1_vd16_load_balance_amp'
                version = 'VD16'
            if is_vd3 or is_vd4 or is_vd5:
                if loaded_dict.get("training_experiment_name") != experiment:
                    raise ValueError(f"{version} resume requires a {version} checkpoint; use a warm-start for another version")
                if legacy_curriculum is not None:
                    raise ValueError(f"Legacy VD2 curriculum options cannot override {version} curriculum")
            state_key = ("vd5_curriculum_state" if is_vd5 else "vd4_curriculum_state" if is_vd4 else
                         "vd3_curriculum_state" if is_vd3 else "vd2_curriculum_state")
            state = loaded_dict.get(state_key)
            if state is None:
                if is_vd3 or is_vd4 or is_vd5:
                    raise ValueError(f"Checkpoint has no {version} curriculum state")
                if legacy_curriculum is None:
                    raise ValueError("Checkpoint has no VD2 curriculum state. Explicitly supply both "
                                     "--vd2_legacy_curve_level and --vd2_legacy_position_steps; "
                                     "these reconstruct an approximation, not the original state.")
                state = legacy_curriculum_state(self.env, *legacy_curriculum)
                print(f"[WARNING] Reconstructed approximate legacy VD2 curriculum: {state}")
            elif legacy_curriculum is not None:
                raise ValueError("Legacy curriculum options cannot override a checkpoint with saved curriculum state")
            if is_vd5:
                restore_vd5_curriculum_state(self.env, state, allow_startup_migration=migrate_vd5_startup)
            else:
                restore_curriculum_state(self.env, state)
            print(f"[INFO] Restored {version} curriculum: {state}")
        # -- Load model
        model_state = loaded_dict["model_state_dict"]
        if vf1_from_ve1:
            from b2_z1.rsl_rl.utils.vf1_transfer import remap_ve1_to_vf1_state_dict

            model_state = remap_ve1_to_vf1_state_dict(model_state)
            print(
                "[INFO] VF1 warm start: remapped VE1 (73D/105D) -> VF1 (74D/112D) "
                "with damped proportional + bias-folded nominal pose preservation"
            )
        if vf3_from_ve1:
            from b2_z1.rsl_rl.utils.vf1_transfer import remap_ve1_to_vf3_split_state_dict

            model_state = remap_ve1_to_vf3_split_state_dict(model_state)
            print(
                "[INFO] VF3 warm start: remapped VE1 (73D/105D) -> VF3 SplitLegArm "
                "(leg 66->12 zero-leakage, arm 74->7 damped proportional, critic 112->1)"
            )
        if vf4_from_vf3:
            from b2_z1.rsl_rl.utils.vf1_transfer import remap_vf3_to_vf4_state_dict

            model_state = remap_vf3_to_vf4_state_dict(model_state)
            print(
                "[INFO] VF4 warm start: expanded VF3 SplitLegArm (74D/112D) -> VF4 "
                "(leg 66->12 verbatim, arm 77->7 zero-init speed columns, critic 117->1)"
            )
        resumed_training = self.alg.policy.load_state_dict(model_state)
        if (is_ve1 or is_vf1 or is_vf3 or is_vf4) and not load_optimizer:
            from b2_z1.assets.ve1_contract import TRANSFER_MAX_STD

            if is_ve1 and os.environ.get("VE1_ZERO_LATERAL_HEAD") == "1":
                action = self.env.unwrapped.action_manager.get_term("JointPositionAction")
                lat_indices = [
                    idx for idx, name in enumerate(action._joint_names)
                    if name in ("joint1", "joint7")
                ]
                final_layer = getattr(self.alg.policy, "actor", None)
                if final_layer is not None and len(final_layer) > 0 and lat_indices:
                    head = final_layer[-1]
                    with torch.no_grad():
                        head.weight[lat_indices].zero_()
                        if head.bias is not None:
                            head.bias[lat_indices].zero_()
                    print(f"[INFO] VE1 transfer: zeroed lateral actor head rows for joint1/joint7 ({lat_indices})")

            self._ve1_pin_locked_std(clamp_max=TRANSFER_MAX_STD)
            std = getattr(self.alg.policy, "std", None)
            if std is not None:
                tag = "VF4" if is_vf4 else ("VF3" if is_vf3 else ("VF1" if is_vf1 else "VE1"))
                print(
                    f"[INFO] {tag} transfer: clamped policy std <= {TRANSFER_MAX_STD:.2f} "
                    f"(mean={std.mean().item():.3f}, max={std.max().item():.3f}, "
                    f"locked_indices={getattr(self, '_ve1_locked_indices', [])})"
                )
        if "discriminator_state_dict" in loaded_dict:
            self.alg.discriminator.load_state_dict(loaded_dict["discriminator_state_dict"])
            state = loaded_dict["amp_normalizer_state_dict"]
            self.alg.amp_normalizer.mean = state["mean"]
            self.alg.amp_normalizer.var = state["var"]
            self.alg.amp_normalizer.count = state["count"]
        elif load_optimizer:
            raise ValueError("Checkpoint has no AMP discriminator state; use load_optimizer=False for a policy warm start.")
        # -- Load RND model if used
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # -- Load observation normalizer if used
        if self.empirical_normalization:
            if resumed_training:
                # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
                # and the critic/teacher normalizer is loaded for the critic/teacher
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            else:
                # if the training is not resumed but a model is loaded, this run must be distillation training following
                # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
                # is not loaded, as the observation space could differ from the previous rl training.
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            # PPO's adaptive scheduler keeps a separate scalar alongside Adam.
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = 0 if (migrate_vd12 or migrate_vd13 or migrate_vd14
                or migrate_vd15 or migrate_vd16 or migrate_vd19 or migrate_vd20 or migrate_vd21
                or migrate_vd22) else loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.policy.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.train()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.privileged_obs_normalizer.train()

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.eval()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.privileged_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    """
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """Configure multi-gpu training."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

        # check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)
