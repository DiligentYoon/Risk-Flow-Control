from __future__ import annotations

import torch
import copy

import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporter
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import quat_apply_inverse, quat_apply, matrix_from_quat

from lib.domain_randomizer.commander import UniformNonHolonomicCommand

from tasks.p02_safety_value.envs.R1.R1_base_env  import R1BaseEnv

from .R1_safe_env_cfg import R1SafeEnvCfg, R1SafePlayEnvCfg


class R1SafeEnv(R1BaseEnv):
    cfg: R1SafeEnvCfg | R1SafePlayEnvCfg

    def __init__(self, cfg: R1SafeEnvCfg | R1SafePlayEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        total_body_ids, _ = self.contact_sensors.find_bodies(".*")
        self.allowed_collision_link_ids, _ = self.contact_sensors.find_bodies(self.cfg.allowed_collision_bodies)
        self.denied_collision_link_ids = [body_id for body_id in total_body_ids if body_id not in self.allowed_collision_link_ids]

        if self.cfg.num_agents > 1:
            self.cfg.action_scale_factor["arm"][1] = self.total_arm_joint_ids
            self.cfg.action_scale_factor["leg"][1] = self.total_leg_joint_ids

        self.root_pos_w = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_rot_w = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.root_lin_vel_b = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_ang_vel_b = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_heading = torch.zeros((self.num_envs, 1), dtype=torch.float, device=self.device)
        self.projected_gravity = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.joint_pos = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.joint_vel = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.joint_acc = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.joint_torque = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)

        self.out_of_limits_joint = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.out_of_limits_torque = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)
        self.joint_deviations = torch.zeros((self.num_envs, self._robot.num_joints), dtype=torch.float, device=self.device)

        self.body_mass = self._robot.root_physx_view.get_masses().to(self.device).reshape(self.num_envs, -1, 1)
        self.body_inertia_b = self._robot.root_physx_view.get_inertias().to(self.device).reshape(self.num_envs, -1, 3, 3)
        self.total_mass = self.body_mass.sum(dim=1)
        self.prev_cam_w = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.cam_w = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.cam_des_w = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)

        self.fail = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        if self.cfg.num_agents > 1:
            self.prev_actions = {
                "leg": torch.zeros((self.num_envs, len(self.total_leg_joint_ids)), device=self.device),
                "arm": torch.zeros((self.num_envs, len(self.total_arm_joint_ids)), device=self.device),
            }
        else:
            self.prev_actions = torch.zeros((self.num_envs, self._robot.num_joints), device=self.device)

        self.forward_vec = torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
   
        debug_vis = self.num_envs <= 32
        self.set_debug_vis(debug_vis)

    def _setup_scene(self):
        super()._setup_scene()
        self.scene.clone_environments(copy_from_source=False)
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = TerrainImporter(self.cfg.terrain)
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        _, _, cam_w, cam_des_w = self._compute_centroidal_state()
        cam_b = quat_apply_inverse(self._robot.data.root_quat_w, cam_w)
        cam_des_b = quat_apply_inverse(self._robot.data.root_quat_w, cam_des_w)
        cam_mixed = torch.cat([cam_b[:, :2], cam_w[:, 2:3]], dim=-1)
        cam_des_mixed = torch.cat([cam_des_b[:, :2], cam_des_w[:, 2:3]], dim=-1)
    
        if self.cfg.num_agents > 1:
            observations = {
                "arm": torch.cat([
                    self._robot.data.root_lin_vel_b,
                    self._robot.data.root_ang_vel_b,
                    self._robot.data.projected_gravity_b,
                    cam_mixed,
                    cam_des_mixed,
                    self._robot.data.joint_pos[:, self.total_arm_joint_ids] - self._robot.data.default_joint_pos[:, self.total_arm_joint_ids],
                    self._robot.data.joint_vel[:, self.total_arm_joint_ids],
                    self.prev_actions["arm"],
                ], dim=-1),
                "leg": torch.cat([
                    self._robot.data.root_lin_vel_b,
                    self._robot.data.root_ang_vel_b,
                    self._robot.data.projected_gravity_b,
                    cam_mixed,
                    self._robot.data.joint_pos[:, self.total_leg_joint_ids] - self._robot.data.default_joint_pos[:, self.total_leg_joint_ids],
                    self._robot.data.joint_vel[:, self.total_leg_joint_ids],
                    self.prev_actions["leg"],
                ], dim=-1),
            }
        else:
            observations = torch.cat([
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                cam_mixed,
                cam_des_mixed,
                self._robot.data.joint_pos,
                self._robot.data.joint_vel,
                self.prev_actions,
            ], dim=-1)

        return observations

    def _get_states(self) -> dict[str, torch.Tensor]:
        _, _, cam_w, cam_des_w = self._compute_centroidal_state()
        cam_b = quat_apply_inverse(self._robot.data.root_quat_w, cam_w)
        cam_des_b = quat_apply_inverse(self._robot.data.root_quat_w, cam_des_w)
        cam_mixed = torch.cat([cam_b[:, :2], cam_w[:, 2:3]], dim=-1)
        cam_des_mixed = torch.cat([cam_des_b[:, :2], cam_des_w[:, 2:3]], dim=-1)
    
        total_joint_ids = self.total_leg_joint_ids + self.total_arm_joint_ids

        shared_states = torch.cat([
            self._robot.data.root_pos_w[:, 2:3],
            self._robot.data.root_lin_vel_b,
            self._robot.data.root_ang_vel_b,
            self._robot.data.projected_gravity_b,
            cam_mixed,
            cam_des_mixed,
            self._robot.data.joint_pos[:, total_joint_ids] - self._robot.data.default_joint_pos[:, total_joint_ids],
            self._robot.data.joint_vel[:, total_joint_ids],
        ], dim=-1)

        if self.cfg.num_agents > 1:
            prev_actions = torch.cat([self.prev_actions["arm"],
                                      self.prev_actions["leg"]], dim=-1)
            shared_states = torch.cat((shared_states, prev_actions), dim=-1)
            states = {
                "arm": shared_states,
                "leg": shared_states,
            }
        else:
            prev_actions = torch.cat([self.prev_actions[:, self.total_leg_joint_ids],
                                      self.prev_actions[:, self.total_arm_joint_ids]], dim=-1)
            states = torch.cat((shared_states, prev_actions), dim=-1)

        return states

    def _get_safety_states(self):

        return torch.cat([self._robot.data.root_lin_vel_b,
                          self._robot.data.root_ang_vel_b,
                          self._robot.data.projected_gravity_b,
                          self._robot.data.joint_pos,
                          self._robot.data.joint_vel], dim=-1)

    def _get_safety_values(self):
        # safety value
        base_tilt = (torch.atan2(torch.norm(self._robot.data.projected_gravity_b[:, :2], dim=-1), 
                                 -self._robot.data.projected_gravity_b[:, 2]) - self.cfg.phi_max) / self.cfg.phi_max
        base_height = (self.cfg.termination_height - self._robot.data.root_pos_w[:, 2]) / self.cfg.termination_height

        return torch.max(base_tilt, base_height)

    def _get_rewards(self) -> torch.Tensor:
        terminate_penalty = -self.reset_terminated.float()
        
        ang_vel_penalty = -torch.sum(torch.square(self.root_ang_vel_b), dim=1)
        lin_vel_penalty = -torch.sum(torch.square(self.root_lin_vel_b), dim=1)

        joint_deviation_penalty_hip_xz = -torch.sum(torch.abs(self.joint_deviations[:, self.hip_xz_joint_ids]), dim=-1)
        joint_deviation_penalty_arm = -torch.sum(torch.abs(self.joint_deviations[:, self.deviation_arm_joint_ids]), dim=1) * torch.exp(-torch.sum(torch.square(self.root_ang_vel_b[:, :2]), dim=1) / 0.5)
        
        joint_limit_penalty_leg = -torch.sum(self.out_of_limits_joint[:, self.total_leg_joint_ids], dim=1)
        joint_torque_limit_penalty_leg = -torch.sum(self.out_of_limits_torque[:, self.total_leg_joint_ids], dim=1)
        joint_torque_penalty_leg = -torch.sum(torch.square(self.joint_torque[:, self.total_leg_joint_ids]), dim=1)
        joint_vel_penalty_leg = -torch.sum(torch.square(self.joint_vel[:, self.total_leg_joint_ids]), dim=1)
        joint_acc_penalty_leg = -torch.sum(torch.square(self.joint_acc[:, self.total_leg_joint_ids]), dim=1)

        if self.cfg.num_agents > 1:
            action_rate_penalty_leg = -torch.sum(torch.square(self.actions["leg"] - self.prev_actions["leg"]), dim=1)
        else:
            action_rate_penalty_leg = -torch.sum(torch.square(self.actions[:, self.total_leg_joint_ids] - self.prev_actions[:, self.total_leg_joint_ids]), dim=1)

        joint_limit_penalty_arm = -torch.sum(self.out_of_limits_joint[:, self.total_arm_joint_ids], dim=1)
        joint_torque_limit_penalty_arm = -torch.sum(self.out_of_limits_torque[:, self.total_arm_joint_ids], dim=1)
        joint_torque_penalty_arm = -torch.sum(torch.square(self.joint_torque[:, self.total_arm_joint_ids]), dim=1)
        joint_vel_penalty_arm = -torch.sum(torch.square(self.joint_vel[:, self.total_arm_joint_ids]), dim=1)
        joint_acc_penalty_arm = -torch.sum(torch.square(self.joint_acc[:, self.total_arm_joint_ids]), dim=1)

        if self.cfg.num_agents > 1:
            action_rate_penalty_arm = -torch.sum(torch.square(self.actions["arm"] - self.prev_actions["arm"]), dim=1)
        else:
            action_rate_penalty_arm = -torch.sum(torch.square(self.actions[:, self.total_arm_joint_ids] - self.prev_actions[:, self.total_arm_joint_ids]), dim=1)

        # CAM rate over the current policy step, projected onto the pre-step heading.
        cam_rate_w = (self.cam_w - self.prev_cam_w) / self.step_dt
        cam_b = quat_apply_inverse(self.root_rot_w, self.cam_w)
        cam_rate_b = quat_apply_inverse(self.root_rot_w, cam_rate_w)

        cam_xy_penalty = -torch.sum(cam_b[:, :2] * cam_rate_b[:, :2], dim=1).clamp_min(0.0)
        cam_z_error = (self.cam_des_w[:, 2] - self.cam_w[:, 2]) / (1.0 + self.cam_des_w[:, 2].abs())
        cam_z_reward = torch.exp(-torch.square(cam_z_error / 0.5) / 0.25)

        common_rewards = (
            self.cfg.p_ang_vel * ang_vel_penalty
            + self.cfg.p_lin_vel * lin_vel_penalty
            + self.cfg.p_fail * terminate_penalty
        )

        arm_specific_rewards = (
            self.cfg.p_deviation_arm * joint_deviation_penalty_arm
            + self.cfg.p_limits * joint_limit_penalty_arm
            + self.cfg.p_joint_torque_limit * joint_torque_limit_penalty_arm
            + self.cfg.p_joint_torque * joint_torque_penalty_arm
            + self.cfg.p_joint_vel * joint_vel_penalty_arm
            + self.cfg.p_joint_acc * joint_acc_penalty_arm
            + self.cfg.p_action_rate * action_rate_penalty_arm
            + self.cfg.p_cam_xy * cam_xy_penalty
            + self.cfg.r_cam_z * cam_z_reward
        )

        leg_specific_rewards = (
            + self.cfg.p_deviation_hip * joint_deviation_penalty_hip_xz
            + self.cfg.p_limits * joint_limit_penalty_leg
            + self.cfg.p_joint_torque_limit * joint_torque_limit_penalty_leg
            + self.cfg.p_joint_torque * joint_torque_penalty_leg
            + self.cfg.p_joint_vel * joint_vel_penalty_leg
            + self.cfg.p_joint_acc * joint_acc_penalty_leg
            + self.cfg.p_action_rate * action_rate_penalty_leg
        )

        if self.cfg.num_agents > 1:
            arm_rewards = common_rewards + arm_specific_rewards
            leg_rewards = common_rewards + leg_specific_rewards
            rewards = torch.stack([arm_rewards, leg_rewards], dim=-1)
            self.prev_actions = {k: v.clone() for k, v in self.actions.items()}
        else:
            rewards = common_rewards + arm_specific_rewards + leg_specific_rewards
            self.prev_actions = self.actions.clone()
        self.prev_cam_w = self.cam_w.clone()

        self.extras["reward"] = {
            "Task Reward / Arm_CAM_Z": cam_z_reward,
            "Task Penalty / Common_Ang_Vel_XY": ang_vel_penalty,
            "Task Penalty / Common_Lin_Vel": lin_vel_penalty,
            "Task Penalty / Arm_CAM_XY": cam_xy_penalty,
            "Task Penalty / Arm_Deviation": joint_deviation_penalty_arm,
            "Task Penalty / Arm_Joint_Limit": joint_limit_penalty_arm,
            "Task Penalty / Arm_Torque_Limit": joint_torque_limit_penalty_arm,
            "Task Penalty / Arm_Torque": joint_torque_penalty_arm,
            "Task Penalty / Arm_Vel": joint_vel_penalty_arm,

            "Task Penalty / Arm_Acc": joint_acc_penalty_arm,
            "Task Penalty / Arm_Action_Rate": action_rate_penalty_arm,
            "Task Penalty / Leg_Hip_XZ_Deviation": joint_deviation_penalty_hip_xz,
            "Task Penalty / Leg_Joint_Limit": joint_limit_penalty_leg,
            "Task Penalty / Leg_Torque_Limit": joint_torque_limit_penalty_leg,
            "Task Penalty / Leg_Torque": joint_torque_penalty_leg,
            "Task Penalty / Leg_Vel": joint_vel_penalty_leg,
            "Task Penalty / Leg_Acc": joint_acc_penalty_leg,
            "Task Penalty / Leg_Action_Rate": action_rate_penalty_leg,
        }

        return rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()

        time_out = self.episode_length_buf >= self.max_episode_length - 1

        critical_contact_forces = torch.norm(self.contact_sensors.data.net_forces_w_history[:, :, self.denied_collision_link_ids], dim=-1)
        died_fall = self.root_pos_w[:, 2] <= self.cfg.termination_height
        died_collision = torch.any(torch.any(critical_contact_forces > 1.0, dim=-1), dim=-1)
        died = died_fall & died_collision
        self.fail = died

        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        if self.cfg.num_agents > 1:
            self.prev_actions["leg"][env_ids] = 0.0
            self.prev_actions["arm"][env_ids] = 0.0
        else:
            self.prev_actions[env_ids] = 0.0
        self.prev_cam_w[env_ids] = 0.0

        self._compute_intermediate_values(env_ids)

    def _compute_intermediate_values(self, env_ids: torch.Tensor | None = None):
        i = env_ids if env_ids is not None else self._robot._ALL_INDICES

        self.root_pos_w[i] = self._robot.data.root_pos_w[i]
        self.root_rot_w[i] = self._robot.data.root_quat_w[i]
        self.root_lin_vel_b[i] = self._robot.data.root_lin_vel_b[i]
        self.root_ang_vel_b[i] = self._robot.data.root_ang_vel_b[i]

        forward_root_w = quat_apply(self._robot.data.root_quat_w[i], self.forward_vec[i])
        self.root_heading[i] = torch.atan2(forward_root_w[:, 1], forward_root_w[:, 0]).unsqueeze(-1)
        self.projected_gravity[i] = self._robot.data.projected_gravity_b[i]

        _, _, cam_w, cam_des_w = self._compute_centroidal_state()
        self.cam_w[i] = cam_w[i]
        self.cam_des_w[i] = cam_des_w[i]

        self.joint_pos[i] = self._robot.data.joint_pos[i]
        self.joint_vel[i] = self._robot.data.joint_vel[i]
        self.joint_acc[i] = self._robot.data.joint_acc[i]
        self.joint_torque[i] = self._robot.data.applied_torque[i]

        self.out_of_limits_joint[i]  = -(self.joint_pos[i] - self._robot.data.soft_joint_pos_limits[i, :, 0]).clip(max=0.0) + \
                                        (self.joint_pos[i] - self._robot.data.soft_joint_pos_limits[i, :, 1]).clip(min=0.0)
        self.out_of_limits_torque[i] = (torch.abs(self._robot.data.applied_torque[i]) - self._robot.data.joint_effort_limits[i] * self.cfg.soft_torque_limit).clip(min=0.0)
        self.joint_deviations[i] = self.joint_pos[i] - self._robot.data.default_joint_pos[i]

    def _compute_centroidal_state(self):
        data = self._robot.data
        pos_w = data.body_com_pos_w
        vel_w = data.body_com_lin_vel_w
        ang_vel_w = data.body_com_ang_vel_w
        rot_wb = matrix_from_quat(data.body_link_quat_w)

        linear_momentum = self.body_mass * vel_w
        com_w = (self.body_mass * pos_w).sum(dim=1) / self.total_mass
        com_vel_w = linear_momentum.sum(dim=1) / self.total_mass

        # Inertia about the link CoM, expressed in link axes.
        omega_b = rot_wb.transpose(-1, -2) @ ang_vel_w.unsqueeze(-1)
        spin_w = (rot_wb @ (self.body_inertia_b @ omega_b)).squeeze(-1)
        r = pos_w - com_w[:, None, :]
        orbital_w = torch.cross(r, linear_momentum, dim=-1)
        cam_w = (spin_w + orbital_w).sum(dim=1)

        # Desired CAM: current configuration, zero joint velocity,
        # commanded base yaw velocity = 0 (compared to loco env).
        omega_des_b = torch.zeros_like(self.root_ang_vel_b)
        omega_des_w = quat_apply(data.root_quat_w, omega_des_b)

        omega_des_link = rot_wb.transpose(-1, -2) @ omega_des_w[:, None, :, None]
        spin_des_w = (rot_wb @ (self.body_inertia_b @ omega_des_link)).squeeze(-1)
        vel_des_w = torch.cross(omega_des_w[:, None, :].expand_as(r), r, dim=-1)
        orbital_des_w = torch.cross(r, self.body_mass * vel_des_w, dim=-1)
        cam_des_w = (spin_des_w + orbital_des_w).sum(dim=1)

        return com_w, com_vel_w, cam_w, cam_des_w

    def _update_viz_data(self):
        return self.extras