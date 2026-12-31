import torch
import numpy as np
import math
from legged_gym.envs.go2.go2_env import GO2Robot
from legged_gym.utils.math import quat_apply
from legged_gym.utils.helpers import class_to_dict


class HighLevelNavigationEnv:
    """
    High-level navigation wrapper.
    - Observations: [cos_heading, sin_heading, body vx, body vy, yaw_rate, dist_to_target, target_dir_body]
      plus optional lidar bins
    - Actions: [vx, vy, vyaw] velocity commands
    - Invokes the low-level GO2 environment to execute motion
    """

    def __init__(self, base_env: GO2Robot, cfg):
        self.base_env = base_env
        self.cfg = cfg
        self.device = base_env.device
        self.num_envs = base_env.num_envs

        # Forward vector used to compute heading
        self.forward_vec = torch.tensor([1., 0., 0.], device=self.device, dtype=torch.float)

        # Precompute region centers relative to each environment origin（兼容多障碍物）
        unsafe_positions = getattr(self.cfg, "unsafe_spheres_pos", None)
        if unsafe_positions is not None and len(unsafe_positions) > 0:
            unsafe_positions = torch.tensor(unsafe_positions, device=self.device, dtype=torch.float)
        else:
            unsafe_positions = torch.tensor(
                [self.cfg.unsafe_sphere_pos], device=self.device, dtype=torch.float
            )
        self._unsafe_pos_base = unsafe_positions  # [num_obstacles, 3]
        self.num_obstacles = self._unsafe_pos_base.shape[0]
        self._target_pos_base = torch.tensor(
            self.cfg.target_sphere_pos, device=self.device, dtype=torch.float
        )

        # Observation bookkeeping
        self._base_obs_dim = 8  # base features (heading, body vel, yaw rate, target dist & direction)
        self.use_manual_lidar = getattr(self.cfg, "enable_manual_lidar", True)
        self.lidar_num_bins = getattr(self.cfg, "lidar_num_bins", 16)
        self.target_lidar_num_bins = getattr(self.cfg, "target_lidar_num_bins", self.lidar_num_bins)
        self.target_lidar_max_range = getattr(self.cfg, "target_lidar_max_range", getattr(self.cfg, "lidar_max_range", 10.0))
        lidar_feature_dim = self.lidar_num_bins if self.use_manual_lidar else 0
        target_feature_dim = self.target_lidar_num_bins if self.target_lidar_num_bins > 0 else 0
        # 精确障碍特征：最近障碍距离、方位 sin/cos、机头方向净空
        self.use_extra_obstacle_features = getattr(self.cfg, "extra_obstacle_features", False)
        extra_feature_dim = 4 if self.use_extra_obstacle_features else 0
        # 上一段位移：让策略能看出"指令给了但机器人没动"，从而自学脱困
        self.use_displacement_feature = getattr(self.cfg, "displacement_feature", False)
        self.displacement_scale = float(getattr(self.cfg, "displacement_scale", 0.1))
        displacement_dim = 2 if self.use_displacement_feature else 0
        self.num_high_level_obs = (
            self._base_obs_dim + target_feature_dim + lidar_feature_dim + extra_feature_dim + displacement_dim
        )
        self.num_high_level_actions = 3  # [vx, vy, vyaw]
        boundary_extents = getattr(self.cfg, "boundary_half_extents", (3.0, 3.0))
        self.boundary_half_extents = torch.tensor(boundary_extents, device=self.device, dtype=torch.float)
        self.boundary_margin = getattr(self.cfg, "boundary_margin", 0.25)
        if self.use_manual_lidar and self.lidar_num_bins > 0:
            bin_size = 2 * math.pi / float(self.lidar_num_bins)
            angles = torch.arange(self.lidar_num_bins, device=self.device, dtype=torch.float) * bin_size - math.pi + 0.5 * bin_size
            self._lidar_dir_body = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
        else:
            self._lidar_dir_body = None

        # High-level observation buffer
        self.high_level_obs_buf = torch.zeros(
            self.num_envs, self.num_high_level_obs,
            dtype=torch.float, device=self.device
        )

        # 上一段位移用到的历史位置（世界系 xy）
        self._prev_pos_xy = torch.zeros(self.num_envs, 2, device=self.device)
        # 位移观测域随机化参数（仅训练；部署脚本自行构造真实观测，不走这里）
        self.use_disp_dr = bool(getattr(self.cfg, "displacement_dr", False))
        self.disp_dr_scale_min = float(getattr(self.cfg, "displacement_dr_scale_min", 0.5))
        self.disp_dr_scale_max = float(getattr(self.cfg, "displacement_dr_scale_max", 1.0))
        self.disp_dr_noise_std = float(getattr(self.cfg, "displacement_dr_noise_std", 0.0))
        # 每个 env 一个 episode 内固定的位移衰减系数（模拟系统性跟踪欠实现）
        self._disp_dr_scale = torch.ones(self.num_envs, device=self.device)
        # 上一高层步观测时的底层 episode_length_buf，用于检测中途自动 reset
        self._prev_ep_len = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # vyaw 指令域随机化（仅训练）：MuJoCo 实测转向速率仅为指令的 ~50~70%，
        # 导致急弯切弯。训练时对 vyaw 指令做逐 episode 固定衰减+小幅噪声，
        # 逼策略提前/打满方向；部署侧下发真实指令，不做随机化。
        self.use_yaw_dr = bool(getattr(self.cfg, "yaw_dr", False))
        self.yaw_dr_scale_min = float(getattr(self.cfg, "yaw_dr_scale_min", 0.6))
        self.yaw_dr_scale_max = float(getattr(self.cfg, "yaw_dr_scale_max", 1.0))
        self.yaw_dr_noise_std = float(getattr(self.cfg, "yaw_dr_noise_std", 0.03))
        self._yaw_dr_scale = torch.ones(self.num_envs, device=self.device)

        # 轨迹风格塑形（叠加到 g 上的每步代价；所有权重默认 0=完全关闭）：
        #  - center：双最近障碍距离不平衡惩罚，逼策略走间隙中线、两侧等距
        #  - heading：机体朝向与目标方位偏差，消灭长期偏角/临到才修正
        #  - vy：侧向速度指令惩罚，抑制"螃蟹走"
        #  - rate：高层动作逐拍变化率惩罚，抑制抖动/蛇形
        self.style_center_weight = float(getattr(self.cfg, "style_center_weight", 0.0))
        self.style_center_flank = float(getattr(self.cfg, "style_center_flank_radius", 2.0))
        self.style_heading_weight = float(getattr(self.cfg, "style_heading_weight", 0.0))
        self.style_vy_weight = float(getattr(self.cfg, "style_vy_weight", 0.0))
        self.style_rate_weight = float(getattr(self.cfg, "style_action_rate_weight", 0.0))
        self._prev_hl_actions = torch.zeros(self.num_envs, 3, device=self.device)
        self._last_hl_actions = torch.zeros(self.num_envs, 3, device=self.device)
        self._last_action_rate = torch.zeros(self.num_envs, device=self.device)

        # 动作限制
        self.action_scale = getattr(cfg, 'action_scale', [1.0, 1.0, 1.0])  # [vx, vy, vyaw] scaling
        self.action_scale = torch.tensor(self.action_scale, device=self.device, dtype=torch.float)

    def reset_motion_history(self, env_ids=None):
        """把位移历史对齐到当前位置，避免重置/传送时的第一帧出现虚假大位移。

        env_ids=None 时重置全部 env（整环境 reset / 评测传送）；
        否则只对齐指定 env（训练中途自动 reset 的 env），并重采样其域随机化系数。
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._prev_pos_xy[env_ids] = self.base_env.base_pos[env_ids, :2].clone()
        self._prev_ep_len[env_ids] = self.base_env.episode_length_buf[env_ids].to(self._prev_ep_len.dtype)
        # 重置动作历史，避免把上一条 episode 的动作差计入动作平滑代价
        self._prev_hl_actions[env_ids] = 0.0
        self._last_hl_actions[env_ids] = 0.0
        self._last_action_rate[env_ids] = 0.0
        if self.use_disp_dr:
            n = env_ids.numel()
            self._disp_dr_scale[env_ids] = (
                torch.rand(n, device=self.device)
                * (self.disp_dr_scale_max - self.disp_dr_scale_min)
                + self.disp_dr_scale_min
            )
        if self.use_yaw_dr:
            n = env_ids.numel()
            self._yaw_dr_scale[env_ids] = (
                torch.rand(n, device=self.device)
                * (self.yaw_dr_scale_max - self.yaw_dr_scale_min)
                + self.yaw_dr_scale_min
            )

    def reset(self):
        """
        Reset the environment and return initial observations plus g/h values.

        Returns:
            high_level_obs: [num_envs, 7] 高层观测（含目标/危险区距离）
            g_values: [num_envs] initial g-function values
            h_values: [num_envs] initial h-function values
        """
        # 重置底层环境
        base_obs = self.base_env.reset()

        # 计算高层观测（先把位移历史对齐到出生点）
        self.reset_motion_history()
        self._compute_high_level_observations()

        # Compute initial g/h values
        initial_avoid_metric, initial_reach_metric = self._get_current_metrics()
        initial_g_values = self._compute_g_with_margin(initial_reach_metric)
        initial_h_values = self._compute_h_function(initial_avoid_metric)

        return self.high_level_obs_buf, initial_g_values, initial_h_values

    def update_velocity_commands(self, high_level_actions):
        """
        将高层动作转换为速度命令并更新到底层环境

        Args:
            high_level_actions: [num_envs, 3] 速度命令 [vx, vy, vyaw]
        """
        # 将高层动作转换为底层环境的速度命令
        high_level_actions = torch.clip(high_level_actions, -1.0, 1.0)
        # 禁止倒车：66 维系列策略在 Isaac 中自发学到全程满 vx=-1 倒车绕行，
        # 而 MuJoCo 底层后退跟踪仅 ~55%（前进 ~80%），导致 sim2sim 速度塌到 0.31 m/s。
        # 在可行域上直接裁掉负 vx，逼策略用"转向+前进"对齐目标。
        if getattr(self.cfg, "forward_only", False):
            high_level_actions = high_level_actions.clone()
            high_level_actions[:, 0] = torch.clamp(high_level_actions[:, 0], min=0.0)

        # 记录动作平滑度（与上一高层步的 L2 变化量），供风格塑形代价使用
        self._last_action_rate = (
            high_level_actions - self._prev_hl_actions
        ).pow(2).sum(dim=1)
        self._last_hl_actions = high_level_actions.detach()
        self._prev_hl_actions = high_level_actions.detach().clone()

        velocity_commands = high_level_actions * self.action_scale

        # 更新底层环境的速度命令
        self.base_env.commands[:, 0] = velocity_commands[:, 0] * 0.5  # vx（降低上限以换取跟踪余量）
        self.base_env.commands[:, 1] = velocity_commands[:, 1] * 0.2 # vy
        vyaw_cmd = velocity_commands[:, 2] * 0.8  # vyaw
        if self.use_yaw_dr:
            # 模拟 MuJoCo 转向欠跟踪：衰减系数逐 episode 固定，噪声逐高层步独立
            vyaw_cmd = vyaw_cmd * self._yaw_dr_scale + torch.randn_like(vyaw_cmd) * self.yaw_dr_noise_std
        self.base_env.commands[:, 2] = vyaw_cmd

    def compute_g_h_values(self, avoid_metric, reach_metric):
        """
        Compute g/h values based on safety and reach metrics

        Args:
            avoid_metric: 避障指标
            reach_metric: 到达指标
        Returns:
            g_values: [num_envs] g-function values
            h_values: [num_envs] h-function values
        """
        g_values = self._compute_g_with_margin(reach_metric)
        h_values = self._compute_h_function(avoid_metric)
        return g_values, h_values

    def _compute_margin_penalty(self):
        """贴近 h(x) 边界的代价，加到到达代价 g 上，把策略推离安全边界。

        距最近障碍 h 边界小于 margin_band 时按平方规律递增，
        贴到边界处取最大值 margin_penalty（与 g 同量纲）。
        """
        band = float(getattr(self.cfg, "margin_band", 0.0))
        max_penalty = float(getattr(self.cfg, "margin_penalty", 0.0))
        if band <= 0.0 or max_penalty == 0.0 or self.num_obstacles == 0:
            return torch.zeros(self.num_envs, device=self.device)

        h_radius = float(self.cfg.unsafe_sphere_radius) * float(
            getattr(self.cfg, "unsafe_radius_h_eval_scale", 1.0)
        )
        # 惩罚起点比 h(x) 边界再外推一段，抵消低层转弯时的跟踪误差
        h_radius += float(getattr(self.cfg, "margin_buffer", 0.0))
        obstacle_centers = self.base_env.env_origins.unsqueeze(1) + self.base_env.obstacle_pos_buf
        obstacle_rel = obstacle_centers - self.base_env.base_pos.unsqueeze(1)
        dist_to_obstacle = torch.norm(obstacle_rel[:, :, :2], dim=2).min(dim=1)[0]

        excess = dist_to_obstacle - h_radius
        # 安全侧线性衰减；越界后继续沿同一斜率增长，避免进圈即饱和导致没有"往外走"的梯度
        closeness = torch.clamp(1.0 - excess / band, min=0.0) + torch.clamp(-excess / band, min=0.0)
        return max_penalty * closeness.pow(2)

    def _compute_time_cost(self):
        """圈外累计的时间代价 c * t_high。

        t_high 由底层 episode_length_buf（低层步计数，reset_idx 时清零）换算，
        每个高层步对应 high_level_action_repeat 个低层步；base env 自动重置的 env
        也会随之归零，不需要额外维护高层步计数器。
        """
        cost = float(getattr(self.cfg, "time_cost", 0.0))
        if cost <= 0.0:
            return torch.zeros(self.num_envs, device=self.device)
        repeat = max(int(getattr(self.cfg, "high_level_action_repeat", 5)), 1)
        t_high = self.base_env.episode_length_buf.float() / float(repeat)
        return cost * t_high

    def _compute_style_penalty(self):
        """轨迹风格代价：间隙居中 + 朝向对齐 + 抑制横移 + 动作平滑。

        用于把策略从"贴单侧切线/螃蟹走/抖动"塑形为"走廊中线等距、平滑直指目标"。
        各权重为 0 时对应项完全不参与；所有项均为非负，只在圈外经 g 叠加生效。
        """
        penalty = torch.zeros(self.num_envs, device=self.device)
        if (self.style_center_weight <= 0.0 and self.style_heading_weight <= 0.0
                and self.style_vy_weight <= 0.0 and self.style_rate_weight <= 0.0):
            return penalty

        robot_pos = self.base_env.base_pos
        env_origins = self.base_env.env_origins

        # 1) 间隙居中：到最近/次近障碍的距离差 (d2-d1)，仅当两者都在 flank 半径内计罚
        if self.style_center_weight > 0.0 and self.num_obstacles >= 2:
            obstacle_centers = env_origins.unsqueeze(1) + self.base_env.obstacle_pos_buf
            obstacle_rel = obstacle_centers - robot_pos.unsqueeze(1)
            dists = torch.norm(obstacle_rel[:, :, :2], dim=2)
            d_sorted, _ = torch.sort(dists, dim=1)
            d1, d2 = d_sorted[:, 0], d_sorted[:, 1]
            imbalance = d2 - d1
            gate = torch.clamp(
                (self.style_center_flank - d2) / max(self.style_center_flank, 1e-6),
                min=0.0,
            )
            penalty = penalty + self.style_center_weight * imbalance.pow(2) * gate
            # 记录最近障碍信息供调试（不影响计算图外行为）
            self._last_d1 = d1
            self._last_d2 = d2

        # 2) 朝向对齐：机体前向与"指向目标中心"方位的余弦偏差 1-cos
        if self.style_heading_weight > 0.0:
            forward_vec_expanded = self.forward_vec.unsqueeze(0).expand(self.num_envs, -1)
            forward = quat_apply(self.base_env.base_quat, forward_vec_expanded)
            target_centers = env_origins + self._target_pos_base
            target_rel_xy = target_centers[:, :2] - robot_pos[:, :2]
            tnorm = torch.norm(target_rel_xy, dim=1).clamp_min(1e-6)
            target_dir = target_rel_xy / tnorm.unsqueeze(1)
            cos_err = (forward[:, :2] * target_dir).sum(dim=1).clamp(-1.0, 1.0)
            penalty = penalty + self.style_heading_weight * (1.0 - cos_err)

        # 3) 侧向速度指令（归一化动作域 [-1,1]）二次惩罚
        if self.style_vy_weight > 0.0:
            penalty = penalty + self.style_vy_weight * self._last_hl_actions[:, 1].pow(2)

        # 4) 动作逐拍变化率惩罚（抑制抖动/蛇形）
        if self.style_rate_weight > 0.0:
            penalty = penalty + self.style_rate_weight * self._last_action_rate

        return penalty

    def _compute_g_with_margin(self, reach_metric):
        """g(x) = 到达代价 + 安全边际代价 + 时间代价 + 风格代价；目标区内的 g 不受附加项影响"""
        g_values = self._compute_g_function(reach_metric)
        penalty = self._compute_margin_penalty()
        time_penalty = self._compute_time_cost()
        style_penalty = self._compute_style_penalty()
        extra = penalty + time_penalty + style_penalty
        return torch.where(g_values < 0.0, g_values, g_values + extra)

    def _compute_high_level_observations(self):
        """Compute high-level observations including target/unsafe distances."""
        # Fetch robot position in world coordinates
        robot_pos = self.base_env.base_pos  # [num_envs, 3]

        # 计算朝向
        forward_vec_expanded = self.forward_vec.unsqueeze(0).expand(self.num_envs, -1)  # [num_envs, 3]
        forward = quat_apply(self.base_env.base_quat, forward_vec_expanded)  # [num_envs, 3]
        heading_cos = forward[:, 0]  # x分量
        heading_sin = forward[:, 1]  # y分量

        # 组织高层观测
        self.high_level_obs_buf[:, 0] = heading_cos       # cos(heading)
        self.high_level_obs_buf[:, 1] = heading_sin       # sin(heading)

        base_lin_vel_body = self.base_env.base_lin_vel  # body-frame linear velocity
        lin_vel_scale = 2.0  # match low-level obs_scales.lin_vel
        self.high_level_obs_buf[:, 2] = torch.clamp(base_lin_vel_body[:, 0] * lin_vel_scale, -1.0, 1.0)
        self.high_level_obs_buf[:, 3] = torch.clamp(base_lin_vel_body[:, 1] * lin_vel_scale, -1.0, 1.0)

        base_ang_vel_body = self.base_env.base_ang_vel  # body-frame angular velocity
        ang_vel_scale = 0.25  # match low-level obs_scales.ang_vel
        self.high_level_obs_buf[:, 4] = torch.clamp(base_ang_vel_body[:, 2] * ang_vel_scale, -1.0, 1.0)

        env_origins = self.base_env.env_origins
        target_centers = env_origins + self._target_pos_base
        # 障碍位置取自每个 env 自己的布局（训练时逐 episode 随机化）
        obstacle_centers = env_origins.unsqueeze(1) + self.base_env.obstacle_pos_buf
        obstacle_rel = obstacle_centers - robot_pos.unsqueeze(1)
        rel_pos_xy = robot_pos[:, :2] - env_origins[:, :2]

        target_rel = target_centers - robot_pos
        target_rel_xy = target_rel[:, :2]
        target_distance = torch.norm(target_rel_xy, dim=1)
        lidar_max_range = getattr(self.cfg, "lidar_max_range", 10.0)
        target_distance_norm = torch.clamp(target_distance / lidar_max_range, 0.0, 1.0)
        heading_cos_exp = heading_cos.unsqueeze(1)
        heading_sin_exp = heading_sin.unsqueeze(1)
        target_rel_x_body = target_rel_xy[:, 0] * heading_cos + target_rel_xy[:, 1] * heading_sin
        target_rel_y_body = -target_rel_xy[:, 0] * heading_sin + target_rel_xy[:, 1] * heading_cos
        target_body_vec = torch.stack((target_rel_x_body, target_rel_y_body), dim=-1)
        target_body_norm = torch.norm(target_body_vec, dim=1, keepdim=True).clamp_min(1e-6)
        target_dir_body = target_body_vec / target_body_norm

        dist_to_unsafe_all = torch.norm(obstacle_rel, dim=2)
        dist_to_unsafe = torch.min(dist_to_unsafe_all, dim=1)[0]

        # Normalize distance similar to lidar features to keep scale consistent
        self.high_level_obs_buf[:, 5] = target_distance_norm
        self.high_level_obs_buf[:, 6] = target_dir_body[:, 0]
        self.high_level_obs_buf[:, 7] = target_dir_body[:, 1]

        # Smooth target proximity encoding across body-frame bins
        target_start = self._base_obs_dim
        if self.target_lidar_num_bins > 0:
            target_surface_dist = torch.clamp(target_distance - self.cfg.target_radius, min=0.0)
            target_intensity = 1.0 - torch.clamp(target_surface_dist / self.target_lidar_max_range, 0.0, 1.0)
            target_angles = torch.atan2(target_dir_body[:, 1], target_dir_body[:, 0])
            normalized_angles = (target_angles + math.pi) / (2 * math.pi)
            scaled_bins = normalized_angles * self.target_lidar_num_bins
            floored = torch.floor(scaled_bins)
            frac = (scaled_bins - floored).clamp(0.0, 1.0)
            lower_bins = torch.remainder(floored.long(), self.target_lidar_num_bins)
            upper_bins = (lower_bins + 1) % self.target_lidar_num_bins
            lower_weights = (1.0 - frac) * target_intensity
            upper_weights = frac * target_intensity
            target_lidar_buf = torch.zeros(self.num_envs, self.target_lidar_num_bins, device=self.device)
            env_indices = torch.arange(self.num_envs, device=self.device)
            target_lidar_buf[env_indices, lower_bins] = torch.maximum(
                target_lidar_buf[env_indices, lower_bins], lower_weights
            )
            target_lidar_buf[env_indices, upper_bins] = torch.maximum(
                target_lidar_buf[env_indices, upper_bins], upper_weights
            )
            self.high_level_obs_buf[:, target_start:target_start + self.target_lidar_num_bins] = target_lidar_buf
        else:
            target_lidar_buf = None

        if self.use_manual_lidar and self.lidar_num_bins > 0:
            rel_xy = obstacle_rel[:, :, :2]
            heading_cos_exp = heading_cos.unsqueeze(1)
            heading_sin_exp = heading_sin.unsqueeze(1)
            rel_x_body = rel_xy[:, :, 0] * heading_cos_exp + rel_xy[:, :, 1] * heading_sin_exp
            rel_y_body = -rel_xy[:, :, 0] * heading_sin_exp + rel_xy[:, :, 1] * heading_cos_exp
            planar_dist = torch.sqrt(rel_x_body ** 2 + rel_y_body ** 2 + 1e-9)
            surface_dist = torch.clamp(planar_dist - self.cfg.unsafe_sphere_radius, min=0.0)
            lidar_max_range = getattr(self.cfg, "lidar_max_range", 10.0)
            normalized_dist = torch.clamp(surface_dist / lidar_max_range, 0.0, 1.0)
            intensity = 1.0 - normalized_dist
            bin_size = 2 * math.pi / float(self.lidar_num_bins)
            angles = torch.atan2(rel_y_body, rel_x_body)
            bin_indices = torch.floor((angles + math.pi) / bin_size).long()
            bin_indices = torch.clamp(bin_indices, min=0, max=self.lidar_num_bins - 1)

            lidar_buf = torch.zeros(self.num_envs, self.lidar_num_bins, device=self.device)
            env_indices = torch.arange(self.num_envs, device=self.device)
            if self.num_obstacles > 0:
                for obs_idx in range(self.num_obstacles):
                    bins = bin_indices[:, obs_idx]
                    vals = intensity[:, obs_idx]
                    lidar_buf[env_indices, bins] = torch.maximum(lidar_buf[env_indices, bins], vals)
            boundary_intensity = self._compute_boundary_lidar(rel_pos_xy, heading_cos, heading_sin)
            if boundary_intensity is not None:
                lidar_buf = torch.maximum(lidar_buf, boundary_intensity)
            lidar_start = target_start + (self.target_lidar_num_bins if self.target_lidar_num_bins > 0 else 0)
            self.high_level_obs_buf[:, lidar_start:lidar_start + self.lidar_num_bins] = lidar_buf

        # 精确障碍特征：binned 激光无法分辨窄通道，这里额外给最近障碍的距离/方位与机头净空
        extra_start = target_start + (
            self.target_lidar_num_bins if self.target_lidar_num_bins > 0 else 0
        ) + (self.lidar_num_bins if self.use_manual_lidar else 0)
        if self.use_extra_obstacle_features and self.num_obstacles > 0:
            rel_xy = obstacle_rel[:, :, :2]
            hx = heading_cos.unsqueeze(1)
            hy = heading_sin.unsqueeze(1)
            rel_x_body = rel_xy[:, :, 0] * hx + rel_xy[:, :, 1] * hy
            rel_y_body = -rel_xy[:, :, 0] * hy + rel_xy[:, :, 1] * hx
            planar = torch.sqrt(rel_x_body ** 2 + rel_y_body ** 2 + 1e-9)

            nearest_idx = torch.argmin(dist_to_unsafe_all, dim=1)
            env_indices = torch.arange(self.num_envs, device=self.device)
            nearest_x = rel_x_body[env_indices, nearest_idx]
            nearest_y = rel_y_body[env_indices, nearest_idx]
            nearest_norm = torch.sqrt(nearest_x ** 2 + nearest_y ** 2 + 1e-9)

            # 机头方向 ±15° 扇区内的最近障碍平面距离，无遮挡时取最大量程
            sector_cos = math.cos(math.radians(15.0))
            in_sector = (rel_x_body > 0) & (rel_x_body / planar > sector_cos)
            forward_clearance = torch.where(
                in_sector, planar, torch.full_like(planar, float(lidar_max_range))
            ).min(dim=1)[0]

            self.high_level_obs_buf[:, extra_start] = torch.clamp(
                dist_to_unsafe / lidar_max_range, 0.0, 1.0
            )
            self.high_level_obs_buf[:, extra_start + 1] = nearest_x / nearest_norm
            self.high_level_obs_buf[:, extra_start + 2] = nearest_y / nearest_norm
            self.high_level_obs_buf[:, extra_start + 3] = torch.clamp(
                forward_clearance / lidar_max_range, 0.0, 1.0
            )

        # 上一段位移（机体系，按 displacement_scale 归一化）：
        # 指令与实测位移不一致时策略能立刻察觉，是脱困与速度跟踪的关键反馈
        if self.use_displacement_feature:
            disp_start = self.num_high_level_obs - 2

            # 检测在 5 个低层步内被底层自动 reset 的 env：episode_length_buf 回退。
            # 这些 env 的位置已传送到新出生点，必须先对齐历史，否则会产生跨传送的虚假位移
            ep_len = self.base_env.episode_length_buf.to(self._prev_ep_len.dtype)
            reset_ids = (ep_len < self._prev_ep_len).nonzero(as_tuple=False).flatten()
            if reset_ids.numel() > 0:
                self.reset_motion_history(reset_ids)

            delta_xy = robot_pos[:, :2] - self._prev_pos_xy
            delta_x_body = delta_xy[:, 0] * heading_cos + delta_xy[:, 1] * heading_sin
            delta_y_body = -delta_xy[:, 0] * heading_sin + delta_xy[:, 1] * heading_cos
            scale = self.displacement_scale
            disp_x = delta_x_body / scale
            disp_y = delta_y_body / scale
            if self.use_disp_dr:
                # 训练时对位移观测做衰减+噪声，覆盖 MuJoCo 跟踪欠实现/步态抖动的分布
                noise_x = torch.randn_like(disp_x) * self.disp_dr_noise_std
                noise_y = torch.randn_like(disp_y) * self.disp_dr_noise_std
                disp_x = disp_x * self._disp_dr_scale + noise_x
                disp_y = disp_y * self._disp_dr_scale + noise_y
            self.high_level_obs_buf[:, disp_start] = torch.clamp(disp_x, -1.0, 1.0)
            self.high_level_obs_buf[:, disp_start + 1] = torch.clamp(disp_y, -1.0, 1.0)
            self._prev_pos_xy = robot_pos[:, :2].clone()
            self._prev_ep_len = ep_len.clone()


    def _compute_g_function(self, reach_metric):
        """
        计算目标函数g(x)
        Args:
            reach_metric: 到目标中心的距离
        Returns:
            g_values: [num_envs] g-function values
        """
        # 判断是否在目标集合内
        distance_from_boundary = reach_metric - self.cfg.target_radius
        in_goal = distance_from_boundary <= 0

        # Compute g-function values using config parameters
        goal_value = torch.full_like(reach_metric, self.cfg.g_target_value)
        outside_value = self.cfg.g_distance_scale * distance_from_boundary
        g_values = torch.where(in_goal, goal_value, outside_value)

        return g_values

    def _compute_h_function(self, avoid_metric):
        """
        计算安全函数h(x)
        Args:
            avoid_metric: safety metric (positive inside unsafe region)
        Returns:
            h_values: [num_envs] h-function values
        """
        # Determine whether the state is unsafe
        in_unsafe = avoid_metric > 0

        # Compute h-function values using config parameters
        unsafe_value = torch.full_like(avoid_metric, self.cfg.h_unsafe_value)
        safe_value = torch.full_like(avoid_metric, self.cfg.h_safe_value)
        h_values = torch.where(in_unsafe, unsafe_value, safe_value)

        return h_values

    def _get_current_metrics(self):
        """
        Retrieve current avoidance and reach metrics
        This triggers the base environment to recompute safety metrics
        Returns:
            current_avoid_metric: 当前状态的避障指标
            current_reach_metric: 当前状态的到达指标
        """
        # Call the base environment safety metric helper
        self.base_env._compute_safety_metrics()
        return self.base_env.avoid_metric.clone(), self.base_env.reach_metric.clone()

    def get_observations(self):
        """返回当前高层观测"""
        return self.high_level_obs_buf

    def get_base_observations(self):
        """返回底层观测"""
        return self.base_env.get_observations()

    def _compute_boundary_lidar(self, rel_pos_xy, heading_cos, heading_sin):
        if not self.use_manual_lidar or self.lidar_num_bins <= 0 or self._lidar_dir_body is None:
            return None
        half_length = self.boundary_half_extents[0]
        half_width = self.boundary_half_extents[1]
        dir_body = self._lidar_dir_body  # [num_bins, 2]
        dir_world_x = heading_cos.unsqueeze(1) * dir_body[:, 0].unsqueeze(0) - heading_sin.unsqueeze(1) * dir_body[:, 1].unsqueeze(0)
        dir_world_y = heading_sin.unsqueeze(1) * dir_body[:, 0].unsqueeze(0) + heading_cos.unsqueeze(1) * dir_body[:, 1].unsqueeze(0)
        rel_x = rel_pos_xy[:, 0].unsqueeze(1)
        rel_y = rel_pos_xy[:, 1].unsqueeze(1)
        inf = torch.full_like(dir_world_x, float("inf"))
        eps = 1e-6

        tx_pos = torch.where(dir_world_x > eps, (half_length - rel_x) / dir_world_x, inf)
        tx_neg = torch.where(dir_world_x < -eps, (-half_length - rel_x) / dir_world_x, inf)
        ty_pos = torch.where(dir_world_y > eps, (half_width - rel_y) / dir_world_y, inf)
        ty_neg = torch.where(dir_world_y < -eps, (-half_width - rel_y) / dir_world_y, inf)

        t_candidates = torch.stack((tx_pos, tx_neg, ty_pos, ty_neg), dim=-1)
        t_candidates = torch.where(t_candidates > 0, t_candidates, inf.unsqueeze(-1))
        boundary_dist = torch.min(t_candidates, dim=-1).values
        lidar_max_range = getattr(self.cfg, "lidar_max_range", 10.0)
        surface_dist = torch.clamp(boundary_dist, min=0.0)
        normalized = torch.clamp(surface_dist / lidar_max_range, 0.0, 1.0)
        intensity = 1.0 - normalized
        intensity = torch.where(torch.isinf(boundary_dist), torch.zeros_like(intensity), intensity)
        return intensity


class HighLevelNavigationConfig:
    """高层导航环境配置"""

    def __init__(self):
        # 动作缩放
        self.action_scale = [1.0, 1.0, 1.0]  # [vx, vy, vyaw]

        # Target and unsafe region configuration (loaded from base_env.cfg)
        self.target_radius = 0.4
        self.target_sphere_pos = [4.0, 0.0, 0.4]
        self.unsafe_sphere_pos = [2.0, 0.0, 0.4]  # Single obstacle (backward compatibility)
        self.unsafe_spheres_pos = None  # Multiple obstacles (if configured)
        self.unsafe_sphere_radius = 0.3

        # reach-avoid函数参数
        self.g_target_value = -300.0      # g value inside target region
        self.g_distance_scale = 100.0     # scaling factor for distance-based g value
        self.g_distance_offset = 0.0      # g value offset (applied after scaling)

        self.h_safe_value = -300.0         # h value in safe region
        self.h_unsafe_value = 300.0        # h value in unsafe region

        # 安全边际惩罚（叠加到到达代价 g 上，把策略推离 h(x) 边界）
        self.margin_band = 0.0             # 距惩罚边界多近开始计罚 [m]，0 表示关闭
        self.margin_penalty = 0.0          # 贴边时的最大代价（与 g 同量纲）
        self.margin_buffer = 0.0           # 惩罚边界相对 h(x) 边界的外推量 [m]
        self.unsafe_radius_h_eval_scale = 1.0  # h(x) 判定半径相对障碍半径的放大系数

        # 时间成本：每个高层步在圈外 g 上累加的代价（0 表示关闭）
        self.time_cost = 0.0
        self.high_level_action_repeat = 5  # 一个高层步包含的低层步数（用于由 episode_length_buf 换算时间）

        # 轨迹风格塑形权重（默认全 0 = 关闭；由 GO2HighLevelCfg.rewards_ext 注入）
        self.style_center_weight = 0.0       # 双障碍距离不平衡 (d2-d1)^2 权重
        self.style_center_flank_radius = 2.0  # 次近障碍距离小于该值才启用居中计罚
        self.style_heading_weight = 0.0      # 1-cos(机体朝向, 目标方位) 权重
        self.style_vy_weight = 0.0           # vy 动作二次惩罚权重
        self.style_action_rate_weight = 0.0  # 动作逐拍变化率惩罚权重

        # 手动“激光雷达”相关参数
        self.enable_manual_lidar = True
        self.lidar_max_range = 10.0
        self.lidar_num_bins = 16
        self.target_lidar_num_bins = 16
        self.extra_obstacle_features = False
        # 上一段位移特征（2 维，机体系），用于感知"给了指令却没动"的死锁
        self.displacement_feature = False
        self.displacement_scale = 0.1      # 位移归一化尺度 [m]，0.1 m 对应满量程（即 1 m/s）
        # 位移观测域随机化（仅训练；默认关闭，由 GO2HighLevelCfg 开启）
        self.displacement_dr = False
        self.displacement_dr_scale_min = 0.5
        self.displacement_dr_scale_max = 1.0
        self.displacement_dr_noise_std = 0.02
        # 禁止负 vx（倒车）；True 时高层动作 vx 被裁到 [0,1]
        self.forward_only = False
        # vyaw 指令域随机化（仅训练；默认关闭，由 GO2HighLevelCfg 开启）
        self.yaw_dr = False
        self.yaw_dr_scale_min = 0.6
        self.yaw_dr_scale_max = 1.0
        self.yaw_dr_noise_std = 0.03
        self.boundary_half_extents = (3.0, 3.0)
        self.boundary_margin = 0.25



