#!/usr/bin/env python3
"""分层 reach-avoid 策略的 MuJoCo sim2sim 复验。

结构：
- 底层 locomotion 策略：45 维观测（角速度 / 重力投影 / 速度指令 / 关节位置 / 关节速度 / 上一步动作），
  50 Hz 输出 12 维关节位置增量，和 Isaac Gym 训练时完全一致。
- 高层 reach-avoid 策略：64 维观测（朝向、机体速度、目标相对位姿、16 bin 目标激光、
  36 bin 障碍激光、最近障碍距离/方位/机头净空），10 Hz 输出 [vx, vy, vyaw]。

几何（障碍位置与半径、目标、场地尺寸）通过 ast 从 go2_config.py 读取，保证与训练同源；
障碍在 MuJoCo 中是纯可视化 geom（contype=0 / conaffinity=0），与 Isaac Gym 里
"解析球 + 解析激光"的语义一致，因此不发生物理碰撞，只按位置计算间距指标。

用法示例：
    python deploy_mujoco_go2_highlevel.py go2_highlevel.yaml --spawns "-5,5;-5,0;5,-5;5,5"
    python deploy_mujoco_go2_highlevel.py go2_highlevel.yaml --video /tmp/sim2sim.mp4 --headless
"""

import argparse
import ast
import json
import math
import os
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_planner import CenteredPathPlanner, PurePursuitController, PlannerParams, PursuitParams

# 按脚本位置推导包根目录（deploy/deploy_mujoco -> legged_gym_go2）
LEGGED_GYM_ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
_DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))

# 训练与评测使用的 4 个固定出生点（与 test_reach_avoid.py 的 FIXED_SPAWN_POINTS 一致）
FIXED_SPAWN_POINTS = [(-5.0, 5.0), (-5.0, -5.0), (5.0, -5.0), (5.0, 5.0)]


# --------------------------------------------------------------------------------------
# 策略加载
# --------------------------------------------------------------------------------------
class MLP(nn.Module):
    """从 checkpoint 的 actor 权重重建 MLP（训练时 activation 为 elu）。"""

    def __init__(self, layer_dims: Sequence[int], activation: str = "elu"):
        super().__init__()
        act_cls = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}[activation]
        modules = []
        for i in range(len(layer_dims) - 1):
            modules.append(nn.Linear(layer_dims[i], layer_dims[i + 1]))
            if i < len(layer_dims) - 2:
                modules.append(act_cls())
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x)


def _actor_layer_dims(state_dict: Dict[str, torch.Tensor], prefix: str = "actor.") -> List[int]:
    """按 actor.<idx>.weight 的形状推断各层维度。"""
    indices = sorted(
        {
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith(prefix) and k.endswith(".weight")
        }
    )
    if not indices:
        raise KeyError(f"checkpoint 中找不到 {prefix}*.weight")
    first = state_dict[f"{prefix}{indices[0]}.weight"]
    dims = [first.shape[1]]
    for idx in indices:
        dims.append(state_dict[f"{prefix}{idx}.weight"].shape[0])
    return dims


def load_actor(path: str) -> Tuple[MLP, List[int]]:
    """加载 checkpoint 中的确定性 actor（等价于 policy(obs) 取均值动作）。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "actor_critic" in ckpt:
        state_dict = ckpt["actor_critic"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        raise TypeError(f"无法识别的 checkpoint 结构: {type(ckpt)}")

    dims = _actor_layer_dims(state_dict)
    policy = MLP(dims)
    actor_sd = {
        "net." + k[len("actor.") :]: v
        for k, v in state_dict.items()
        if k.startswith("actor.")
    }
    missing = policy.load_state_dict(actor_sd, strict=False)
    if missing.unexpected_keys:
        raise KeyError(f"actor 权重不匹配: {missing.unexpected_keys[:4]}")
    policy.eval()
    return policy, dims


# --------------------------------------------------------------------------------------
# 从训练配置里读取几何参数
# --------------------------------------------------------------------------------------
def _collect_class_attrs(node: ast.AST, out: Dict[str, object]) -> None:
    for item in getattr(node, "body", []):
        if isinstance(item, ast.ClassDef):
            out[item.name] = {}
            _collect_class_attrs(item, out[item.name])
        elif isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    try:
                        out[target.id] = ast.literal_eval(item.value)
                    except (ValueError, SyntaxError):
                        pass


def load_geometry(cfg_path: str) -> Dict[str, object]:
    """解析 go2_config.py，取出高层观测/奖励用到的几何量（单一数据源，避免手抄漂移）。"""
    with open(cfg_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    classes: Dict[str, Dict[str, object]] = {}
    _collect_class_attrs(tree, classes)

    hl = classes.get("GO2HighLevelCfg", {})
    hl_ext = hl.get("rewards_ext", {}) or {}
    hl_env = hl.get("env", {}) or {}
    rough = classes.get("GO2RoughCfg", {})
    rough_ext = rough.get("rewards_ext", {}) or {}
    rough_env = rough.get("env", {}) or {}
    rough_terrain = rough.get("terrain", {}) or {}
    rough_sim = rough.get("sim", {}) or {}
    rough_control = rough.get("control", {}) or {}

    def pick(name: str, default=None):
        # GO2HighLevelCfg 继承 GO2RoughCfg，按派生 -> 基类的顺序查找
        for table in (
            hl,
            hl_env,
            hl_ext,
            hl.get("terrain", {}) or {},
            rough,
            rough_env,
            rough_ext,
            rough_terrain,
            rough_sim,
            rough_control,
        ):
            if name in table:
                return table[name]
        if default is not None:
            return default
        raise KeyError(f"go2_config.py 中找不到 {name}")

    geom = {
        "obstacles": [list(map(float, p)) for p in pick("unsafe_spheres_pos")],
        "obstacle_radius": float(pick("unsafe_sphere_radius")),
        "h_radius_scale": float(pick("unsafe_radius_h_eval_scale", 1.0)),
        "target_pos": list(map(float, pick("target_sphere_pos"))),
        "target_radius": float(pick("target_sphere_radius")),
        "lidar_max_range": float(pick("lidar_max_range", 10.0)),
        "lidar_num_bins": int(pick("lidar_num_bins", 16)),
        "target_lidar_num_bins": int(pick("target_lidar_num_bins", 16)),
        "target_lidar_max_range": float(pick("target_lidar_max_range", 10.0)),
        "enable_manual_lidar": bool(pick("enable_manual_lidar", True)),
        "extra_obstacle_features": bool(pick("extra_obstacle_features", False)),
        "displacement_feature": bool(pick("displacement_feature", False)),
        "displacement_scale": float(pick("displacement_scale", 0.1)),
        "high_level_action_repeat": int(pick("high_level_action_repeat", 5)),
        "arena_length": float(pick("terrain_length", 6.0)),
        "arena_width": float(pick("terrain_width", 6.0)),
        "boundary_margin": float(pick("boundary_margin", 0.25)),
        # HighLevelNavigationConfig 的默认值，训练时没有被 cfg 覆盖，边界激光一直按 3 m 半宽计算
        "boundary_half_extents": (3.0, 3.0),
    }
    geom["h_radius"] = geom["obstacle_radius"] * geom["h_radius_scale"]
    return geom


# --------------------------------------------------------------------------------------
# MuJoCo 场景（平地 + 障碍可视化）
# --------------------------------------------------------------------------------------
def build_scene_xml(base_xml: str, geom: Dict[str, object]) -> str:
    obstacle_geoms = []
    for i, pos in enumerate(geom["obstacles"]):
        x, y, z = pos
        r = geom["obstacle_radius"]
        h = geom["h_radius"]
        obstacle_geoms.append(
            f'    <geom name="obstacle_{i}" type="cylinder" pos="{x:.4f} {y:.4f} {z:.4f}" '
            f'size="{r:.4f} {z:.4f}" rgba="0.80 0.18 0.18 1" contype="0" conaffinity="0"/>'
        )
        obstacle_geoms.append(
            f'    <geom name="h_ring_{i}" type="sphere" pos="{x:.4f} {y:.4f} {z:.4f}" '
            f'size="{h:.4f}" rgba="1.0 0.62 0.20 0.12" contype="0" conaffinity="0"/>'
        )
    tx, ty, tz = geom["target_pos"]
    tr = geom["target_radius"]
    obstacle_geoms.append(
        f'    <geom name="target" type="cylinder" pos="{tx:.4f} {ty:.4f} 0.02" '
        f'size="{tr:.4f} 0.01" rgba="0.15 0.85 0.30 0.35" contype="0" conaffinity="0"/>'
    )

    return f"""<mujoco model="go2 reach-avoid scene">
  <include file="{base_xml}"/>

  <statistic center="0 0 0.6" extent="7"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20" offwidth="1280" offheight="960"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.35 0.5 0.65" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.22 0.28 0.34"
      rgb2="0.14 0.18 0.24" markrgb="0.75 0.75 0.75" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="16 16" reflectance="0.15"/>
  </asset>

  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
{chr(10).join(obstacle_geoms)}
  </worldbody>
</mujoco>
"""


# --------------------------------------------------------------------------------------
# 观测构造函数
# --------------------------------------------------------------------------------------
class LowLevelObsBuilder:
    """45 维底层观测，顺序与 go2_env.compute_observations 完全一致。"""

    def __init__(self, cfg: Dict[str, object]):
        self.cfg = cfg
        self.default_angles = np.asarray(cfg["default_angles"], dtype=np.float32)
        self.cmd_scale = np.asarray(cfg["cmd_scale"], dtype=np.float32)
        self.num = int(cfg["num_obs"])

    def compute(self, ang_vel_body, gravity_body, cmd, qj, dqj, prev_action) -> np.ndarray:
        obs = np.zeros(self.num, dtype=np.float32)
        obs[0:3] = ang_vel_body * self.cfg["ang_vel_scale"]
        obs[3:6] = gravity_body
        obs[6:9] = cmd * self.cmd_scale
        obs[9:21] = (qj - self.default_angles) * self.cfg["dof_pos_scale"]
        obs[21:33] = dqj * self.cfg["dof_vel_scale"]
        obs[33:45] = prev_action
        return np.clip(obs, -100.0, 100.0)


class HighLevelObsBuilder:
    """64 维高层观测，逐行对齐 HighLevelNavigationEnv._compute_high_level_observations。"""

    BASE_DIM = 8

    def __init__(self, geom: Dict[str, object]):
        self.obstacles = np.asarray(geom["obstacles"], dtype=np.float64)[:, :3]
        self.obstacle_radius = float(geom["obstacle_radius"])
        self.target = np.asarray(geom["target_pos"], dtype=np.float64)
        self.target_radius = float(geom["target_radius"])
        self.lidar_max_range = float(geom["lidar_max_range"])
        self.num_bins = int(geom["lidar_num_bins"])
        self.target_bins = int(geom["target_lidar_num_bins"])
        self.target_max_range = float(geom["target_lidar_max_range"])
        self.use_lidar = bool(geom["enable_manual_lidar"])
        self.use_extra = bool(geom["extra_obstacle_features"])
        self.use_displacement = bool(geom.get("displacement_feature", False))
        self.displacement_scale = float(geom.get("displacement_scale", 0.1))
        self._prev_pos_xy = None
        self.boundary_half = np.asarray(geom["boundary_half_extents"], dtype=np.float64)

        bin_size = 2.0 * math.pi / float(self.num_bins)
        angles = np.arange(self.num_bins) * bin_size - math.pi + 0.5 * bin_size
        self._lidar_dir_body = np.stack((np.cos(angles), np.sin(angles)), axis=-1)

        self.dim = (
            self.BASE_DIM
            + (self.target_bins if self.target_bins > 0 else 0)
            + (self.num_bins if self.use_lidar else 0)
            + (4 if self.use_extra else 0)
            + (2 if self.use_displacement else 0)
        )

    def reset_motion_history(self, pos: np.ndarray) -> None:
        """对齐位移历史，避免重置/传送后第一帧出现虚假大位移。"""
        self._prev_pos_xy = np.asarray(pos[:2], dtype=np.float64).copy()

    def compute(self, pos: np.ndarray, yaw: float, vel_body: np.ndarray, yaw_rate: float) -> np.ndarray:
        obs = np.zeros(self.dim, dtype=np.float32)
        c, s = math.cos(yaw), math.sin(yaw)
        obs[0], obs[1] = c, s
        obs[2] = np.clip(vel_body[0] * 2.0, -1.0, 1.0)
        obs[3] = np.clip(vel_body[1] * 2.0, -1.0, 1.0)
        obs[4] = np.clip(yaw_rate * 0.25, -1.0, 1.0)

        target_rel = self.target - pos
        target_rel_xy = target_rel[:2]
        target_distance = float(np.linalg.norm(target_rel_xy))
        obs[5] = np.clip(target_distance / self.lidar_max_range, 0.0, 1.0)

        tx_b = target_rel_xy[0] * c + target_rel_xy[1] * s
        ty_b = -target_rel_xy[0] * s + target_rel_xy[1] * c
        t_norm = max(math.hypot(tx_b, ty_b), 1e-6)
        obs[6], obs[7] = tx_b / t_norm, ty_b / t_norm

        # 目标接近度：在机体坐标系里对一个环向 bin 做软分配
        cursor = self.BASE_DIM
        if self.target_bins > 0:
            surface = max(target_distance - self.target_radius, 0.0)
            intensity = 1.0 - min(surface / self.target_max_range, 1.0)
            angle = math.atan2(ty_b, tx_b)
            scaled = (angle + math.pi) / (2.0 * math.pi) * self.target_bins
            lower = int(math.floor(scaled)) % self.target_bins
            frac = min(max(scaled - math.floor(scaled), 0.0), 1.0)
            upper = (lower + 1) % self.target_bins
            obs[cursor + lower] = max(obs[cursor + lower], (1.0 - frac) * intensity)
            obs[cursor + upper] = max(obs[cursor + upper], frac * intensity)
        cursor += self.target_bins

        if self.use_lidar and self.num_bins > 0:
            obs[cursor : cursor + self.num_bins] = self._obstacle_lidar(pos, c, s)
        cursor += self.num_bins if self.use_lidar else 0

        if self.use_extra and len(self.obstacles) > 0:
            obstacle_rel = self.obstacles - pos
            rel_xy = obstacle_rel[:, :2]
            rel_x_b = rel_xy[:, 0] * c + rel_xy[:, 1] * s
            rel_y_b = -rel_xy[:, 0] * s + rel_xy[:, 1] * c
            planar = np.sqrt(rel_x_b ** 2 + rel_y_b ** 2 + 1e-9)
            dist3d = np.linalg.norm(obstacle_rel, axis=1)

            nearest = int(np.argmin(dist3d))
            nx, ny = rel_x_b[nearest], rel_y_b[nearest]
            nn = max(math.hypot(nx, ny), 1e-6)

            sector_cos = math.cos(math.radians(15.0))
            in_sector = (rel_x_b > 0.0) & (rel_x_b / planar > sector_cos)
            forward_clearance = float(
                np.where(in_sector, planar, self.lidar_max_range).min()
            )

            obs[cursor] = np.clip(dist3d.min() / self.lidar_max_range, 0.0, 1.0)
            obs[cursor + 1] = nx / nn
            obs[cursor + 2] = ny / nn
            obs[cursor + 3] = np.clip(forward_clearance / self.lidar_max_range, 0.0, 1.0)
            cursor += 4

        # 上一段位移（机体系），与训练侧 displacement_feature 完全一致
        if self.use_displacement:
            pos_xy = np.asarray(pos[:2], dtype=np.float64)
            if self._prev_pos_xy is None:
                self._prev_pos_xy = pos_xy.copy()
            delta = pos_xy - self._prev_pos_xy
            obs[cursor] = np.clip((delta[0] * c + delta[1] * s) / self.displacement_scale, -1.0, 1.0)
            obs[cursor + 1] = np.clip((-delta[0] * s + delta[1] * c) / self.displacement_scale, -1.0, 1.0)
            self._prev_pos_xy = pos_xy.copy()

        return obs

    def _obstacle_lidar(self, pos: np.ndarray, c: float, s: float) -> np.ndarray:
        lidar = np.zeros(self.num_bins, dtype=np.float32)
        rel = self.obstacles - pos
        rel_xy = rel[:, :2]
        rel_x_b = rel_xy[:, 0] * c + rel_xy[:, 1] * s
        rel_y_b = -rel_xy[:, 0] * s + rel_xy[:, 1] * c
        planar = np.sqrt(rel_x_b ** 2 + rel_y_b ** 2 + 1e-9)
        surface = np.clip(planar - self.obstacle_radius, 0.0, None)
        intensity = 1.0 - np.clip(surface / self.lidar_max_range, 0.0, 1.0)
        bin_size = 2.0 * math.pi / float(self.num_bins)
        bins = np.clip(
            np.floor((np.arctan2(rel_y_b, rel_x_b) + math.pi) / bin_size).astype(int),
            0,
            self.num_bins - 1,
        )
        for k in range(bins.shape[0]):
            lidar[bins[k]] = max(lidar[bins[k]], intensity[k])
        lidar = np.maximum(lidar, self._boundary_lidar(pos[:2], c, s))
        return lidar

    def _boundary_lidar(self, pos_xy: np.ndarray, c: float, s: float) -> np.ndarray:
        """场地边界（HighLevelNavigationConfig 里默认 ±3 m 矩形）对视线的遮挡强度。"""
        half_x, half_y = float(self.boundary_half[0]), float(self.boundary_half[1])
        dir_x = c * self._lidar_dir_body[:, 0] - s * self._lidar_dir_body[:, 1]
        dir_y = s * self._lidar_dir_body[:, 0] + c * self._lidar_dir_body[:, 1]
        px, py = float(pos_xy[0]), float(pos_xy[1])
        eps = 1e-6
        inf = np.full_like(dir_x, np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx_pos = np.where(dir_x > eps, (half_x - px) / dir_x, inf)
            tx_neg = np.where(dir_x < -eps, (-half_x - px) / dir_x, inf)
            ty_pos = np.where(dir_y > eps, (half_y - py) / dir_y, inf)
            ty_neg = np.where(dir_y < -eps, (-half_y - py) / dir_y, inf)
        candidates = np.stack((tx_pos, tx_neg, ty_pos, ty_neg), axis=-1)
        candidates = np.where(candidates > 0.0, candidates, np.inf)
        boundary_dist = candidates.min(axis=-1)
        intensity = 1.0 - np.clip(np.clip(boundary_dist, 0.0, None) / self.lidar_max_range, 0.0, 1.0)
        return np.where(np.isinf(boundary_dist), 0.0, intensity).astype(np.float32)


# --------------------------------------------------------------------------------------
# 仿真
# --------------------------------------------------------------------------------------
def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    import mujoco

    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    return rot.reshape(3, 3)


def pd_control(target_q, q, kp, dq, kd):
    return (target_q - q) * kp - dq * kd


class Sim2SimRunner:
    def __init__(self, cfg: Dict[str, object], geom: Dict[str, object], device: str = "cpu"):
        global mujoco
        import mujoco

        self.mujoco = mujoco
        self.cfg = cfg
        self.geom = geom
        self.device = torch.device(device)

        scene_xml = build_scene_xml(cfg["_xml_path"], geom)
        # MJCF 里的 meshdir 是相对路径，from_xml_string 会按当前工作目录解析，
        # 因此加载期间临时切到 xml 所在目录（与直接加载 scene.xml 的行为一致）
        base_dir = os.path.dirname(os.path.abspath(cfg["_xml_path"]))
        cwd = os.getcwd()
        try:
            os.chdir(base_dir)
            self.model = mujoco.MjModel.from_xml_string(scene_xml)
        finally:
            os.chdir(cwd)
        self.model.opt.timestep = float(cfg["simulation_dt"])
        self.data = mujoco.MjData(self.model)

        self.kps = np.asarray(cfg["kps"], dtype=np.float64)
        self.kds = np.asarray(cfg["kds"], dtype=np.float64)
        self.default_angles = np.asarray(cfg["default_angles"], dtype=np.float64)
        self.torque_limits = np.asarray(cfg["torque_limits"], dtype=np.float64)
        self.cmd_limits = np.asarray(cfg["high_level_cmd_limits"], dtype=np.float64)

        self.low_policy, self.low_dims = load_actor(cfg["_low_policy_path"])
        self.high_policy, self.high_dims = load_actor(cfg["_high_policy_path"])
        self.low_policy.to(self.device)
        self.high_policy.to(self.device)

        self.low_obs_builder = LowLevelObsBuilder(cfg)
        self.high_obs_builder = HighLevelObsBuilder(geom)

        if self.low_dims[0] != int(cfg["num_obs"]):
            raise ValueError(f"底层策略输入维度 {self.low_dims[0]} != 配置 num_obs={cfg['num_obs']}")
        if self.high_dims[0] != self.high_obs_builder.dim:
            raise ValueError(
                f"高层策略输入维度 {self.high_dims[0]} != 复现的观测维度 {self.high_obs_builder.dim}"
            )

        self.decimation = int(cfg["control_decimation"])
        self.high_repeat = int(geom["high_level_action_repeat"])
        self.dt = float(cfg["simulation_dt"])

        self._apply_foot_friction(cfg.get("foot_friction"))

    def _apply_foot_friction(self, friction) -> None:
        """把脚掌切向摩擦对齐到训练时的随机化区间（Unitree MJCF 自带的 0.4 会让步态打滑）。"""
        if friction is None:
            return
        mujoco = self.mujoco
        count = 0
        for i in range(self.model.ngeom):
            if self.model.geom_condim[i] == 6 and self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE:
                self.model.geom_friction[i, 0] = float(friction)
                count += 1
        print(f"[INFO] 脚掌摩擦系数设为 {float(friction):.2f}（{count} 个脚掌 geom）")

    # -- 状态读取 -------------------------------------------------------------
    def _state(self):
        d = self.data
        pos = d.qpos[0:3].copy()
        rot = quat_to_mat(d.qpos[3:7].copy())
        vel_world = d.qvel[0:3].copy()
        ang_vel_body = d.qvel[3:6].copy()  # MuJoCo 自由关节角速度即机体坐标系
        return pos, rot, vel_world, ang_vel_body

    def reset(self, spawn_xy: Sequence[float], yaw: float) -> None:
        mujoco = self.mujoco
        d = self.data
        mujoco.mj_resetData(self.model, d)
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, [0.0, 0.0, yaw], "xyz")
        d.qpos[0:3] = [float(spawn_xy[0]), float(spawn_xy[1]), 0.42]
        d.qpos[3:7] = quat
        d.qpos[7:] = self.default_angles
        d.qvel[:] = 0.0
        mujoco.mj_forward(self.model, d)
        self.high_obs_builder.reset_motion_history(d.qpos[0:2])

    def _low_level_step(self, cmd: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        """一次 50 Hz 底层策略推理 + decimation 个物理步。"""
        mujoco = self.mujoco
        d = self.data
        pos, rot, _, ang_vel_body = self._state()
        gravity_body = rot.T @ np.array([0.0, 0.0, -1.0])
        qj = d.qpos[7:].copy()
        dqj = d.qvel[6:].copy()
        obs = self.low_obs_builder.compute(ang_vel_body, gravity_body, cmd, qj, dqj, prev_action)

        with torch.no_grad():
            action = (
                self.low_policy(torch.from_numpy(obs).unsqueeze(0).to(self.device))
                .squeeze(0)
                .cpu()
                .numpy()
            )
        target_q = action * float(self.cfg["action_scale"]) + self.default_angles
        for _ in range(self.decimation):
            tau = pd_control(target_q, d.qpos[7:], self.kps, d.qvel[6:], self.kds)
            d.ctrl[:] = np.clip(tau, -self.torque_limits, self.torque_limits)
            mujoco.mj_step(self.model, d)
        return action

    def high_level_obs(self) -> np.ndarray:
        pos, rot, vel_world, ang_vel_body = self._state()
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        vel_body = rot.T @ vel_world
        return self.high_obs_builder.compute(pos, yaw, vel_body, float(ang_vel_body[2]))

    def planarity(self) -> float:
        """机体 z 轴与世界 z 轴对齐程度，1 表示完全水平。"""
        _, rot, _, _ = self._state()
        return float(rot[2, 2])

    def clearance(self) -> float:
        pos, _, _, _ = self._state()
        obstacles = np.asarray(self.geom["obstacles"], dtype=np.float64)[:, :2]
        return float(np.min(np.linalg.norm(obstacles - pos[:2], axis=1)))

    def distance_to_target(self) -> float:
        pos, _, _, _ = self._state()
        target = np.asarray(self.geom["target_pos"], dtype=np.float64)[:2]
        return float(np.linalg.norm(target - pos[:2]))


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _watchdog_escape_cmd(pos, yaw, target_xyz) -> np.ndarray:
    """死锁脱困指令（物理单位 [vx, vy, vyaw]）：边转向目标边前进，禁止后退。"""
    dx = float(target_xyz[0]) - float(pos[0])
    dy = float(target_xyz[1]) - float(pos[1])
    bearing_err = _wrap_pi(math.atan2(dy, dx) - yaw)  # >0 目标在左侧
    if abs(bearing_err) > 0.5:
        return np.array([0.12, 0.0, float(np.clip(1.2 * bearing_err, -0.7, 0.7))], dtype=np.float32)
    return np.array([0.35, 0.0, float(np.clip(1.0 * bearing_err, -0.5, 0.5))], dtype=np.float32)


def _rollout(xy, yaw, cmd, obs_xy, horizon=20, dt=0.1, substeps=2,
             vx_gain=0.80, yaw_gain=0.55):
    """单自行车模型外推恒定指令，返回 (horizon 内最小间距, 终点 xy)。

    跟踪增益取 MuJoCo 实测的保守值（前进 ~0.8、转向 ~0.5），低估实际转弯能力，
    使"切弯欠跟踪"在预测中更早暴露。
    """
    vx = float(cmd[0]) * vx_gain
    wy = float(cmd[2]) * yaw_gain
    x, y, th = float(xy[0]), float(xy[1]), float(yaw)
    h = dt / substeps
    min_d = float("inf")
    for _ in range(horizon * substeps):
        th += wy * h
        x += vx * math.cos(th) * h
        y += vx * math.sin(th) * h
        d = float(np.min(np.linalg.norm(obs_xy - np.array([x, y]), axis=1)))
        if d < min_d:
            min_d = d
    return min_d, np.array([x, y], dtype=np.float64)


def _predict_min_clearance(xy, yaw, cmd, obs_xy, horizon=20, dt=0.1, substeps=2,
                           vx_gain=0.80, yaw_gain=0.55) -> float:
    return _rollout(xy, yaw, cmd, obs_xy, horizon, dt, substeps, vx_gain, yaw_gain)[0]


def _select_shield_cmd(pol_cmd, xy, yaw, obs_xy, target_xy, horizon=20, dt=0.1,
                       vx_gain=0.80, yaw_gain=0.55, safe_target=0.62,
                       yaw_lim=0.8, slow_vx=0.25, danger=False):
    """候选指令安全过滤器：枚举一组 vx/vyaw 候选，用保守模型外推并选优。

    多障碍场景下势场法会在"最近障碍切换"时方向跳变（实测把机器人送进两障碍夹缝），
    因此直接对候选轨迹做安全预测：
    - 有预测余量 >= safe_target 的候选：选偏离策略最小的（只做最小安全纠正，
      任务推进仍交给策略）；
    - 都不达标且已进入 danger（当前间距极低）：选预测余量最大的，不计进度；
    - 都不达标但尚有距离：在最优余量 0.05 m 带宽内选推进最多的，避免原地停车。
    返回 (cmd, pred_min)。
    """
    start = np.asarray(xy, dtype=np.float64)
    target = np.asarray(target_xy, dtype=np.float64)
    d_start_goal = float(np.linalg.norm(target - start))
    vx_p = max(float(pol_cmd[0]), 0.0)
    vy_p = float(np.clip(float(pol_cmd[2]), -yaw_lim, yaw_lim))
    cands: Dict[tuple, np.ndarray] = {}

    def add(vx, vy):
        vx = float(np.clip(vx, 0.0, 0.5))
        vy = float(np.clip(vy, -yaw_lim, yaw_lim))
        cands[(round(vx, 3), round(vy, 3))] = np.array([vx, 0.0, vy], dtype=np.float32)

    # 策略原指令（基线）+ 同速不同转向偏置
    add(vx_p, vy_p)
    for vy in (vy_p * 0.5, 0.0, 0.35, -0.35, 0.6, -0.6, yaw_lim, -yaw_lim):
        add(vx_p, vy)
    # 减速 + 强转向（近距争取转向时间）+ 原地转向
    for vx in (min(vx_p, slow_vx), 0.12, 0.0):
        for vy in (-yaw_lim, -0.6, 0.6, yaw_lim):
            add(vx, vy)

    scored = []
    for c in cands.values():
        pm, end = _rollout(start, yaw, c, obs_xy, horizon=horizon, dt=dt,
                           vx_gain=vx_gain, yaw_gain=yaw_gain)
        progress = d_start_goal - float(np.linalg.norm(target - end))
        scored.append((pm, progress, c))

    feasible = [t for t in scored if t[0] >= safe_target]
    if feasible:
        # 安全达标：最小干预（少改 yaw、少减速），并列时取推进多的
        pm, prog, c = min(
            feasible,
            key=lambda t: (
                abs(float(t[2][2]) - vy_p) + 0.6 * abs(float(t[2][0]) - vx_p),
                -t[1],
            ),
        )
        return c, float(pm)

    if danger:
        # 已贴脸：余量绝对优先，并列取前进更快
        pm, prog, c = max(scored, key=lambda t: (t[0], float(t[2][0])))
        return c, float(pm)

    # 无安全候选但尚有距离：在最优余量 0.05 m 带宽内选推进最多的（避免停车陷阱）
    m_max = max(t[0] for t in scored)
    band = [t for t in scored if t[0] >= m_max - 0.05]
    pm, prog, c = max(band, key=lambda t: (t[1], t[0]))
    return c, float(pm)


def run_episode(
    runner: Sim2SimRunner,
    spawn_xy: Sequence[float],
    yaw: float,
    max_steps: int,
    video_writer=None,
    video_stride: int = 1,
    verbose: bool = True,
    watchdog: bool = True,
    safety_shield: bool = True,
    heading_assist: bool = False,
    use_planner: bool = False,
    path_planner: "Optional[CenteredPathPlanner]" = None,
    pursuit_params: "Optional[PursuitParams]" = None,
) -> Dict[str, object]:
    runner.reset(spawn_xy, yaw)
    # 每个底层步推进 dt * decimation，站立时间换算成底层步数
    settle_steps = int(round(float(runner.cfg["settle_time"]) / (runner.dt * runner.decimation)))
    prev_action = np.zeros(int(runner.cfg["num_actions"]), dtype=np.float32)
    zero_cmd = np.zeros(3, dtype=np.float32)
    for _ in range(settle_steps):
        prev_action = runner._low_level_step(zero_cmd, prev_action)

    # 死锁看门狗参数（与 yaml 对齐，缺省值与训练观测尺度匹配）
    wd_window = int(runner.cfg.get("watchdog_window", 15))       # 15 高层步 = 1.5 s
    wd_stuck_dist = float(runner.cfg.get("watchdog_stuck_dist", 0.15))
    wd_stuck_yaw = float(runner.cfg.get("watchdog_stuck_yaw", 0.35))
    wd_escape_steps = int(runner.cfg.get("watchdog_escape_steps", 25))
    wd_enabled = bool(watchdog and runner.cfg.get("watchdog_enabled", True))
    # 规划器启动状态机（原地对正 + 速度渐增）期间，位移/转角天然偏小，曾在多个
    # 中弯薄点把"正常慢启动"误判为死锁，触发 25 拍直奔目标的逃逸、放弃参考路径而
    # 内切障碍（实测 #125/#66/#166 等 9 点共同根因）。此窗口内不武装看门狗。
    wd_startup_exempt = bool(runner.cfg.get("watchdog_startup_exempt", True))
    wd_startup_grace = int(runner.cfg.get("watchdog_startup_grace", 60))
    forward_only = bool(runner.cfg.get("high_level_forward_only", False))
    # 确定性安全屏蔽参数
    obs_xy = np.asarray(runner.geom["obstacles"], dtype=np.float64)[:, :2]
    ss_enabled = bool(safety_shield and runner.cfg.get("safety_shield_enabled", True))
    ss_horizon = int(runner.cfg.get("shield_horizon_steps", 20))
    ss_pred_trig = float(runner.cfg.get("shield_pred_trigger", 0.62))
    ss_near_trig = float(runner.cfg.get("shield_near_trigger", 0.70))
    ss_danger_d = float(runner.cfg.get("shield_danger_dist", 0.55))
    ss_yaw_max = float(runner.cfg.get("shield_yaw_max", 0.8))
    ss_slow_vx = float(runner.cfg.get("shield_slow_vx", 0.25))
    ss_vx_gain = float(runner.cfg.get("shield_vx_gain", 0.80))
    ss_yaw_gain = float(runner.cfg.get("shield_yaw_gain", 0.55))
    ss_events = 0
    ss_steps_used = 0
    ss_prev = False  # 上一高层步是否在屏蔽（用于统计连续接管次数）
    # 朝向辅助（heading assist）：开阔安全段用目标方位 P 控制器替换策略 vyaw，
    # 补偿 MuJoCo 转向欠跟踪（实测跟踪比 ~0.64），并衰减 vy 抑制"螃蟹走"。
    ha_enabled = bool(heading_assist and runner.cfg.get("heading_assist_enabled", False))
    ha_gate_clear = float(runner.cfg.get("heading_assist_gate_clearance", 0.85))
    ha_gate_full = float(runner.cfg.get("heading_assist_gate_full", 1.2))
    ha_ray_trig = float(runner.cfg.get("heading_assist_ray_trigger", 0.85))
    ha_ray_full = float(runner.cfg.get("heading_assist_ray_full", 1.2))
    ha_kp = float(runner.cfg.get("heading_assist_kp", 1.2))
    ha_track_gain = float(runner.cfg.get("heading_assist_yaw_track_gain", 0.64))
    ha_max_wz = float(runner.cfg.get("heading_assist_max_wz", 0.5))
    ha_vy_scale = float(runner.cfg.get("heading_assist_vy_scale", 0.3))
    ha_target = np.asarray(runner.geom["target_pos"][:2], dtype=np.float64)
    ha_events = 0
    ha_steps_used = 0
    ha_prev = False
    # 风格度量采样（每高层步）：机体朝向误差、实际位移方向误差、指令横移比
    style_body_err: List[float] = []
    style_vel_err: List[float] = []
    style_vy_ratio: List[float] = []
    clearance_hist: List[float] = []
    # 最近 W 个高层步的 (x, y, yaw)，用于判定"既没位移也没转身"的真死锁
    history = []
    wd_left = 0
    wd_events = 0
    wd_steps_used = 0

    path: List[List[float]] = []
    yaws: List[float] = []
    min_clearance = float("inf")
    reached_step: Optional[int] = None
    fell = False

    h_radius = float(runner.geom["h_radius"])
    target_radius = float(runner.geom["target_radius"])
    obstacle_radius = float(runner.geom["obstacle_radius"])

    pos0, _rot0, _, _ = runner._state()
    yaw0_actual = math.atan2(_rot0[1, 0], _rot0[0, 0])
    history.append((float(pos0[0]), float(pos0[1]), float(yaw)))

    # 规划器模式：以站稳后的实际位置为起点一次性生成平滑居中参考路径
    reference_path = None
    follower = None
    if use_planner and path_planner is not None:
        try:
            if getattr(path_planner.p, "start_escape", False):
                reference_path = path_planner.plan_with_start_escape(pos0[:2], yaw0_actual)
            else:
                reference_path = path_planner.plan(pos0[:2])
        except Exception as exc:  # 规划不可行（如 A* 无路径）：记为单条失败，不拖垮整批
            c0 = float(np.linalg.norm(obs_xy - pos0[:2], axis=1).min()) if len(obs_xy) else float("inf")
            err_result = {
                "spawn": [float(spawn_xy[0]), float(spawn_xy[1])],
                "init_yaw": float(yaw),
                "reached": False, "reached_step": None, "success": False, "fell": False,
                "min_clearance": c0,
                "final_dist": float(np.linalg.norm(np.asarray(runner.geom["target_pos"])[:2] - pos0[:2])),
                "physical_collision": bool(c0 < obstacle_radius),
                "watchdog_events": 0, "watchdog_steps": 0,
                "shield_events": 0, "shield_steps": 0,
                "heading_assist_events": 0, "heading_assist_steps": 0,
                "controller": "planner", "reference_path": None,
                "style": {}, "path": [], "plan_error": f"{type(exc).__name__}: {exc}",
            }
            if verbose:
                print(f"[FAIL] spawn=({spawn_xy[0]:+.1f},{spawn_xy[1]:+.1f}) yaw={yaw:+.2f} "
                      f"规划失败: {err_result['plan_error']}（起始中心余量 {c0:.3f}）")
            return err_result
        follower = PurePursuitController(reference_path, params=pursuit_params)
    if video_writer is not None and hasattr(video_writer, "set_reference"):
        video_writer.set_reference(reference_path)

    for step in range(max_steps):
        pos, rot, _, _ = runner._state()
        yaw_now = math.atan2(rot[1, 0], rot[0, 0])
        shield_override = False
        assist_active = False
        pos_pre = np.asarray(pos[:2], dtype=np.float64)
        yaw_pre = yaw_now
        cmd_pre = None
        if wd_left > 0:
            # 看门狗接管：强制前进脱困，避免策略自锁
            cmd = _watchdog_escape_cmd(pos, yaw_now, runner.geom["target_pos"])
            wd_left -= 1
            wd_steps_used += 1
            ss_prev = False
        else:
            if use_planner and follower is not None:
                # 规划器跟踪：pure pursuit 直接给物理速度指令（vy 恒 0）
                cmd, _pa, _ld = follower.update(pos[:2], yaw_now)
                cmd = cmd.astype(np.float32)
                if forward_only:
                    cmd[0] = max(float(cmd[0]), 0.0)
            else:
                obs = runner.high_level_obs()
                with torch.no_grad():
                    action = (
                        runner.high_policy(torch.from_numpy(obs).unsqueeze(0).to(runner.device))
                        .squeeze(0)
                        .cpu()
                        .numpy()
                    )
                action = np.clip(action, -1.0, 1.0)
                # 与训练侧 update_velocity_commands 的 forward_only 约束严格对齐
                if forward_only:
                    action[0] = max(float(action[0]), 0.0)
                cmd = (action * runner.cmd_limits).astype(np.float32)

            # 朝向辅助 v3（仅 RL 控制器 + 显式开启时生效）：几何"直达走廊"门控 + 连续混合。
            # 关键事实：指向目标中心的方位射线可能正好穿过障碍（如 (5,-5)→原点
            # 穿过 (2,-2)），纯方位控制会抹掉策略的绕行。因此先求每个障碍中心到
            # "当前位置→目标"线段的最短距离 ray_d：只有直达走廊足够宽时才辅助，
            # 射线被障碍挡住（绕障段）权重为 0，完全保留策略避障转向。
            assist_active = False
            if ha_enabled:
                p_xy = pos[:2].astype(np.float64)
                to_goal = ha_target - p_xy
                d_goal = float(np.linalg.norm(to_goal))
                d_now = float(np.min(np.linalg.norm(obs_xy - p_xy, axis=1)))
                bear = math.atan2(float(to_goal[1]), float(to_goal[0]))
                ang_err = _wrap_pi(bear - yaw_now)
                wz_des = float(np.clip(ha_kp * ang_err, -ha_max_wz, ha_max_wz))
                wy_assist = float(np.clip(wz_des / max(ha_track_gain, 1e-3),
                                          -float(runner.cmd_limits[2]),
                                          float(runner.cmd_limits[2])))
                # 障碍中心到直达线段的最短距离（投影夹到 [0,L]）
                ray_d = float("inf")
                if d_goal > 1e-6:
                    u = to_goal / d_goal
                    for oc in obs_xy:
                        t = float(np.clip(np.dot(oc - p_xy, u), 0.0, d_goal))
                        closest = p_xy + u * t
                        ray_d = min(ray_d, float(np.linalg.norm(oc - closest)))
                w_ray = float(np.clip(
                    (ray_d - ha_ray_trig) / max(ha_ray_full - ha_ray_trig, 1e-3), 0.0, 1.0))
                w_now = float(np.clip(
                    (d_now - ha_gate_clear) / max(ha_gate_full - ha_gate_clear, 1e-3), 0.0, 1.0))
                w = min(w_ray, w_now)
                if d_goal <= target_radius:
                    w = 0.0
                if w > 0.0:
                    cmd[2] = (1.0 - w) * float(cmd[2]) + w * wy_assist
                    # vy 也按权重从策略值过渡到压缩值，抑制螃蟹走
                    cmd[1] = float(cmd[1]) * (1.0 - w * (1.0 - ha_vy_scale))
                    assist_active = w > 0.5
                    ha_steps_used += 1
                    if not ha_prev:
                        ha_events += 1
                    ha_prev = True
                else:
                    ha_prev = False
            else:
                ha_prev = False

            # 确定性安全屏蔽（无状态逐拍过滤）：仅当策略指令预测有风险时才干预，
            # 下一拍策略预测恢复安全即归还控制权，避免长锁存把机器人困在障碍区。
            if ss_enabled:
                xy_now = pos[:2]
                d_now = float(np.min(np.linalg.norm(obs_xy - xy_now, axis=1)))
                pred_pol = _predict_min_clearance(
                    xy_now, yaw_now, cmd, obs_xy, horizon=ss_horizon,
                    vx_gain=ss_vx_gain, yaw_gain=ss_yaw_gain,
                )
                threat = pred_pol < ss_pred_trig or d_now < ss_near_trig
                if threat:
                    sel, _pred_sel = _select_shield_cmd(
                        cmd, xy_now, yaw_now, obs_xy, runner.geom["target_pos"][:2],
                        horizon=ss_horizon,
                        vx_gain=ss_vx_gain, yaw_gain=ss_yaw_gain,
                        safe_target=ss_pred_trig, yaw_lim=ss_yaw_max,
                        slow_vx=ss_slow_vx, danger=d_now < ss_danger_d,
                    )
                    cmd = sel
                    if forward_only:
                        cmd[0] = max(float(cmd[0]), 0.0)
                    ss_steps_used += 1
                    shield_override = True
                    if not ss_prev:
                        ss_events += 1
                    ss_prev = True
                else:
                    ss_prev = False

        cmd_pre = np.asarray(cmd, dtype=np.float64)
        for _ in range(runner.high_repeat):
            prev_action = runner._low_level_step(cmd, prev_action)

        pos, rot, _, _ = runner._state()
        yaw_now = math.atan2(rot[1, 0], rot[0, 0])
        path.append([float(pos[0]), float(pos[1])])
        yaws.append(float(yaw_now))
        clearance = runner.clearance()
        min_clearance = min(min_clearance, clearance)
        clearance_hist.append(float(clearance))

        # ---- 风格度量（目标圈外采样，避免圆心附近方位角奇快变化污染统计）----
        pos_post = np.asarray(pos[:2], dtype=np.float64)
        to_goal_post = ha_target - pos_post
        d_goal_post = float(np.linalg.norm(to_goal_post))
        if d_goal_post > target_radius + 0.2:
            bear_post = math.atan2(float(to_goal_post[1]), float(to_goal_post[0]))
            style_body_err.append(abs(_wrap_pi(yaw_now - bear_post)))
            disp = pos_post - pos_pre
            seg_len = float(np.linalg.norm(disp))
            if seg_len > 1e-4:
                bear_pre = math.atan2(float(ha_target[1] - pos_pre[1]),
                                      float(ha_target[0] - pos_pre[0]))
                style_vel_err.append(
                    abs(_wrap_pi(math.atan2(float(disp[1]), float(disp[0])) - bear_pre))
                )
            if cmd_pre is not None:
                style_vy_ratio.append(
                    abs(float(cmd_pre[1])) / max(abs(float(cmd_pre[0])), 1e-3)
                )

        if video_writer is not None and step % video_stride == 0:
            video_writer(runner, pos, yaw_now, step)

        if runner.planarity() < 0.35 or pos[2] < 0.15:
            fell = True
            break
        if abs(pos[0]) > runner.geom["arena_length"] * 0.5 or abs(pos[1]) > runner.geom["arena_width"] * 0.5:
            break
        if runner.distance_to_target() <= target_radius:
            reached_step = step + 1
            break

        # 看门狗判定：滑动窗口内位移极小且朝向几乎没变 → 判定自锁
        history.append((float(pos[0]), float(pos[1]), float(yaw_now)))
        if len(history) > wd_window + 1:
            history.pop(0)
        # 规划器启动状态机（未完成对正或仍在速度渐增 ramp 内）视为"有意慢/停"，
        # 重置死锁窗口；超过 grace 拍仍未结束（疑似真卡死）则照常武装看门狗。
        planner_startup = False
        if wd_startup_exempt and use_planner and follower is not None \
                and step < wd_startup_grace:
            planner_startup = (
                not follower.phase_aligned
                or follower.steps_since_align < int(follower.pp.startup_ramp_steps))
        if shield_override or planner_startup:
            # 屏蔽器正在主动限速/转向，其慢移动不是策略自锁；重置窗口，
            # 避免看门狗用"朝目标直冲"的脱困指令覆盖安全规避（实测会撞向障碍）
            history[:] = [(float(pos[0]), float(pos[1]), float(yaw_now))]
        elif wd_enabled and wd_left == 0 and len(history) >= wd_window + 1:
            x0, y0, yaw0_h = history[0]
            moved = math.hypot(float(pos[0]) - x0, float(pos[1]) - y0)
            turned = abs(_wrap_pi(yaw_now - yaw0_h))
            if moved < wd_stuck_dist and turned < wd_stuck_yaw:
                wd_left = wd_escape_steps
                wd_events += 1

    reached = reached_step is not None
    success = bool(reached and min_clearance > h_radius)

    def _stat(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"median": None, "mean": None, "p90": None}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "median": float(np.median(a)),
            "mean": float(np.mean(a)),
            "p90": float(np.percentile(a, 90)),
        }

    # 贴边连续窗口（clearance < 0.65 m 的连续高层步）
    burst_max = 0
    burst_count = 0
    _run = 0
    for c in clearance_hist:
        if c < 0.65:
            _run += 1
        else:
            if _run > 0:
                burst_count += 1
                burst_max = max(burst_max, _run)
            _run = 0
    if _run > 0:
        burst_count += 1
        burst_max = max(burst_max, _run)
    path_len = sum(
        math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        for i in range(len(path) - 1)
    ) if len(path) >= 2 else 0.0
    straight0 = math.hypot(float(spawn_xy[0]), float(spawn_xy[1]))

    style = {
        # 角度单位：弧度；vy_ratio 为 |vy|/|vx| 指令比
        "body_heading_err": _stat(style_body_err),
        "velocity_dir_err": _stat(style_vel_err),
        "vy_vx_cmd_ratio": _stat(style_vy_ratio),
        "tight_burst_count": int(burst_count),
        "tight_burst_max_steps": int(burst_max),
        "tight_fraction": float(sum(1 for c in clearance_hist if c < 0.65)
                                / max(len(clearance_hist), 1)),
        "path_length_ratio": float(path_len / straight0) if straight0 > 0.5 else None,
    }

    result = {
        "spawn": [float(spawn_xy[0]), float(spawn_xy[1])],
        "init_yaw": float(yaw),
        "reached": reached,
        "reached_step": reached_step,
        "success": success,
        "fell": fell,
        "min_clearance": float(min_clearance),
        "final_dist": float(runner.distance_to_target()),
        "physical_collision": bool(min_clearance < obstacle_radius),
        "watchdog_events": int(wd_events),
        "watchdog_steps": int(wd_steps_used),
        "shield_events": int(ss_events),
        "shield_steps": int(ss_steps_used),
        "heading_assist_events": int(ha_events),
        "heading_assist_steps": int(ha_steps_used),
        "controller": "planner" if use_planner else "rl",
        "reference_path": (reference_path.tolist() if reference_path is not None else None),
        "style": style,
        "path": path,
    }
    if verbose:
        flag = "OK " if success else "FAIL"
        wd_tag = f" 看门狗触发x{wd_events}({wd_steps_used}步)" if wd_events else ""
        ss_tag = f" 屏蔽接管x{ss_events}({ss_steps_used}步)" if ss_events else ""
        print(
            f"[{flag}] spawn=({spawn_xy[0]:+.1f},{spawn_xy[1]:+.1f}) yaw={yaw:+.2f}  "
            f"到达={reached} 步数={reached_step} 最小间距={min_clearance:.3f} m "
            f"终点距离={result['final_dist']:.3f} m 摔倒={fell}{wd_tag}{ss_tag}"
        )
    return result


def make_video_writer(path: str, geom: Dict[str, object], width: int = 960, height: int = 720,
                      map_size: int = 720):
    """离屏 3D 渲染 + 右侧俯视地图小窗，写出 mp4（需要 MUJOCO_GL=egl 或 osmesa）。"""
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    writer = imageio.get_writer(path, fps=10, macro_block_size=None)
    holder = {"trail": [], "label": "", "ref": None}

    # 画面上叠加条数/出生点/结果文字，优先用 matplotlib 自带的 DejaVu 字体
    label_font = None
    for font_path in (
        os.path.join(os.path.dirname(mujoco.__file__), "..", "matplotlib", "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            label_font = ImageFont.truetype(font_path, 24)
            break
        except Exception:  # 字体缺失时退回 PIL 位图字体
            continue
    if label_font is None:
        label_font = ImageFont.load_default()

    arena = float(geom["arena_length"])
    scale = map_size / arena
    cx = cy = map_size / 2.0

    def _to_px(x, y):
        return cx + x * scale, cy - y * scale

    def _draw_map(pos, yaw):
        img = Image.new("RGB", (map_size, map_size), (24, 30, 38))
        draw = ImageDraw.Draw(img, "RGBA")
        # 场地方框
        x0, y0 = _to_px(-arena / 2, arena / 2)
        x1, y1 = _to_px(arena / 2, -arena / 2)
        draw.rectangle([x0, y0, x1, y1], outline=(120, 140, 160, 255), width=2)
        # 障碍 h 圈 + 本体 + 目标
        hr = float(geom["h_radius"]) * scale
        rr = float(geom["obstacle_radius"]) * scale
        for ox, oy, _ in geom["obstacles"]:
            px, py = _to_px(ox, oy)
            draw.ellipse([px - hr, py - hr, px + hr, py + hr], fill=(255, 160, 60, 40),
                         outline=(255, 160, 60, 120))
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(200, 45, 45, 255))
        tx, ty = _to_px(geom["target_pos"][0], geom["target_pos"][1])
        tr = float(geom["target_radius"]) * scale
        draw.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=(40, 200, 90, 120),
                     outline=(40, 220, 100, 255))
        # 规划器参考路径（红色理想中线），先画在实际轨迹下层
        if holder.get("ref") is not None and len(holder["ref"]) > 1:
            rpts = [_to_px(float(p[0]), float(p[1])) for p in holder["ref"]]
            draw.line(rpts, fill=(255, 70, 70, 255), width=2)
        # 实际轨迹（蓝色）
        if len(holder["trail"]) > 1:
            pts = [_to_px(p[0], p[1]) for p in holder["trail"]]
            draw.line(pts, fill=(90, 190, 255, 255), width=3)
        # 机器人（位置 + 朝向）
        rx, ry = _to_px(pos[0], pos[1])
        draw.ellipse([rx - 7, ry - 7, rx + 7, ry + 7], fill=(255, 255, 255, 255))
        hx, hy = _to_px(pos[0] + 0.5 * math.cos(yaw), pos[1] + 0.5 * math.sin(yaw))
        draw.line([rx, ry, hx, hy], fill=(255, 255, 255, 255), width=3)
        # 左上角文字：第几条轨迹 / 出生点 / 结果
        if holder["label"]:
            draw.rectangle([0, 0, map_size, 40], fill=(16, 20, 26, 230))
            draw.text((10, 8), holder["label"], fill=(235, 240, 245, 255), font=label_font)
        return np.asarray(img)

    def _init(runner: Sim2SimRunner):
        if "renderer" not in holder:
            holder["renderer"] = mujoco.Renderer(runner.model, height=height, width=width)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.distance = 4.5
            cam.elevation = -42.0
            cam.azimuth = -90.0
            holder["cam"] = cam

    def _grab(runner: Sim2SimRunner, pos, yaw, step):
        _init(runner)
        if step == 0:
            holder["trail"] = []
        holder["trail"].append([float(pos[0]), float(pos[1])])
        cam = holder["cam"]
        cam.lookat[:] = [pos[0], pos[1], 0.35]
        # 相机跟着机器人转，但只跟随一部分，避免画面晃得太厉害
        cam.azimuth = -90.0 - math.degrees(yaw) * 0.35
        holder["renderer"].update_scene(runner.data, cam)
        frame = holder["renderer"].render()
        holder["last"] = (frame, pos, yaw)
        panel = _draw_map(pos, yaw)
        writer.append_data(np.concatenate([frame, panel], axis=1))

    def _set_label(text: str):
        holder["label"] = text

    def _set_reference(ref):
        holder["ref"] = ref

    def _pause(frames: int = 8):
        """重复最后一帧，停留一下方便看清结果。"""
        if "last" not in holder:
            return
        frame, pos, yaw = holder["last"]
        panel = _draw_map(pos, yaw)
        for _ in range(frames):
            writer.append_data(np.concatenate([frame, panel], axis=1))

    def _close():
        writer.close()
        holder["renderer"].close()

    _grab.close = _close
    _grab.set_label = _set_label
    _grab.set_reference = _set_reference
    _grab.pause = _pause
    return _grab


def parse_spawns(text: Optional[str]) -> List[Sequence[float]]:
    if not text:
        return FIXED_SPAWN_POINTS
    spawns = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        xy = [float(v) for v in chunk.split(",")]
        spawns.append((xy[0], xy[1]))
    return spawns


def sample_random_spawns(count: int, geom: Dict[str, object], spawn_range: float,
                         rng: random.Random) -> List[Sequence[float]]:
    """在场地内随机采样出生点，避开障碍 h 圈与目标圈（与 test_reach_avoid.py 同规则）。"""
    obstacles = [(float(p[0]), float(p[1])) for p in geom["obstacles"]]
    h_radius = float(geom["h_radius"])
    target_xy = (float(geom["target_pos"][0]), float(geom["target_pos"][1]))
    target_radius = float(geom["target_radius"])
    spawns: List[Sequence[float]] = []
    while len(spawns) < count:
        x = rng.uniform(-spawn_range, spawn_range)
        y = rng.uniform(-spawn_range, spawn_range)
        if any(math.hypot(x - ox, y - oy) <= h_radius + 0.2 for ox, oy in obstacles):
            continue
        if math.hypot(x - target_xy[0], y - target_xy[1]) <= target_radius + 0.3:
            continue
        spawns.append((x, y))
    return spawns


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo sim2sim 复验（高层 reach-avoid + 底层 locomotion）")
    parser.add_argument("config_file", type=str, help="configs/ 下的 yaml 文件名")
    parser.add_argument("--spawns", type=str, default=None, help='出生点列表，形如 "-5,5;-5,0;5,-5;5,5"')
    parser.add_argument("--num-trajs", type=int, default=None, help="按 4 个固定出生点循环采集的轨迹条数")
    parser.add_argument("--random-spawn", action="store_true", help="在场地内随机采样出生点（默认 4 个固定点）")
    parser.add_argument("--spawn-range", type=float, default=5.0, help="随机出生点的采样范围（|x|,|y| 上限，米）")
    parser.add_argument("--seed", type=int, default=0, help="初始朝向随机种子")
    parser.add_argument("--fixed-yaw", type=float, default=None, help="固定初始朝向（弧度），默认随机")
    parser.add_argument("--max-steps", type=int, default=500, help="每条轨迹最大高层步数（0.1 s/步）")
    parser.add_argument("--layout", type=str, default="original",
                        choices=["original", "mirror_x", "mirror_y", "rotate90"],
                        help="场地布局整体变换（复验泛化用）")
    parser.add_argument("--layout-file", type=str, default=None,
                        help="外部布局 JSON 注入障碍坐标（多布局泛化验证）；"
                             "格式 {'obstacles':[[x,y],...], 'obstacle_radius'?:r}，给定后覆盖 --layout")
    parser.add_argument("--obs-noise-sigma", type=float, default=0.0,
                        help="仅给规划器的障碍坐标加高斯噪声标准差(m)，模拟感知/地图误差；"
                             "MuJoCo 物理实体与安全余量仍用真值。0=关闭。固定噪声图（每进程一次抽样）")
    parser.add_argument("--obs-noise-seed", type=int, default=0,
                        help="障碍观测噪声随机种子（不同种子=不同误差实现）")
    parser.add_argument("--output", type=str, default=None, help="轨迹与指标 JSON 输出路径")
    parser.add_argument("--video", type=str, default=None, help="mp4 视频输出路径（逐条录制全部轨迹）")
    parser.add_argument("--video-stride", type=int, default=1, help="每隔多少个高层步抓一帧")
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 交互窗口（需要显示环境）")
    parser.add_argument("--device", type=str, default="cpu", help="策略推理设备")
    parser.add_argument("--allow-reverse", action="store_true",
                        help="关闭前进约束（默认按 yaml high_level_forward_only 执行；用于评测旧的倒车策略）")
    parser.add_argument("--no-watchdog", action="store_true", help="关闭死锁看门狗（默认开启）")
    parser.add_argument("--no-safety-shield", action="store_true", help="关闭确定性安全屏蔽")
    parser.add_argument("--safety-shield", action="store_true", help="强制开启确定性安全屏蔽（覆盖 yaml）")
    parser.add_argument("--heading-assist", action="store_true",
                        help="开启开阔段目标方位朝向辅助（覆盖 yaml heading_assist_enabled）")
    parser.add_argument("--planner", action="store_true",
                        help="用确定性平滑居中规划器+pure pursuit 替代高层 RL 策略")
    args = parser.parse_args()

    # MUJOCO_GL 必须在 import mujoco 之前设置，否则离屏渲染拿不到 GL 上下文
    if args.video and not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")

    global mujoco
    import mujoco  # noqa: F401  (Sim2SimRunner / 相机等都依赖该模块)

    config_path = args.config_file
    if not os.path.isabs(config_path):
        candidate = os.path.join(_DEPLOY_DIR, "configs", config_path)
        config_path = candidate if os.path.exists(candidate) else config_path

    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    for key in ("low_policy_path", "high_policy_path", "xml_path", "env_cfg_path"):
        cfg[key] = cfg[key].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
    cfg["_low_policy_path"] = cfg["low_policy_path"]
    cfg["_high_policy_path"] = cfg["high_policy_path"]
    cfg["_xml_path"] = cfg["xml_path"]
    if args.allow_reverse:
        cfg["high_level_forward_only"] = False
        print("[INFO] --allow-reverse：已关闭前进约束")
    if args.no_safety_shield:
        cfg["safety_shield_enabled"] = False
    if args.safety_shield:
        cfg["safety_shield_enabled"] = True
        print("[INFO] --safety-shield：强制开启安全屏蔽")
    if args.heading_assist:
        cfg["heading_assist_enabled"] = True
        print("[INFO] --heading-assist：开启开阔段朝向辅助")

    geom = load_geometry(cfg["env_cfg_path"])
    apply_layout(geom, args.layout)
    if args.layout_file:
        apply_layout_file(geom, args.layout_file)

    planner = None
    pursuit_params = None
    # P4 感知/地图误差：仅污染规划器所见障碍，物理与安全度量继续用 geom 真值。
    true_obs_xy = np.asarray(geom["obstacles"], dtype=np.float64)[:, :2]
    perceived_obs_xy = true_obs_xy
    if args.obs_noise_sigma and args.obs_noise_sigma > 0.0:
        noise_rng = np.random.default_rng(args.obs_noise_seed)
        perceived_obs_xy = true_obs_xy + noise_rng.normal(
            0.0, float(args.obs_noise_sigma), size=true_obs_xy.shape)
        print(f"[INFO] 规划器障碍观测加噪 sigma={args.obs_noise_sigma:.3f}m "
              f"seed={args.obs_noise_seed}（物理/度量仍为真值，最大中心偏移 "
              f"{np.linalg.norm(perceived_obs_xy - true_obs_xy, axis=1).max():.3f}m）")
    if args.planner:
        # yaml 中 planner_<field> / pursuit_<field> 键可覆盖默认参数（只覆盖显式给出的）
        p_defaults = PlannerParams()
        p_kw = {k: cfg[f"planner_{k}"] for k in p_defaults.__dataclass_fields__
                if f"planner_{k}" in cfg}
        pp_defaults = PursuitParams()
        pp_kw = {k: cfg[f"pursuit_{k}"] for k in pp_defaults.__dataclass_fields__
                 if f"pursuit_{k}" in cfg}
        planner = CenteredPathPlanner(
            perceived_obs_xy,
            np.asarray(geom["target_pos"])[:2],
            PlannerParams(**p_kw) if p_kw else p_defaults,
        )
        pursuit_params = PursuitParams(**pp_kw) if pp_kw else pp_defaults
        print(f"[INFO] --planner：确定性平滑居中规划器 + pure pursuit 模式（不使用高层 RL）"
              f"；覆盖参数 planner={sorted(p_kw)} pursuit={sorted(pp_kw)}")

    print("=" * 78)
    print("MuJoCo sim2sim 复验：高层 reach-avoid + 底层 locomotion")
    print(f"  底层策略: {cfg['_low_policy_path']}")
    print(f"  高层策略: {cfg['_high_policy_path']}")
    print(f"  布局: {args.layout}  障碍数: {len(geom['obstacles'])}  "
          f"障碍半径: {geom['obstacle_radius']:.2f} m  h 半径: {geom['h_radius']:.2f} m  "
          f"目标半径: {geom['target_radius']:.2f} m")
    print("=" * 78)

    runner = Sim2SimRunner(cfg, geom, device=args.device)
    print(f"[INFO] 底层策略输入维度 {runner.low_dims}，高层策略输入维度 {runner.high_dims}")

    rng = random.Random(args.seed)
    if args.random_spawn:
        count = args.num_trajs or len(FIXED_SPAWN_POINTS)
        spawns = sample_random_spawns(count, geom, args.spawn_range, rng)
    elif args.num_trajs:
        spawns = [FIXED_SPAWN_POINTS[i % len(FIXED_SPAWN_POINTS)] for i in range(args.num_trajs)]
    else:
        spawns = parse_spawns(args.spawns)

    yaws = [
        args.fixed_yaw if args.fixed_yaw is not None else rng.uniform(-math.pi, math.pi)
        for _ in spawns
    ]

    video_grab = make_video_writer(args.video, geom) if args.video else None

    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(runner.model, runner.data)

    results = []
    try:
        for i, (spawn, yaw) in enumerate(zip(spawns, yaws)):
            if video_grab is not None:
                video_grab.set_label(
                    f"#{i + 1}/{len(spawns)} ({spawn[0]:+.1f},{spawn[1]:+.1f}) yaw={yaw:+.2f}"
                )
            result = run_episode(runner, spawn, yaw, args.max_steps, video_writer=video_grab,
                                 video_stride=args.video_stride, watchdog=not args.no_watchdog,
                                 safety_shield=not args.no_safety_shield,
                                 heading_assist=bool(cfg.get("heading_assist_enabled", False)),
                                 use_planner=args.planner, path_planner=planner,
                                 pursuit_params=pursuit_params)
            results.append(result)
            if video_grab is not None:
                tag = "OK  " if result["success"] else "FAIL"
                video_grab.set_label(
                    f"#{i + 1}/{len(spawns)} ({spawn[0]:+.1f},{spawn[1]:+.1f}) {tag} "
                    f"min={result['min_clearance']:.2f} st={result['reached_step']}"
                )
                video_grab.pause(8)
            if viewer is not None:
                viewer.sync()
    finally:
        if video_grab is not None:
            video_grab.close()
        if viewer is not None:
            viewer.close()

    n = len(results)
    n_success = sum(r["success"] for r in results)
    n_reached = sum(r["reached"] for r in results)
    n_fell = sum(r["fell"] for r in results)
    n_wd = sum(r.get("watchdog_events", 0) for r in results)
    wd_steps = sum(r.get("watchdog_steps", 0) for r in results)
    n_ss = sum(r.get("shield_events", 0) for r in results)
    ss_steps = sum(r.get("shield_steps", 0) for r in results)
    n_ha = sum(r.get("heading_assist_events", 0) for r in results)
    ha_steps = sum(r.get("heading_assist_steps", 0) for r in results)
    clearances = [r["min_clearance"] for r in results]
    steps = [r["reached_step"] for r in results if r["reached_step"]]

    def _pool_style(key: str, sub: str) -> List[float]:
        out = []
        for r in results:
            v = r.get("style", {}).get(key, {}).get(sub)
            if v is not None:
                out.append(float(v))
        return out

    body_med = _pool_style("body_heading_err", "median")
    vel_med = _pool_style("velocity_dir_err", "median")
    vy_med = _pool_style("vy_vx_cmd_ratio", "median")
    burst_max = max((r.get("style", {}).get("tight_burst_max_steps", 0) for r in results), default=0)
    tight_frac = float(np.mean([r.get("style", {}).get("tight_fraction", 0.0) for r in results]))

    print("-" * 78)
    print(f"轨迹数            : {n}")
    print(f"到达目标          : {n_reached}/{n}  ({100.0 * n_reached / n:.1f}%)")
    print(f"成功率(到达且安全): {n_success}/{n}  ({100.0 * n_success / n:.1f}%)")
    print(f"摔倒              : {n_fell}/{n}")
    print(f"看门狗            : 触发 {n_wd} 次，接管 {wd_steps} 个高层步")
    print(f"安全屏蔽          : 触发 {n_ss} 次，接管 {ss_steps} 个高层步")
    print(f"朝向辅助          : 触发 {n_ha} 段，接管 {ha_steps} 个高层步")
    if body_med:
        print(f"风格(各轨迹中位数): 机体朝向误差 {180.0/math.pi*float(np.median(body_med)):.1f}°  "
              f"位移方向误差 {180.0/math.pi*float(np.median(vel_med)):.1f}°  "
              f"|vy|/|vx| {float(np.median(vy_med)):.2f}")
        print(f"贴边(<0.65m)      : 平均路径占比 {100.0*tight_frac:.1f}%  最长连续窗口 {burst_max} 步")
    print(f"最小避障间距      : {min(clearances):.3f} m (h 半径 {geom['h_radius']:.2f} m，"
          f"物理半径 {geom['obstacle_radius']:.2f} m)")
    print(f"平均最近间距      : {float(np.mean(clearances)):.3f} m")
    if steps:
        print(f"到达步数          : 平均 {float(np.mean(steps)):.1f} 步 "
              f"(≈{float(np.mean(steps)) * 0.1:.1f} s)")
    print("-" * 78)

    if args.output:
        payload = {
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "geometry": {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                         for k, v in geom.items()},
            "layout": args.layout,
            "layout_file": args.layout_file,
            "obs_noise_sigma": float(args.obs_noise_sigma),
            "obs_noise_seed": int(args.obs_noise_seed),
            "perceived_obstacles": [[float(x), float(y)] for x, y in perceived_obs_xy],
            "seed": args.seed,
            "random_spawn": bool(args.random_spawn),
            "summary": {
                "num_trajs": n,
                "reached": n_reached,
                "success": n_success,
                "fell": n_fell,
                "watchdog_events": n_wd,
                "watchdog_steps": wd_steps,
                "shield_events": n_ss,
                "shield_steps": ss_steps,
                "heading_assist_events": n_ha,
                "heading_assist_steps": ha_steps,
                "style_body_err_med_deg": float(np.median(body_med) * 180.0 / math.pi) if body_med else None,
                "style_vel_err_med_deg": float(np.median(vel_med) * 180.0 / math.pi) if vel_med else None,
                "style_vy_ratio_med": float(np.median(vy_med)) if vy_med else None,
                "tight_fraction_mean": tight_frac,
                "tight_burst_max_steps": burst_max,
                "success_rate": n_success / n,
                "min_clearance": float(min(clearances)),
                "mean_clearance": float(np.mean(clearances)),
            },
            "episodes": results,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[INFO] 结果已写入 {args.output}")


def apply_layout(geom: Dict[str, object], layout: str) -> None:
    """与 test_reach_avoid.py 的布局变换保持一致。"""
    if layout == "original":
        return

    def transform(x: float, y: float):
        if layout == "mirror_x":
            return -x, y
        if layout == "mirror_y":
            return x, -y
        if layout == "rotate90":
            return -y, x
        return x, y

    geom["obstacles"] = [[*transform(p[0], p[1]), p[2]] for p in geom["obstacles"]]
    tx, ty = transform(geom["target_pos"][0], geom["target_pos"][1])
    geom["target_pos"] = [tx, ty, geom["target_pos"][2]]
    print(f"[INFO] 布局变换: {layout}")


def apply_layout_file(geom: Dict[str, object], path: str) -> None:
    """从外部 JSON 注入随机障碍布局（多布局泛化验证，opt-in）。

    JSON: {"obstacles": [[x,y], ...], "obstacle_radius"?: float}。
    只覆盖 x/y（z 沿用原配置），可选覆盖半径并重算 h_radius；目标点不动。
    geom 同时用于 MuJoCo XML 与规划器，因此两者天然一致。
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    new_xy = data["obstacles"]
    z0 = float(geom["obstacles"][0][2]) if geom.get("obstacles") else 0.0
    geom["obstacles"] = [
        [float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else z0] for p in new_xy
    ]
    if "obstacle_radius" in data:
        geom["obstacle_radius"] = float(data["obstacle_radius"])
        geom["h_radius"] = geom["obstacle_radius"] * float(geom.get("h_radius_scale", 1.0))
    print(f"[INFO] 注入外部布局: {path}（障碍 {len(geom['obstacles'])} 个，"
          f"半径 {geom['obstacle_radius']:.2f}）")


if __name__ == "__main__":
    main()
