#!/usr/bin/env python3
"""
Eval script: load a trained high-level reach-avoid policy, roll out several random
trajectories, and dump the XY paths to a JSON file that can be visualized later.
"""

import argparse
import json
import math
import os
import random
import sys
import types
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import isaacgym
from isaacgym import gymtorch
import torch
from legged_gym.envs.go2.go2_config import GO2HighLevelCfg, GO2HighLevelCfgPPO
from legged_gym.scripts.train_reach_avoid import HierarchicalVecEnv, create_env
from legged_gym.utils import get_args
from legged_gym.utils.helpers import update_cfg_from_args
from rsl_rl.modules import ActorCritic

FIXED_SPAWN_POINTS = [(-5, 5), (-5.0, -5.0), (5.0, -5.0), (5.0, 5.0)]


def parse_eval_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reach-avoid policy rollouts and store the resulting trajectories."
    )
    parser.add_argument(
        "--checkpoint-path",
        required=True,
        help="Path to the trained high-level checkpoint (.pt).",
    )
    parser.add_argument(
        "--num-trajs",
        type=int,
        default=10,
        help="How many trajectories to record.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="Max high-level steps per trajectory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reach_avoid_rollouts.json",
        help="JSON file used to store the XY paths.",
    )
    parser.add_argument(
        "--low-level-model",
        type=str,
        default=None,
        help="Optional override for the pretrained low-level locomotion policy.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Parallel envs for rollouts (each env produces one trajectory).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Open Isaac Gym viewer during rollouts.",
    )
    parser.add_argument(
        "--max-reset-attempts",
        type=int,
        default=20,
        help="Safety cap on how many environment resets we attempt.",
    )
    parser.add_argument(
        "--random-spawn",
        action="store_true",
        help="在场地内随机采样出生点（默认复用 4 个固定点）。",
    )
    parser.add_argument(
        "--spawn-range",
        type=float,
        default=5.0,
        help="随机出生点的采样范围（|x|,|y| 上限，米）。",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="original",
        choices=["original", "mirror_x", "mirror_y", "rotate90", "holdout"],
        help="场地布局变换；holdout 表示从训练同分布中重新采样未见过的新布局。",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="录制 mp4 视频的输出路径（仅录制第一个环境，建议配合 --num-envs 1）。",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=10,
        help="视频帧率；每个高层步对应 0.1 s 仿真时间，10 fps 即实时回放。",
    )
    parser.add_argument(
        "--video-stride",
        type=int,
        default=1,
        help="每隔多少个高层步抓一帧。",
    )
    parser.add_argument(
        "--enable-displacement-dr",
        action="store_true",
        help="评测时也开启位移观测域随机化（默认关闭，用真实位移以与历史评测可比）。",
    )
    parser.add_argument(
        "--enable-yaw-dr",
        action="store_true",
        help="评测时也开启 vyaw 指令域随机化（默认关闭）。",
    )
    eval_args, remaining = parser.parse_known_args()
    # Let Isaac Gym / legged_gym parse their usual CLI flags using the remaining argv.
    sys.argv = [sys.argv[0]] + remaining
    if eval_args.num_envs != 1:
        print("[INFO] For sequential trajectory collection we force num_envs=1.")
    eval_args.num_envs = 1
    return eval_args


def _resolve_low_level_model_path(
    eval_args: argparse.Namespace,
    train_cfg: GO2HighLevelCfgPPO,
    checkpoint: dict,
) -> str:
    candidates = []
    if eval_args.low_level_model:
        candidates.append(("argument --low-level-model", eval_args.low_level_model))
    ckpt_path = checkpoint.get("low_level_model_path") if isinstance(checkpoint, dict) else None
    if ckpt_path:
        candidates.append(("checkpoint metadata", ckpt_path))
    cfg_path = getattr(train_cfg.runner, "low_level_model_path", None)
    if cfg_path:
        candidates.append(("config default", cfg_path))

    checked_sources = []
    for source, path in candidates:
        expanded = os.path.expanduser(str(path))
        checked_sources.append(f"{source}: {expanded}")
        if os.path.isfile(expanded):
            print(f"Using low-level policy from {source}: {expanded}")
            return expanded
        else:
            print(f"[WARN] Low-level checkpoint not found at {expanded} ({source}).")

    detail = "\n  ".join(checked_sources) if checked_sources else "  (no candidates available)"
    raise FileNotFoundError(
        "Unable to locate a valid low-level policy checkpoint. Checked:\n"
        f"{detail}\n"
        "Please pass --low-level-model with an existing file, or update the config/checkpoint metadata."
    )


def _set_spawn_position(env: HierarchicalVecEnv, spawn_xy: Sequence[float]):
    base_env = env.env.base_env
    high_level_env = env.env.high_level_env
    device = base_env.device
    spawn_tensor = torch.tensor(spawn_xy, device=device, dtype=torch.float)

    base_env.root_states[0, 0] = spawn_tensor[0]
    base_env.root_states[0, 1] = spawn_tensor[1]
    env_id = torch.tensor([0], device=device, dtype=torch.int32)
    base_env.gym.set_actor_root_state_tensor_indexed(
        base_env.sim,
        gymtorch.unwrap_tensor(base_env.root_states),
        gymtorch.unwrap_tensor(env_id),
        len(env_id),
    )
    base_env.gym.refresh_actor_root_state_tensor(base_env.sim)
    base_env.compute_observations()
    high_level_env.reset_motion_history()
    high_level_env._compute_high_level_observations()
    obs = high_level_env.get_observations()
    avoid_metric, reach_metric = high_level_env._get_current_metrics()
    g_vals, h_vals = high_level_env.compute_g_h_values(avoid_metric, reach_metric)
    return obs, g_vals, h_vals


def _clone_rewards_ext(ext) -> types.SimpleNamespace:
    """浅拷贝一份几何配置，避免直接改到类属性。"""
    return types.SimpleNamespace(
        **{
            name: getattr(ext, name)
            for name in dir(ext)
            if not name.startswith("_") and not callable(getattr(ext, name))
        }
    )


def apply_layout_transform(env_cfg: GO2HighLevelCfg, layout: str) -> None:
    """把障碍与目标位置整体做刚体变换，得到训练时未见过的场地布局。"""
    if layout in ("original", "holdout"):
        return

    def transform(x: float, y: float):
        if layout == "mirror_x":
            return -x, y
        if layout == "mirror_y":
            return x, -y
        if layout == "rotate90":
            return -y, x
        return x, y

    base_ext = env_cfg.rewards_ext
    ext = _clone_rewards_ext(base_ext)
    transformed_obstacles = []
    for point in base_ext.unsafe_spheres_pos:
        tx, ty = transform(float(point[0]), float(point[1]))
        transformed_obstacles.append([tx, ty, point[2]])
    ext.unsafe_spheres_pos = transformed_obstacles

    target_x, target_y = transform(
        float(base_ext.target_sphere_pos[0]), float(base_ext.target_sphere_pos[1])
    )
    ext.target_sphere_pos = [target_x, target_y, base_ext.target_sphere_pos[2]]
    env_cfg.rewards_ext = ext
    print(f"[INFO] 布局变换: {layout}（障碍与目标位置已整体变换）")


def sample_random_spawns(count: int, env_cfg: GO2HighLevelCfg, spawn_range: float) -> List[Sequence[float]]:
    """在场地内随机采样出生点，避开障碍 h 圈与目标圈。"""
    ext = env_cfg.rewards_ext
    obstacles = [(float(p[0]), float(p[1])) for p in ext.unsafe_spheres_pos]
    h_radius = float(ext.unsafe_sphere_radius) * float(getattr(ext, "unsafe_radius_h_eval_scale", 1.0))
    target_xy = (float(ext.target_sphere_pos[0]), float(ext.target_sphere_pos[1]))
    target_radius = float(ext.target_sphere_radius)

    spawns: List[Sequence[float]] = []
    while len(spawns) < count:
        x = random.uniform(-spawn_range, spawn_range)
        y = random.uniform(-spawn_range, spawn_range)
        if any(math.hypot(x - ox, y - oy) <= h_radius + 0.2 for ox, oy in obstacles):
            continue
        if math.hypot(x - target_xy[0], y - target_xy[1]) <= target_radius + 0.3:
            continue
        spawns.append((x, y))
    return spawns


def build_spawn_sequence(eval_args: argparse.Namespace, env_cfg: GO2HighLevelCfg) -> List[Sequence[float]]:
    """按参数生成出生点序列：固定 4 点循环，或场地内随机采样。

    holdout 场景返回 None 序列，交给环境自己按当前采样布局挑选安全出生点。
    """
    if eval_args.layout == "holdout":
        return [None] * eval_args.num_trajs
    if eval_args.random_spawn:
        return sample_random_spawns(eval_args.num_trajs, env_cfg, eval_args.spawn_range)
    spawns: List[Sequence[float]] = []
    while len(spawns) < eval_args.num_trajs:
        spawns.extend(FIXED_SPAWN_POINTS)
    return spawns[: eval_args.num_trajs]


def _infer_hidden_dims_from_state_dict(state_dict: dict, prefix: str, expected_output_dim: int) -> List[int]:
    """Infer hidden layer sizes from a Sequential actor/critic stored in the checkpoint."""
    if not state_dict:
        return []
    dims = []
    layer_idx = 0
    while True:
        weight_key = f"{prefix}.{layer_idx}.weight"
        if weight_key not in state_dict:
            break
        weight = state_dict[weight_key]
        dims.append(weight.shape[0])
        layer_idx += 2  # skip activation modules that follow each Linear
    if not dims:
        return []
    if expected_output_dim is not None and dims[-1] != expected_output_dim:
        return []
    hidden = dims[:-1]
    return hidden


def _override_policy_dims_from_checkpoint(
    train_cfg: GO2HighLevelCfgPPO, checkpoint: dict, num_actions: int
) -> None:
    state_dict = checkpoint.get("actor_critic")
    if not isinstance(state_dict, dict):
        return

    actor_hidden = _infer_hidden_dims_from_state_dict(state_dict, "actor", num_actions)
    if actor_hidden:
        train_cfg.policy.actor_hidden_dims = actor_hidden
        print(f"Inferred actor hidden dims from checkpoint: {actor_hidden}")
    critic_hidden = _infer_hidden_dims_from_state_dict(state_dict, "critic", 1)
    if critic_hidden:
        train_cfg.policy.critic_hidden_dims = critic_hidden
        print(f"Inferred critic hidden dims from checkpoint: {critic_hidden}")


def build_env_and_policy(eval_args: argparse.Namespace):
    """Create the hierarchical env and load the trained policy."""
    sim_args = get_args()
    sim_args.headless = not eval_args.render
    sim_args.num_envs = eval_args.num_envs
    device = torch.device(sim_args.rl_device)

    checkpoint = torch.load(eval_args.checkpoint_path, map_location="cpu")

    env_cfg = GO2HighLevelCfg()
    train_cfg = GO2HighLevelCfgPPO()
    env_cfg.env.num_envs = eval_args.num_envs
    # 评测默认关闭位移/yaw 指令域随机化，使用真实物理，保证与历史评测口径一致
    env_cfg.displacement_dr = bool(getattr(eval_args, "enable_displacement_dr", False))
    env_cfg.yaw_dr = bool(getattr(eval_args, "enable_yaw_dr", False))
    # holdout：从训练同分布重新采样未见过的新布局；其余场景固定为配置里的原始布局
    eval_ext = _clone_rewards_ext(env_cfg.rewards_ext)
    eval_ext.randomize_obstacles = eval_args.layout == "holdout"
    env_cfg.rewards_ext = eval_ext
    apply_layout_transform(env_cfg, eval_args.layout)
    env_cfg, train_cfg = update_cfg_from_args(env_cfg, train_cfg, sim_args)
    resolved_low_level = _resolve_low_level_model_path(eval_args, train_cfg, checkpoint)
    train_cfg.runner.low_level_model_path = resolved_low_level

    env = create_env(env_cfg, train_cfg, sim_args, device)
    _override_policy_dims_from_checkpoint(train_cfg, checkpoint, env.num_actions)

    actor_critic = ActorCritic(
        num_actor_obs=env.num_obs,
        num_critic_obs=env.num_obs,
        num_actions=env.num_actions,
        actor_hidden_dims=train_cfg.policy.actor_hidden_dims,
        critic_hidden_dims=train_cfg.policy.critic_hidden_dims,
        activation=train_cfg.policy.activation,
        init_noise_std=train_cfg.policy.init_noise_std,
    ).to(device)

    actor_critic.load_state_dict(checkpoint["actor_critic"])
    actor_critic.eval()

    return env, actor_critic, device, train_cfg, env_cfg


def _snapshot_xy(env: HierarchicalVecEnv) -> torch.Tensor:
    """Return the current XY base positions for every env."""
    return env.env.base_env.base_pos[:, :2].detach().clone()


class VideoRecorder:
    """追尾视角 3D 画面 + 右侧 2D 场地地图（障碍球为解析几何，不在仿真中渲染）。"""

    MAP_PANEL = 720          # 2D 地图面板边长 [px]
    WORLD_HALF = 6.5         # 地图覆盖半宽 [m]

    def __init__(self, base_env, output_path: str, fps: int, width: int = 640, height: int = 720):
        from isaacgym import gymapi

        try:
            import imageio.v2 as imageio
        except ImportError:  # pragma: no cover - 兼容旧版 imageio
            import imageio

        self._gymapi = gymapi
        self._base_env = base_env
        self._width = width
        self._height = height
        props = gymapi.CameraProperties()
        props.width = width
        props.height = height
        self._camera = base_env.gym.create_camera_sensor(base_env.envs[0], props)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(
            str(output_path), fps=float(fps), codec="libx264", quality=8, macro_block_size=None
        )
        self.frames = 0
        self._trail: List[Tuple[float, float]] = []
        self._prev_xy: Optional[Tuple[float, float]] = None

    # ---------- 相机 ----------
    def _robot_local_xy(self) -> Tuple[float, float]:
        base = self._base_env
        pos = base.base_pos[0, :2] - base.env_origins[0, :2]
        return float(pos[0]), float(pos[1])

    def _update_camera(self, xy: Tuple[float, float]) -> None:
        gx, gy = xy
        self._base_env.gym.set_camera_location(
            self._camera,
            self._base_env.envs[0],
            self._gymapi.Vec3(gx + 1.5, gy - 1.5, 1.05),
            self._gymapi.Vec3(gx, gy, 0.30),
        )

    # ---------- 2D 地图面板 ----------
    def _draw_map(self, xy: Tuple[float, float]):
        from PIL import Image, ImageDraw

        size = self.MAP_PANEL
        scale = size / (2.0 * self.WORLD_HALF)
        img = Image.new("RGB", (size, size), (28, 32, 40))
        draw = ImageDraw.Draw(img)

        def to_px(wx: float, wy: float) -> Tuple[float, float]:
            return (size / 2 + wx * scale, size / 2 - wy * scale)

        base = self._base_env
        cfg = base.cfg.rewards_ext
        h_scale = float(getattr(cfg, "unsafe_radius_h_eval_scale", 2.0))
        obstacle_r = float(cfg.unsafe_sphere_radius)
        h_r = obstacle_r * h_scale
        target = cfg.target_sphere_pos
        target_r = float(cfg.target_sphere_radius)

        # 目标区
        tx, ty = to_px(float(target[0]), float(target[1]))
        draw.ellipse((tx - target_r * scale, ty - target_r * scale,
                      tx + target_r * scale, ty + target_r * scale),
                     fill=(16, 90, 60), outline=(60, 200, 140))

        # 当前 env 的障碍布局
        layout = base.obstacle_pos_buf[0, :, :2].detach().cpu().numpy()
        for ox, oy in layout:
            px, py = to_px(float(ox), float(oy))
            # h(x) 判定圈（虚线近似）
            r = h_r * scale
            for k in range(0, 360, 24):
                draw.arc((px - r, py - r, px + r, py + r), start=k, end=k + 12,
                         fill=(200, 90, 90), width=2)
            draw.ellipse((px - obstacle_r * scale, py - obstacle_r * scale,
                          px + obstacle_r * scale, py + obstacle_r * scale),
                         fill=(196, 60, 60))

        # 轨迹
        if len(self._trail) > 1:
            pts = [to_px(x, y) for x, y in self._trail]
            draw.line(pts, fill=(90, 160, 240), width=3)

        # 机器人
        px, py = to_px(*xy)
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(250, 220, 90))
        if self._prev_xy is not None:
            dx, dy = xy[0] - self._prev_xy[0], xy[1] - self._prev_xy[1]
            norm = math.hypot(dx, dy)
            if norm > 1e-4:
                hx, hy = to_px(xy[0] + dx / norm * 0.45, xy[1] + dy / norm * 0.45)
                draw.line((px, py, hx, hy), fill=(250, 220, 90), width=3)
        return img

    def grab(self) -> None:
        gym = self._base_env.gym
        xy = self._robot_local_xy()
        self._update_camera(xy)
        gym.render_all_camera_sensors(self._base_env.sim)
        image = gym.get_camera_image(
            self._base_env.sim, self._base_env.envs[0], self._camera, self._gymapi.IMAGE_COLOR
        )
        if image is None:
            return

        import numpy as np

        frame = image.reshape(self._height, self._width, 4)[:, :, :3]
        panel = np.asarray(self._draw_map(xy), dtype=np.uint8)
        composite = np.concatenate((frame, panel), axis=1)
        self._writer.append_data(composite)

        self._trail.append(xy)
        self._prev_xy = xy
        self.frames += 1

    def reset_trail(self) -> None:
        self._trail = []
        self._prev_xy = None

    def close(self) -> None:
        self._writer.close()


def collect_trajectories(
    env: HierarchicalVecEnv,
    actor_critic: ActorCritic,
    device: torch.device,
    spawn_sequence: Sequence[Sequence[float]],
    max_steps: int,
    max_reset_attempts: int,
    video_recorder: Optional["VideoRecorder"] = None,
    video_stride: int = 1,
) -> Tuple[List[List[Sequence[float]]], List[List[Sequence[float]]]]:
    """按给定出生点序列逐个 rollout，直到收齐所有轨迹。

    返回 (轨迹列表, 每条轨迹对应的障碍布局)。
    """
    recorded: List[List[Sequence[float]]] = []
    recorded_layouts: List[List[Sequence[float]]] = []
    envs_per_batch = env.num_envs
    num_trajs = len(spawn_sequence)
    resets_attempted = 0
    if num_trajs < 1:
        return recorded, recorded_layouts

    # 每个出生点都要重置一次，上限不能被默认值卡住
    reset_limit = max(max_reset_attempts, num_trajs)

    for spawn_xy in spawn_sequence:
        if resets_attempted >= reset_limit:
            break
        resets_attempted += 1
        obs, _, _ = env.reset()
        if spawn_xy is not None:
            obs, _, _ = _set_spawn_position(env, spawn_xy)
        obs = obs.to(device)

        batch_paths: List[List[Sequence[float]]] = [[] for _ in range(envs_per_batch)]
        # 本次 reset 后每个 env 实际使用的障碍布局（holdout 时各 env 不同）
        batch_layouts = env.env.base_env.obstacle_pos_buf[:, :, :2].cpu().numpy()
        xy = _snapshot_xy(env).cpu().numpy()
        for env_idx in range(envs_per_batch):
            batch_paths[env_idx].append([float(xy[env_idx, 0]), float(xy[env_idx, 1])])

        active = torch.ones(envs_per_batch, dtype=torch.bool, device=device)
        if video_recorder is not None:
            video_recorder.reset_trail()
            video_recorder.grab()  # 出生时刻
        for step_idx in range(max_steps):
            xy_before = _snapshot_xy(env)
            with torch.no_grad():
                actions = actor_critic.act_inference(obs)
            obs, _, _, step_dones, _ = env.step(actions)
            obs = obs.to(device)
            if video_recorder is not None and (step_idx + 1) % max(1, video_stride) == 0:
                video_recorder.grab()
            xy_before = xy_before.cpu().numpy()
            active_np = active.cpu().numpy()
            for env_idx in range(envs_per_batch):
                if active_np[env_idx]:
                    batch_paths[env_idx].append(
                        [float(xy_before[env_idx, 0]), float(xy_before[env_idx, 1])]
                    )
            # 终止后环境会自动重置并可能换布局，因此到此截断，避免混入传送后的点
            active &= ~step_dones.to(device).bool()
            if not active.any():
                break

        for env_idx, path in enumerate(batch_paths):
            if len(recorded) < num_trajs:
                recorded.append(path)
                recorded_layouts.append(
                    [[float(px), float(py)] for px, py in batch_layouts[env_idx]]
                )

    if len(recorded) < num_trajs:
        raise RuntimeError(
            f"Only collected {len(recorded)} trajectories after {resets_attempted} resets "
            f"(requested {num_trajs}). Increase --max-reset-attempts."
        )
    return recorded, recorded_layouts


def report_metrics(
    trajectories: List[List[Sequence[float]]],
    env_cfg: GO2HighLevelCfg,
    layouts: Optional[List[List[Sequence[float]]]] = None,
) -> None:
    """打印成功率与避障间距统计。

    成功判据：轨迹中途进入目标圈，且全程未侵入 h(x) 判定圈。
    layouts 非空时按每条轨迹自己的障碍布局计算间距（holdout 场景）。
    """
    ext = env_cfg.rewards_ext
    target_xy = (float(ext.target_sphere_pos[0]), float(ext.target_sphere_pos[1]))
    target_radius = float(ext.target_sphere_radius)
    obstacle_radius = float(ext.unsafe_sphere_radius)
    h_radius = obstacle_radius * float(getattr(ext, "unsafe_radius_h_eval_scale", 1.0))
    default_obstacles = [(float(p[0]), float(p[1])) for p in getattr(ext, "unsafe_spheres_pos", [])]

    successes = 0
    clearances = []
    reach_steps = []
    per_spawn = {}

    for traj_idx, path in enumerate(trajectories):
        if layouts is not None and traj_idx < len(layouts):
            obstacles = [(float(p[0]), float(p[1])) for p in layouts[traj_idx]]
        else:
            obstacles = default_obstacles
        dist_to_target = [math.hypot(pt[0] - target_xy[0], pt[1] - target_xy[1]) for pt in path]
        enter_step = next((idx for idx, d in enumerate(dist_to_target) if d <= target_radius), None)
        nearest = (
            min(math.hypot(pt[0] - ox, pt[1] - oy) for pt in path for ox, oy in obstacles)
            if obstacles
            else float("inf")
        )
        clearances.append(nearest)
        ok = enter_step is not None and nearest > h_radius
        successes += int(ok)
        if ok:
            reach_steps.append(enter_step)

        spawn = (round(path[0][0], 1), round(path[0][1], 1))
        spawn_stat = per_spawn.setdefault(spawn, [0, 0])
        spawn_stat[0] += int(ok)
        spawn_stat[1] += 1

    total = len(trajectories)
    if total == 0:
        print("[指标] 没有采集到轨迹")
        return

    print("\n=== 评测指标 ===")
    print(f"成功率        : {successes}/{total} ({100.0 * successes / total:.1f}%)")
    if reach_steps:
        print(
            f"到达步数      : {min(reach_steps)} ~ {max(reach_steps)} 步"
            f"（均值 {sum(reach_steps) / len(reach_steps):.1f}）"
        )
    print(
        f"最小避障间距  : {min(clearances):.3f} m"
        f"（h 边界 {h_radius:.2f} m，障碍实体半径 {obstacle_radius:.2f} m）"
    )
    print(f"平均最近间距  : {sum(clearances) / len(clearances):.3f} m")
    spawn_desc = " | ".join(
        f"({key[0]:.1f}, {key[1]:.1f}) {val[0]}/{val[1]}" for key, val in sorted(per_spawn.items())
    )
    if len(per_spawn) <= 6:
        print(f"按出生点      : {spawn_desc}")
    else:
        print(f"按出生点      : 共 {len(per_spawn)} 个不同出生点（随机采样，略）")


def save_trajectories(
    trajectories: List[List[Sequence[float]]],
    eval_args: argparse.Namespace,
    train_cfg: GO2HighLevelCfgPPO,
    layouts: Optional[List[List[Sequence[float]]]] = None,
) -> Path:
    out_path = Path(eval_args.output).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_path": os.path.abspath(eval_args.checkpoint_path),
        "num_trajs": len(trajectories),
        "max_steps": eval_args.max_steps,
        "layout": eval_args.layout,
        "random_spawn": bool(eval_args.random_spawn),
        "low_level_model": train_cfg.runner.low_level_model_path,
        "trajectories": trajectories,
    }
    if layouts is not None:
        payload["layouts"] = layouts
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def main() -> None:
    eval_args = parse_eval_args()
    env, actor_critic, device, train_cfg, env_cfg = build_env_and_policy(eval_args)
    video_recorder = None
    try:
        if eval_args.video:
            video_recorder = VideoRecorder(
                env.env.base_env, eval_args.video, eval_args.video_fps
            )
            print(f"Recording video to {eval_args.video}")
        spawn_sequence = build_spawn_sequence(eval_args, env_cfg)
        trajectories, layouts = collect_trajectories(
            env,
            actor_critic,
            device,
            spawn_sequence=spawn_sequence,
            max_steps=eval_args.max_steps,
            max_reset_attempts=eval_args.max_reset_attempts,
            video_recorder=video_recorder,
            video_stride=eval_args.video_stride,
        )
        out_path = save_trajectories(trajectories, eval_args, train_cfg, layouts)
        print(f"Saved {len(trajectories)} trajectories to {out_path}")
        report_metrics(
            trajectories,
            env_cfg,
            layouts if eval_args.layout == "holdout" else None,
        )
    finally:
        if video_recorder is not None:
            video_recorder.close()
            print(f"Video frames written: {video_recorder.frames}")
        env.close()


if __name__ == "__main__":
    main()
