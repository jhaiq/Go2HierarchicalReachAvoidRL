#!/usr/bin/env python
"""Isaac Gym 侧的确定性规划器评测 harness。

与 MuJoCo 部署评测使用**完全相同**的 path_planner.py（A*+弹性带+PurePursuit），
仅把高层 RL 策略的输出替换为规划器的物理速度指令，并按 Isaac 高层环境的动作
尺度反归一化后喂给 env.step：

    Isaac 高层动作 a ∈ [-1,1]^3
      -> vx    = a_x * 0.5      （high_level_navigation_env.update_velocity_commands）
      -> vy    = a_y * 0.2
      -> vyaw  = a_w * 0.8

因此规划器输出的物理指令 [vx, vy=0, vyaw] 需反解为
    a_x = vx / 0.5, a_y = vy / 0.2, a_w = vyaw / 0.8

每个高层步 = high_level_action_repeat(5) 个低层步，dt=0.1s，与 MuJoCo 口径一致。
成败/间距判据与 test_reach_avoid.py::report_metrics 完全相同。
"""
import json
import math
import os
import random
import sys
from pathlib import Path

# Isaac Gym 要求 isaacgym 必须在 torch 之前导入，否则 gymdeps 直接报错
import isaacgym  # noqa: F401,E402
from isaacgym import gymtorch  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# 在 parse_eval_args 之前取走自定义 --seed（其余 Isaac/legged_gym 参数交给其内部解析）
_SEED = None
if "--seed" in sys.argv:
    _i = sys.argv.index("--seed")
    try:
        _SEED = int(sys.argv[_i + 1])
    except Exception:
        _SEED = None
    del sys.argv[_i:_i + 2]

# 自定义开关：是否启用贴障出生点"先平移脱离再重规划"（默认开，与 MuJoCo jog2 同逻辑）
_START_ESCAPE = "--no-start-escape" not in sys.argv
if "--no-start-escape" in sys.argv:
    sys.argv.remove("--no-start-escape")

# 评测专用 A/B：把 jog 候选包络退回 jog3 旧表（只到 1.1rad）并关闭大转角 ratio 守卫，
# 用于在 Isaac 内复现 dk4 基线 choose_jog 行为，与当前 jog7（1.2/1.3 补点+守卫）配对。
_JOG_BASELINE = "--jog-baseline" in sys.argv
if "--jog-baseline" in sys.argv:
    sys.argv.remove("--jog-baseline")

# 评测专用：强制单个出生点坐标与 yaw（用于把 MuJoCo 特定案例的精确 spawn/yaw 注入 Isaac，
# 做无 gym-RNG 分叉的严格 A/B）。形式 --target-spawn x,y [--force-yaw rad]，亦支持 = 形式
def _take_value(flag: str):
    """从 sys.argv 取出并删除自定义 flag（支持 --f v 与 --f=v），返回值字符串或 None。"""
    for j, tok in enumerate(sys.argv):
        if tok == flag and j + 1 < len(sys.argv):
            val = sys.argv[j + 1]
            del sys.argv[j:j + 2]
            return val
        if tok.startswith(flag + "="):
            val = tok.split("=", 1)[1]
            del sys.argv[j]
            return val
    return None

_TARGET_SPAWN = None
_ts = _take_value("--target-spawn")
if _ts is not None:
    try:
        _p = _ts.split(",")
        _TARGET_SPAWN = (float(_p[0]), float(_p[1]))
    except Exception:
        _TARGET_SPAWN = None
_FORCE_YAW = None
_fy = _take_value("--force-yaw")
if _fy is not None:
    try:
        _FORCE_YAW = float(_fy)
    except Exception:
        _FORCE_YAW = None

from test_reach_avoid import (  # noqa: E402
    parse_eval_args,
    build_env_and_policy,
    build_spawn_sequence,
    _set_spawn_position,
)
from legged_gym.utils.isaacgym_utils import get_euler_xyz  # noqa: E402

# 复用 MuJoCo 部署侧同一份规划器，保证跨仿真器算法一致
_DEPLOY_MUJOCO = Path(__file__).resolve().parents[2] / "deploy" / "deploy_mujoco"
sys.path.insert(0, str(_DEPLOY_MUJOCO))
from path_planner import (  # noqa: E402
    CenteredPathPlanner, PurePursuitController, PlannerParams,
)

# 与 high_level_navigation_env.py 的指令映射常量保持一致
VX_GAIN, VY_GAIN, YAW_GAIN = 0.5, 0.2, 0.8


def _yaw_of(base_env, env_idx: int = 0) -> float:
    return float(get_euler_xyz(base_env.base_quat[env_idx:env_idx + 1])[0, 2].item())


def _physical_to_action(cmd: np.ndarray, device) -> torch.Tensor:
    ax = float(np.clip(cmd[0] / VX_GAIN, -1.0, 1.0))
    ay = float(np.clip(cmd[1] / VY_GAIN, -1.0, 1.0))
    aw = float(np.clip(cmd[2] / YAW_GAIN, -1.0, 1.0))
    return torch.tensor([[ax, ay, aw]], device=device, dtype=torch.float32)


def run_one(env, device, spawn_xy, max_steps, target_xy, target_radius,
            obstacle_xy, h_radius, obstacle_radius, start_escape=True,
            jog_baseline=False, force_yaw=None):
    base_env = env.env.base_env
    obs, _, _ = env.reset()
    if force_yaw is not None:
        # 先改 root_states 四元数（Isaac 约定 xyzw），随后 _set_spawn_position
        # 会把含该朝向的完整 root_state 一并下发，保证强制 yaw 生效。
        base_env.root_states[0, 3:7] = torch.tensor(
            [0.0, 0.0, math.sin(force_yaw / 2.0), math.cos(force_yaw / 2.0)],
            device=device, dtype=torch.float)
    if spawn_xy is not None:
        obs, _, _ = _set_spawn_position(env, spawn_xy)
    obs = obs.to(device)

    pos0 = base_env.base_pos[0, :2].detach().cpu().numpy().astype(np.float64)
    yaw0 = _yaw_of(base_env, 0)

    if start_escape and jog_baseline:
        # 精确退回 dk4/jog3 choose_jog：旧候选偏移表（只到 1.1rad）且无大转角 ratio 守卫
        planner_params = PlannerParams(
            start_escape=True, jog_extended_candidates=False)
    else:
        planner_params = PlannerParams(start_escape=bool(start_escape))
    planner = CenteredPathPlanner(
        obstacle_xy.astype(np.float64),
        np.asarray(target_xy, dtype=np.float64),
        planner_params,
    )
    if start_escape:
        reference = planner.plan_with_start_escape(pos0, yaw0)
    else:
        reference = planner.plan(pos0)
    follower = PurePursuitController(reference)

    target_np = np.asarray(target_xy, dtype=np.float64)
    path = []
    yaws = []
    min_clearance = float("inf")
    reached_step = None
    done = False

    # 记录每个高层动作执行**前**的合法状态（与 test_reach_avoid 记录 xy_before 同口径），
    # env.step 触发 done 后会在内部自动 reset 并传送，故 done 当步不再读末态。
    for step in range(max_steps):
        xy = base_env.base_pos[0, :2].detach().cpu().numpy().astype(np.float64)
        yaw = _yaw_of(base_env, 0)
        path.append(xy.tolist())
        yaws.append(yaw)
        d_obs = float(np.linalg.norm(obstacle_xy - xy[None, :], axis=1).min())
        min_clearance = min(min_clearance, d_obs)
        if reached_step is None and float(np.linalg.norm(xy - target_np)) <= target_radius:
            reached_step = step
            break  # 已在目标圈内，无需再动作

        cmd_phys, _alpha, _ld = follower.update(xy, yaw)
        action = _physical_to_action(cmd_phys, device)
        _obs, _g, _h, dones, _infos = env.step(action)
        if bool(dones[0].item()):
            done = True
            break

    success = reached_step is not None and min_clearance > h_radius
    physical_collision = min_clearance < obstacle_radius
    return {
        "spawn": [float(pos0[0]), float(pos0[1])],
        "init_yaw": yaw0,
        "path": path,
        "yaws": yaws,
        "reference_path": reference.tolist(),
        "min_clearance": float(min_clearance),
        "reached": reached_step is not None,
        "reached_step": reached_step,
        "success": bool(success),
        "physical_collision": bool(physical_collision),
        "episode_done": done,
    }


def main():
    eval_args = parse_eval_args()
    seed = _SEED if _SEED is not None else 7
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"[INFO] eval_planner_isaac seed={seed}")

    env, _actor, device, _train_cfg, env_cfg = build_env_and_policy(eval_args)

    # base env 由 task_registry 用注册的 GO2RoughCfg 构建，episode_length_s=20
    # （=1000 低层步 / repeat5 = 200 高层步），而 MuJoCo 评测给 500 高层步(50s)，
    # 固定角点规划约需 225~245 步。构建后直接放宽底层 max_episode_length 对齐口径。
    _hier = env.env
    _repeat = int(getattr(_hier, "low_level_action_repeat", 5))
    _base = _hier.base_env
    _base.max_episode_length = int(eval_args.max_steps) * _repeat
    print(f"[INFO] base max_episode_length={_base.max_episode_length} "
          f"低层步 (repeat={_repeat}) -> {eval_args.max_steps} 高层步上限")
    ext = env_cfg.rewards_ext
    target_xy = (float(ext.target_sphere_pos[0]), float(ext.target_sphere_pos[1]))
    target_radius = float(ext.target_sphere_radius)
    obstacle_radius = float(ext.unsafe_sphere_radius)
    h_radius = obstacle_radius * float(getattr(ext, "unsafe_radius_h_eval_scale", 1.0))

    # 关键：环境构建(make_env)内部会把全局 Python random 重置为配置固定种子，
    # 覆盖 main 开头的 random.seed(_SEED)。必须在 build 之后、spawn 采样之前重新播种，
    # 否则不同 --seed 会得到完全相同的出生序列。
    random.seed(seed)
    spawn_sequence = build_spawn_sequence(eval_args, env_cfg)
    if _TARGET_SPAWN is not None:
        spawn_sequence = [_TARGET_SPAWN]
        print(f"[INFO] 强制单出生点 {_TARGET_SPAWN} force_yaw={_FORCE_YAW}")
    # 先 reset 一次以填充障碍缓冲；original 布局下坐标恒定，后续每条轨迹复用
    env.reset()
    obstacle_xy = env.env.base_env.obstacle_pos_buf[0, :, :2].detach().cpu().numpy()
    print(f"[INFO] Isaac 障碍数={obstacle_xy.shape[0]} 目标={target_xy} "
          f"h_radius={h_radius:.2f} obs_r={obstacle_radius:.2f}")
    results = []
    try:
        for i, spawn_xy in enumerate(spawn_sequence):
            ep = run_one(
                env, device, spawn_xy, eval_args.max_steps,
                target_xy, target_radius, obstacle_xy,
                h_radius, obstacle_radius, start_escape=_START_ESCAPE,
                jog_baseline=_JOG_BASELINE, force_yaw=_FORCE_YAW,
            )
            results.append(ep)
            tag = "OK  " if ep["success"] else "FAIL"
            sp = ep["spawn"]
            print(
                f"[{tag}] #{i+1}/{len(spawn_sequence)} spawn=({sp[0]:+.2f},{sp[1]:+.2f}) "
                f"yaw={ep['init_yaw']:+.2f} reached={ep['reached']} "
                f"step={ep['reached_step']} min={ep['min_clearance']:.3f} "
                f"phys_coll={ep['physical_collision']}"
            )
    finally:
        env.close()

    n = len(results)
    n_succ = sum(r["success"] for r in results)
    n_reach = sum(r["reached"] for r in results)
    n_phys = sum(r["physical_collision"] for r in results)
    min_cl = min((r["min_clearance"] for r in results), default=float("nan"))
    print("\n=== Isaac + Planner 评测指标 ===")
    print(f"成功率(到达且安全) : {n_succ}/{n} ({100.0*n_succ/max(n,1):.1f}%)")
    print(f"到达               : {n_reach}/{n}")
    print(f"物理碰撞(<{obstacle_radius:.2f}) : {n_phys}")
    print(f"最小避障间距       : {min_cl:.3f} m (h 半径 {h_radius:.2f} m)")

    payload = {
        "controller": "planner",
        "simulator": "isaacgym",
        "seed": seed,
        "num_trajs": n,
        "max_steps": eval_args.max_steps,
        "random_spawn": bool(eval_args.random_spawn),
        "jog_baseline": bool(_JOG_BASELINE),
        "layout": eval_args.layout,
        "geometry": {
            "target_pos": list(target_xy),
            "target_radius": target_radius,
            "obstacle_radius": obstacle_radius,
            "h_radius": h_radius,
            "obstacles": [p.tolist() for p in obstacle_xy],
        },
        "episodes": results,
        "summary": {
            "success": n_succ, "reached": n_reach,
            "physical_collision": n_phys, "min_clearance": min_cl,
        },
    }
    out = Path(eval_args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[SAVED] {out}")


if __name__ == "__main__":
    main()
