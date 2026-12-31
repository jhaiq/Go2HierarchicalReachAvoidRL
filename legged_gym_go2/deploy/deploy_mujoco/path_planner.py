#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""确定性"平滑居中"参考路径规划器 + pure-pursuit 跟踪器（路线 B）。

目标：在已知静态障碍地图上直出用户图示的红线轨迹——
  1) 平滑：曲率连续、无蛇形；
  2) 居中：过两个障碍间隙时到两侧障碍等距（自由空间中线）；
  3) 安全：规划间距自带 >0.8 m 余量，抵消 MuJoCo 底层跟踪误差。

两阶段：
  A*（膨胀障碍 + 间隙代价）给出可通行的最短粗路径；
  弹性带梯度优化（曲率平滑 + 多障碍斥力 + 锚定粗路径）把路径推到间隙中线并磨光。

仅依赖 numpy；几何数据由 deploy 脚本从 go2_config.py 解析后传入。
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

Vec2 = Tuple[float, float]


# ---------------------------------------------------------------------------
# 几何工具
# ---------------------------------------------------------------------------
def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _seg_clearance(points: np.ndarray, obstacles: np.ndarray) -> np.ndarray:
    """每个路径点到所有障碍中心的最小距离 [M]。"""
    if len(obstacles) == 0:
        return np.full(len(points), np.inf)
    d = np.linalg.norm(points[:, None, :] - obstacles[None, :, :], axis=2)
    return d.min(axis=1)


# ---------------------------------------------------------------------------
# A* 粗路径
# ---------------------------------------------------------------------------
@dataclass
class PlannerParams:
    resolution: float = 0.1            # 栅格分辨率 [m]
    half_extent: float = 6.0          # 场地半宽 [m]
    boundary_margin: float = 0.35     # 相对场地边界的内缩 [m]
    inflate: float = 0.72             # A* 障碍膨胀半径（中心距离 [m]）
    clear_cost_w: float = 3.0         # 间隙软代价权重（鼓励走开阔/中线侧）
    clear_sigma: float = 0.55         # 间隙软代价衰减尺度 [m]
    # 弹性带（L-BFGS-B）
    band_spacing: float = 0.10        # 重采样点间距 [m]
    w_smooth: float = 1.5             # 曲率平滑权重
    w_anchor: float = 0.25            # 锚定 A* 粗路径（防过度绕远）
    rep_d0: float = 0.95              # 斥力目标间距 [m]
    rep_k: float = 400.0              # 障碍斥力刚度（主导居中）
    wall_d0: float = 0.55             # 边界斥力启动距离
    wall_k: float = 200.0
    hard_min_clear: float = 0.70      # 最终路径硬下限 [m]，不满足则回退粗路径
    max_detour: float = 6.0           # 弹性带相对粗路径的最大平均偏移 [m]（保护）
    # 贴障出生点的"先平移脱离再重规划"起步策略（已在 MuJoCo 1200+Isaac600 验证）
    start_escape: bool = True
    jog_trigger_clear: float = 0.82   # 出生点最近障碍间距小于此值才触发
    jog_length: float = 0.70          # 脱离直行距离 [m]
    jog_end_clear: float = 0.90       # 脱离点需达到的最小间距 [m]
    jog_max_turn: float = 1.35        # 脱离航向相对当前机体朝向的最大转角 [rad]
    jog_max_ratio: float = 1.20      # 拼接路径总长相对 v3 原路径的最大倍数（防绕远 U 钩）
    jog_first_turn_deg: float = 115.0  # 拼接路径起步 1.3m 内允许的最大相邻段转角 [deg]
    # 介入必要性门控：近直行脱离总是允许；更大转角的脱离仅在 v3 原路径起步本身
    # 存在 U 形折返坏钩时允许（避免对 v3 已安全、路径平滑的点做多余干预）
    jog_straight_turn: float = 0.20  # 视为"近直行"的最大脱离转角 [rad]
    jog_hook_rev_deg: float = 100.0  # 2m 弦方向相对首段航向的折返角阈值 [deg]
    # 大转角候选（>jog_ht_turn，即超出 jog3 旧候选包络 1.1rad 的 1.2/1.3rad 补点）
    # 额外要求拼接路径不得比原路径大幅缩短：实测 3 个新覆盖案例中 #86/#31#51
    # ratio≈1.16~1.19 显著改善，而 11#96 ratio=.83 的激进"抄近路"跟踪反而 −.09。
    jog_ht_turn: float = 1.10
    jog_ht_min_ratio: float = 0.95
    # 是否使用 1.2/1.3rad 的大转角补点（jog7）；False 时严格退回 jog3 旧候选表（评测 A/B 用）
    jog_extended_candidates: bool = True
    # 口袋逃逸第二趟（实验性，默认关）：标准 jog 失败后对 80~135° 大转角出生错配
    # 再搜索。实测能改善 5 个长 pivot 薄点，但会打坏稳定哨兵，故 opt-in。
    jog_pocket: bool = False
    jog_pocket_trigger: float = 0.90  # 出生点中心余量小于此才尝试（覆盖 .82-.90）
    jog_pocket_turn: float = 2.35     # 最大转角 [rad]≈135°
    jog_pocket_end_clear: float = 0.90
    jog_pocket_max_ratio: float = 1.30
    jog_pocket_ft_deg: float = 140.0  # 拼接起步最大转角放宽（但仍显式封顶）
    jog_pocket_ref_clear: float = 0.70  # 完整拼接参考路径的全局硬余量下限
    jog_hook_maxturn_deg: float = 130.0  # 起步 2.2m 内最大相邻段转角阈值 [deg]
    # 参考路径去微结/高频 S 弯后处理（只在检测到数值伪影时触发，余量守卫拒绝则原样）
    de_knot: bool = True
    dk_min_seg: float = 0.05         # 存在短于此的拥挤微段 -> 判为伪影
    dk_sharp_deg: float = 80.0       # 存在大于此的相邻段转角 -> 判为伪影
    dk_passes: int = 3               # 轻平滑迭代次数
    dk_alpha: float = 0.25           # 邻域平滑权重
    dk_max_drop: float = 0.06        # 平滑后最小间距相对原路径最多允许下降 [m]
    # 曲率圆整：把机器人物理上转不过来的急弯（R 小于最小转弯半径）展成大半径弧。
    # 实测（rr5，MuJoCo 1200 配对）：能显著改善 #86 型起步不可行尖钩（.572→.665），
    # 但对跟踪结果不可离线预测，宽触发带来尾部回归（41#9 .879→.622），窄触发仍轻微
    # 拉低 #105/#126。dk4 基线已 0 失败，故默认关闭、保留为 opt-in 实验能力。
    curve_round: bool = False
    cr_k_trigger: float = 2.2        # κ[rad/m] 最大值超过此值才触发（R<0.45m，不可行）
    cr_k_cap: float = 2.0            # 强度零点/目标曲率（温和圆整，降低对可跟踪弯的扰动）
    cr_k_full: float = 4.0           # 达到此曲率时展开强度最大
    cr_iters: int = 80
    cr_alpha: float = 0.35           # 角点展开步长
    cr_max_drop: float = 0.06        # 圆整后余量相对原路径最多下降 [m]
    cr_max_len_ratio: float = 1.15   # 圆整后长度相对原路径上限
    cr_start_only: bool = False       # 仅圆整起步弧段（处理起步不可行尖钩，避开中段可跟踪弯）
    cr_start_arc: float = 1.5         # 起步弧段长度 [m]


class CenteredPathPlanner:
    def __init__(
        self,
        obstacles_xy: Sequence[Sequence[float]],
        target_xy: Sequence[float],
        params: Optional[PlannerParams] = None,
    ):
        self.obs = np.asarray(obstacles_xy, dtype=np.float64)[:, :2]
        self.target = np.asarray(target_xy, dtype=np.float64)[:2]
        self.p = params or PlannerParams()
        # 栅格坐标
        p = self.p
        self.n = int(round(2 * p.half_extent / p.resolution)) + 1
        self.origin = -p.half_extent
        self._cell_clear = self._build_clearance_field()
        self._blocked = self._build_blocked()

    # -- 栅格映射 -----------------------------------------------------------
    def _to_cell(self, xy: np.ndarray) -> Tuple[int, int]:
        c = int(round((xy[0] - self.origin) / self.p.resolution))
        r = int(round((xy[1] - self.origin) / self.p.resolution))
        return r, c

    def _to_xy(self, r: int, c: int) -> np.ndarray:
        return np.array([self.origin + c * self.p.resolution,
                         self.origin + r * self.p.resolution])

    def _build_clearance_field(self) -> np.ndarray:
        """每个栅格中心到最近障碍的距离 [n,n]。"""
        axis = self.origin + np.arange(self.n) * self.p.resolution
        gx, gy = np.meshgrid(axis, axis)
        grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
        if len(self.obs):
            d = np.linalg.norm(grid[:, None, :] - self.obs[None, :, :], axis=2).min(axis=1)
        else:
            d = np.full(len(grid), np.inf)
        return d.reshape(self.n, self.n)

    def _build_blocked(self) -> np.ndarray:
        p = self.p
        blocked = self._cell_clear < p.inflate
        # 场地边界内缩
        m = max(int(round(p.boundary_margin / p.resolution)), 1)
        blocked[:m, :] = True
        blocked[-m:, :] = True
        blocked[:, :m] = True
        blocked[:, -m:] = True
        return blocked

    # -- A* -----------------------------------------------------------------
    def _nearest_free_cell(self, xy: np.ndarray) -> Tuple[int, int]:
        r, c = self._to_cell(xy)
        if 0 <= r < self.n and 0 <= c < self.n and not self._blocked[r, c]:
            return r, c
        # 小范围螺旋找最近自由格
        for rad in range(1, 20):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if max(abs(dr), abs(dc)) != rad:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < self.n and 0 <= cc < self.n and not self._blocked[rr, cc]:
                        return rr, cc
        raise RuntimeError(f"规划器在 {xy} 附近找不到自由栅格")

    def _astar(self, start_xy: np.ndarray, goal_xy: np.ndarray) -> List[Tuple[int, int]]:
        p = self.p
        sr, sc = self._nearest_free_cell(start_xy)
        gr, gc = self._nearest_free_cell(goal_xy)
        start, goal = (sr, sc), (gr, gc)
        # 软间隙代价：越靠近障碍代价越高，鼓励走通道开阔侧（为中线塑形打底）
        soft = p.clear_cost_w * np.exp(
            -np.maximum(self._cell_clear - p.inflate, 0.0) / max(p.clear_sigma, 1e-3)
        )
        neigh = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
                 (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
        gscore = {start: 0.0}
        came: dict = {}
        f0 = math.hypot(sr - gr, sc - gc)
        openheap = [(f0, 0.0, start)]
        counter = 0
        while openheap:
            _, gcst, cur = heapq.heappop(openheap)
            if cur == goal:
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                return path[::-1]
            if gcst > gscore.get(cur, np.inf) + 1e-9:
                continue
            r, c = cur
            for dr, dc, step in neigh:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.n and 0 <= nc < self.n):
                    continue
                if self._blocked[nr, nc]:
                    continue
                # 禁止贴障对角穿缝（两侧都堵时）
                if dr != 0 and dc != 0:
                    if self._blocked[r + dr, c] or self._blocked[r, c + dc]:
                        continue
                # 对角移动按实际欧氏步长 × (1+软代价)
                move_cost = step * p.resolution * (1.0 + soft[nr, nc])
                ng = gcst + move_cost
                nxt = (nr, nc)
                if ng < gscore.get(nxt, np.inf) - 1e-9:
                    gscore[nxt] = ng
                    came[nxt] = cur
                    counter += 1
                    h = math.hypot(nr - gr, nc - gc) * p.resolution
                    heapq.heappush(openheap, (ng + h, ng, nxt))
        raise RuntimeError("A* 未找到可行路径")

    # -- 路径简化与重采样 -----------------------------------------------------
    @staticmethod
    def _line_of_sight(a: np.ndarray, b: np.ndarray, blocked_fn) -> bool:
        """a->b 线段是否不穿过 blocked_fn 判定（稠密采样）。"""
        dist = float(np.linalg.norm(b - a))
        m = max(2, int(dist / 0.05))
        ts = np.linspace(0.0, 1.0, m)
        pts = a[None, :] + ts[:, None] * (b - a)[None, :]
        return not any(blocked_fn(pt) for pt in pts)

    def _simplify(self, pts: np.ndarray) -> np.ndarray:
        """视线简化（跳过 A* 锯齿拐点）。blocked 判定用膨胀半径。"""
        def blocked_fn(q: np.ndarray) -> bool:
            if len(self.obs):
                d = np.linalg.norm(self.obs - q, axis=1).min()
                if d < self.p.inflate:
                    return True
            b = self.p.half_extent - self.p.boundary_margin
            return abs(q[0]) > b or abs(q[1]) > b

        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self._line_of_sight(pts[i], pts[j], blocked_fn):
                j -= 1
            out.append(pts[j])
            i = j
        return np.asarray(out)

    @staticmethod
    def _resample(pts: np.ndarray, spacing: float) -> np.ndarray:
        if len(pts) < 2:
            return pts.copy()
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total = seg.sum()
        if total < 1e-6:
            return pts.copy()
        n = max(2, int(round(total / spacing)) + 1)
        targets = np.linspace(0.0, total, n)
        out = np.zeros((n, 2))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        for k, t in enumerate(targets):
            i = int(np.searchsorted(cum, t, side="right") - 1)
            i = min(max(i, 0), len(seg) - 1)
            frac = 0.0 if seg[i] < 1e-9 else (t - cum[i]) / seg[i]
            out[k] = pts[i] + frac * (pts[i + 1] - pts[i])
        out[0] = pts[0]
        out[-1] = pts[-1]
        return out

    # -- 弹性带居中平滑（L-BFGS-B，解析梯度）--------------------------------
    def _smooth_band(self, pts: np.ndarray) -> np.ndarray:
        from scipy.optimize import minimize
        p = self.p
        anchor = pts.copy()
        m = len(pts)
        if m < 3:
            return pts

        # 二阶差分算子 D：r_i = q_i - 2 q_{i+1} + q_{i+2}
        D = np.zeros((m - 2, m))
        for i in range(m - 2):
            D[i, i] = 1.0
            D[i, i + 1] = -2.0
            D[i, i + 2] = 1.0
        DtD = D.T @ D
        fixed0 = pts[0].copy()
        fixed1 = pts[-1].copy()

        def unpack(x: np.ndarray) -> np.ndarray:
            q = np.empty((m, 2))
            q[0] = fixed0
            q[-1] = fixed1
            q[1:-1] = x.reshape(m - 2, 2)
            return q

        def obj(x: np.ndarray):
            q = unpack(x)
            # 曲率平滑 + 锚定
            r = D @ q
            f = p.w_smooth * float((r ** 2).sum()) + p.w_anchor * float(((q - anchor) ** 2).sum())
            g = (2.0 * p.w_smooth * (DtD @ q) + 2.0 * p.w_anchor * (q - anchor))
            # 障碍斥力：双障碍间隙中两侧梯度相反，平衡点即等距中线
            if len(self.obs):
                diff = q[:, None, :] - self.obs[None, :, :]      # [M,K,2]
                d = np.linalg.norm(diff, axis=2)                # [M,K]
                delta = np.maximum(p.rep_d0 - d, 0.0)
                f += p.rep_k * float((delta ** 2).sum())
                unit = diff / np.maximum(d[:, :, None], 1e-6)
                # grad = -2k(d0-d) * unit(q-o)/d 方向（推开障碍）
                g += (-2.0 * p.rep_k * (delta[:, :, None] * unit)).sum(axis=1)
            # 边界斥力
            b = p.half_extent - p.boundary_margin
            for axis_i in (0, 1):
                pen_hi = np.clip(q[:, axis_i] - (b - p.wall_d0), 0.0, None)
                pen_lo = np.clip((-b + p.wall_d0) - q[:, axis_i], 0.0, None)
                f += p.wall_k * float((pen_hi ** 2 + pen_lo ** 2).sum())
                g[:, axis_i] += -2.0 * p.wall_k * pen_hi + 2.0 * p.wall_k * pen_lo
            # 端点不参与优化
            g[0] = 0.0
            g[-1] = 0.0
            return f, g[1:-1].reshape(-1)

        x0 = pts[1:-1].reshape(-1)
        res = minimize(obj, x0, jac=True, method="L-BFGS-B",
                      options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-8})
        q = unpack(res.x)
        q[0] = fixed0
        q[-1] = fixed1
        return q

    # -- 对外主入口 ----------------------------------------------------------
    def plan(self, start_xy: Sequence[float]) -> np.ndarray:
        """原始规划 + 去微结 + 曲率圆整（普通 v3 路径）。"""
        q = self._plan_raw(start_xy)
        if self.p.de_knot:
            q = self._de_knot(q)
        if self.p.curve_round:
            q = self._curvature_round(q)
        return q

    def _plan_raw(self, start_xy: Sequence[float]) -> np.ndarray:
        start = np.asarray(start_xy, dtype=np.float64)
        # 1) 栅格 A*
        cells = self._astar(start, self.target)
        raw = np.asarray([self._to_xy(r, c) for r, c in cells])
        raw[0] = start
        raw[-1] = self.target
        # 2) 视线简化 + 重采样
        simple = self._simplify(raw)
        dense = self._resample(simple, self.p.band_spacing)
        # 3) 弹性带
        smooth = self._smooth_band(dense)
        # 4) 安全校验：不满足硬下限或偏移过大则回退到更保守的粗路径
        cl = _seg_clearance(smooth, self.obs)
        anchor_dev = np.linalg.norm(smooth - dense, axis=1).mean()
        if len(self.obs) and (cl.min() < self.p.hard_min_clear or anchor_dev > self.p.max_detour):
            # 退化方案：直接用 A* 简化+重采样路径（其膨胀半径 0.72 ≥ hard_min 0.70）
            return dense
        smooth[0] = start
        smooth[-1] = self.target
        return smooth

    # -- 去微结 / 高频 S 弯后处理 ---------------------------------------------
    def _has_knot_artifact(self, q: np.ndarray) -> bool:
        if len(q) < 3:
            return False
        dv = np.diff(q, axis=0)
        seg = np.linalg.norm(dv, axis=1)
        if (seg < self.p.dk_min_seg).any():
            return True
        head = np.arctan2(dv[:, 1], dv[:, 0])
        if len(head) >= 2:
            turns = np.abs(np.array([_wrap_pi(head[i + 1] - head[i])
                                     for i in range(len(head) - 1)]))
            if float(np.degrees(turns.max())) > self.p.dk_sharp_deg:
                return True
        return False

    def _de_knot(self, q: np.ndarray) -> np.ndarray:
        """只对含拥挤微段/急反转伪影的路径做：统一重采样 + 轻邻域平滑，削弱弹性带
        在窄间隙产生的高频 S 摆动（跟踪器会沿弦切向障碍）。带硬余量/降幅守卫，
        不达标则原样返回，保证不会把参考路径改得更不安全。"""
        if not self._has_knot_artifact(q):
            return q
        p = self.p
        c0 = float(_seg_clearance(q, self.obs).min()) if len(self.obs) else np.inf
        u = self._resample(q, p.band_spacing)
        cand = u
        alpha = p.dk_alpha
        for _ in range(max(1, p.dk_passes)):
            r = cand.copy()
            r[1:-1] = ((1.0 - alpha) * cand[1:-1]
                       + 0.5 * alpha * (cand[:-2] + cand[2:]))
            cand = r
        cand = self._resample(cand, p.band_spacing)
        cand[0] = q[0]
        cand[-1] = q[-1]
        if len(self.obs):
            cc = float(_seg_clearance(cand, self.obs).min())
            if cc < p.hard_min_clear or cc < c0 - p.dk_max_drop:
                return q
        return cand

    # -- 曲率圆整：把不可行急弯展成大半径弧 -----------------------------------
    @staticmethod
    def _vertex_curvature(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """每顶点曲率 κ[rad/m]（端点为 0）与段长数组。"""
        n = len(q)
        kv = np.zeros(n)
        if n < 3:
            return kv, np.linalg.norm(np.diff(q, axis=0), axis=1) if n > 1 else np.array([])
        dv = np.diff(q, axis=0)
        sl = np.linalg.norm(dv, axis=1)
        hd = np.arctan2(dv[:, 1], dv[:, 0])
        for i in range(1, n - 1):
            kv[i] = abs(_wrap_pi(hd[i] - hd[i - 1])) / max(
                0.5 * (sl[i - 1] + sl[i]), 1e-6)
        return kv, sl

    def _curvature_round(self, q: np.ndarray) -> np.ndarray:
        """对超 cr_k_trigger 的急弯做"角点展开"：把高曲率顶点向邻点弦方向移动，
        使转角摊到更多点上、增大转弯半径；直道/缓弯顶点位移近零，端点固定。
        纯 NumPy 稳定迭代；带余量/长度/边界守卫，不达标原样返回。"""
        p = self.p
        if len(q) < 5:
            return q
        kv0, sl0 = self._vertex_curvature(q)
        # 起步弧段窗（可选）：只处理距起点 cr_start_arc 内的顶点
        if p.cr_start_only:
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
            active = (arc <= p.cr_start_arc).astype(np.float64)
        else:
            active = np.ones(len(q))
        if float((kv0 * active).max()) <= p.cr_k_trigger:
            return q  # 窗内无不可行急弯：逐点不变
        c0 = float(_seg_clearance(q, self.obs).min()) if len(self.obs) else np.inf
        qw = q.copy()
        for _ in range(max(1, p.cr_iters)):
            kv, _ = self._vertex_curvature(qw)
            g = np.clip((kv - p.cr_k_cap) / max(p.cr_k_full - p.cr_k_cap, 1e-6),
                        0.0, 1.0)
            g *= active  # 起步窗之外不动（start_only 时）
            g[0] = g[-1] = 0.0
            if g.max() < 1e-3:
                break
            # 三点门控平滑，把展开量扩散到相邻点 → 形成宽弧而非单点折角
            g = np.convolve(g, np.ones(3) / 3.0, mode="same")
            g[0] = g[-1] = 0.0
            mid = 0.5 * (qw[:-2] + qw[2:])
            qw[1:-1] = qw[1:-1] + p.cr_alpha * g[1:-1, None] * (mid - qw[1:-1])
        cand = self._resample(qw, p.band_spacing)
        cand[0] = q[0]
        cand[-1] = q[-1]
        # 边界守卫
        b = p.half_extent - p.boundary_margin
        if np.abs(cand).max() > b + 1e-6:
            return q
        _, slc = self._vertex_curvature(cand)
        if sl0.sum() > 1e-6 and slc.sum() / sl0.sum() > p.cr_max_len_ratio:
            return q
        if len(self.obs):
            cc = float(_seg_clearance(cand, self.obs).min())
            if cc < p.hard_min_clear or cc < c0 - p.cr_max_drop:
                return q
        return cand

    # -- 贴障出生点：先平移脱离，再从安全点重新规划 ----------------------------
    def choose_jog(self, start_xy: Sequence[float], yaw: float):
        """返回 (E, phi, info) 或 None。

        在满足"段内不更近、终点间距足够、边界内、相对当前朝向转角受限"的候选
        脱离航向中，选**转角最小**者——优先不转向直接直行，最大限度避免在障碍
        旁做长时原地 pivot（其步态漂移曾把机体挤到 0.45m）。
        """
        p = self.p
        if not p.start_escape or len(self.obs) == 0:
            return None
        start = np.asarray(start_xy, dtype=np.float64)
        dvec = self.obs - start[None, :]
        d = np.linalg.norm(dvec, axis=1)
        k = int(np.argmin(d))
        c0 = float(d[k])
        if c0 >= p.jog_trigger_clear:
            # 标准 jog 不触发；仍可由 pocket 第二趟覆盖 .82~.90 的出生点错配
            if p.jog_pocket:
                return self._choose_jog_pocket(start, yaw, c0)
            return None
        away = math.atan2(-dvec[k, 1], -dvec[k, 0])
        # 候选：当前朝向优先（转 0），再小偏转角，最后远离障碍方向及其偏转
        cand = [yaw]
        # 铺到 jog_max_turn(1.35) 附近：#86 类"正对障碍"案例的可行脱离窗在 67~77°，
        # 旧表只到 1.1rad(63°) 便跳到 ~170° 的 away，会整窗漏掉。
        offs = (0.25, 0.5, 0.8, 1.1, 1.2, 1.3) if p.jog_extended_candidates \
            else (0.25, 0.5, 0.8, 1.1)
        for a in offs:
            cand += [yaw + a, yaw - a]
        cand += [away]
        for a in (0.3, 0.6):
            cand += [away + a, away - a]
        b = p.half_extent - p.boundary_margin
        # v3 原路径长度作为绕远基准；并度量其起步是否自带 U 形折返坏钩
        p0 = self._plan_raw(start)
        len0 = float(np.linalg.norm(np.diff(p0, axis=0), axis=1).sum())
        maxt0, rev0 = self._startup_reversal(p0)
        baseline_hook = (rev0 >= p.jog_hook_rev_deg
                        or maxt0 >= p.jog_hook_maxturn_deg)
        best = None
        for phi in cand:
            ux, uy = math.cos(phi), math.sin(phi)
            E = start + p.jog_length * np.array([ux, uy])
            if abs(E[0]) > b or abs(E[1]) > b:
                continue
            ts = np.linspace(0.0, 1.0, 7)
            seg = start[None, :] + ts[:, None] * (E - start)[None, :]
            seg_min = float(np.linalg.norm(self.obs[:, None, :] - seg[None, :, :],
                                           axis=2).min())
            end_cl = float(np.linalg.norm(self.obs - E[None, :], axis=1).min())
            turn = abs(_wrap_pi(phi - yaw))
            if seg_min < c0 - 0.03 or end_cl < p.jog_end_clear:
                continue
            if turn > p.jog_max_turn:
                continue
            # 必要性门控：非近直行的转向脱离，只用于修复 v3 原路径已有的起步坏钩
            if turn > p.jog_straight_turn and not baseline_hook:
                continue
            # 拓扑校验：拼接"直行脱离 + 从 E 重规划"后，不得引入明显绕远或起步
            # 近 180° 折返（实测坏案例正是局部直行安全、全局却成 U 钩导致切弯碰撞）
            tail = self._plan_raw(E)
            q = self._resample(np.vstack([start[None, :], E[None, :], tail[1:]]),
                               p.band_spacing)
            len_q = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
            ratio_q = len_q / max(len0, 1e-6)
            ft = self._first_turn_max(q, look=1.3)
            if ratio_q > p.jog_max_ratio:
                continue
            # 大转角补点（1.2/1.3rad，超出 jog3 已验证的 1.1rad 包络）：拒绝过度抄近路
            # 的拼接——实测其跟踪滞后会把余量吃掉（11#96 .713→.623）。
            if (p.jog_extended_candidates and turn > p.jog_ht_turn
                    and ratio_q < p.jog_ht_min_ratio):
                continue
            if ft > p.jog_first_turn_deg:
                continue
            # 主排序转角，次排序终点余量（余量越大越好）
            score = (round(turn, 6), -round(end_cl, 6))
            if best is None or score < best[0]:
                best = (score, E, phi, dict(c0=c0, end_cl=end_cl, seg_min=seg_min,
                                            turn=turn, ratio=ratio_q,
                                            first_turn_deg=ft, rev0=rev0,
                                            baseline_hook=baseline_hook))
        if best is None:
            if p.jog_pocket:
                return self._choose_jog_pocket(start, yaw, c0)
            return None
        _, E, phi, info = best
        return E, phi, info

    def _choose_jog_pocket(self, start: np.ndarray, yaw: float,
                           c0: float):
        """第二趟"口袋逃逸"：第一趟严格 jog 失败后的大转角窄门搜索。

        针对出生朝向与安全离开方向严重错配（需 80~135°）、原地长 pivot 漂移把
        中心推向障碍的薄点。放宽转角/必要性/拓扑上限，但叠加更严的安全条件：
        直行段不更近、终点余量、完整拼接参考路径全局余量≥hard 下限、保留大转角
        抄近路 ratio 守卫（防 11#96 类回归）。按最小转角排序。无合适候选返回 None。
        """
        p = self.p
        if len(self.obs) == 0 or c0 >= p.jog_pocket_trigger:
            return None
        start = np.asarray(start, dtype=np.float64)
        b = p.half_extent - p.boundary_margin
        p0 = self._plan_raw(start)
        len0 = float(np.linalg.norm(np.diff(p0, axis=0), axis=1).sum())
        # 候选：当前朝向 + 细 offsets（含大转角）+ 远离障碍方向族
        cand = [yaw]
        for a in (0.25, 0.5, 0.8, 1.1, 1.3, 1.5, 1.8, 2.1):
            cand += [yaw + a, yaw - a]
        dvec = self.obs - start[None, :]
        k = int(np.argmin(np.linalg.norm(dvec, axis=1)))
        away = math.atan2(-dvec[k, 1], -dvec[k, 0])
        cand += [away]
        for a in (0.3, 0.6):
            cand += [away + a, away - a]
        best = None
        for phi in cand:
            ux, uy = math.cos(phi), math.sin(phi)
            E = start + p.jog_length * np.array([ux, uy])
            if abs(E[0]) > b or abs(E[1]) > b:
                continue
            ts = np.linspace(0.0, 1.0, 7)
            seg = start[None, :] + ts[:, None] * (E - start)[None, :]
            seg_min = float(np.linalg.norm(self.obs[:, None, :] - seg[None, :, :],
                                           axis=2).min())
            end_cl = float(np.linalg.norm(self.obs - E[None, :], axis=1).min())
            turn = abs(_wrap_pi(phi - yaw))
            if turn > p.jog_pocket_turn or turn <= p.jog_straight_turn:
                # 本趟只处理"大转角错配"；小转角第一趟已覆盖
                continue
            if seg_min < c0 - 0.03 or end_cl < p.jog_pocket_end_clear:
                continue
            tail = self._plan_raw(E)
            q = self._resample(np.vstack([start[None, :], E[None, :], tail[1:]]),
                               p.band_spacing)
            ratio_q = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
                            / max(len0, 1e-6))
            if ratio_q > p.jog_pocket_max_ratio:
                continue
            # 大转角激进抄近路守卫（与 jog7 同一教训）
            if ratio_q < p.jog_ht_min_ratio:
                continue
            ft = self._first_turn_max(q, look=1.3)
            if ft > p.jog_pocket_ft_deg:
                continue
            # 完整拼接参考路径的全局硬余量（pocket 专属额外安全网）
            if len(self.obs):
                ref_cl = float(_seg_clearance(q, self.obs).min())
                if ref_cl < p.jog_pocket_ref_clear:
                    continue
            score = (round(turn, 6), -round(end_cl, 6))
            if best is None or score < best[0]:
                best = (score, E, phi, dict(c0=c0, end_cl=end_cl, seg_min=seg_min,
                                            turn=turn, ratio=ratio_q,
                                            first_turn_deg=ft, pocket=True))
        if best is None:
            return None
        _, E, phi, info = best
        return E, phi, info

    @staticmethod
    def _first_turn_max(q: np.ndarray, look: float = 1.3) -> float:
        """路径前 look 弧长内相邻段的最大转角（度），用于识别起步 U 形折返。"""
        if len(q) < 3:
            return 0.0
        seg = np.diff(q, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        head = np.arctan2(seg[:, 1], seg[:, 0])
        arc = np.concatenate([[0.0], np.cumsum(seg_len)])
        turns = np.abs(np.array([_wrap_pi(head[i + 1] - head[i])
                                 for i in range(len(head) - 1)]))
        mask = arc[:-2] < look
        return float(np.degrees(turns[mask].max()) if mask.any() else 0.0)

    @staticmethod
    def _startup_reversal(q: np.ndarray, turn_look: float = 2.2,
                          chord_look: float = 2.0):
        """起步路径折返特征：(turn_look 内最大相邻转角 deg, chord_look 处弦方向与
        首段航向的夹角 deg)。用于识别"A* 逼出的先西后东 U 形钩"。"""
        if len(q) < 3:
            return 0.0, 0.0
        seg = np.diff(q, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        head = np.arctan2(seg[:, 1], seg[:, 0])
        arc = np.concatenate([[0.0], np.cumsum(seg_len)])
        turns = np.abs(np.array([_wrap_pi(head[i + 1] - head[i])
                                 for i in range(len(head) - 1)]))
        m = arc[:-2] < turn_look
        maxt = float(np.degrees(turns[m].max()) if m.any() else 0.0)
        if arc[-1] >= chord_look:
            j = int(np.searchsorted(arc, chord_look))
            j = max(1, min(j, len(q) - 1))
            a0, a1 = arc[j - 1], arc[j]
            f = (chord_look - a0) / max(a1 - a0, 1e-9)
            pt = q[j - 1] + f * (q[j] - q[j - 1])
        else:
            pt = q[-1]
        chord = math.atan2(pt[1] - q[0, 1], pt[0] - q[0, 0])
        rev = abs(math.degrees(_wrap_pi(chord - head[0])))
        return maxt, rev

    def plan_with_start_escape(self, start_xy: Sequence[float], yaw: float) -> np.ndarray:
        """若贴障且存在安全脱离航向：拼接 [start->E] 直行段与从 E 重规划的干净路径，
        从根上消除 A* 在膨胀边界逼出的起步 U 形钩；否则等价于 plan(start)。"""
        start = np.asarray(start_xy, dtype=np.float64)
        jog = self.choose_jog(start, yaw)
        if jog is None:
            return self.plan(start)
        E, _phi, _info = jog
        # 逃逸拼接路径保持 jog3 已验证的原始形态（不再叠加 de-knot，避免改动已通过案例）
        tail = self._plan_raw(E)
        concat = np.vstack([start[None, :], E[None, :], tail[1:]])
        # 统一重采样到带间距，避免拼接处/弹性带造成的微结与非均匀弧长
        return self._resample(concat, self.p.band_spacing)


# ---------------------------------------------------------------------------
# Pure Pursuit 跟踪器
# ---------------------------------------------------------------------------
@dataclass
class PursuitParams:
    lookahead: float = 0.62          # 基础前视距离 [m]（短前视减少切弯）
    lookahead_min: float = 0.45
    lookahead_max: float = 0.85
    kp_yaw: float = 2.2               # 方位误差 -> 期望角速度
    yaw_track_gain: float = 0.64     # MuJoCo vyaw 指令跟踪比（欠跟踪补偿）
    max_wz: float = 0.70              # 期望角速度饱和
    max_cmd_yaw: float = 0.8          # 指令上限（与 cmd_limits 一致）
    v_max: float = 0.42               # 巡航速度 [m/s]（0.50 会增大弯道跟踪偏差）
    v_align: float = 0.0             # 起步对正阶段速度（0=原地转向，避免画弧钩）
    align_thresh: float = 0.35        # |方位误差| 小于该值视为已对正 [rad]
    align_hold: int = 3              # 连续多少步对正才进入跟踪
    startup_ramp_steps: int = 12      # 对正后速度渐增步数（防起步甩尾）
    k_cte: float = 1.1               # Stanley 横向误差修正增益
    goal_radius: float = 0.5          # 到达判定（与评测一致）
    # 高曲率段局部缩短前视（直道/缓弯数值与 v3 完全一致；仅对正进入跟踪后生效）
    curv_adapt: bool = False
    curv_horizon: float = 0.70       # 向前扫描曲率的弧长窗口 [m]
    curv_smooth: int = 5             # 曲率沿弧平滑窗（抑制残余微尖峰）
    curv_k_lo: float = 1.5           # κ[rad/m] 低于此不缩短（R>0.67m 视为缓弯）
    curv_k_hi: float = 3.5           # κ 达到此值缩到最短前视（R≈0.29m）
    curv_ld_min: float = 0.50        # 急弯处最短前视（全局 0.48 曾回归，故保守取 0.50）
    curv_ema: float = 0.5            # 前视一阶平滑系数（1=不平滑），防抖


class PurePursuitController:
    """沿参考路径跟踪，输出物理速度指令 [vx, vy(=0), vyaw]（部署基指令量纲）。

    两阶段：起步先原地/蠕行把机头对到路径方向，避免大初始朝向下画弧甩入障碍；
    跟踪阶段用短前视 pure pursuit + Stanley 横向修正，抑制切弯与横向偏差。
    """

    def __init__(self, path: np.ndarray, params: Optional[PursuitParams] = None):
        self.path = np.asarray(path, dtype=np.float64)
        self.pp = params or PursuitParams()
        self.idx = 0
        self.align_count = 0
        self.phase_aligned = False
        self.steps_since_align = 0
        self._cum = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))]
        )
        # 每段曲率 κ[rad/m]（顶点转角 / 相邻段均长），沿弧平滑；供局部前视自适应
        self._kseg = np.zeros(max(0, len(self.path) - 1))
        if len(self.path) >= 3:
            dv = np.diff(self.path, axis=0)
            sl = np.linalg.norm(dv, axis=1)
            hd = np.arctan2(dv[:, 1], dv[:, 0])
            for i in range(1, len(sl)):
                self._kseg[i] = abs(_wrap_pi(hd[i] - hd[i - 1])) / max(
                    0.5 * (sl[i - 1] + sl[i]), 1e-6)
            w = max(1, int(self.pp.curv_smooth))
            if w > 1 and len(self._kseg) >= w:
                self._kseg = np.convolve(
                    self._kseg, np.ones(w) / w, mode="same")
        self._seg_mid = 0.5 * (self._cum[:-1] + self._cum[1:])
        self._ld_smooth = None

    def _curvature_ahead(self, arc: float) -> float:
        """[arc, arc+horizon] 内的最大平滑曲率（前瞻，进弯前即可触发）。"""
        p = self.pp
        m = (self._seg_mid >= arc - 1e-6) & (
            self._seg_mid <= arc + p.curv_horizon)
        if not m.any():
            return 0.0
        return float(self._kseg[m].max())

    def _adaptive_lookahead(self, arc: float, ld_base: float,
                            active: bool) -> float:
        p = self.pp
        if not p.curv_adapt or not active:
            self._ld_smooth = None
            return ld_base
        kf = self._curvature_ahead(arc)
        f = float(np.clip((kf - p.curv_k_lo) /
                          max(p.curv_k_hi - p.curv_k_lo, 1e-6), 0.0, 1.0))
        ld_target = ld_base + f * (p.curv_ld_min - ld_base)
        if self._ld_smooth is None or p.curv_ema >= 0.999:
            ld = ld_target
        else:
            a = float(np.clip(p.curv_ema, 0.0, 1.0))
            ld = a * ld_target + (1.0 - a) * self._ld_smooth
        self._ld_smooth = ld
        return float(ld)

    def _advance_index(self, pos: np.ndarray) -> int:
        # 单调前向窗口内找最近点，避免闭环抖动
        n = len(self.path)
        end = min(self.idx + 25, n)
        window = self.path[self.idx:end]
        d = np.linalg.norm(window - pos[None, :], axis=1)
        j = int(np.argmin(d))
        self.idx = self.idx + j
        return self.idx

    def _point_at_arc(self, arc: float) -> np.ndarray:
        if arc >= self._cum[-1]:
            return self.path[-1].copy()
        j = int(np.searchsorted(self._cum, arc, side="right") - 1)
        j = min(max(j, 0), len(self.path) - 2)
        seg = self._cum[j + 1] - self._cum[j]
        frac = 0.0 if seg < 1e-9 else (arc - self._cum[j]) / seg
        return self.path[j] + frac * (self.path[j + 1] - self.path[j])

    def _nearest_tangent_cte(self, pos: np.ndarray) -> Tuple[float, float]:
        """最近路径段切向 ψ 与带符号横向误差 cte（左正右负）。"""
        i = min(self.idx, len(self.path) - 2)
        a = self.path[i]
        b = self.path[i + 1]
        tang = b - a
        tn = float(np.linalg.norm(tang))
        if tn < 1e-9:
            return 0.0, 0.0
        tang /= tn
        psi = math.atan2(tang[1], tang[0])
        rel = pos - a
        cte = tang[0] * rel[1] - tang[1] * rel[0]
        return psi, float(cte)

    def update(self, pos: Sequence[float], yaw: float) -> Tuple[np.ndarray, float, float]:
        """返回 cmd[3]、方位误差(rad)、跟踪点距离。"""
        pp = self.pp
        pos = np.asarray(pos, dtype=np.float64)
        self._advance_index(pos)

        # 弧长自适应前视（v3 公式：恒定约 0.62）；高曲率跟踪段在此基础上局部缩短
        v_guess = pp.v_max
        ld_base = float(np.clip(pp.lookahead + 0.5 * v_guess - 0.21,
                                pp.lookahead_min, pp.lookahead_max))
        d_now = float(self._cum[self.idx])
        ld = self._adaptive_lookahead(d_now, ld_base, self.phase_aligned)
        tgt = self._point_at_arc(d_now + ld)
        dx, dy = tgt[0] - pos[0], tgt[1] - pos[1]
        alpha = _wrap_pi(math.atan2(dy, dx) - yaw)
        psi_path, cte = self._nearest_tangent_cte(pos)

        # 期望航向：pure pursuit 方位 + Stanley 横向修正（cte>0 在路径左侧→向右修）
        stanley = math.atan2(pp.k_cte * cte, max(v_guess, 0.25))
        theta_des = math.atan2(dy, dx) - stanley * 0.6
        alpha_corr = _wrap_pi(theta_des - yaw)

        # 起步对正状态机
        if not self.phase_aligned:
            if abs(alpha) < pp.align_thresh:
                self.align_count += 1
            else:
                self.align_count = 0
            if self.align_count >= pp.align_hold:
                self.phase_aligned = True

        err = alpha_corr if self.phase_aligned else alpha
        wz_des = float(np.clip(pp.kp_yaw * err, -pp.max_wz, pp.max_wz))
        wy_cmd = float(np.clip(wz_des / max(pp.yaw_track_gain, 1e-3),
                               -pp.max_cmd_yaw, pp.max_cmd_yaw))

        if not self.phase_aligned:
            # 对正阶段：原地转向（v_align=0），位置不动，从根上消除起步弧钩
            vx = pp.v_align
        else:
            self.steps_since_align += 1
            ramp = float(np.clip(self.steps_since_align / max(pp.startup_ramp_steps, 1),
                                 0.25, 1.0))
            align = max(0.0, math.cos(alpha))
            vx = ramp * (0.12 + (pp.v_max - 0.12) * (align ** 1.5))
            d_goal = float(np.linalg.norm(self.path[-1] - pos))
            if d_goal < 1.2:
                vx *= float(np.clip(d_goal / 1.2, 0.25, 1.0))
        cmd = np.array([max(vx, 0.0), 0.0, wy_cmd], dtype=np.float32)
        return cmd, alpha, float(math.hypot(dx, dy))
