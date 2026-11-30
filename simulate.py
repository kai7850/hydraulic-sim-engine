"""
液压管网稳态求解
================

给定管网拓扑（节点、管段、恒压源、负载），求各节点压力与各支路流量。
采用节点压力法 + Newton-Raphson，并额外提供线性阻力模型做对照，
用来说明「液压管路的压降按流量平方走」这件事会怎样改变流量分配。

物理模型
--------
每条管段连接节点 i、j，压差 dp = p_i - p_j，流量 q_{ij}（正表示 i -> j）：

    湍流（默认，平方阻力）： dp = R * q * |q|
                              q = sign(dp) * sqrt(|dp| / R)
    层流（线性阻力）：       dp = R * q
                              q = dp / R

每个非恒压节点满足连续性：Σ_j q_ij = d_i，其中 d_i 是外部注入流量
（正表示向管网注油、负表示从管网抽油，例如液压缸消耗）。
恒压节点（泵源、油箱）的压力已知，其流量由解自动给出，不进方程组。

单位：压力 bar、流量 L/min、阻力 R 分别为 bar/(L/min)^2 与 bar/(L/min)。

适用边界
--------
稳态、不可压缩、等温；不计管路容性/惯性、油液黏度随温度变化、
泵的特性曲线、阀的动态响应与局部损失。适合方案阶段的流量分配校核，
不是专业液压仿真软件的替代品。

依赖：仅 numpy。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

__all__ = [
    "Edge", "Network", "Solution", "flow", "dflow",
    "solve", "check_conservation",
    "case_series", "case_parallel", "case_bridge", "build_cases",
]

EPS_DP = 1e-4          # 压差下限（bar），防止 sqrt 导数在 dp->0 时发散
MODELS = ("turbulent", "laminar")


# ---------------------------------------------------------------------------
# 元件与网络
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Edge:
    """一段管路。R 恒为正；i -> j 为流量的正方向。"""

    name: str
    i: int
    j: int
    R: float

    def __post_init__(self) -> None:
        if self.R <= 0:
            raise ValueError("管阻 R 必须为正")
        if self.i == self.j:
            raise ValueError("管段两端不能是同一节点")


@dataclass
class Network:
    name: str
    n_nodes: int
    edges: List[Edge]
    fixed_pressures: Dict[int, float]
    demands: Dict[int, float] = field(default_factory=dict)   # 外部注入：正=注油、负=抽油
    model: str = "turbulent"
    note: str = ""

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError("model 只能是 %s" % (MODELS,))
        if not self.fixed_pressures:
            raise ValueError("至少要有一个恒压节点，否则压力没有基准")
        for e in self.edges:
            if not (0 <= e.i < self.n_nodes and 0 <= e.j < self.n_nodes):
                raise ValueError("管段 %s 的节点编号越界" % e.name)
        for n in self.demands:
            if not (0 <= n < self.n_nodes):
                raise ValueError("需求节点编号越界")

    @property
    def unknown_nodes(self) -> List[int]:
        return [i for i in range(self.n_nodes) if i not in self.fixed_pressures]


@dataclass
class Solution:
    converged: bool
    iterations: int
    pressures: np.ndarray               # (n_nodes,)
    flows: Dict[str, float]             # edge.name -> q (L/min)
    node_balance: Dict[int, float]      # 净流出 - demand（含恒压节点）
    max_residual: float
    history: List[float]                # 每次迭代的 max|残差|


# ---------------------------------------------------------------------------
# 管阻模型
# ---------------------------------------------------------------------------

def flow(dp: float, R: float, model: str = "turbulent") -> float:
    """给定压差求支路流量（统一返回原生 float，便于打印与 JSON 导出）。"""
    if model == "laminar":
        return float(dp / R)
    return float(math.copysign(math.sqrt(abs(dp) / R), dp)) if dp != 0 else 0.0


def dflow(dp: float, R: float, model: str = "turbulent") -> float:
    """dq/d(压差)，用于组装 Newton 雅可比。"""
    if model == "laminar":
        return 1.0 / R
    return 1.0 / (2.0 * math.sqrt(R * max(abs(dp), EPS_DP)))


# ---------------------------------------------------------------------------
# 求解器
# ---------------------------------------------------------------------------

def solve(net: Network, tol: float = 1e-10, max_iter: int = 80,
          init_pressure: float | None = None) -> Solution:
    """
    节点压力法 Newton-Raphson。带步长线搜索，残差不降就把步长减半。
    返回压力、支路流量、节点平衡量与收敛历史。
    """
    unknown = net.unknown_nodes
    m = len(unknown)
    idx = {node: k for k, node in enumerate(unknown)}
    fixed_vals = list(net.fixed_pressures.values())
    p0 = (sum(fixed_vals) / len(fixed_vals)
          if init_pressure is None else float(init_pressure))

    p = np.full(net.n_nodes, p0, dtype=float)
    for node, val in net.fixed_pressures.items():
        p[node] = val

    def residual_vec(press: np.ndarray, want_jac: bool = False):
        f = np.zeros(m, dtype=float)
        J = np.zeros((m, m), dtype=float) if want_jac else None
        for e in net.edges:
            dp = press[e.i] - press[e.j]
            q = flow(dp, e.R, net.model)
            if e.i in idx:
                f[idx[e.i]] += q
            if e.j in idx:
                f[idx[e.j]] -= q
            if want_jac:
                g = dflow(dp, e.R, net.model)
                ii, jj = idx.get(e.i), idx.get(e.j)
                if ii is not None:
                    J[ii, ii] += g
                    if jj is not None:
                        J[ii, jj] -= g
                if jj is not None:
                    J[jj, jj] += g
                    if ii is not None:
                        J[jj, ii] -= g
        for node, d in net.demands.items():
            if node in idx:
                f[idx[node]] -= d
        return f, J

    history: List[float] = []
    converged = False
    iterations = 0

    if m == 0:                              # 全是恒压节点，直接算流量
        f = np.zeros(0)
        converged = True
    else:
        for it in range(1, max_iter + 1):
            iterations = it
            f, J = residual_vec(p, want_jac=True)
            res = float(np.max(np.abs(f))) if m else 0.0
            history.append(res)
            if res < tol:
                converged = True
                break
            try:
                step = np.linalg.solve(J, -f)
            except np.linalg.LinAlgError:
                break
            alpha = 1.0
            accepted = False
            for _ in range(30):
                trial = p.copy()
                trial[unknown] += alpha * step
                f_trial, _ = residual_vec(trial, want_jac=False)
                if float(np.max(np.abs(f_trial))) < res:
                    p = trial
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

    # 由最终压力算支路流量与节点平衡
    flows: Dict[str, float] = {}
    balance = {i: 0.0 for i in range(net.n_nodes)}
    for e in net.edges:
        dp = p[e.i] - p[e.j]
        q = flow(dp, e.R, net.model)
        flows[e.name] = q
        balance[e.i] += q
        balance[e.j] -= q
    for node, d in net.demands.items():
        balance[node] -= d

    final_f, _ = residual_vec(p, want_jac=False)
    max_res = float(np.max(np.abs(final_f))) if m else 0.0
    return Solution(
        converged=converged,
        iterations=iterations,
        pressures=p,
        flows=flows,
        node_balance=balance,
        max_residual=max_res,
        history=history,
    )


def check_conservation(net: Network, sol: Solution) -> Dict[int, float]:
    """返回每个未知节点的连续性残差，理想情况应接近 0。"""
    return {n: sol.node_balance[n] for n in net.unknown_nodes}


# ---------------------------------------------------------------------------
# 三个算例
# ---------------------------------------------------------------------------

def case_series(model: str = "turbulent") -> Network:
    """两段串联：源 10 bar -> 中间节点 -> 油箱 0 bar。有严格解析解。"""
    return Network(
        name="series",
        n_nodes=3,
        edges=[Edge("e_in", 0, 1, 0.02), Edge("e_out", 1, 2, 0.03)],
        fixed_pressures={0: 10.0, 2: 0.0},
        model=model,
        note="两段串联，R1=0.02 / R2=0.03，可解析求流量与中间压力",
    )


def case_parallel(model: str = "turbulent") -> Network:
    """主管 + 两条并联支管。分流比只取决于阻力比，与中间压力无关。"""
    return Network(
        name="parallel",
        n_nodes=3,
        edges=[Edge("e_feed", 0, 1, 0.01),
               Edge("e_a", 1, 2, 0.02),
               Edge("e_b", 1, 2, 0.08)],
        fixed_pressures={0: 10.0, 2: 0.0},
        model=model,
        note="两条并联支管 R=0.02 / 0.08，湍流分流比应为 sqrt(0.08/0.02)=2",
    )


def case_bridge(model: str = "turbulent") -> Network:
    """桥式环网：含跨接支路，无解析解，靠守恒与多初值一致性验证。"""
    return Network(
        name="bridge",
        n_nodes=5,
        edges=[Edge("e1", 0, 1, 0.02),
               Edge("e2", 0, 2, 0.03),
               Edge("e3", 1, 2, 0.05),
               Edge("e4", 1, 3, 0.02),
               Edge("e5", 2, 3, 0.04),
               Edge("e6", 3, 4, 0.01)],
        fixed_pressures={0: 10.0, 4: 0.0},
        model=model,
        note="5 节点桥式环网，含跨接支路 e3",
    )


def build_cases() -> List[Network]:
    return [case_series(), case_parallel(), case_bridge()]
