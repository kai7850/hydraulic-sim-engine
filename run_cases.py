"""
液压管网算例
============

三个算例分别用「湍流平方阻力」与「层流线性阻力」求解，
对照解析解、守恒残差与流量分配差异，并输出管网示意图与收敛曲线。

用法：
    python run_cases.py
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate import (
    Network, build_cases, case_series, case_parallel, case_bridge,
    solve, check_conservation, flow,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
MODELS = ("turbulent", "laminar")

BRIDGE_POS = {
    0: (0.0, 1.0),
    1: (1.0, 1.6),
    2: (1.0, 0.4),
    3: (2.0, 1.0),
    4: (3.0, 1.0),
}


def analytic_checks() -> Dict:
    """能解析求出的量（不依赖求解器），用于对照。"""
    # 串联：dp_total = (R1 + R2) * q^2  /  (R1 + R2) * q
    q_turb = math.sqrt(10.0 / (0.02 + 0.03))
    q_lam = 10.0 / (0.02 + 0.03)
    p_mid = 10.0 * 0.03 / (0.02 + 0.03)
    return {
        "series": {
            "p_node1_bar": p_mid,
            "q_turbulent_Lmin": q_turb,
            "q_laminar_Lmin": q_lam,
        },
        "parallel": {
            "flow_ratio_turbulent": math.sqrt(0.08 / 0.02),
            "flow_ratio_laminar": 0.08 / 0.02,
            "note": "分流比只取决于两支管阻力比，与中间节点压力无关",
        },
    }


def solve_one(net: Network) -> Dict:
    sol = solve(net)
    return {
        "converged": sol.converged,
        "iterations": sol.iterations,
        "max_residual": float(sol.max_residual),
        "pressures": {str(i): round(float(v), 6) for i, v in enumerate(sol.pressures)},
        "flows": {k: round(v, 6) for k, v in sol.flows.items()},
        "node_balance": {str(k): round(v, 9) for k, v in sol.node_balance.items()},
        "conservation_residual": {str(k): round(v, 9)
                                  for k, v in check_conservation(net, sol).items()},
        "history": [float(x) for x in sol.history],
        "_sol": sol,
    }


def plot_network(net: Network, sol, path: str) -> None:
    """桥式管网示意：节点压力、支路流量方向。"""
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for e in net.edges:
        (x0, y0), (x1, y1) = BRIDGE_POS[e.i], BRIDGE_POS[e.j]
        q = sol.flows[e.name]
        ax.plot([x0, x1], [y0, y1], color="#7f8c8d", lw=1.6, zorder=1)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        tx = mx - 0.17 if abs(x1 - x0) < 1e-6 else mx   # 竖直支路把数字挪开
        ax.text(tx, my + 0.09, "%.1f" % q, fontsize=8, color="#c0392b",
                ha="center", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        # 箭头指示流向（负流量则反向）
        a, b = (x0, y0), (x1, y1)
        if q < 0:
            a, b = b, a
        start = (a[0] + 0.38 * (b[0] - a[0]), a[1] + 0.38 * (b[1] - a[1]))
        end = (a[0] + 0.62 * (b[0] - a[0]), a[1] + 0.62 * (b[1] - a[1]))
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2))
    for node, (x, y) in BRIDGE_POS.items():
        fixed = node in net.fixed_pressures
        ax.scatter([x], [y], s=170 if fixed else 110,
                   marker="s" if fixed else "o",
                   c="#e67e22" if fixed else "#2c3e50", zorder=3)
        label = "N%d  %.1f bar" % (node, sol.pressures[node]) if fixed \
            else "N%d  %.2f bar" % (node, sol.pressures[node])
        ax.text(x, y - 0.22, label, ha="center", fontsize=8)
    ax.set_title("Bridge network: node pressures (bar) and branch flows (L/min)")
    ax.set_xlim(-0.4, 3.4); ax.set_ylim(-0.1, 2.2)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_convergence(turb: Dict, lam: Dict, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for label, data, color in (("Turbulent (square law)", turb, "#c0392b"),
                               ("Laminar (linear law)", lam, "#2980b9")):
        h = [max(v, 1e-16) for v in data["history"]]
        ax.semilogy(range(1, len(h) + 1), h, "o-", ms=4, lw=1.6,
                    color=color, label="%s  (%d iters)" % (label, data["iterations"]))
    ax.axhline(1e-10, ls="--", color="#7f8c8d", lw=1.1, label="tolerance 1e-10")
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel("max |node residual| / (L/min)")
    ax.set_title("Convergence on the bridge network")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    analytic = analytic_checks()
    all_results: Dict[str, Dict[str, Dict]] = {}

    print("=" * 90)
    print("液压管网稳态求解：三个算例 × 两种阻力模型")
    print("=" * 90)

    for base in build_cases():
        all_results[base.name] = {}
        for model in MODELS:
            net = Network(base.name, base.n_nodes, base.edges,
                          dict(base.fixed_pressures), dict(base.demands),
                          model=model, note=base.note)
            all_results[base.name][model] = solve_one(net)

        t = all_results[base.name]["turbulent"]
        l = all_results[base.name]["laminar"]
        print("\n算例 %s —— %s" % (base.name, base.note))
        print("  湍流：%d 次迭代收敛，最大残差 %.2e" %
              (t["iterations"], t["max_residual"]))
        print("    节点压力 bar : %s" % t["pressures"])
        print("    支路流量 L/min: %s" % t["flows"])
        print("  层流：%d 次迭代收敛，流量 %s" % (l["iterations"], l["flows"]))

    print("\n" + "=" * 90)
    print("解析对照")
    print("=" * 90)
    s = all_results["series"]
    print("  串联中间节点压力  解析 %.4f | 湍流 %.4f | 层流 %.4f" %
          (analytic["series"]["p_node1_bar"],
           s["turbulent"]["pressures"]["1"], s["laminar"]["pressures"]["1"]))
    print("  串联流量          解析(湍流) %.4f | 计算 %.4f" %
          (analytic["series"]["q_turbulent_Lmin"], s["turbulent"]["flows"]["e_in"]))
    print("  串联流量          解析(层流) %.4f | 计算 %.4f" %
          (analytic["series"]["q_laminar_Lmin"], s["laminar"]["flows"]["e_in"]))
    p = all_results["parallel"]
    for model in MODELS:
        qa, qb = p[model]["flows"]["e_a"], p[model]["flows"]["e_b"]
        ratio = qa / qb
        target = analytic["parallel"]["flow_ratio_" + model]
        print("  %s 并联分流比   解析 %.4f | 计算 %.4f" %
              (model, target, ratio))

    b = all_results["bridge"]
    print("\n桥式环网守恒残差（湍流）：%s" % b["turbulent"]["conservation_residual"])
    print("两种模型下的总供油量 L/min：湍流 %.2f | 层流 %.2f" %
          (sum(b["turbulent"]["flows"][k] for k in ("e1", "e2")),
           sum(b["laminar"]["flows"][k] for k in ("e1", "e2"))))

    # 导出
    def strip(d):
        return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                for k, v in d.items()}
    payload = {
        "description": "液压管网稳态求解：三个算例在平方阻力与线性阻力下的结果",
        "units": {"pressure": "bar", "flow": "L/min",
                  "R_turbulent": "bar/(L/min)^2", "R_laminar": "bar/(L/min)"},
        "analytic": analytic,
        "cases": {name: strip(res) for name, res in all_results.items()},
    }
    with open(os.path.join(RESULTS, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    bridge_net = case_bridge()
    plot_network(bridge_net, b["turbulent"]["_sol"],
                 os.path.join(RESULTS, "fig_network.png"))
    plot_convergence(b["turbulent"], b["laminar"],
                     os.path.join(RESULTS, "fig_convergence.png"))
    print("\n结果已写入 results/ : cases.json, fig_network.png, fig_convergence.png")


if __name__ == "__main__":
    main()
