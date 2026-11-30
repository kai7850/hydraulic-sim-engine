"""simulate.py 单元测试：管阻模型、解析解、守恒性与收敛性。"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulate import (  # noqa: E402
    Edge, Network, flow, dflow, solve, check_conservation,
    case_series, case_parallel, case_bridge, build_cases,
)


class TestModel(unittest.TestCase):
    def test_flow_turbulent(self):
        self.assertAlmostEqual(flow(4.0, 0.02, "turbulent"), math.sqrt(4.0 / 0.02))
        self.assertAlmostEqual(flow(-4.0, 0.02, "turbulent"), -math.sqrt(4.0 / 0.02))
        self.assertEqual(flow(0.0, 0.02, "turbulent"), 0.0)

    def test_flow_laminar(self):
        self.assertAlmostEqual(flow(4.0, 0.02, "laminar"), 200.0)
        self.assertAlmostEqual(flow(-4.0, 0.02, "laminar"), -200.0)

    def test_dflow_matches_numeric_gradient(self):
        for model in ("turbulent", "laminar"):
            dp, R, eps = 2.0, 0.03, 1e-5
            numeric = (flow(dp + eps, R, model) - flow(dp - eps, R, model)) / (2 * eps)
            self.assertAlmostEqual(dflow(dp, R, model), numeric, places=5)

    def test_edge_validation(self):
        with self.assertRaises(ValueError):
            Edge("bad", 0, 1, 0.0)
        with self.assertRaises(ValueError):
            Edge("bad", 1, 1, 0.1)

    def test_network_validation(self):
        with self.assertRaises(ValueError):
            Network("x", 2, [Edge("e", 0, 1, 0.1)], {}, model="weird")
        with self.assertRaises(ValueError):
            Network("x", 2, [Edge("e", 0, 1, 0.1)], {})
        with self.assertRaises(ValueError):
            Network("x", 2, [Edge("e", 0, 5, 0.1)], {0: 10.0})

    def test_build_cases_names(self):
        self.assertEqual([n.name for n in build_cases()],
                         ["series", "parallel", "bridge"])


class TestSeries(unittest.TestCase):
    def test_turbulent_analytic(self):
        sol = solve(case_series("turbulent"))
        self.assertTrue(sol.converged)
        self.assertAlmostEqual(sol.pressures[1], 6.0, places=6)
        self.assertAlmostEqual(sol.flows["e_in"], math.sqrt(200.0), places=6)
        self.assertAlmostEqual(sol.flows["e_in"], sol.flows["e_out"], places=9)

    def test_laminar_analytic(self):
        sol = solve(case_series("laminar"))
        self.assertTrue(sol.converged)
        self.assertAlmostEqual(sol.pressures[1], 6.0, places=6)
        self.assertAlmostEqual(sol.flows["e_in"], 200.0, places=6)

    def test_fixed_pressures_unchanged(self):
        sol = solve(case_series())
        self.assertEqual(sol.pressures[0], 10.0)
        self.assertEqual(sol.pressures[2], 0.0)


class TestParallel(unittest.TestCase):
    def test_turbulent_ratio(self):
        sol = solve(case_parallel("turbulent"))
        self.assertTrue(sol.converged)
        self.assertAlmostEqual(sol.flows["e_a"] / sol.flows["e_b"], 2.0, places=6)

    def test_laminar_ratio(self):
        sol = solve(case_parallel("laminar"))
        self.assertTrue(sol.converged)
        self.assertAlmostEqual(sol.flows["e_a"] / sol.flows["e_b"], 4.0, places=6)

    def test_feed_equals_branches(self):
        sol = solve(case_parallel())
        self.assertAlmostEqual(sol.flows["e_feed"],
                               sol.flows["e_a"] + sol.flows["e_b"], places=8)

    def test_models_give_different_split(self):
        t = solve(case_parallel("turbulent"))
        l = solve(case_parallel("laminar"))
        self.assertGreater(abs(t.flows["e_a"] / t.flows["e_b"]
                               - l.flows["e_a"] / l.flows["e_b"]), 1.5)


class TestBridge(unittest.TestCase):
    def test_converged_and_conservation(self):
        net = case_bridge()
        sol = solve(net)
        self.assertTrue(sol.converged)
        self.assertLess(sol.max_residual, 1e-8)
        for v in check_conservation(net, sol).values():
            self.assertLess(abs(v), 1e-8)

    def test_different_initial_pressure_same_solution(self):
        net = case_bridge()
        a = solve(net, init_pressure=1.0)
        b = solve(net, init_pressure=9.0)
        self.assertTrue(np.allclose(a.pressures, b.pressures, atol=1e-7))
        for k in a.flows:
            self.assertAlmostEqual(a.flows[k], b.flows[k], places=7)

    def test_history_decreases(self):
        sol = solve(case_bridge())
        self.assertGreater(len(sol.history), 2)
        self.assertLess(sol.history[-1], sol.history[0])
        self.assertTrue(all(sol.history[i + 1] <= sol.history[i] * 1.0000001
                            for i in range(len(sol.history) - 1)))

    def test_source_supply_equals_return(self):
        net = case_bridge()
        sol = solve(net)
        supply = sol.flows["e1"] + sol.flows["e2"]
        self.assertAlmostEqual(supply, sol.flows["e6"], places=8)

    def test_global_balance_sums_to_zero(self):
        net = case_bridge()
        sol = solve(net)
        self.assertAlmostEqual(sum(sol.node_balance.values()), 0.0, places=8)


class TestExternalDemand(unittest.TestCase):
    def test_withdrawal_increases_pump_supply(self):
        """从中间节点抽走 5 L/min，泵供油量应相应增加。"""
        base = case_parallel()
        net = Network("parallel_with_load", base.n_nodes, base.edges,
                      dict(base.fixed_pressures), {1: -5.0}, model="turbulent")
        sol = solve(net)
        self.assertTrue(sol.converged)
        self.assertAlmostEqual(sol.flows["e_feed"],
                               sol.flows["e_a"] + sol.flows["e_b"] + 5.0, places=7)
        self.assertAlmostEqual(sol.node_balance[1], 0.0, places=8)
        plain = solve(case_parallel())
        self.assertGreater(sol.flows["e_feed"], plain.flows["e_feed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
