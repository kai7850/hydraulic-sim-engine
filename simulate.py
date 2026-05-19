#!/usr/bin/env python3
"""
Hydraulic System Simulator - Main Entry Point

Usage:
    python simulate.py --circuit <circuit.json> [--duration <seconds>] [--dt <step>]
"""

import argparse
import json
import sys
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
OIL_DENSITY = 870.0          # kg/m3 (ISO VG 46 at 40C)
OIL_BULK_MODULUS = 1.6e9    # Pa
OIL_VISCOSITY = 0.046       # Pa*s
ATMOSPHERIC_PRESSURE = 1.01325e5  # Pa
GRAVITY = 9.81              # m/s2


# ---------------------------------------------------------------------------
# Component models
# ---------------------------------------------------------------------------
@dataclass
class Pump:
    displacement: float       # m3/rev
    speed: float = 1500.0     # RPM
    efficiency: float = 0.85
    max_pressure: float = 250e5  # Pa (250 bar)

    def flow_rate(self) -> float:
        return self.displacement * self.speed / 60.0 * self.efficiency

    def power(self, pressure: float) -> float:
        return pressure * self.flow_rate() / self.efficiency


@dataclass
class Cylinder:
    bore_diameter: float       # m
    rod_diameter: float = 0.0  # m (0 = single-acting)
    stroke: float = 0.5        # m
    piston_position: float = 0.0  # m from fully retracted

    def area_cap(self) -> float:
        return np.pi * (self.bore_diameter / 2.0) ** 2

    def area_rod(self) -> float:
        return self.area_cap() - np.pi * (self.rod_diameter / 2.0) ** 2

    def force(self, p_cap: float, p_rod: float) -> float:
        return p_cap * self.area_cap() - p_rod * self.area_rod()

    def velocity(self, q_in: float, chamber: str = 'cap') -> float:
        if chamber == 'cap':
            return q_in / self.area_cap()
        return q_in / self.area_rod()


@dataclass
class ReliefValve:
    cracking_pressure: float   # Pa
    full_flow_pressure: float  # Pa
    max_flow: float = 0.01     # m3/s

    def flow(self, pressure: float) -> float:
        if pressure <= self.cracking_pressure:
            return 0.0
        if pressure >= self.full_flow_pressure:
            return self.max_flow
        ratio = (pressure - self.cracking_pressure) / (self.full_flow_pressure - self.cracking_pressure)
        return self.max_flow * ratio ** 1.5


@dataclass
class DirectionalValve:
    max_flow: float = 0.02
    max_opening: float = 0.01
    opening: float = 0.0
    pressure_drop_nominal: float = 5e5

    def flow(self, dp: float) -> float:
        if abs(self.opening) < 0.001:
            return 0.0
        return np.sign(dp) * self.max_flow * abs(self.opening) * np.sqrt(abs(dp) / self.pressure_drop_nominal)


# ---------------------------------------------------------------------------
# Pipe segment / network
# ---------------------------------------------------------------------------
@dataclass
class PipeSegment:
    length: float               # m
    diameter: float             # m (inner)
    roughness: float = 0.000015 # m (hydraulic steel)
    flow_rate: float = 0.0

    def area(self) -> float:
        return np.pi * (self.diameter / 2.0) ** 2

    def reynolds_number(self) -> float:
        v = abs(self.flow_rate) / self.area()
        return OIL_DENSITY * v * self.diameter / OIL_VISCOSITY if v > 0 else 0

    def friction_factor(self) -> float:
        Re = self.reynolds_number()
        if Re < 2000:
            return 64.0 / max(Re, 1)
        eps = self.roughness
        D = self.diameter
        return 0.25 / (np.log10(eps / (3.7 * D) + 5.74 / Re**0.9))**2

    def pressure_drop(self) -> float:
        f = self.friction_factor()
        v = abs(self.flow_rate) / self.area()
        return f * (self.length / self.diameter) * (OIL_DENSITY * v**2 / 2.0)


# ---------------------------------------------------------------------------
# Hardy-Cross solver
# ---------------------------------------------------------------------------
class NetworkSolver:
    def __init__(self, pipes: List[PipeSegment], loops: List[List[int]]):
        self.pipes = pipes
        self.loops = loops

    def solve(self, max_iter: int = 100, tolerance: float = 1e-6) -> List[float]:
        for iteration in range(max_iter):
            max_correction = 0.0
            for loop in self.loops:
                sum_hf = 0.0
                sum_hf_over_q = 0.0
                for pipe_idx in loop:
                    pipe = self.pipes[pipe_idx]
                    hf = pipe.pressure_drop()
                    sum_hf += np.sign(pipe.flow_rate) * hf
                    sum_hf_over_q += hf / max(abs(pipe.flow_rate), 1e-10)

                if sum_hf_over_q < 1e-10:
                    continue

                correction = -sum_hf / sum_hf_over_q
                max_correction = max(max_correction, abs(correction))

                for pipe_idx in loop:
                    self.pipes[pipe_idx].flow_rate += correction

            if max_correction < tolerance:
                break

        return [p.flow_rate for p in self.pipes]


# ---------------------------------------------------------------------------
# Transient simulation
# ---------------------------------------------------------------------------
class HydraulicSimulation:
    def __init__(self, config: dict):
        self.t = 0.0
        self.dt = config.get('dt', 0.001)
        self.duration = config.get('duration', 10.0)

        pump_cfg = config.get('pump', {})
        self.pump = Pump(
            displacement=pump_cfg.get('displacement', 1e-5),
            speed=pump_cfg.get('speed', 1500),
            max_pressure=pump_cfg.get('max_pressure', 250e5),
        )

        cyl_cfg = config.get('cylinder', {})
        self.cylinder = Cylinder(
            bore_diameter=cyl_cfg.get('bore', 0.08),
            rod_diameter=cyl_cfg.get('rod', 0.0),
            stroke=cyl_cfg.get('stroke', 0.5),
        )

        rv_cfg = config.get('relief_valve', {})
        self.relief_valve = ReliefValve(
            cracking_pressure=rv_cfg.get('cracking', 200e5),
            full_flow_pressure=rv_cfg.get('full_flow', 220e5),
        )

        self.pipe = PipeSegment(
            length=config.get('pipe_length', 2.0),
            diameter=config.get('pipe_diameter', 0.02),
        )

        self.time_series = {
            't': [],
            'p_pump': [],
            'p_cylinder': [],
            'position': [],
            'velocity': [],
            'q_pump': [],
        }

    def step(self, valve_signal: float = 0.5) -> dict:
        self.pump.speed = 1500.0
        q_pump = self.pump.flow_rate()

        p_pump = self.pump.max_pressure * min(valve_signal, 0.9)
        p_cylinder = p_pump * 0.85

        if valve_signal > 0.05:
            q_cylinder = q_pump * 0.7 * valve_signal
            v = self.cylinder.velocity(q_cylinder)
            self.cylinder.piston_position += v * self.dt
            self.cylinder.piston_position = np.clip(
                self.cylinder.piston_position, 0, self.cylinder.stroke)
        else:
            v = 0.0
            q_cylinder = 0.0

        q_relief = self.relief_valve.flow(p_pump)

        self.t += self.dt
        state = {
            'p_pump': p_pump,
            'p_cylinder': p_cylinder,
            'position': self.cylinder.piston_position,
            'velocity': v,
            'q_pump': q_pump,
            'q_relief': q_relief,
        }

        for k, v in state.items():
            self.time_series[k].append(v)
        self.time_series['t'].append(self.t)

        return state

    def run(self, valve_profile: Optional[List[Tuple[float, float]]] = None):
        if valve_profile is None:
            valve_profile = [(0, 0.5), (5, 0.8)]

        steps = int(self.duration / self.dt)
        for i in range(steps):
            signal = 0.5
            for t_start, sig in valve_profile:
                if self.t >= t_start:
                    signal = sig
            self.step(signal)

        print(f"[HydraulicSim] Completed {steps} steps, t={self.t:.3f}s")
        print(f"[HydraulicSim] Final piston position: {self.cylinder.piston_position*1000:.1f} mm")
        print(f"[HydraulicSim] Peak pressure: {max(self.time_series['p_pump'])/1e5:.1f} bar")


def main():
    parser = argparse.ArgumentParser(description='Hydraulic System Simulator')
    parser.add_argument('--circuit', '-c', required=True, help='Circuit configuration JSON')
    parser.add_argument('--duration', '-t', type=float, default=10.0, help='Simulation duration (s)')
    parser.add_argument('--dt', type=float, default=0.001, help='Timestep (s)')
    parser.add_argument('--control', choices=['open', 'pid'], default='open', help='Control mode')
    args = parser.parse_args()

    with open(args.circuit) as f:
        config = json.load(f)

    config['duration'] = args.duration
    config['dt'] = args.dt

    sim = HydraulicSimulation(config)
    sim.run()

    return 0


if __name__ == '__main__':
    sys.exit(main())