# Hydraulic Sim Engine

A Python-based hydraulic system simulation framework. Models fluid flow, pressure distribution, and component behavior in closed-loop hydraulic circuits.

## Features

- **Pipe Network Solver** - Hardy-Cross and Newton-Raphson methods for steady-state flow analysis
- **Component Library** - Pumps, valves (directional/proportional/relief), cylinders, accumulators, filters
- **Transient Analysis** - Water hammer / pressure surge simulation using method of characteristics
- **Cavitation Detection** - Identify regions where pressure drops below vapor pressure
- **Heat Transfer** - Oil temperature rise, cooler sizing, and thermal equilibrium modeling
- **PID Controller** - Closed-loop position/pressure/flow control simulation
- **MATLAB-Style Visualization** - Pressure contours, flow vectors, Bode plots

## Quick Start

```bash
pip install -r requirements.txt
python simulate.py --circuit examples/simple_cylinder.json --duration 10.0
python simulate.py --circuit examples/double_acting.json --control pid
```

## Example Circuit

```
        +--------+
   Pump-|4/3 DCV +---Cylinder A
        |        |
        +---+----+
            |
         Relief Valve -- Tank
```

## Project Structure

```
.
+-- simulate.py              # Main simulation runner
+-- network.py               # Pipe network solver
+-- components/              # Hydraulic component models
|   +-- pump.py
|   +-- valve.py
|   +-- cylinder.py
|   +-- accumulator.py
+-- solvers/                 # Numerical solvers
|   +-- steady_state.py
|   +-- transient.py
+-- controllers/
|   +-- pid.py
+-- examples/
|   +-- simple_cylinder.json
|   +-- double_acting.json
+-- tests/
    +-- test_network.py
```

## License

MIT - see [LICENSE](LICENSE).