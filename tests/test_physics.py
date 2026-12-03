"""
Unit tests for the physics engine.
Run with:  python -m pytest tests/ -v
"""
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from config import PhysicsConfig, Config
from physics.world import World
from physics.dynamics import RocketDynamics


def make_dynamics():
    cfg = PhysicsConfig()
    world = World(cfg)
    return RocketDynamics(cfg, world), cfg


def test_thrust_direction_upright():
    dyn, _ = make_dynamics()
    d = dyn.thrust_direction(0.0)
    assert np.allclose(d, [0.0, 1.0])


def test_thrust_direction_tilted():
    dyn, _ = make_dynamics()
    d = dyn.thrust_direction(np.pi / 2)
    assert np.allclose(d, [1.0, 0.0], atol=1e-9)


def test_gravity_points_down():
    dyn, _ = make_dynamics()
    F = dyn.gravity_force(100.0)
    assert F[0] == 0.0 and F[1] < 0.0


def test_drag_opposes_velocity():
    dyn, _ = make_dynamics()
    v = np.array([10.0, -5.0])
    F = dyn.drag_force(v, altitude=100.0)
    # Drag must oppose velocity
    assert np.dot(F, v) < 0.0


def test_fuel_decreases_with_thrust():
    dyn, cfg = make_dynamics()
    state = np.array([0.0, 100.0, 0.0, -5.0, 0.0, 0.0, cfg.fuel_capacity])
    u = np.array([1.0, 0.0])
    s1 = dyn.step(state, u)
    assert s1[6] < state[6]


def test_fuel_does_not_go_negative():
    dyn, cfg = make_dynamics()
    state = np.array([0.0, 100.0, 0.0, -5.0, 0.0, 0.0, 0.5])
    u = np.array([1.0, 0.0])
    for _ in range(5000):
        state = dyn.step(state, u)
    assert state[6] >= 0.0


def test_zero_thrust_freefall():
    dyn, cfg = make_dynamics()
    # Start high, no velocity, no thrust, no drag (vacuum by zeroing Cd)
    cfg.drag_coefficient = 0.0
    world = World(cfg)
    dyn = RocketDynamics(cfg, world)
    state = np.array([0.0, 1000.0, 0.0, 0.0, 0.0, 0.0, cfg.fuel_capacity])
    u = np.array([0.0, 0.0])
    for _ in range(500):
        state = dyn.step(state, u)
    # vy should be ~ -g*t
    expected_vy = -cfg.gravity * (500 * cfg.dt)
    assert abs(state[3] - expected_vy) < 0.5


def test_rk4_conservation_of_energy_approx():
    """With thrust exactly balancing gravity, altitude should stay roughly constant."""
    dyn, cfg = make_dynamics()
    cfg.drag_coefficient = 0.0
    world = World(cfg)
    dyn = RocketDynamics(cfg, world)
    mass = cfg.dry_mass + cfg.fuel_capacity
    # Required thrust level to hover
    thrust_level = (mass * cfg.gravity) / cfg.max_thrust
    state = np.array([0.0, 100.0, 0.0, 0.0, 0.0, 0.0, cfg.fuel_capacity])
    u = np.array([thrust_level, 0.0])
    for _ in range(200):
        state = dyn.step(state, u)
    # y should not have drifted much
    assert abs(state[1] - 100.0) < 2.0, f"Hover drift too large: y={state[1]}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")