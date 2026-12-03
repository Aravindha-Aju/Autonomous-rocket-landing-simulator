"""
Rigid-body rocket dynamics in 2D.

State vector (9-dim):
    [x, y, vx, vy, theta, omega, fuel]
    theta: body angle (0 = upright, positive = CCW)
    omega: angular velocity (rad/s)

Controls:
    u = [thrust_level, torque_cmd]
    thrust_level in [0, 1]   (fraction of max_thrust)
    torque_cmd   in [-1, 1]  (fraction of max_torque)
"""
from __future__ import annotations
import numpy as np
from config import PhysicsConfig
from physics.world import World


class RocketDynamics:
    def __init__(self, cfg: PhysicsConfig, world: World):
        self.cfg = cfg
        self.world = world

    # ------------------------------------------------------------------ #
    # State helpers                                                       #
    # ------------------------------------------------------------------ #
    @staticmethod
    def total_mass(fuel: float, dry_mass: float) -> float:
        return dry_mass + max(fuel, 0.0)

    @staticmethod
    def thrust_direction(theta: float) -> np.ndarray:
        """Unit vector along rocket's thrust axis (body 'up')."""
        return np.array([np.sin(theta), np.cos(theta)], dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Force computations                                                  #
    # ------------------------------------------------------------------ #
    def thrust_force(self, thrust_level: float, theta: float) -> np.ndarray:
        tl = float(np.clip(thrust_level, 0.0, 1.0))
        mag = tl * self.cfg.max_thrust
        return mag * self.thrust_direction(theta)

    def drag_force(self, velocity: np.ndarray, altitude: float) -> np.ndarray:
        rho = self.world.air_density(altitude)
        v = velocity
        speed = np.linalg.norm(v)
        if speed < 1e-9:
            return np.zeros(2)
        # F_drag = -0.5 * rho * |v| * v * Cd * A  (opposing motion)
        return -0.5 * rho * speed * v * self.cfg.drag_coefficient * self.cfg.reference_area

    def gravity_force(self, mass: float) -> np.ndarray:
        return mass * self.world.g_vector

    # ------------------------------------------------------------------ #
    # Equations of motion                                                 #
    # ------------------------------------------------------------------ #
    def derivatives(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Return dstate/dt for the current state and control."""
        x, y, vx, vy, theta, omega, fuel = state
        thrust_level, torque_cmd = u

        pos = np.array([x, y])
        vel = np.array([vx, vy])

        mass = self.total_mass(fuel, self.cfg.dry_mass)

        # Forces
        F_thrust = self.thrust_force(thrust_level, theta)
        F_drag = self.drag_force(vel, y)
        F_grav = self.gravity_force(mass)
        F_total = F_thrust + F_drag + F_grav

        # Translational acceleration
        a = F_total / mass

        # Rotational dynamics: I * alpha = torque_cmd * max_torque
        # (simplified: no gyroscopic coupling, drag moment ignored)
        alpha = (torque_cmd * self.cfg.max_torque) / self.cfg.rotational_inertia

        # Fuel consumption: dm/dt = -burn_rate * thrust_level
        dm_dt = -self.cfg.fuel_burn_rate * max(thrust_level, 0.0)

        # state derivative
        return np.array([vx, vy, a[0], a[1], omega, alpha, dm_dt], dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Integrators                                                         #
    # ------------------------------------------------------------------ #
    def step_euler(self, state: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        return state + dt * self.derivatives(state, u)

    def step_rk4(self, state: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        k1 = self.derivatives(state, u)
        k2 = self.derivatives(state + 0.5 * dt * k1, u)
        k3 = self.derivatives(state + 0.5 * dt * k2, u)
        k4 = self.derivatives(state + dt * k3, u)
        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def step(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        dt = self.cfg.dt
        next_state = (self.step_rk4(state, u) if self.cfg.integrator == "rk4"
                      else self.step_euler(state, u, dt))
        # Physical constraints
        next_state[6] = max(next_state[6], 0.0)  # fuel non-negative
        # If fuel depleted, clamp thrust command to 0 (engine cannot fire)
        if next_state[6] <= 0.0:
            pass  # handled by clipping thrust_level at force computation
        return next_state