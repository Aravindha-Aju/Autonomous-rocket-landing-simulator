"""
Gymnasium environment for the rocket landing task.
"""
from __future__ import annotations
from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import CFG, Config
from physics.dynamics import RocketDynamics
from physics.world import World


class RocketLanderEnv(gym.Env):
    """
    Continuous-action 2D rocket landing environment.

    Observation (10-dim, all normalized to roughly [-1, 1]):
        0: x position          (scaled by out_of_bounds_x)
        1: y position          (scaled by spawn_y max)
        2: vx                  (scaled by 30 m/s)
        3: vy                  (scaled by 30 m/s)
        4: sin(theta)
        5: cos(theta)
        6: omega               (scaled by 2 rad/s)
        7: fuel fraction       [0, 1]
        8: dx to pad (left edge)  / out_of_bounds_x
        9: dx to pad (right edge) / out_of_bounds_x

    Action (2-dim, continuous):
        0: thrust_level in [0, 1]
        1: torque_cmd   in [-1, 1]
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": int(1 / CFG.physics.dt)}

    def __init__(self, render_mode: str | None = None, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg or CFG
        self.render_mode = render_mode

        self.world = World(self.cfg.physics)
        self.dynamics = RocketDynamics(self.cfg.physics, self.world)

        # Spaces
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32
        )

        # Internal state
        self.state: np.ndarray | None = None
        self.prev_shaping: float | None = None
        self.trajectory: list[np.ndarray] = []
        self._step_count = 0
        self._rng = np.random.default_rng(self.cfg.train.seed)

    # ------------------------------------------------------------------ #
    # Gymnasium API                                                       #
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None) \
            -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        cfg = self.cfg.env
        x = self._rng.uniform(*cfg.spawn_x_range)
        y = self._rng.uniform(*cfg.spawn_y_range)
        vx = self._rng.uniform(*cfg.spawn_vx_range)
        vy = self._rng.uniform(*cfg.spawn_vy_range)
        theta = self._rng.uniform(*cfg.spawn_angle_range)
        omega = 0.0
        fuel = self.cfg.physics.fuel_capacity

        self.state = np.array([x, y, vx, vy, theta, omega, fuel], dtype=np.float64)
        self.prev_shaping = None
        self.trajectory = [self.state.copy()]
        self._step_count = 0

        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.state is not None, "Call reset() before step()"
        action = np.asarray(action, dtype=np.float64).reshape(2)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # Enforce fuel cutoff
        if self.state[6] <= 0.0:
            action = np.array([0.0, action[1]])

        prev_state = self.state.copy()
        self.state = self.dynamics.step(self.state, action)
        self.trajectory.append(self.state.copy())
        self._step_count += 1

        reward, terminated, info = self._compute_reward_and_termination(prev_state, action)
        truncated = self._step_count >= self.cfg.env.max_episode_steps
        if truncated and not terminated:
            reward += self.cfg.env.timeout_penalty
            info["result"] = "timeout"

        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ #
    # Reward shaping                                                      #
    # ------------------------------------------------------------------ #
    def _compute_reward_and_termination(self, prev_state: np.ndarray, action: np.ndarray) \
            -> Tuple[float, bool, Dict[str, Any]]:
        cfg = self.cfg
        s = self.state
        x, y, vx, vy, theta, omega, fuel = s

        # --- Terminal conditions ---
        on_pad = (abs(x - cfg.landing.pad_x) <= cfg.landing.pad_half_width)
        touched_ground = (y <= cfg.landing.pad_y + 0.5)

        terminated = False
        info: Dict[str, Any] = {"result": "running"}

        if touched_ground:
            if (on_pad
                    and abs(vx) <= cfg.landing.max_landing_vx
                    and abs(vy) <= cfg.landing.max_landing_vy
                    and abs(theta) <= cfg.landing.max_landing_angle):
                terminated = True
                info["result"] = "landing"
                reward = cfg.env.landing_bonus
                # Bonus for remaining fuel and gentle touch
                reward += 0.05 * fuel
                reward += max(0.0, (cfg.landing.max_landing_vy - abs(vy)) * 5.0)
                return reward, terminated, info
            else:
                terminated = True
                info["result"] = "crash"
                return cfg.env.crash_penalty, terminated, info

        if abs(x) > cfg.env.out_of_bounds_x or y < -20.0:
            terminated = True
            info["result"] = "oob"
            return cfg.env.crash_penalty, terminated, info

        # --- Shaping reward (dense) ---
        # Distance to pad center
        dx = x - cfg.landing.pad_x
        dist_to_pad = np.hypot(dx, y - cfg.landing.pad_y)
        # Shaping: reward for reducing distance + penalize speed & tilt
        shaping = (
            -0.05 * dist_to_pad
            -0.10 * (vx * vx + vy * vy)
            -2.0 * (theta * theta)
            -0.5 * (omega * omega)
        )
        if self.prev_shaping is None:
            reward = shaping
        else:
            reward = shaping - self.prev_shaping
        self.prev_shaping = shaping

        # Small fuel cost to encourage efficiency
        reward -= 0.002 * max(action[0], 0.0)

        return reward, terminated, info

    # ------------------------------------------------------------------ #
    # Observation                                                         #
    # ------------------------------------------------------------------ #
    def _get_obs(self) -> np.ndarray:
        s = self.state
        x, y, vx, vy, theta, omega, fuel = s
        cfg = self.cfg
        pad_left = cfg.landing.pad_x - cfg.landing.pad_half_width
        pad_right = cfg.landing.pad_x + cfg.landing.pad_half_width
        scale_x = cfg.env.out_of_bounds_x
        scale_y = max(cfg.env.spawn_y_range[1], 300.0)
        scale_v = 30.0
        scale_w = 2.0
        obs = np.array([
            x / scale_x,
            y / scale_y,
            vx / scale_v,
            vy / scale_v,
            np.sin(theta),
            np.cos(theta),
            omega / scale_w,
            fuel / cfg.physics.fuel_capacity,
            (pad_left - x) / scale_x,
            (pad_right - x) / scale_x,
        ], dtype=np.float32)
        return obs

    def _get_info(self) -> Dict[str, Any]:
        s = self.state
        return {
            "state": s.copy(),
            "fuel": float(s[6]),
            "x": float(s[0]),
            "y": float(s[1]),
            "vx": float(s[2]),
            "vy": float(s[3]),
            "theta": float(s[4]),
            "omega": float(s[5]),
            "trajectory": self.trajectory,
        }

    # ------------------------------------------------------------------ #
    # Optional render stub (real rendering lives in render/visualizer.py) #
    # ------------------------------------------------------------------ #
    def render(self):
        pass

    def close(self):
        pass