"""
Pygame-based real-time visualization of the rocket landing simulation.
"""
from __future__ import annotations
from typing import List, Optional

import numpy as np

try:
    import pygame
    _HAS_PYGAME = True
except ImportError:
    _HAS_PYGAME = False

from config import CFG, Config


class Visualizer:
    def __init__(self, cfg: Config | None = None):
        if not _HAS_PYGAME:
            raise RuntimeError("pygame is required for rendering. Install with `pip install pygame`.")
        self.cfg = cfg or CFG
        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.Clock] = None
        self.font = None
        self._initialized = False

    # ------------------------------------------------------------------ #
    # Coordinate transforms                                               #
    # ------------------------------------------------------------------ #
    def _world_to_screen(self, wx: float, wy: float) -> tuple[int, int]:
        r = self.cfg.render
        sx = (wx - r.world_x_range[0]) / (r.world_x_range[1] - r.world_x_range[0]) * r.width
        # flip y: world y grows up, screen y grows down
        sy = (1.0 - (wy - r.world_y_range[0]) / (r.world_y_range[1] - r.world_y_range[0])) * r.height
        return int(sx), int(sy)

    def _world_len_to_screen(self, wl: float) -> float:
        r = self.cfg.render
        return wl / (r.world_x_range[1] - r.world_x_range[0]) * r.width

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #
    def init(self):
        pygame.init()
        r = self.cfg.render
        self.screen = pygame.display.set_mode((r.width, r.height))
        pygame.display.set_caption("Autonomous Rocket Lander — PPO")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 14)
        self._initialized = True

    def handle_events(self) -> bool:
        """Return False if user requested quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False
        return True

    # ------------------------------------------------------------------ #
    # Drawing primitives                                                  #
    # ------------------------------------------------------------------ #
    def clear(self, color=(10, 12, 25)):
        self.screen.fill(color)

    def draw_ground(self):
        r = self.cfg.render
        gy = self.cfg.landing.pad_y
        x0, y0 = self._world_to_screen(r.world_x_range[0], gy)
        x1, y1 = self._world_to_screen(r.world_x_range[1], gy)
        pygame.draw.line(self.screen, (80, 90, 110), (x0, y0), (x1, y1), 2)
        # fill below
        pygame.draw.rect(self.screen, (20, 25, 40),
                         (x0, y1, x1 - x0, r.height - y1))

    def draw_pad(self):
        cfg = self.cfg
        lx = cfg.landing.pad_x - cfg.landing.pad_half_width
        rx = cfg.landing.pad_x + cfg.landing.pad_half_width
        y = cfg.landing.pad_y
        p0 = self._world_to_screen(lx, y)
        p1 = self._world_to_screen(rx, y)
        pygame.draw.line(self.screen, (255, 215, 0), p0, p1, 4)
        # Hash marks
        n = 8
        for i in range(n + 1):
            wx = lx + i * (rx - lx) / n
            a = self._world_to_screen(wx, y)
            b = self._world_to_screen(wx, y - 1.5)
            pygame.draw.line(self.screen, (180, 150, 0), a, b, 2)

    def draw_trajectory(self, trajectory: List[np.ndarray]):
        if len(trajectory) < 2:
            return
        trail = trajectory[-self.cfg.render.trail_length:]
        points = [self._world_to_screen(float(s[0]), float(s[1])) for s in trail]
        if len(points) >= 2:
            pygame.draw.lines(self.screen, (120, 180, 255), False, points, 2)

    def draw_rocket(self, state: np.ndarray, thrust_level: float):
        x, y, _vx, _vy, theta, _omega, _fuel = state
        # Rocket body polygon (local coords, pointing up)
        h, w = 6.0, 2.2
        local = np.array([
            [-w, 0], [w, 0], [w, h * 0.8], [0, h], [-w, h * 0.8]
        ], dtype=np.float64)
        # Rotate by theta
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        world_pts = (R @ local.T).T + np.array([x, y])
        screen_pts = [self._world_to_screen(float(p[0]), float(p[1])) for p in world_pts]
        pygame.draw.polygon(self.screen, (220, 220, 230), screen_pts)
        pygame.draw.polygon(self.screen, (60, 60, 80), screen_pts, 2)

        # Thrust flame
        if thrust_level > 0.02:
            flame_len = 2.0 + 5.0 * thrust_level
            base = np.array([x, y]) - np.array([np.sin(theta), np.cos(theta)]) * 0.2
            tip = base - np.array([np.sin(theta), np.cos(theta)]) * flame_len
            # Jitter
            jitter = np.random.uniform(-0.4, 0.4, size=2)
            tip += jitter * thrust_level
            a = self._world_to_screen(float(base[0]), float(base[1]))
            b = self._world_to_screen(float(tip[0]), float(tip[1]))
            pygame.draw.line(self.screen, (255, 140, 40), a, b, max(2, int(4 * thrust_level)))
            pygame.draw.line(self.screen, (255, 240, 120), a, b, max(1, int(2 * thrust_level)))

    def draw_hud(self, state: np.ndarray, thrust_level: float,
                 episode_reward: float, step: int, result: str = ""):
        x, y, vx, vy, theta, omega, fuel = state
        lines = [
            f"Step: {step}",
            f"Pos  : x={x:+7.2f}  y={y:7.2f}",
            f"Vel  : vx={vx:+6.2f}  vy={vy:+6.2f}",
            f"Angle: {np.degrees(theta):+6.2f} deg   w={omega:+5.2f}",
            f"Fuel : {fuel:6.1f} / {self.cfg.physics.fuel_capacity:.0f} kg",
            f"Thrust: {thrust_level*100:5.1f}%",
            f"Reward: {episode_reward:+8.2f}",
        ]
        if result:
            lines.append(f"Result: {result.upper()}")
        for i, line in enumerate(lines):
            surf = self.font.render(line, True, (230, 230, 240))
            self.screen.blit(surf, (10, 8 + i * 18))

        # Fuel bar
        frac = fuel / self.cfg.physics.fuel_capacity
        bx, by, bw, bh = self.cfg.render.width - 170, 10, 150, 14
        pygame.draw.rect(self.screen, (40, 40, 60), (bx, by, bw, bh))
        pygame.draw.rect(self.screen, (80, 200, 120), (bx, by, int(bw * frac), bh))
        pygame.draw.rect(self.screen, (200, 200, 220), (bx, by, bw, bh), 1)
        label = self.font.render("FUEL", True, (230, 230, 240))
        self.screen.blit(label, (bx, by + 16))

    # ------------------------------------------------------------------ #
    # High-level frame                                                    #
    # ------------------------------------------------------------------ #
    def render_frame(self, state: np.ndarray, thrust_level: float,
                     trajectory: List[np.ndarray],
                     episode_reward: float = 0.0, step: int = 0,
                     result: str = "") -> bool:
        if not self._initialized:
            self.init()
        self.clear()
        self.draw_ground()
        self.draw_pad()
        self.draw_trajectory(trajectory)
        self.draw_rocket(state, thrust_level)
        self.draw_hud(state, thrust_level, episode_reward, step, result)
        pygame.display.flip()
        self.clock.tick(self.cfg.render.target_fps)
        return self.handle_events()

    def close(self):
        if self._initialized:
            pygame.quit()
            self._initialized = False