"""
Global simulation and training configuration.
All physical quantities use SI units unless otherwise noted.
"""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class PhysicsConfig:
    # World
    gravity: float = 9.81            # m/s^2 (downward)
    air_density_sea_level: float = 1.225   # kg/m^3
    atmosphere_scale_height: float = 8500.0  # m
    wind_max: float = 0.0            # m/s (set >0 for wind perturbation)

    # Rocket
    dry_mass: float = 500.0          # kg (structure + engine, no fuel)
    fuel_capacity: float = 300.0     # kg
    max_thrust: float = 12000.0      # N
    fuel_burn_rate: float = 2.5      # kg/s at full thrust
    drag_coefficient: float = 0.4
    reference_area: float = 2.0      # m^2 (projected)
    rotational_inertia: float = 2000.0  # kg*m^2
    max_torque: float = 5000.0       # N*m

    # Numerical
    dt: float = 0.02                 # s (50 Hz physics)
    integrator: str = "rk4"          # "euler" or "rk4"


@dataclass
class LandingConfig:
    pad_x: float = 0.0               # center of pad, world x
    pad_y: float = 0.0               # ground level
    pad_half_width: float = 8.0      # m
    # Success thresholds
    max_landing_vx: float = 1.5      # m/s
    max_landing_vy: float = 2.0      # m/s (downward speed magnitude)
    max_landing_angle: float = 0.15  # rad (~8.6 deg)


@dataclass
class EnvConfig:
    spawn_x_range: Tuple[float, float] = (-60.0, 60.0)
    spawn_y_range: Tuple[float, float] = (150.0, 250.0)
    spawn_vx_range: Tuple[float, float] = (-15.0, 15.0)
    spawn_vy_range: Tuple[float, float] = (-10.0, 0.0)
    spawn_angle_range: Tuple[float, float] = (-0.4, 0.4)
    max_episode_steps: int = 1000
    timeout_penalty: float = -20.0
    crash_penalty: float = -100.0
    landing_bonus: float = 150.0
    out_of_bounds_x: float = 200.0   # terminate if |x| > this


@dataclass
class TrainConfig:
    total_timesteps: int = 1_500_000
    n_envs: int = 8
    learning_rate: float = 3e-4
    n_steps: int = 1024
    batch_size: int = 512
    n_epochs: int = 8
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    log_dir: str = "logs/ppo"
    model_dir: str = "models"
    eval_freq: int = 20_000
    eval_episodes: int = 20
    seed: int = 42


@dataclass
class RenderConfig:
    width: int = 900
    height: int = 650
    world_x_range: Tuple[float, float] = (-120.0, 120.0)
    world_y_range: Tuple[float, float] = (-10.0, 300.0)
    trail_length: int = 200
    target_fps: int = 60


@dataclass
class Config:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    landing: LandingConfig = field(default_factory=LandingConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    render: RenderConfig = field(default_factory=RenderConfig)


CFG = Config()