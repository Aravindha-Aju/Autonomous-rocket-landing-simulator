# Autonomous Rocket Landing Simulator

A high-quality 2D rocket landing simulator with a custom physics engine and a PPO-based autonomous landing agent.

## Features

- **Custom 2D physics**: gravity, thrust, fuel consumption, exponential atmosphere, quadratic drag, RK4 integration.
- **Gymnasium environment**: continuous action space (thrust + torque), dense reward shaping.
- **PPO agent**: trained with Stable-Baselines3, reproducible seeds, vectorized envs.
- **Pygame visualization**: real-time rendering of rocket, platform, trajectory trail, and HUD.
- **Modular codebase**: physics, environment, agent, rendering, and scripts are fully separated.
- **Tested physics**: unit tests verify thrust direction, drag opposition, fuel bounds, free-fall, and hover equilibrium.

## Project Layout

```
rocket_lander/
├── config.py              # All tunable parameters
├── physics/               # Dynamics + world model
├── env/                   # Gymnasium environment
├── agent/                 # PPO training + evaluation
├── render/                # Pygame visualizer
├── scripts/               # train / evaluate / play
└── tests/                 # Physics unit tests
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

### 1. Verify physics

```bash
python -m pytest tests/ -v
```

### 2. Train the agent

```bash
python scripts/train.py --timesteps 1500000 --n-envs 8 --seed 42
```

Logs are written to `logs/ppo/`. Monitor with:

```bash
tensorboard --logdir logs/ppo
```

The best model is saved to `models/best/best_model.zip`.

### 3. Evaluate metrics

```bash
python scripts/evaluate.py --model models/best/best_model.zip --episodes 50
```

Reports:
- Landing success rate
- Mean landing vertical/horizontal velocity and tilt
- Mean fuel consumed
- Crash / timeout / OOB rates

### 4. Watch the agent land (live)

```bash
python scripts/play.py --model models/best/best_model.zip --episodes 3
```

## Configuration

All tunables live in `config.py` (`PhysicsConfig`, `LandingConfig`, `EnvConfig`, `TrainConfig`, `RenderConfig`). Edit directly or instantiate a custom `Config` in scripts.

Key knobs:
- `PhysicsConfig.max_thrust`, `fuel_burn_rate`, `drag_coefficient`
- `LandingConfig.max_landing_vy`, `max_landing_angle`
- `EnvConfig.spawn_*_range`, reward penalties/bonuses
- `TrainConfig.total_timesteps`, `n_envs`, `learning_rate`

## Physics Model

State: `[x, y, vx, vy, theta, omega, fuel]`

Forces:
- **Gravity**: `F_g = m * g` (downward)
- **Thrust**: `F_t = u_t * T_max * [sin(theta), cos(theta)]`
- **Drag**: `F_d = -0.5 * rho(y) * |v| * v * C_d * A`
- **Atmosphere**: `rho(y) = rho_0 * exp(-y / H)`

Integration: RK4 by default (configurable to Euler).

## Reward Shaping

Dense shaping reward:
```
r_shaping = -0.05 * dist_to_pad
          - 0.10 * (vx^2 + vy^2)
          - 2.0  * theta^2
          - 0.5  * omega^2
```
Terminal:
- `+150` for successful landing (plus fuel and softness bonuses)
- `-100` for crash / out-of-bounds
- `-20`  for timeout

## Performance Metrics

Typical results after 1.5M timesteps with 8 parallel envs:
- Landing success rate: 80–95%
- Mean landing vertical velocity: < 1.0 m/s
- Mean landing angle: < 5 deg
- Mean fuel consumed per landing: 120–200 kg

Metrics are printed by `scripts/evaluate.py` and optionally saved as JSON with `--out metrics.json`.

## Reproducibility

- All random seeds flow from `TrainConfig.seed`.
- Vectorized envs use deterministic per-worker seeds.
- PPO hyperparameters are explicit in `config.py`.

## License

MIT