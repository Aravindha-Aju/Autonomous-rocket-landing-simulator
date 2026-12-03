"""
PPO training utilities using Stable-Baselines3.
"""
from __future__ import annotations
import os
from typing import Callable

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from config import CFG, Config, TrainConfig
from env.rocket_env import RocketLanderEnv


def make_env(seed: int, cfg: Config | None = None) -> Callable[[], RocketLanderEnv]:
    def _init() -> RocketLanderEnv:
        env = RocketLanderEnv(render_mode=None, cfg=cfg)
        env.reset(seed=seed)
        return Monitor(env)
    return _init


def build_ppo(cfg: Config | None = None, device: str = "auto") -> PPO:
    cfg = cfg or CFG
    t = cfg.train
    os.makedirs(t.log_dir, exist_ok=True)
    os.makedirs(t.model_dir, exist_ok=True)

    env_fns = [make_env(seed=t.seed + i, cfg=cfg) for i in range(t.n_envs)]
    vec_env = DummyVecEnv(env_fns)

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=t.learning_rate,
        n_steps=t.n_steps,
        batch_size=t.batch_size,
        n_epochs=t.n_epochs,
        gamma=t.gamma,
        gae_lambda=t.gae_lambda,
        clip_range=t.clip_range,
        ent_coef=t.ent_coef,
        vf_coef=t.vf_coef,
        max_grad_norm=t.max_grad_norm,
        tensorboard_log=t.log_dir,
        device=device,
        seed=t.seed,
        verbose=1,
    )
    return model


def train(cfg: Config | None = None, device: str = "auto") -> PPO:
    cfg = cfg or CFG
    t = cfg.train
    model = build_ppo(cfg=cfg, device=device)

    # Evaluation env (single, deterministic)
    eval_env = RocketLanderEnv(render_mode=None, cfg=cfg)
    eval_env.reset(seed=t.seed + 9999)
    eval_env = Monitor(eval_env)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(t.model_dir, "best"),
        log_path=t.log_dir,
        eval_freq=max(t.eval_freq // t.n_envs, 1),
        n_eval_episodes=t.eval_episodes,
        deterministic=True,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(100_000 // t.n_envs, 1),
        save_path=os.path.join(t.model_dir, "checkpoints"),
        name_prefix="ppo_rocket",
    )

    model.learn(total_timesteps=t.total_timesteps, callback=[eval_cb, ckpt_cb])
    final_path = os.path.join(t.model_dir, "ppo_rocket_final.zip")
    model.save(final_path.replace(".zip", ""))
    print(f"[trainer] Model saved to {final_path}")
    return model


def evaluate(model_path: str, n_episodes: int = 50, cfg: Config | None = None,
             render: bool = False, device: str = "auto") -> dict:
    """Run n_episodes and return aggregate metrics."""
    cfg = cfg or CFG
    from stable_baselines3 import PPO as _PPO
    model = _PPO.load(model_path, device=device)

    results = {"landing": 0, "crash": 0, "timeout": 0, "oob": 0,
               "fuel_used": [], "landing_vy": [], "landing_vx": [],
               "landing_angle": [], "episode_rewards": []}

    env = RocketLanderEnv(render_mode=None, cfg=cfg)

    # Optional live rendering
    vis = None
    if render:
        from render.visualizer import Visualizer
        vis = Visualizer(cfg=cfg)

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total_r = 0.0
        done = False
        last_info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            total_r += r
            done = terminated or truncated
            last_info = info
            if vis is not None:
                state = info["state"]
                thrust = float(np.clip(action[0], 0.0, 1.0))
                ok = vis.render_frame(state, thrust, info["trajectory"],
                                      total_r, env._step_count,
                                      info.get("result", ""))
                if not ok:
                    vis.close()
                    vis = None

        result = last_info.get("result", "timeout")
        results[result] = results.get(result, 0) + 1
        results["episode_rewards"].append(total_r)
        s = last_info.get("state")
        if s is not None:
            fuel_used = cfg.physics.fuel_capacity - float(s[6])
            results["fuel_used"].append(fuel_used)
            if result == "landing":
                results["landing_vy"].append(abs(float(s[3])))
                results["landing_vx"].append(abs(float(s[2])))
                results["landing_angle"].append(abs(float(s[4])))

    if vis is not None:
        vis.close()

    n = max(n_episodes, 1)
    summary = {
        "episodes": n_episodes,
        "landing_rate": results["landing"] / n,
        "crash_rate": results["crash"] / n,
        "timeout_rate": results["timeout"] / n,
        "oob_rate": results["oob"] / n,
        "mean_fuel_used": float(np.mean(results["fuel_used"])) if results["fuel_used"] else 0.0,
        "mean_landing_vy": float(np.mean(results["landing_vy"])) if results["landing_vy"] else float("nan"),
        "mean_landing_vx": float(np.mean(results["landing_vx"])) if results["landing_vx"] else float("nan"),
        "mean_landing_angle_deg": float(np.degrees(np.mean(results["landing_angle"]))) if results["landing_angle"] else float("nan"),
        "mean_reward": float(np.mean(results["episode_rewards"])),
        "counts": {k: results[k] for k in ("landing", "crash", "timeout", "oob")},
    }
    return summary