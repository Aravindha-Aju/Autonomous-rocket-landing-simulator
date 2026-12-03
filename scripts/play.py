"""
Run a trained policy with live Pygame visualization.
"""
import argparse
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stable_baselines3 import PPO

from config import CFG
from env.rocket_env import RocketLanderEnv
from render.visualizer import Visualizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    model = PPO.load(args.model, device=args.device)
    env = RocketLanderEnv(render_mode=None)
    vis = Visualizer()

    for ep in range(args.episodes):
        obs, _ = env.reset()
        total_r = 0.0
        done = False
        result = ""
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            total_r += r
            done = terminated or truncated
            result = info.get("result", "")
            state = info["state"]
            thrust = float(np.clip(action[0], 0.0, 1.0))
            ok = vis.render_frame(state, thrust, info["trajectory"],
                                  total_r, env._step_count, result)
            if not ok:
                vis.close()
                return
        print(f"[ep {ep+1}] result={result}  reward={total_r:.2f}")
        # Pause briefly between episodes
        import pygame
        pygame.time.wait(800)

    vis.close()


if __name__ == "__main__":
    main()