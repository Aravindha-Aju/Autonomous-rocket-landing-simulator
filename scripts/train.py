"""
Train the PPO agent.
"""
import argparse
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CFG, Config, TrainConfig
from agent.trainer import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=CFG.train.total_timesteps)
    p.add_argument("--n-envs", type=int, default=CFG.train.n_envs)
    p.add_argument("--seed", type=int, default=CFG.train.seed)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    cfg = Config()
    cfg.train.total_timesteps = args.timesteps
    cfg.train.n_envs = args.n_envs
    cfg.train.seed = args.seed

    print(f"[train] total_timesteps={cfg.train.total_timesteps}, n_envs={cfg.train.n_envs}, seed={cfg.train.seed}")
    model = train(cfg=cfg, device=args.device)
    print("[train] Done.")


if __name__ == "__main__":
    main()