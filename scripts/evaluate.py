"""
Evaluate a trained model and report metrics.
"""
import argparse
import sys, os, json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.trainer import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True,
                   help="Path to .zip model (e.g. models/best/best_model.zip)")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--render", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = p.parse_args()

    summary = evaluate(args.model, n_episodes=args.episodes,
                       render=args.render, device=args.device)

    print("\n===== Evaluation Summary =====")
    for k, v in summary.items():
        print(f"  {k:24s}: {v}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"[evaluate] Wrote {args.out}")


if __name__ == "__main__":
    main()