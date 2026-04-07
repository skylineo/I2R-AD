#!/usr/bin/env python3
"""
Plot episode return vs training step from stable VAD-SAC logs.

Examples:
    python leaderboard/scripts/plot_vad_sac_stable_rewards.py
    python leaderboard/scripts/plot_vad_sac_stable_rewards.py \
        --logdir ./vad_sac_stable_logs \
        --output ./results/vad_sac_reward_step.png
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPISODE_RE = re.compile(
    r"\[Episode\s+(?P<episode>\d+)\]\s+Step\s+(?P<step>\d+):\s+"
    r"(?:reward|return)=(?P<value>[-+]?\d+(?:\.\d+)?)"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot stable VAD-SAC episode return vs step")
    parser.add_argument(
        "--logdir",
        default="/home/tmp2/Bench2Drive/vad_sac_stable_logs",
        help="Directory containing stable_train_*.log files",
    )
    parser.add_argument(
        "--output",
        default="/home/tmp2/Bench2Drive/results/vad_sac_reward_step.png",
        help="Output PNG path",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=5,
        help="Moving-average window for the smoothed curve (0 or 1 disables smoothing)",
    )
    return parser.parse_args()


def moving_average(values, window):
    if window <= 1 or len(values) < window:
        return values
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        chunk = values[start:idx + 1]
        smoothed.append(sum(chunk) / len(chunk))
    return smoothed


def collect_points(logdir: Path):
    points = []
    for log_path in sorted(logdir.glob("stable_train_*.log")):
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = EPISODE_RE.search(line)
                if not match:
                    continue
                points.append(
                    {
                        "log": log_path.name,
                        "episode": int(match.group("episode")),
                        "step": int(match.group("step")),
                        "return": float(match.group("value")),
                    }
                )
    points.sort(key=lambda item: (item["step"], item["log"], item["episode"]))
    return points


def main():
    args = parse_args()
    logdir = Path(args.logdir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    points = collect_points(logdir)
    if not points:
        raise SystemExit(f"No episode returns found in {logdir}")

    steps = [point["step"] for point in points]
    returns = [point["return"] for point in points]
    smooth_returns = moving_average(returns, args.smooth_window)

    plt.figure(figsize=(12, 6))
    plt.plot(steps, returns, color="#7a8fa6", alpha=0.35, linewidth=1.0, label="Episode Return")
    if args.smooth_window > 1:
        plt.plot(steps, smooth_returns, color="#b33a3a", linewidth=2.0, label=f"Moving Avg ({args.smooth_window})")

    plt.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0, alpha=0.7)
    plt.title("Stable VAD-SAC Episode Return vs Step")
    plt.xlabel("Training Step")
    plt.ylabel("Episode Return")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160, bbox_inches="tight")
    print(f"Saved plot to: {output}")
    print(f"Points plotted: {len(points)}")
    print(f"Step range: {steps[0]} -> {steps[-1]}")
    print(f"Return range: {min(returns):.3f} -> {max(returns):.3f}")


if __name__ == "__main__":
    main()
