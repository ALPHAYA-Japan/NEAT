"""
Draw training statistics from a saved Population checkpoint.

Produces a 2×2 grid:
  1. Best & mean fitness over generations
  2. Number of species
  3. Mean hidden nodes
  4. Mean enabled connections

Usage
-----
    python draw_stats.py results/checkpoints/cartpole/cartpole_final.pkl
    python draw_stats.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl --save results/stats/volleyball/mirror_stats.png
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

# Add parent directory to sys.path for imports (tools/ is a subdirectory)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_training_stats(
    checkpoint_path: str,
    save_path: str | None = None,
    show: bool = True,
) -> None:
    with open(checkpoint_path, "rb") as f:
        pop = pickle.load(f)

    stats = pop.stats
    gens  = list(range(len(stats["best_fitness"])))

    if not gens:
        print("No statistics recorded in this checkpoint.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("NEAT Training Statistics", fontsize=13, fontweight="bold")

    # 1. Fitness
    ax = axes[0, 0]
    ax.plot(gens, stats["best_fitness"], "b-",  linewidth=1.5, label="Best")
    ax.plot(gens, stats["mean_fitness"], "r--", linewidth=1.0, label="Mean", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
    ax.set_title("Fitness")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Species count
    ax = axes[0, 1]
    ax.plot(gens, stats["n_species"], "g-", linewidth=1.5)
    ax.set_title("Number of Species")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3)

    # 3. Mean hidden nodes
    ax = axes[1, 0]
    ax.plot(gens, stats["mean_hidden_nodes"], "m-", linewidth=1.5)
    ax.set_title("Mean Hidden Nodes (complexification)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Nodes")
    ax.grid(True, alpha=0.3)

    # 4. Mean connections
    ax = axes[1, 1]
    ax.plot(gens, stats["mean_connections"], "c-", linewidth=1.5)
    ax.set_title("Mean Enabled Connections")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Connections")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Stats plot saved → {save_path}")

    if show:
        try:
            matplotlib.use("TkAgg")
        except Exception:
            pass
        plt.show()

    plt.close()

    # --- Print summary ---
    best_gen = int(np.argmax(stats["best_fitness"]))
    print(
        f"\nSummary after {len(gens)} generations:\n"
        f"  Best fitness:  {max(stats['best_fitness']):+.3f}  (gen {best_gen})\n"
        f"  Final species: {stats['n_species'][-1]}\n"
        f"  Final mean hidden nodes:  {stats['mean_hidden_nodes'][-1]:.2f}\n"
        f"  Final mean connections:   {stats['mean_connections'][-1]:.2f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot NEAT training statistics")
    parser.add_argument("checkpoint", type=str, help="Path to Population .pkl checkpoint")
    parser.add_argument("--save", type=str, default=None, help="Save path for the plot (auto-set to results/stats/<env>/ if omitted)")
    args = parser.parse_args()

    # Auto-detect env for default output path
    save = args.save
    if save is None:
        import pickle as _pkl
        with open(args.checkpoint, "rb") as _f:
            _pop = _pkl.load(_f)
        _env = getattr(getattr(_pop, "config", None) or getattr(_pop, "best_genome", _pop).config, "env_type", "unknown")
        save = f"results/stats/{_env}/stats.png"
        os.makedirs(f"results/stats/{_env}", exist_ok=True)

    plot_training_stats(
        args.checkpoint,
        save_path=save,
        show=False,
    )
