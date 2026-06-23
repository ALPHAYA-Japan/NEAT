"""
XOR benchmark NEAT training.

XOR is the classical NEAT validation task — the simplest non-linearly
separable problem.  A network with at least one hidden node can solve it.
Typical NEAT with the default settings solves XOR in 10-50 generations.

Fitness range: [0, 16]   (perfect = 16.0)
Solved threshold: >= 15.9

Usage
-----
    python train_xor.py
    python train_xor.py --pop 150 --gens 300
    python train_xor.py --pop 150 --gens 300 --threshold 3.0
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

from neat.config import NEATConfig
from neat.genome import Genome
from neat.network import NetworkEvaluator
from neat.population import Population
from envs.xor_wrapper import XORWrapper

SOLVED_THRESHOLD = 15.9   # fitness / 16.0 ≈ 0.994


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------

def train_xor(config: NEATConfig) -> Population:
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)

    population = Population(config)
    population.initialize()

    print("=" * 60)
    print("NEAT Training — XOR Benchmark")
    print(f"  Population : {config.population_size}")
    print(f"  Max gens   : {config.max_generations}")
    print(f"  n_inputs   : {config.n_inputs}")
    print(f"  n_outputs  : {config.n_outputs}")
    print(f"  Solved at  : fitness >= {SOLVED_THRESHOLD}")
    print("=" * 60)

    wrapper = XORWrapper()
    # Single-process: XOR evaluation takes microseconds — process overhead
    # would dominate if we used workers.
    evaluator = NetworkEvaluator(config, use_jax=False)

    try:
        for gen in range(config.max_generations):
            t0 = time.time()

            # Evaluate every genome directly (no subprocess overhead needed)
            for genome in population.genomes:
                params = genome.to_network_params()
                if params is None:
                    genome.fitness = 0.0
                    continue
                fwd = evaluator.make_forward(params)
                genome.fitness = wrapper.evaluate_genome(fwd)

            elapsed = time.time() - t0
            population.record_stats()
            population.print_summary(eval_time_s=elapsed)

            best = population.get_best_genome()

            # Early stop when solved
            if best.fitness >= SOLVED_THRESHOLD:
                print(f"\n*** XOR SOLVED at generation {gen}! "
                      f"(fitness = {best.fitness:.4f}) ***")
                _print_truth_table(best, evaluator, wrapper)
                ckpt = os.path.join(
                    config.checkpoint_dir, f"xor_solved_gen_{gen:04d}.pkl"
                )
                best_path = os.path.join(
                    config.checkpoint_dir, f"best_xor_solved_gen_{gen:04d}.pkl"
                )
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")
                return population

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(
                    config.checkpoint_dir, f"xor_gen_{gen:04d}.pkl"
                )
                best_path = os.path.join(
                    config.checkpoint_dir, f"best_xor_gen_{gen:04d}.pkl"
                )
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "xor_interrupted.pkl")
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
        print(f"Resume not supported for XOR (runs are very fast — just restart).")
        return population

    # Final checkpoint (not solved within max_generations)
    ckpt = os.path.join(config.checkpoint_dir, "xor_final.pkl")
    population.save_checkpoint(ckpt)
    print(f"\nFinal checkpoint: {ckpt}")

    best = population.get_best_genome()
    print(f"Best fitness: {best.fitness:.4f} / 16.0  (not solved)")
    _print_truth_table(best, evaluator, wrapper)
    return population


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_truth_table(genome: Genome, evaluator: NetworkEvaluator, wrapper: XORWrapper) -> None:
    params = genome.to_network_params()
    if params is None:
        print("  (cyclic genome — cannot evaluate)")
        return
    fwd = evaluator.make_forward(params)
    rows = wrapper.evaluate_truth_table(fwd)
    fitness = wrapper.evaluate_genome(fwd)
    n_correct = sum(1 for r in rows if r[4])

    print("\n  A   B  | Target | Predicted |  OK?")
    print("  " + "-" * 36)
    for a, b, target, pred, correct in rows:
        mark = "✓" if correct else "✗"
        print(f"  {int(a)}   {int(b)}  |   {int(target)}    |  {pred:.4f}   |  {mark}")
    print(f"\n  {n_correct}/4 correct  |  fitness = {fitness:.4f} / 16.0")
    print(f"  Hidden nodes: {genome.n_hidden_nodes()}  |  "
          f"Connections: {genome.n_enabled_connections()}")
    print(f"  Activations: {genome.activation_counts()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="NEAT XOR benchmark training")
    p.add_argument("--pop",        type=int,   default=150,           help="Population size")
    p.add_argument("--gens",       type=int,   default=300,           help="Max generations")
    p.add_argument("--threshold",  type=float, default=3.0,
                   help="Compatibility threshold for speciation")
    p.add_argument("--selection",  type=str,   default="tournament",
                   help="Selection strategy (tournament|fitness_proportionate|rank)")
    p.add_argument("--prob-add-node",       type=float, default=0.03,
                   help="Probability of add-node mutation")
    p.add_argument("--prob-add-connection", type=float, default=0.05,
                   help="Probability of add-connection mutation")
    p.add_argument("--max-nodes",  type=int,   default=20,
                   help="Maximum node slots (increase if hidden nodes hit the cap)")
    p.add_argument("--ckpt-dir",  type=str,   default="results/checkpoints/xor",
                   help="Checkpoint directory")
    p.add_argument("--results",    type=str,   default="results",
                   help="Results directory")
    args = p.parse_args()

    cfg = NEATConfig(
        # Environment
        n_inputs=2,
        n_outputs=1,
        env_type="xor",
        output_activation="sigmoid",
        # Population
        population_size=args.pop,
        max_generations=args.gens,
        max_nodes=args.max_nodes,
        # Speciation
        compatibility_threshold=args.threshold,
        # Selection
        selection_strategy=args.selection,
        # Mutation
        prob_add_node=args.prob_add_node,
        prob_add_connection=args.prob_add_connection,
        # Evaluation
        eval_episodes=1,          # XOR is deterministic — one "episode" = full truth table
        max_episode_steps=1,      # not used by XOR
        fitness_shaping_weight=0.0,
        # Parallelism — single process: XOR eval is microseconds
        n_workers=1,
        # I/O
        checkpoint_dir=args.ckpt_dir,
        results_dir=args.results,
    )
    return cfg


if __name__ == "__main__":
    cfg = _parse_args()
    train_xor(cfg)
