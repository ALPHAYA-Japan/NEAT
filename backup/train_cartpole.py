"""
CartPole-v1 NEAT training.

Balance a pole on a cart.  Observation: 4 floats.  Action: left or right.
Fitness = mean steps survived per episode (max = 500).
Solved when mean fitness >= 475 (OpenAI standard).

Usage
-----
    python train_cartpole.py
    python train_cartpole.py --pop 150 --gens 300 --workers 6
    python train_cartpole.py --resume checkpoints_cartpole/cartpole_gen_0050.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

from neat.config import NEATConfig
from neat.population import Population
from neat.parallel_eval import parallel_evaluate_gym

SOLVED_THRESHOLD = 475.0   # mean reward per episode (max = 500)


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------

def train_cartpole(
    config: NEATConfig,
    resume: str | None = None,
) -> Population:
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)

    if resume:
        print(f"Resuming from: {resume}")
        population = Population.load_checkpoint(resume)
        population.config = config
        start_gen = population.generation
        print(f"  Continuing from generation {start_gen}")
    else:
        population = Population(config)
        population.initialize()
        start_gen = 0

    print("=" * 60)
    print("NEAT Training — CartPole-v1")
    print(f"  Population : {config.population_size}")
    print(f"  Max gens   : {config.max_generations}")
    print(f"  Episodes   : {config.eval_episodes}")
    print(f"  Workers    : {config.n_workers}")
    print(f"  Solved at  : mean reward >= {SOLVED_THRESHOLD:.0f}")
    print("=" * 60)

    try:
        for gen in range(start_gen, start_gen + config.max_generations):
            t0 = time.time()

            parallel_evaluate_gym(population, config)

            elapsed = time.time() - t0
            population.record_stats()
            population.print_summary(eval_time_s=elapsed)

            best = population.get_best_genome()

            # Early stop when solved
            if best.fitness >= SOLVED_THRESHOLD:
                print(f"\n*** CartPole-v1 SOLVED at generation {gen}! "
                      f"(best fitness = {best.fitness:.1f}) ***")
                ckpt = os.path.join(
                    config.checkpoint_dir, f"cartpole_solved_gen_{gen:04d}.pkl"
                )
                best_path = os.path.join(
                    config.checkpoint_dir, f"best_cartpole_solved_gen_{gen:04d}.pkl"
                )
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")
                return population

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(
                    config.checkpoint_dir, f"cartpole_gen_{gen:04d}.pkl"
                )
                best_path = os.path.join(
                    config.checkpoint_dir, f"best_cartpole_gen_{gen:04d}.pkl"
                )
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

            # Decay shaping weight if configured (not commonly needed for CartPole)
            if config.fitness_shaping_decay < 1.0:
                config.fitness_shaping_weight = max(
                    0.0,
                    config.fitness_shaping_weight * config.fitness_shaping_decay,
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "cartpole_interrupted.pkl")
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
        print(f"Resume with:  python train_cartpole.py --resume {ckpt}")
        return population

    # Final checkpoint
    ckpt = os.path.join(config.checkpoint_dir, "cartpole_final.pkl")
    population.save_checkpoint(ckpt)
    print(f"\nFinal checkpoint: {ckpt}")

    best = population.get_best_genome()
    print(f"Best fitness: {best.fitness:.1f} / 500.0  "
          f"({'SOLVED' if best.fitness >= SOLVED_THRESHOLD else 'not solved'})")
    return population


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="NEAT CartPole-v1 training")
    p.add_argument("--resume",     type=str,   default=None,
                   help="Resume training from a checkpoint file")
    p.add_argument("--pop",        type=int,   default=150,
                   help="Population size")
    p.add_argument("--gens",       type=int,   default=300,
                   help="Maximum generations to run")
    p.add_argument("--episodes",   type=int,   default=3,
                   help="Eval episodes per genome per generation")
    p.add_argument("--selection",  type=str,   default="tournament",
                   help="Selection strategy (tournament|fitness_proportionate|rank|truncation)")
    p.add_argument("--threshold",  type=float, default=3.0,
                   help="Compatibility threshold for speciation")
    p.add_argument("--workers",    type=int,   default=4,
                   help="Parallel worker processes (set to 1 to disable multiprocessing)")
    p.add_argument("--prob-add-node",       type=float, default=0.03,
                   help="Probability of add-node mutation")
    p.add_argument("--prob-add-connection", type=float, default=0.05,
                   help="Probability of add-connection mutation")
    p.add_argument("--prob-toggle-connection", type=float, default=0.01,
                   help="Probability of toggle-connection mutation")
    p.add_argument("--weight-new-conn-sigma", type=float, default=0.1,
                   help="Std-dev for weights of newly added connections")
    p.add_argument("--elitism",    type=int,   default=2,
                   help="Elite survivors per species (copied without mutation)")
    p.add_argument("--adaptive-threshold", action="store_true",
                   help="Auto-adjust compatibility threshold toward --target-species")
    p.add_argument("--target-species", type=int, default=8,
                   help="Target species count when --adaptive-threshold is active")
    p.add_argument("--inject-gens", type=int,  default=0,
                   help="Inject diversity after N gens of global stagnation (0=off)")
    p.add_argument("--inject-n",    type=int,  default=20,
                   help="Heavily-mutated genomes to inject on stagnation event")
    p.add_argument("--max-nodes",  type=int,   default=30,
                   help="Maximum node slots in the weight matrix")
    p.add_argument("--ckpt-dir",   type=str,   default="results/checkpoints/cartpole",
                   help="Checkpoint directory")
    p.add_argument("--results",    type=str,   default="results",
                   help="Results directory")
    args = p.parse_args()

    cfg = NEATConfig(
        # Environment
        n_inputs=4,
        n_outputs=1,
        env_type="cartpole",
        output_activation="sigmoid",   # threshold 0.5 → binary action
        # Population
        population_size=args.pop,
        max_generations=args.gens,
        max_nodes=args.max_nodes,
        # Speciation
        compatibility_threshold=args.threshold,
        adaptive_threshold=args.adaptive_threshold,
        target_species=args.target_species,
        # Selection
        selection_strategy=args.selection,
        elitism=args.elitism,
        # Mutation
        prob_add_node=args.prob_add_node,
        prob_add_connection=args.prob_add_connection,
        prob_toggle_connection=args.prob_toggle_connection,
        weight_new_connection_sigma=args.weight_new_conn_sigma,
        # Evaluation
        eval_episodes=args.episodes,
        max_episode_steps=500,
        fitness_shaping_weight=0.0,    # CartPole reward is already dense (1/step)
        # Diversity injection
        stagnation_injection_gens=args.inject_gens,
        stagnation_injection_n=args.inject_n,
        # Parallelism
        n_workers=args.workers,
        # I/O
        checkpoint_dir=args.ckpt_dir,
        results_dir=args.results,
    )
    return cfg, args.resume


if __name__ == "__main__":
    cfg, resume = _parse_args()
    train_cartpole(cfg, resume=resume)
