"""
LunarLander-v2 NEAT training.

Land a rocket between two flags.  Observation: 8 floats.  Action: discrete 0-3.
Fitness = mean episode reward.  Solved when mean >= 200 (OpenAI standard).

Typical reward ranges:
    Random agent      : −100 to −300
    Learning agent    : −50  to +150  during training
    Solved agent      : 200+ consistently

Usage
-----
    python train_lunarlander.py
    python train_lunarlander.py --pop 150 --gens 500 --workers 6
    python train_lunarlander.py --resume checkpoints_lunarlander/lunarlander_gen_0100.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

from neat.config import NEATConfig
from neat.population import Population
from neat.parallel_eval import parallel_evaluate_gym

SOLVED_THRESHOLD = 200.0   # mean reward per episode


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------

def train_lunarlander(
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
    print("NEAT Training — LunarLander-v2")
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
                print(f"\n*** LunarLander-v2 SOLVED at generation {gen}! "
                      f"(best fitness = {best.fitness:.1f}) ***")
                ckpt = os.path.join(
                    config.checkpoint_dir, f"lunarlander_solved_gen_{gen:04d}.pkl"
                )
                best_path = os.path.join(
                    config.checkpoint_dir, f"best_lunarlander_solved_gen_{gen:04d}.pkl"
                )
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")
                return population

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(
                    config.checkpoint_dir, f"lunarlander_gen_{gen:04d}.pkl"
                )
                best_path = os.path.join(
                    config.checkpoint_dir, f"best_lunarlander_gen_{gen:04d}.pkl"
                )
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

            # Decay shaping weight if configured
            if config.fitness_shaping_decay < 1.0:
                config.fitness_shaping_weight = max(
                    0.0,
                    config.fitness_shaping_weight * config.fitness_shaping_decay,
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "lunarlander_interrupted.pkl")
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
        print(f"Resume with:  python train_lunarlander.py --resume {ckpt}")
        return population

    # Final checkpoint
    ckpt = os.path.join(config.checkpoint_dir, "lunarlander_final.pkl")
    population.save_checkpoint(ckpt)
    print(f"\nFinal checkpoint: {ckpt}")

    best = population.get_best_genome()
    print(f"Best fitness: {best.fitness:.1f}  "
          f"({'SOLVED' if best.fitness >= SOLVED_THRESHOLD else 'not solved'})")
    return population


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="NEAT LunarLander-v2 training")
    p.add_argument("--resume",     type=str,   default=None,
                   help="Resume training from a checkpoint file")
    p.add_argument("--pop",        type=int,   default=150,
                   help="Population size")
    p.add_argument("--gens",       type=int,   default=500,
                   help="Maximum generations to run")
    p.add_argument("--episodes",   type=int,   default=3,
                   help="Eval episodes per genome per generation")
    p.add_argument("--selection",  type=str,   default="tournament",
                   help="Selection strategy (tournament|fitness_proportionate|rank|truncation)")
    p.add_argument("--threshold",  type=float, default=3.0,
                   help="Compatibility threshold for speciation")
    p.add_argument("--workers",    type=int,   default=4,
                   help="Parallel worker processes (set to 1 to disable multiprocessing)")
    p.add_argument("--prob-add-node",          type=float, default=0.03,
                   help="Probability of add-node mutation")
    p.add_argument("--prob-add-connection",    type=float, default=0.05,
                   help="Probability of add-connection mutation")
    p.add_argument("--prob-toggle-connection", type=float, default=0.01,
                   help="Probability of toggle-connection mutation")
    p.add_argument("--weight-new-conn-sigma",  type=float, default=0.1,
                   help="Std-dev for weights of newly added connections")
    p.add_argument("--elitism",    type=int,   default=2,
                   help="Elite survivors per species (copied without mutation)")
    p.add_argument("--shaping-weight", type=float, default=0.0,
                   help="Survival shaping bonus weight (0=off; try 1.0 if reward is too sparse)")
    p.add_argument("--shaping-decay",  type=float, default=1.0,
                   help="Per-gen multiplier for shaping-weight (e.g. 0.998 to decay toward 0)")
    p.add_argument("--adaptive-threshold", action="store_true",
                   help="Auto-adjust compatibility threshold toward --target-species")
    p.add_argument("--target-species", type=int, default=8,
                   help="Target species count when --adaptive-threshold is active")
    p.add_argument("--inject-gens", type=int,  default=0,
                   help="Inject diversity after N gens of global stagnation (0=off)")
    p.add_argument("--inject-n",    type=int,  default=20,
                   help="Heavily-mutated genomes to inject on stagnation event")
    p.add_argument("--max-nodes",  type=int,   default=50,
                   help="Maximum node slots in the weight matrix")
    p.add_argument("--ckpt-dir",   type=str,   default="results/checkpoints/lunarlander",
                   help="Checkpoint directory")
    p.add_argument("--results",    type=str,   default="results",
                   help="Results directory")
    args = p.parse_args()

    cfg = NEATConfig(
        # Environment
        n_inputs=8,
        n_outputs=4,
        env_type="lunarlander",
        output_activation="identity",  # argmax over raw logits — monotone, so sigmoid
                                       # and identity produce the same argmax result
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
        max_episode_steps=1000,
        fitness_shaping_weight=args.shaping_weight,
        fitness_shaping_decay=args.shaping_decay,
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
    train_lunarlander(cfg, resume=resume)
