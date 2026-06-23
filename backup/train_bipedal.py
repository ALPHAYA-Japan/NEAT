"""
BipedalWalker-v3 NEAT training.

Walk a 2D bipedal robot forward as far as possible.
Observation: 24 floats.  Action: 4 continuous torques in [-1, 1].
Fitness = mean episode reward.  Solved when mean >= 300.

IMPORTANT: BipedalWalker requires continuous outputs — set
output_activation="tanh" so all four output nodes produce values in [-1, 1]
that are used directly as joint torques.

Usage
-----
    python train_bipedal.py
    python train_bipedal.py --pop 150 --gens 1000 --workers 6
    python train_bipedal.py --resume checkpoints_bipedal/bipedal_gen_0100.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

from neat.config import NEATConfig
from neat.population import Population
from neat.parallel_eval import parallel_evaluate_gym, apply_cmaes_to_elites

SOLVED_THRESHOLD = 300.0


def train_bipedal(config: NEATConfig, resume: str | None = None) -> Population:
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
    print("NEAT Training — BipedalWalker-v3")
    print(f"  Population    : {config.population_size}")
    print(f"  Max gens      : {config.max_generations}")
    print(f"  Episodes      : {config.eval_episodes}")
    print(f"  Workers       : {config.n_workers}")
    print(f"  Output act    : {config.output_activation}  (must be tanh)")
    print(f"  Solved at     : mean reward >= {SOLVED_THRESHOLD:.0f}")
    print("=" * 60)

    try:
        for gen in range(start_gen, start_gen + config.max_generations):
            t0 = time.time()

            parallel_evaluate_gym(population, config)

            elapsed = time.time() - t0
            population.record_stats()
            population.print_summary(eval_time_s=elapsed)

            best = population.get_best_genome()

            # CMA-ES weight refinement on top genomes
            if config.cmaes_apply_to_elites and (gen % config.cmaes_apply_interval == 0):
                print(f"  [CMA-ES] Refining top {config.cmaes_n_top} genomes "
                      f"({config.cmaes_inner_generations} inner gens, σ={config.cmaes_sigma0})...")
                apply_cmaes_to_elites(population, config)
                best = population.get_best_genome()  # refresh after refinement

            if best.fitness >= SOLVED_THRESHOLD:
                print(f"\n*** BipedalWalker-v3 SOLVED at generation {gen}! "
                      f"(best fitness = {best.fitness:.1f}) ***")
                ckpt = os.path.join(config.checkpoint_dir, f"bipedal_solved_gen_{gen:04d}.pkl")
                best_path = os.path.join(config.checkpoint_dir, f"best_bipedal_solved_gen_{gen:04d}.pkl")
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")
                return population

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(config.checkpoint_dir, f"bipedal_gen_{gen:04d}.pkl")
                best_path = os.path.join(config.checkpoint_dir, f"best_bipedal_gen_{gen:04d}.pkl")
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

            if config.fitness_shaping_decay < 1.0:
                config.fitness_shaping_weight = max(
                    0.0, config.fitness_shaping_weight * config.fitness_shaping_decay
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "bipedal_interrupted.pkl")
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
        print(f"Resume with:  python train_bipedal.py --resume {ckpt}")
        return population

    ckpt = os.path.join(config.checkpoint_dir, "bipedal_final.pkl")
    population.save_checkpoint(ckpt)
    best = population.get_best_genome()
    print(f"\nFinal checkpoint: {ckpt}")
    print(f"Best fitness: {best.fitness:.1f}  "
          f"({'SOLVED' if best.fitness >= SOLVED_THRESHOLD else 'not solved'})")
    return population


def _parse_args():
    p = argparse.ArgumentParser(description="NEAT BipedalWalker-v3 training")
    p.add_argument("--resume",     type=str,   default=None)
    p.add_argument("--pop",        type=int,   default=150)
    p.add_argument("--gens",       type=int,   default=1000)
    p.add_argument("--episodes",   type=int,   default=3,
                   help="Eval episodes per genome (BipedalWalker is stochastic; use >= 3)")
    p.add_argument("--selection",  type=str,   default="tournament")
    p.add_argument("--threshold",  type=float, default=3.0)
    p.add_argument("--workers",    type=int,   default=4)
    p.add_argument("--prob-add-node",          type=float, default=0.03)
    p.add_argument("--prob-add-connection",    type=float, default=0.05)
    p.add_argument("--prob-toggle-connection", type=float, default=0.01)
    p.add_argument("--weight-new-conn-sigma",  type=float, default=0.1)
    p.add_argument("--crossover-rate",         type=float, default=0.75,
                   help="Fraction of offspring from crossover (0.0 = mutation-only)")
    p.add_argument("--elitism",    type=int,   default=2)
    # CMA-ES weight refinement
    p.add_argument("--cmaes",           action="store_true",
                   help="Enable CMA-ES weight refinement on top genomes each interval")
    p.add_argument("--cmaes-interval",  type=int,   default=10,
                   help="Apply CMA-ES every N generations (default: 10)")
    p.add_argument("--cmaes-top",       type=int,   default=3,
                   help="Number of top genomes to refine (default: 3)")
    p.add_argument("--cmaes-sigma",     type=float, default=0.3,
                   help="Initial CMA-ES sigma (step size, default: 0.3)")
    p.add_argument("--cmaes-inner-gens",type=int,   default=30,
                   help="CMA-ES inner generations per genome (default: 30)")
    p.add_argument("--cmaes-episodes",  type=int,   default=5,
                   help="Episodes for each CMA-ES fitness eval (default: 5)")
    p.add_argument("--adaptive-threshold", action="store_true")
    p.add_argument("--target-species", type=int, default=8)
    p.add_argument("--inject-gens", type=int,  default=0)
    p.add_argument("--inject-n",    type=int,  default=20)
    p.add_argument("--max-nodes",  type=int,   default=60,
                   help="Max node slots (24 inputs + 1 bias + 4 outputs = 29 base; "
                        "60 gives 31 hidden-node slots)")
    p.add_argument("--ckpt-dir",   type=str,   default="results/checkpoints/bipedal")
    p.add_argument("--results",    type=str,   default="results")
    args = p.parse_args()

    cfg = NEATConfig(
        n_inputs=24,
        n_outputs=4,
        env_type="bipedal",
        output_activation="tanh",   # continuous torques in [-1, 1]
        population_size=args.pop,
        max_generations=args.gens,
        max_nodes=args.max_nodes,
        compatibility_threshold=args.threshold,
        adaptive_threshold=args.adaptive_threshold,
        target_species=args.target_species,
        selection_strategy=args.selection,
        elitism=args.elitism,
        crossover_rate=args.crossover_rate,
        prob_add_node=args.prob_add_node,
        prob_add_connection=args.prob_add_connection,
        prob_toggle_connection=args.prob_toggle_connection,
        weight_new_connection_sigma=args.weight_new_conn_sigma,
        eval_episodes=args.episodes,
        max_episode_steps=1600,
        fitness_shaping_weight=0.0,
        stagnation_injection_gens=args.inject_gens,
        stagnation_injection_n=args.inject_n,
        n_workers=args.workers,
        checkpoint_dir=args.ckpt_dir,
        results_dir=args.results,
        # CMA-ES
        cmaes_apply_to_elites=args.cmaes,
        cmaes_apply_interval=args.cmaes_interval,
        cmaes_n_top=args.cmaes_top,
        cmaes_sigma0=args.cmaes_sigma,
        cmaes_inner_generations=args.cmaes_inner_gens,
        cmaes_eval_episodes=args.cmaes_episodes,
    )
    return cfg, args.resume


if __name__ == "__main__":
    cfg, resume = _parse_args()
    train_bipedal(cfg, resume=resume)
