"""
Phase 1 — Self-play training.

Each genome plays against opponents drawn from a rolling hall-of-fame of
past-generation champions.  When the hall-of-fame is empty (first few
generations), all genomes bootstrap against the built-in AI.

Usage
-----
    # Fresh run
    python train_volley_selfplay.py

    # Resume from a checkpoint
    python train_volley_selfplay.py --resume checkpoints/selfplay_gen_0050.pkl

    # Resume + override generations or workers
    python train_volley_selfplay.py --resume checkpoints/selfplay_final.pkl --gens 300 --workers 8
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from typing import List

from neat.config import NEATConfig
from neat.genome import Genome
from neat.population import Population
from neat.parallel_eval import parallel_evaluate_selfplay, apply_cmaes_to_elites
from neat.novelty import update_novelty_scores


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

_HOF_FILENAME = "selfplay_hof.pkl"  # hall-of-fame saved alongside population


def train_selfplay(
    config: NEATConfig,
    resume_from: str | None = None,
) -> Population:
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)

    # --- Load or initialise population ---
    if resume_from:
        print(f"Resuming from: {resume_from}")
        population = Population.load_checkpoint(resume_from)
        population.config = config  # allow CLI overrides (gens, workers, …)
    else:
        population = Population(config)
        population.initialize()

    # --- Load or initialise hall-of-fame ---
    hof_path = os.path.join(config.checkpoint_dir, _HOF_FILENAME)
    if resume_from and os.path.isfile(hof_path):
        with open(hof_path, "rb") as f:
            hall_of_fame: List[Genome] = pickle.load(f)
        print(f"  Hall-of-fame restored: {len(hall_of_fame)} genomes")
    else:
        hall_of_fame = []

    print("=" * 65)
    print("NEAT Self-Play Training")
    print(f"  Population : {config.population_size}")
    print(f"  Max gens   : {config.max_generations}")
    print(f"  Selection  : {config.selection_strategy}")
    print(f"  W-optim    : {config.weight_optimizer}")
    print(f"  Workers    : {config.n_workers}")
    print("=" * 65)

    # Novelty archive (persists across generations)
    novelty_archive: list = []

    try:
        for gen in range(config.max_generations):
            t0 = time.time()

            # --- Evaluate (parallel) ---
            parallel_evaluate_selfplay(population, hall_of_fame, config)

            # Novelty search: blend novelty score into fitness
            if config.novelty_weight > 0.0:
                update_novelty_scores(population.genomes, novelty_archive, config)
                for g in population.genomes:
                    g.fitness += config.novelty_weight * g.novelty_score

            # CMA-ES elite refinement (every N gens)
            if config.cmaes_apply_to_elites and gen % config.cmaes_apply_interval == 0:
                apply_cmaes_to_elites(population, config)

            # --- Stats ---
            population.record_stats()
            elapsed = time.time() - t0
            population.print_summary(eval_time_s=elapsed)

            # --- Update hall-of-fame ---
            best = population.get_best_genome()
            hall_of_fame.append(best.copy())
            if len(hall_of_fame) > config.hall_of_fame_size:
                hall_of_fame.pop(0)

            # --- Checkpoint ---
            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(
                    config.checkpoint_dir, f"selfplay_gen_{gen:04d}.pkl"
                )
                population.save_checkpoint(ckpt)

                best_path = os.path.join(
                    config.checkpoint_dir, f"best_selfplay_gen_{gen:04d}.pkl"
                )
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)

                # Save hall-of-fame so --resume can restore it
                with open(hof_path, "wb") as f:
                    pickle.dump(hall_of_fame, f)

                print(f"  [checkpoint saved → {ckpt}]")

            # --- Evolve ---
            population.evolve()

            # Decay shaping weight toward 0 over time
            if config.fitness_shaping_decay < 1.0:
                config.fitness_shaping_weight = max(
                    0.0, config.fitness_shaping_weight * config.fitness_shaping_decay
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        interrupt_ckpt = os.path.join(config.checkpoint_dir, "selfplay_interrupted.pkl")
        population.save_checkpoint(interrupt_ckpt)
        with open(hof_path, "wb") as f:
            pickle.dump(hall_of_fame, f)
        print(f"Saved → {interrupt_ckpt}  (HOF: {len(hall_of_fame)} genomes)")
        print("Resume with:  python train_volley_selfplay.py --resume", interrupt_ckpt)
        return population

    # Final checkpoint
    final_ckpt = os.path.join(config.checkpoint_dir, "selfplay_final.pkl")
    population.save_checkpoint(final_ckpt)
    with open(hof_path, "wb") as f:
        pickle.dump(hall_of_fame, f)
    print(f"\nFinal checkpoint: {final_ckpt}")

    return population


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="NEAT self-play training")
    parser.add_argument("--resume",    type=str,   default=None,                    help="Resume from a population checkpoint (.pkl)")
    parser.add_argument("--pop",       type=int,   default=150,                     help="Population size")
    parser.add_argument("--gens",      type=int,   default=500,                     help="Max generations")
    parser.add_argument("--episodes",  type=int,   default=3,                       help="Eval episodes per genome")
    parser.add_argument("--selection", type=str,   default="fitness_proportionate", help="Selection strategy")
    parser.add_argument("--woptim",    type=str,   default="random_perturbation",   help="Weight optimizer")
    parser.add_argument("--workers",   type=int,   default=4,                       help="Parallel worker processes")
    parser.add_argument("--shaping-weight",  type=float, default=0.0,
                        help="Survival-time fitness bonus weight (0=off, 1.0 recommended for early training)")
    parser.add_argument("--shaping-decay",   type=float, default=1.0,
                        help="Per-gen multiplier for shaping-weight (e.g. 0.998 to decay toward 0)")
    parser.add_argument("--ball-proximity",  type=float, default=0.0,
                        help="Ball-proximity reward weight (0=off, try 0.1-0.5)")
    parser.add_argument("--adaptive-threshold", action="store_true",
                        help="Auto-adjust compatibility threshold toward --target-species")
    parser.add_argument("--target-species", type=int, default=10,
                        help="Target species count when --adaptive-threshold is set")
    parser.add_argument("--inject-gens", type=int, default=0,
                        help="Inject diversity after N gens of global stagnation (0=off)")
    parser.add_argument("--inject-n", type=int, default=30,
                        help="Number of heavily-mutated genomes to inject on stagnation")
    parser.add_argument("--cmaes-elites", action="store_true",
                        help="Apply CMA-ES weight refinement to top genomes after each eval")
    parser.add_argument("--cmaes-interval", type=int, default=10,
                        help="Apply CMA-ES every N generations")
    parser.add_argument("--novelty-weight", type=float, default=0.0,
                        help="Novelty bonus weight blended into fitness (0=off, 0.2=mild)")
    parser.add_argument("--map-elites", action="store_true",
                        help="Use MAP-Elites quality-diversity grid instead of speciation")
    parser.add_argument("--threshold",  type=float, default=2.0,
                        help="Compatibility threshold for speciation")
    parser.add_argument("--ckpt-dir",  type=str,   default="results/checkpoints/volleyball_selfplay", help="Checkpoint directory")
    parser.add_argument("--results",   type=str,   default="results",               help="Results directory")
    args = parser.parse_args()

    cfg = NEATConfig(
        population_size=args.pop,
        max_generations=args.gens,
        eval_episodes=args.episodes,
        selection_strategy=args.selection,
        weight_optimizer=args.woptim,
        n_workers=args.workers,
        fitness_shaping_weight=args.shaping_weight,
        fitness_shaping_decay=args.shaping_decay,
        ball_proximity_weight=args.ball_proximity,
        adaptive_threshold=args.adaptive_threshold,
        target_species=args.target_species,
        stagnation_injection_gens=args.inject_gens,
        stagnation_injection_n=args.inject_n,
        cmaes_apply_to_elites=args.cmaes_elites,
        cmaes_apply_interval=args.cmaes_interval,
        novelty_weight=args.novelty_weight,
        map_elites_enabled=args.map_elites,
        compatibility_threshold=args.threshold,
        checkpoint_dir=args.ckpt_dir,
        results_dir=args.results,
    )
    return cfg, args.resume


if __name__ == "__main__":
    cfg, resume = _parse_args()
    train_selfplay(cfg, resume_from=resume)
