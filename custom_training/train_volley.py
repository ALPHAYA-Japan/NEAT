"""
Volleyball NEAT training — self-play and vs built-in AI modes.

Two modes selected by the first positional argument:

  selfplay     Each genome plays against opponents drawn from a rolling
               hall-of-fame of past champions.  Bootstraps against the
               built-in AI when the hall-of-fame is empty.

  builtin      Direct evolution against the built-in 120-parameter AI.
               Can be seeded from a self-play checkpoint for better
               initial diversity.

Usage
-----
    # Self-play — fresh run
    python train_volley.py selfplay

    # Self-play — resume
    python train_volley.py selfplay --resume results/checkpoints/volleyball_selfplay/selfplay_gen_0050.pkl

    # Vs built-in — fresh run
    python train_volley.py builtin

    # Vs built-in — seed from self-play checkpoint (recommended)
    python train_volley.py builtin --resume results/checkpoints/volleyball_selfplay/selfplay_final.pkl

    # Vs built-in — resume an interrupted run (preserves generation counter)
    python train_volley.py builtin --resume-builtin results/checkpoints/volleyball_vs_builtin/builtin_gen_0050.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from typing import List

import numpy as np

from neat.config import NEATConfig
from neat.genome import Genome
from neat.population import Population
from neat.parallel_eval import (
    parallel_evaluate_selfplay,
    parallel_evaluate_vs_builtin,
    apply_cmaes_to_elites,
)
from neat.novelty import update_novelty_scores


# ---------------------------------------------------------------------------
# Stabilizer (vs-builtin only)
# ---------------------------------------------------------------------------

def _make_stabilizer_fitness_fn(config: NEATConfig):
    """Build a deterministic single-genome fitness function for re-evaluation."""
    from neat.network import NetworkEvaluator
    from envs.slimevolley_wrapper import SlimeVolleyWrapper

    evaluator = NetworkEvaluator(config, use_jax=False)
    env = SlimeVolleyWrapper(render=False)

    def fitness_fn(genome, seeds: list[int]) -> float:
        params = genome.to_network_params()
        if params is None:
            return -5.0
        fwd = evaluator.make_forward(params)
        return env.evaluate_genome(
            fwd,
            n_episodes=len(seeds),
            max_steps=config.max_episode_steps,
            seeds=seeds,
            shaping_weight=config.fitness_shaping_weight,
            ball_proximity_weight=config.ball_proximity_weight,
        )

    return fitness_fn, env


def _stabilize_top_genomes(population: Population, config: NEATConfig, gen: int) -> None:
    """Re-evaluate top-K genomes on extra seeds and blend into fitness."""
    if config.stabilizer_interval <= 0:
        return
    if config.stabilizer_top_k <= 0 or config.stabilizer_extra_episodes <= 0:
        return
    if gen % config.stabilizer_interval != 0:
        return

    top_k = min(config.stabilizer_top_k, len(population.genomes))
    if top_k == 0:
        return

    blend = float(np.clip(config.stabilizer_blend, 0.0, 1.0))
    top = sorted(population.genomes, key=lambda g: g.fitness, reverse=True)[:top_k]
    fitness_fn, env = _make_stabilizer_fitness_fn(config)

    print(
        f"    [stabilizer] re-evaluating top {top_k} "
        f"on {config.stabilizer_extra_episodes} extra episodes (blend={blend:.2f})"
    )

    try:
        for rank, genome in enumerate(top, start=1):
            rng = np.random.default_rng(
                config.stabilizer_seed_base + gen * 100_000 + genome.genome_id
            )
            seeds = [
                int(rng.integers(0, 2**31 - 1))
                for _ in range(config.stabilizer_extra_episodes)
            ]
            old = genome.fitness
            refreshed = fitness_fn(genome, seeds)
            genome.fitness = (1.0 - blend) * old + blend * refreshed
            print(
                f"      rank {rank:2d} id={genome.genome_id:4d}: "
                f"{old:+.3f} -> {refreshed:+.3f} => {genome.fitness:+.3f}"
            )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Self-play training loop
# ---------------------------------------------------------------------------

_HOF_FILENAME = "selfplay_hof.pkl"


def _train_selfplay(config: NEATConfig, resume: str | None) -> Population:
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)

    if resume:
        print(f"Resuming from: {resume}")
        population = Population.load_checkpoint(resume)
        population.config = config
    else:
        population = Population(config)
        population.initialize()

    hof_path = os.path.join(config.checkpoint_dir, _HOF_FILENAME)
    if resume and os.path.isfile(hof_path):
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

    novelty_archive: list = []

    try:
        for gen in range(config.max_generations):
            t0 = time.time()

            parallel_evaluate_selfplay(population, hall_of_fame, config)

            if config.novelty_weight > 0.0:
                update_novelty_scores(population.genomes, novelty_archive, config)
                for g in population.genomes:
                    g.fitness += config.novelty_weight * g.novelty_score

            if config.cmaes_apply_to_elites and gen % config.cmaes_apply_interval == 0:
                apply_cmaes_to_elites(population, config)

            population.record_stats()
            population.print_summary(eval_time_s=time.time() - t0)

            best = population.get_best_genome()
            hall_of_fame.append(best.copy())
            if len(hall_of_fame) > config.hall_of_fame_size:
                hall_of_fame.pop(0)

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(config.checkpoint_dir, f"selfplay_gen_{gen:04d}.pkl")
                population.save_checkpoint(ckpt)
                with open(os.path.join(config.checkpoint_dir, f"best_selfplay_gen_{gen:04d}.pkl"), "wb") as f:
                    pickle.dump(best, f)
                with open(hof_path, "wb") as f:
                    pickle.dump(hall_of_fame, f)
                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

            if config.fitness_shaping_decay < 1.0:
                config.fitness_shaping_weight = max(
                    0.0, config.fitness_shaping_weight * config.fitness_shaping_decay
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "selfplay_interrupted.pkl")
        population.save_checkpoint(ckpt)
        with open(hof_path, "wb") as f:
            pickle.dump(hall_of_fame, f)
        print(f"Saved → {ckpt}  (HOF: {len(hall_of_fame)} genomes)")
        print(f"Resume with:  python train_volley.py selfplay --resume {ckpt}")
        return population

    final_ckpt = os.path.join(config.checkpoint_dir, "selfplay_final.pkl")
    population.save_checkpoint(final_ckpt)
    with open(hof_path, "wb") as f:
        pickle.dump(hall_of_fame, f)
    print(f"\nFinal checkpoint: {final_ckpt}")
    return population


# ---------------------------------------------------------------------------
# Vs built-in training loop
# ---------------------------------------------------------------------------

def _train_builtin(
    config: NEATConfig,
    resume: str | None,
    resume_builtin: str | None,
) -> Population:
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)

    if resume_builtin:
        print(f"Resuming builtin training from: {resume_builtin}")
        population = Population.load_checkpoint(resume_builtin)
        population.config = config
        start_gen = population.generation
        print(f"  Continuing from generation {start_gen}")
    elif resume:
        print(f"Seeding from self-play checkpoint: {resume}")
        population = Population.load_checkpoint(resume)
        population.config = config
        start_gen = 0
    else:
        population = Population(config)
        population.initialize()
        start_gen = 0

    print("=" * 65)
    print("NEAT Training vs Built-in AI")
    print(f"  Population : {config.population_size}")
    print(f"  Max gens   : {config.max_generations}")
    print(f"  Selection  : {config.selection_strategy}")
    print(f"  W-optim    : {config.weight_optimizer}")
    print(f"  Workers    : {config.n_workers}")
    print("=" * 65)

    hof_p2: list = []
    novelty_archive: list = []

    try:
        for gen in range(start_gen, start_gen + config.max_generations):
            t0 = time.time()

            parallel_evaluate_vs_builtin(population, config)

            if config.phase2_hof_opponent_prob > 0.0 and hof_p2:
                builtin_fits = {g.genome_id: g.fitness for g in population.genomes}
                parallel_evaluate_selfplay(population, hof_p2, config)
                p = config.phase2_hof_opponent_prob
                for g in population.genomes:
                    g.fitness = (1.0 - p) * builtin_fits[g.genome_id] + p * g.fitness

            if config.novelty_weight > 0.0:
                update_novelty_scores(population.genomes, novelty_archive, config)
                for g in population.genomes:
                    g.fitness += config.novelty_weight * g.novelty_score

            if config.complexity_hidden_penalty > 0.0 or config.complexity_conn_penalty > 0.0:
                for g in population.genomes:
                    g.fitness -= (
                        config.complexity_hidden_penalty * g.n_hidden_nodes()
                        + config.complexity_conn_penalty * g.n_enabled_connections()
                    )

            if config.cmaes_apply_to_elites and (gen - start_gen) % config.cmaes_apply_interval == 0:
                apply_cmaes_to_elites(population, config)

            _stabilize_top_genomes(population, config, gen)

            population.record_stats()
            population.print_summary(eval_time_s=time.time() - t0)

            best = population.get_best_genome()

            if config.phase2_hof_opponent_prob > 0.0:
                hof_p2.append(best.copy())
                if len(hof_p2) > config.hall_of_fame_size:
                    hof_p2.pop(0)

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(config.checkpoint_dir, f"builtin_gen_{gen:04d}.pkl")
                population.save_checkpoint(ckpt)
                with open(os.path.join(config.checkpoint_dir, f"best_builtin_gen_{gen:04d}.pkl"), "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

            if config.fitness_shaping_decay < 1.0:
                config.fitness_shaping_weight = max(
                    0.0, config.fitness_shaping_weight * config.fitness_shaping_decay
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "builtin_interrupted.pkl")
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
        print(f"Resume with:  python train_volley.py builtin --resume-builtin {ckpt}")
        return population

    final_ckpt = os.path.join(config.checkpoint_dir, "builtin_final.pkl")
    population.save_checkpoint(final_ckpt)
    print(f"\nFinal checkpoint: {final_ckpt}")
    return population


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Volleyball NEAT training — self-play and vs built-in AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument("mode", choices=["selfplay", "builtin"],
                        help="Training mode")

    # --- resume ---
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume self-play, or seed builtin from any checkpoint")
    parser.add_argument("--resume-builtin", type=str, default=None,
                        help="(builtin only) Resume interrupted builtin run, preserving generation counter")

    # --- population / speciation ---
    parser.add_argument("--pop",       type=int,   default=150)
    parser.add_argument("--gens",      type=int,   default=500)
    parser.add_argument("--episodes",  type=int,   default=3)
    parser.add_argument("--selection", type=str,   default="fitness_proportionate")
    parser.add_argument("--woptim",    type=str,   default="random_perturbation")
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--adaptive-threshold", action="store_true")
    parser.add_argument("--target-species", type=int, default=10)
    parser.add_argument("--workers",   type=int,   default=4)
    parser.add_argument("--elitism",   type=int,   default=2)
    parser.add_argument("--max-nodes", type=int,   default=50)

    # --- mutation ---
    parser.add_argument("--prob-add-node",          type=float, default=0.03)
    parser.add_argument("--prob-add-connection",    type=float, default=0.05)
    parser.add_argument("--prob-toggle-connection", type=float, default=0.01)
    parser.add_argument("--weight-new-conn-sigma",  type=float, default=0.1)
    parser.add_argument("--crossover-rate",         type=float, default=0.75)
    parser.add_argument("--depth-split-bias",       type=float, default=0.0,
                        help="(builtin) Prob that add-node splits a hidden-source connection")
    parser.add_argument("--hidden-conn-bias",       type=float, default=0.0,
                        help="(builtin) Prob that add-connection uses a hidden source")

    # --- shaping ---
    parser.add_argument("--shaping-weight", type=float, default=0.0)
    parser.add_argument("--shaping-decay",  type=float, default=1.0)
    parser.add_argument("--ball-proximity", type=float, default=0.0)

    # --- diversity injection ---
    parser.add_argument("--inject-gens", type=int, default=0)
    parser.add_argument("--inject-n",    type=int, default=30)

    # --- novelty / MAP-Elites ---
    parser.add_argument("--novelty-weight",  type=float, default=0.0)
    parser.add_argument("--map-elites",      action="store_true")
    parser.add_argument("--map-elites-bins", type=int,   default=8)

    # --- CMA-ES ---
    parser.add_argument("--cmaes-elites",   action="store_true")
    parser.add_argument("--cmaes-interval", type=int,   default=10)
    parser.add_argument("--cmaes-top",      type=int,   default=3)

    # --- eval seeds ---
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[])

    # --- builtin-only features ---
    parser.add_argument("--phase2-hof-prob",  type=float, default=0.0,
                        help="(builtin) Fraction of episodes using past-best-NEAT opponents")
    parser.add_argument("--complexity-hidden-penalty", type=float, default=0.0,
                        help="(builtin) Fitness penalty per hidden node")
    parser.add_argument("--complexity-conn-penalty",   type=float, default=0.0,
                        help="(builtin) Fitness penalty per enabled connection")
    parser.add_argument("--stabilizer-interval",       type=int,   default=0,
                        help="(builtin) Re-evaluate top genomes every N gens (0=off)")
    parser.add_argument("--stabilizer-top-k",          type=int,   default=5)
    parser.add_argument("--stabilizer-extra-episodes", type=int,   default=5)
    parser.add_argument("--stabilizer-blend",          type=float, default=0.5)
    parser.add_argument("--stabilizer-seed-base",      type=int,   default=1337)

    # --- I/O ---
    parser.add_argument("--ckpt-dir", type=str, default=None,
                        help="Checkpoint directory (default: results/checkpoints/volleyball_<mode>)")
    parser.add_argument("--results",  type=str, default="results")

    args = parser.parse_args()

    default_ckpt = (
        "results/checkpoints/volleyball_selfplay"
        if args.mode == "selfplay"
        else "results/checkpoints/volleyball_vs_builtin"
    )

    cfg = NEATConfig(
        population_size=args.pop,
        max_generations=args.gens,
        eval_episodes=args.episodes,
        selection_strategy=args.selection,
        weight_optimizer=args.woptim,
        crossover_rate=args.crossover_rate,
        prob_add_node=args.prob_add_node,
        prob_add_connection=args.prob_add_connection,
        prob_toggle_connection=args.prob_toggle_connection,
        depth_split_bias=args.depth_split_bias,
        hidden_conn_bias=args.hidden_conn_bias,
        weight_new_connection_sigma=args.weight_new_conn_sigma,
        elitism=args.elitism,
        compatibility_threshold=args.threshold,
        adaptive_threshold=args.adaptive_threshold,
        target_species=args.target_species,
        n_workers=args.workers,
        max_nodes=args.max_nodes,
        fitness_shaping_weight=args.shaping_weight,
        fitness_shaping_decay=args.shaping_decay,
        ball_proximity_weight=args.ball_proximity,
        stagnation_injection_gens=args.inject_gens,
        stagnation_injection_n=args.inject_n,
        novelty_weight=args.novelty_weight,
        map_elites_enabled=args.map_elites,
        map_elites_n_bins=args.map_elites_bins,
        cmaes_apply_to_elites=args.cmaes_elites,
        cmaes_apply_interval=args.cmaes_interval,
        cmaes_n_top=args.cmaes_top,
        eval_seeds=args.eval_seeds,
        phase2_hof_opponent_prob=args.phase2_hof_prob,
        complexity_hidden_penalty=args.complexity_hidden_penalty,
        complexity_conn_penalty=args.complexity_conn_penalty,
        stabilizer_interval=args.stabilizer_interval,
        stabilizer_top_k=args.stabilizer_top_k,
        stabilizer_extra_episodes=args.stabilizer_extra_episodes,
        stabilizer_blend=args.stabilizer_blend,
        stabilizer_seed_base=args.stabilizer_seed_base,
        checkpoint_dir=args.ckpt_dir if args.ckpt_dir else default_ckpt,
        results_dir=args.results,
    )

    return cfg, args.mode, args.resume, getattr(args, "resume_builtin", None)


if __name__ == "__main__":
    cfg, mode, resume, resume_builtin = _parse_args()

    if mode == "selfplay":
        _train_selfplay(cfg, resume=resume)
    else:
        _train_builtin(cfg, resume=resume, resume_builtin=resume_builtin)
