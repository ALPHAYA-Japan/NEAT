"""
Phase 2 — Direct evolution against the built-in AI.

Can be run standalone (fresh population) or from a self-play checkpoint
(recommended: better initial diversity from self-play).

Usage
-----
    # Fresh run
    python train_vs_builtin.py

    # Start from a self-play checkpoint (recommended)
    python train_vs_builtin.py --resume checkpoints/selfplay_final.pkl

    # Resume an interrupted builtin training run
    python train_vs_builtin.py --resume-builtin checkpoints/builtin_gen_0050.pkl

    # Resume builtin + override remaining generations
    python train_vs_builtin.py --resume-builtin checkpoints/builtin_gen_0050.pkl --gens 200
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np

from neat.config import NEATConfig
from neat.population import Population
from neat.parallel_eval import (
    parallel_evaluate_vs_builtin,
    parallel_evaluate_selfplay,
    apply_cmaes_to_elites,
)
from neat.novelty import update_novelty_scores


def _make_stabilizer_fitness_fn(config: NEATConfig):
    """Build a deterministic single-genome fitness function for re-evaluation."""
    from neat.network import NetworkEvaluator

    env_type = getattr(config, "env_type", "volleyball")
    evaluator = NetworkEvaluator(config, use_jax=False)

    if env_type == "cartpole":
        from envs.cartpole_wrapper import CartPoleWrapper
        env = CartPoleWrapper(render=False)
    elif env_type == "lunarlander":
        from envs.lunarlander_wrapper import LunarLanderWrapper
        env = LunarLanderWrapper(render=False)
    elif env_type == "bipedal":
        from envs.bipedal_wrapper import BipedalWrapper
        env = BipedalWrapper(render=False)
    elif env_type == "pong_ram":
        from envs.pong_ram_wrapper import PongRamWrapper
        env = PongRamWrapper(render=False)
    elif env_type == "volleyball_survival":
        from envs.volleyball_survival_wrapper import VolleyballSurvivalWrapper
        env = VolleyballSurvivalWrapper(render=False)
    else:
        from envs.slimevolley_wrapper import SlimeVolleyWrapper
        env = SlimeVolleyWrapper(render=False)

    def fitness_fn(genome, seeds: list[int]) -> float:
        params = genome.to_network_params()
        if params is None:
            return -5.0
        fwd = evaluator.make_forward(params)

        kwargs = {
            "n_episodes": len(seeds),
            "max_steps": config.max_episode_steps,
            "seeds": seeds,
        }

        if env_type in ("volleyball", "volleyball_survival"):
            return env.evaluate_genome(
                fwd,
                shaping_weight=config.fitness_shaping_weight,
                ball_proximity_weight=config.ball_proximity_weight,
                **kwargs,
            )
        return env.evaluate_genome(fwd, **kwargs)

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
# Main training loop
# ---------------------------------------------------------------------------

def train_vs_builtin(
    config: NEATConfig,
    resume_from: str | None = None,
    resume_builtin: str | None = None,
) -> Population:
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)

    if resume_builtin:
        # Continue an interrupted builtin run from where it left off
        print(f"Resuming builtin training from: {resume_builtin}")
        population = Population.load_checkpoint(resume_builtin)
        population.config = config
        start_gen = population.generation
        print(f"  Continuing from generation {start_gen}")
    elif resume_from:
        # Seed from a self-play (or other) checkpoint, start gen counter fresh
        print(f"Initialising from self-play checkpoint: {resume_from}")
        population = Population.load_checkpoint(resume_from)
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

    # Phase-2 hall-of-fame (for HoF opponent blending)
    hof_p2: list = []
    # Novelty archive (persists across generations)
    novelty_archive: list = []

    try:
        for gen in range(start_gen, start_gen + config.max_generations):
            t0 = time.time()

            # Main evaluation vs built-in AI
            parallel_evaluate_vs_builtin(population, config)

            # Phase-2 HoF blending: re-evaluate fraction of episodes vs past-best-NEAT
            if config.phase2_hof_opponent_prob > 0.0 and hof_p2:
                builtin_fits = {g.genome_id: g.fitness for g in population.genomes}
                parallel_evaluate_selfplay(population, hof_p2, config)
                p = config.phase2_hof_opponent_prob
                for g in population.genomes:
                    g.fitness = (1.0 - p) * builtin_fits[g.genome_id] + p * g.fitness

            # Novelty search: blend novelty score into fitness
            if config.novelty_weight > 0.0:
                update_novelty_scores(population.genomes, novelty_archive, config)
                for g in population.genomes:
                    g.fitness += config.novelty_weight * g.novelty_score

            # Optional complexity penalty to discourage topology bloat.
            if (config.complexity_hidden_penalty > 0.0
                    or config.complexity_conn_penalty > 0.0):
                for g in population.genomes:
                    g.fitness -= (
                        config.complexity_hidden_penalty * g.n_hidden_nodes()
                        + config.complexity_conn_penalty * g.n_enabled_connections()
                    )

            # CMA-ES elite refinement (every N gens)
            if (config.cmaes_apply_to_elites
                    and (gen - start_gen) % config.cmaes_apply_interval == 0):
                apply_cmaes_to_elites(population, config)

            # Re-evaluate top genomes on extra seeds to reduce lucky outliers.
            _stabilize_top_genomes(population, config, gen)

            elapsed = time.time() - t0
            population.record_stats()
            population.print_summary(eval_time_s=elapsed)

            best = population.get_best_genome()

            # Update phase-2 HoF
            if config.phase2_hof_opponent_prob > 0.0:
                hof_p2.append(best.copy())
                if len(hof_p2) > config.hall_of_fame_size:
                    hof_p2.pop(0)

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(
                    config.checkpoint_dir, f"builtin_gen_{gen:04d}.pkl"
                )
                population.save_checkpoint(ckpt)

                best_path = os.path.join(
                    config.checkpoint_dir, f"best_builtin_gen_{gen:04d}.pkl"
                )
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)

                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

            # Decay shaping weight toward 0 over time
            if config.fitness_shaping_decay < 1.0:
                config.fitness_shaping_weight = max(
                    0.0, config.fitness_shaping_weight * config.fitness_shaping_decay
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        interrupt_ckpt = os.path.join(config.checkpoint_dir, "builtin_interrupted.pkl")
        population.save_checkpoint(interrupt_ckpt)
        print(f"Saved → {interrupt_ckpt}")
        print("Resume with:  python train_vs_builtin.py --resume-builtin", interrupt_ckpt)
        return population

    final_ckpt = os.path.join(config.checkpoint_dir, "builtin_final.pkl")
    population.save_checkpoint(final_ckpt)
    print(f"\nFinal checkpoint: {final_ckpt}")

    return population


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="NEAT training vs built-in AI")
    parser.add_argument("--resume",         type=str, default=None, help="Seed from a self-play checkpoint (starts gen counter from 0)")
    parser.add_argument("--resume-builtin",  type=str, default=None, help="Resume an interrupted builtin run (continues from saved generation)")
    parser.add_argument("--pop",       type=int,   default=150,                     help="Population size")
    parser.add_argument("--gens",      type=int,   default=500,                     help="Max generations")
    parser.add_argument("--episodes",  type=int,   default=3,                       help="Eval episodes per genome")
    parser.add_argument("--selection", type=str,   default="fitness_proportionate", help="Selection strategy")
    parser.add_argument("--woptim",    type=str,   default="random_perturbation",   help="Weight optimizer")
    parser.add_argument("--crossover-rate",  type=float, default=0.75,
                        help="Fraction of offspring from crossover (lower = more mutation-only offspring, helps structural diversity)")
    parser.add_argument("--prob-add-node",   type=float, default=0.03,
                        help="Probability of add-node mutation per genome (raise to 0.05-0.10 if topology stagnates)")
    parser.add_argument("--depth-split-bias", type=float, default=0.0,
                        help="Prob that add-node splits a hidden-source connection (0=uniform, 0.7=deep-biased)")
    parser.add_argument("--hidden-conn-bias", type=float, default=0.0,
                        help="Prob that add-connection uses a hidden node as source (0=uniform, 0.6=deep-biased)")
    parser.add_argument("--threshold",       type=float, default=2.0,
                        help="Compatibility threshold for speciation (default 2.0 matches the non-normalised distance formula)")
    parser.add_argument("--workers",        type=int,   default=4,                       help="Parallel worker processes")
    parser.add_argument("--shaping-weight",  type=float, default=0.0,
                        help="Survival-time fitness bonus weight (0=off, 1.0 recommended for early training)")
    parser.add_argument("--prob-add-connection", type=float, default=0.05,
                        help="Probability of add-connection mutation per genome")
    parser.add_argument("--prob-toggle-connection", type=float, default=0.01,
                        help="Probability of toggle-connection mutation (0.0 prevents orphaned nodes)")
    parser.add_argument("--weight-new-conn-sigma", type=float, default=0.1,
                        help="Std-dev for weights of newly mutated-in connections (small = silent start)")
    parser.add_argument("--elitism", type=int, default=2,
                        help="Elite survivors per species carried over without mutation")
    parser.add_argument("--shaping-decay", type=float, default=1.0,
                        help="Per-gen multiplier for shaping-weight (e.g. 0.998 to decay toward 0)")
    parser.add_argument("--ball-proximity", type=float, default=0.0,
                        help="Ball-proximity reward weight (0=off, try 0.1-0.5)")
    parser.add_argument("--adaptive-threshold", action="store_true",
                        help="Auto-adjust compatibility threshold toward --target-species")
    parser.add_argument("--target-species", type=int, default=10,
                        help="Target species count when --adaptive-threshold is set")
    parser.add_argument("--inject-gens", type=int, default=0,
                        help="Inject diversity after N gens of global stagnation (0=off)")
    parser.add_argument("--inject-n", type=int, default=30,
                        help="Number of heavily-mutated genomes to inject on stagnation")
    parser.add_argument("--phase2-hof-prob", type=float, default=0.0,
                        help="Fraction of eval episodes using past-best-NEAT opponents (0=off)")
    parser.add_argument("--cmaes-elites", action="store_true",
                        help="Apply CMA-ES weight refinement to top genomes after each eval")
    parser.add_argument("--cmaes-interval", type=int, default=10,
                        help="Apply CMA-ES every N generations")
    parser.add_argument("--cmaes-top", type=int, default=3,
                        help="Number of top genomes to refine with CMA-ES")
    parser.add_argument("--novelty-weight", type=float, default=0.0,
                        help="Novelty bonus weight blended into fitness (0=off, 0.2=mild)")
    parser.add_argument("--map-elites", action="store_true",
                        help="Use MAP-Elites quality-diversity grid instead of speciation")
    parser.add_argument("--map-elites-bins", type=int, default=8,
                        help="Grid resolution per axis for MAP-Elites")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[],
                        help="Fixed RNG seeds for evaluation episodes (deterministic eval)")
    parser.add_argument("--max-nodes", type=int,   default=50,
                        help="Max node slots in weight matrix (12 inputs + 1 bias + 3 outputs = 16 base; "
                             "default 50 gives 34 hidden-node slots; use 20 for compact networks)")
    parser.add_argument("--complexity-hidden-penalty", type=float, default=0.0,
                        help="Penalty per hidden node subtracted from fitness (0=off)")
    parser.add_argument("--complexity-conn-penalty", type=float, default=0.0,
                        help="Penalty per enabled connection subtracted from fitness (0=off)")
    parser.add_argument("--stabilizer-interval", type=int, default=0,
                        help="Re-evaluate top genomes every N generations (0=off)")
    parser.add_argument("--stabilizer-top-k", type=int, default=5,
                        help="Number of top genomes to re-evaluate when stabilizer runs")
    parser.add_argument("--stabilizer-extra-episodes", type=int, default=5,
                        help="Extra episodes per top genome during stabilizer pass")
    parser.add_argument("--stabilizer-blend", type=float, default=0.5,
                        help="Blend factor for refreshed fitness: (1-b)*old + b*new")
    parser.add_argument("--stabilizer-seed-base", type=int, default=1337,
                        help="Base RNG seed used to generate stabilizer episode seeds")
    parser.add_argument("--ckpt-dir",  type=str,   default="results/checkpoints/volleyball_vs_builtin", help="Checkpoint directory")
    parser.add_argument("--results",   type=str,   default="results",               help="Results directory")
    args = parser.parse_args()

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
        n_workers=args.workers,
        fitness_shaping_weight=args.shaping_weight,
        fitness_shaping_decay=args.shaping_decay,
        ball_proximity_weight=args.ball_proximity,
        adaptive_threshold=args.adaptive_threshold,
        target_species=args.target_species,
        stagnation_injection_gens=args.inject_gens,
        stagnation_injection_n=args.inject_n,
        phase2_hof_opponent_prob=args.phase2_hof_prob,
        cmaes_apply_to_elites=args.cmaes_elites,
        cmaes_apply_interval=args.cmaes_interval,
        cmaes_n_top=args.cmaes_top,
        novelty_weight=args.novelty_weight,
        map_elites_enabled=args.map_elites,
        map_elites_n_bins=args.map_elites_bins,
        eval_seeds=args.eval_seeds,
        max_nodes=args.max_nodes,
        complexity_hidden_penalty=args.complexity_hidden_penalty,
        complexity_conn_penalty=args.complexity_conn_penalty,
        stabilizer_interval=args.stabilizer_interval,
        stabilizer_top_k=args.stabilizer_top_k,
        stabilizer_extra_episodes=args.stabilizer_extra_episodes,
        stabilizer_blend=args.stabilizer_blend,
        stabilizer_seed_base=args.stabilizer_seed_base,
        checkpoint_dir=args.ckpt_dir,
        results_dir=args.results,
    )
    return cfg, args.resume, args.resume_builtin


if __name__ == "__main__":
    cfg, resume, resume_builtin = _parse_args()
    train_vs_builtin(cfg, resume_from=resume, resume_builtin=resume_builtin)
