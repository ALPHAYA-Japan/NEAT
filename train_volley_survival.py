"""
Volleyball Survival NEAT training.

Same environment as SlimeVolley-v0 but reward is shaped for ball-tracking
and survival rather than competitive scoring.  This is a curriculum step
between LunarLander-v2 and the full competitive volleyball task.

Because the observation and action spaces are IDENTICAL to train_vs_builtin.py,
a checkpoint trained here can be loaded directly into Phase 2:
    python train_vs_builtin.py --resume results/checkpoints/volleyball_survival/survival_final.pkl

Fitness formula (default weights):
    proximity_weight=1.0  → mean per-step ball proximity [0,1]
    survival_weight=0.5   → fraction of max_steps survived
    touch_weight=2.0      → touches per episode
    competitive_weight=0.0 → raw ±1 competitive score (0 = pure survival mode)

Usage
-----
    python train_volley_survival.py
    python train_volley_survival.py --workers 8 --gens 300
    python train_volley_survival.py --resume results/checkpoints/volleyball_survival/survival_gen_0100.pkl

    # After converging, feed into competitive training:
    python train_vs_builtin.py --resume results/checkpoints/volleyball_survival/survival_final.pkl \\
        --shaping-weight 1.0 --shaping-decay 0.998 --workers 8
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

from neat.config import NEATConfig
from neat.population import Population
from neat.parallel_eval import _run_parallel, apply_cmaes_to_elites

# ---------------------------------------------------------------------------
# Worker: evaluate on volleyball survival reward
# ---------------------------------------------------------------------------

def _worker_survival(args):
    """Evaluate one genome under the survival reward.  Runs in a worker."""
    genome_params, config, n_episodes, max_steps, seeds, pw, sw, tw, cw = args
    try:
        from envs.volleyball_survival_wrapper import VolleyballSurvivalWrapper
        from neat.network import NetworkEvaluator

        env = VolleyballSurvivalWrapper(
            proximity_weight=pw,
            survival_weight=sw,
            touch_weight=tw,
            competitive_weight=cw,
        )
        evaluator = NetworkEvaluator(config, use_jax=False)
        fwd = evaluator.make_forward(genome_params)
        fitness = env.evaluate_genome(
            fwd,
            n_episodes=n_episodes,
            max_steps=max_steps,
            seeds=seeds if seeds else None,
        )
        env.close()
        return float(fitness)
    except Exception:
        return 0.0


def _parallel_evaluate_survival(population, config, pw, sw, tw, cw) -> None:
    args_list = [
        (
            g.to_network_params(),
            config,
            config.eval_episodes,
            config.max_episode_steps,
            config.eval_seeds,
            pw, sw, tw, cw,
        )
        for g in population.genomes
    ]
    _run_parallel(args_list, population, _worker_survival, config.n_workers)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_volleyball_survival(
    config: NEATConfig,
    resume: str | None = None,
    proximity_weight: float = 1.0,
    survival_weight: float = 0.5,
    touch_weight: float = 2.0,
    competitive_weight: float = 0.0,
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

    print("=" * 65)
    print("NEAT Training — Volleyball Survival (curriculum mode)")
    print(f"  Population       : {config.population_size}")
    print(f"  Max gens         : {config.max_generations}")
    print(f"  Episodes         : {config.eval_episodes}")
    print(f"  Workers          : {config.n_workers}")
    print(f"  Proximity weight : {proximity_weight}")
    print(f"  Survival weight  : {survival_weight}")
    print(f"  Touch weight     : {touch_weight}")
    print(f"  Competitive wt   : {competitive_weight}")
    print(f"  → Resume with train_vs_builtin.py --resume <checkpoint>")
    print("=" * 65)

    try:
        for gen in range(start_gen, start_gen + config.max_generations):
            t0 = time.time()

            _parallel_evaluate_survival(
                population, config,
                proximity_weight, survival_weight, touch_weight, competitive_weight,
            )

            # Optional CMA-ES elite refinement (enabled by default for survival).
            if config.cmaes_apply_to_elites and gen % config.cmaes_apply_interval == 0:
                apply_cmaes_to_elites(population, config)

            elapsed = time.time() - t0
            population.record_stats()
            population.print_summary(eval_time_s=elapsed)

            best = population.get_best_genome()

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(config.checkpoint_dir, f"survival_gen_{gen:04d}.pkl")
                best_path = os.path.join(config.checkpoint_dir, f"best_survival_gen_{gen:04d}.pkl")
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
        ckpt = os.path.join(config.checkpoint_dir, "survival_interrupted.pkl")
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
        print(f"Resume:  python train_volley_survival.py --resume {ckpt}")
        print(f"Phase 2: python train_vs_builtin.py --resume {ckpt}")
        return population

    ckpt = os.path.join(config.checkpoint_dir, "survival_final.pkl")
    population.save_checkpoint(ckpt)
    print(f"\nFinal checkpoint: {ckpt}")
    print(f"Next step: python train_vs_builtin.py --resume {ckpt} --workers 8 "
          f"--shaping-weight 1.0 --shaping-decay 0.998")
    return population


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="NEAT Volleyball Survival training")
    p.add_argument("--resume",      type=str,   default=None)
    p.add_argument("--pop",         type=int,   default=150)
    p.add_argument("--gens",        type=int,   default=300)
    p.add_argument("--episodes",    type=int,   default=3)
    p.add_argument("--workers",     type=int,   default=4)
    p.add_argument("--selection",   type=str,   default="tournament")
    p.add_argument("--threshold",   type=float, default=3.0)
    p.add_argument("--elitism",     type=int,   default=2)
    p.add_argument("--prob-add-node",          type=float, default=0.02)
    p.add_argument("--prob-add-connection",    type=float, default=0.04)
    p.add_argument("--prob-toggle-connection", type=float, default=0.0)
    p.add_argument("--weight-new-conn-sigma",  type=float, default=0.1)
    p.add_argument("--adaptive-threshold",     action="store_true")
    p.add_argument("--target-species",         type=int,   default=8)
    p.add_argument("--inject-gens",            type=int,   default=0)
    p.add_argument("--inject-n",               type=int,   default=25)
    p.add_argument("--eval-seeds",             type=int, nargs="+", default=[],
                   help="Fixed RNG seeds for evaluation episodes (deterministic eval)")
    p.add_argument("--proximity-weight",   type=float, default=1.0,
                   help="Reward weight for ball proximity (default 1.0)")
    p.add_argument("--survival-weight",    type=float, default=0.5,
                   help="Reward weight for survival fraction (default 0.5)")
    p.add_argument("--touch-weight",       type=float, default=2.0,
                   help="Reward per ball touch (default 2.0)")
    p.add_argument("--competitive-weight", type=float, default=0.0,
                   help="Weight on raw ±1 competitive score (0 = pure survival)")
    p.add_argument("--no-cmaes", action="store_true",
                   help="Disable CMA-ES elite refinement")
    p.add_argument("--cmaes-interval", type=int, default=5,
                   help="Apply CMA-ES every N generations (default 5)")
    p.add_argument("--cmaes-top", type=int, default=3,
                   help="Number of top genomes refined by CMA-ES (default 3)")
    p.add_argument("--cmaes-episodes", type=int, default=5,
                   help="Episodes per CMA-ES inner fitness eval (default 5)")
    p.add_argument("--ckpt-dir",    type=str,   default="results/checkpoints/volleyball_survival")
    p.add_argument("--results",     type=str,   default="results")
    args = p.parse_args()

    cfg = NEATConfig(
        n_inputs=12,
        n_outputs=3,
        env_type="volleyball_survival",
        output_activation="sigmoid",
        population_size=args.pop,
        max_generations=args.gens,
        max_nodes=100,
        compatibility_threshold=args.threshold,
        adaptive_threshold=args.adaptive_threshold,
        target_species=args.target_species,
        selection_strategy=args.selection,
        elitism=args.elitism,
        prob_add_node=args.prob_add_node,
        prob_add_connection=args.prob_add_connection,
        prob_toggle_connection=args.prob_toggle_connection,
        weight_new_connection_sigma=args.weight_new_conn_sigma,
        eval_episodes=args.episodes,
        max_episode_steps=3000,
        cmaes_apply_to_elites=not args.no_cmaes,
        cmaes_apply_interval=args.cmaes_interval,
        cmaes_n_top=args.cmaes_top,
        cmaes_eval_episodes=args.cmaes_episodes,
        stagnation_injection_gens=args.inject_gens,
        stagnation_injection_n=args.inject_n,
        eval_seeds=args.eval_seeds,
        n_workers=args.workers,
        checkpoint_dir=args.ckpt_dir,
        results_dir=args.results,
    )
    return cfg, args


if __name__ == "__main__":
    cfg, args = _parse_args()
    train_volleyball_survival(
        cfg,
        resume=args.resume,
        proximity_weight=args.proximity_weight,
        survival_weight=args.survival_weight,
        touch_weight=args.touch_weight,
        competitive_weight=args.competitive_weight,
    )
