"""
CPU-parallel genome evaluation.

Uses concurrent.futures.ProcessPoolExecutor instead of multiprocessing.Pool
because Pool.AsyncResult.get(timeout=T) can hang indefinitely on Windows when
a worker process is killed by the OS — a known CPython bug.  ProcessPoolExecutor
handles crashed/killed workers more reliably and supports per-future timeouts.

Worker functions MUST be module-level (not closures) so they can be
pickled by the 'spawn' start method used on Windows.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Optional

import numpy as np


def _worker_init():
    """Ignore SIGINT in worker processes so Ctrl+C is handled only by the main process.
    Also disable SDL display so pygame/slimevolleygym never tries to open a window
    inside a worker process (which can hang indefinitely on Windows).
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


# ---------------------------------------------------------------------------
# Worker: evaluate one genome vs the built-in AI
# ---------------------------------------------------------------------------

def _worker_vs_builtin(args):
    """Evaluate a single genome against the internal AI.  Runs in a worker."""
    genome_params, config, n_episodes, max_steps, seeds = args
    try:
        from envs.slimevolley_wrapper import SlimeVolleyWrapper
        from neat.network import NetworkEvaluator

        env = SlimeVolleyWrapper()
        evaluator = NetworkEvaluator(config, use_jax=False)  # NumPy in workers
        fwd = evaluator.make_forward(genome_params)
        fitness = env.evaluate_genome(
            fwd,
            n_episodes=n_episodes,
            max_steps=max_steps,
            shaping_weight=config.fitness_shaping_weight,
            ball_proximity_weight=config.ball_proximity_weight,
            seeds=seeds if seeds else None,
        )
        env.close()
        return float(fitness)
    except Exception:
        return -5.0  # safety fallback


# ---------------------------------------------------------------------------
# Worker: evaluate one genome in self-play vs hall-of-fame opponents
# ---------------------------------------------------------------------------

def _worker_selfplay(args):
    """Evaluate a genome in self-play against sampled hall-of-fame opponents."""
    genome_params, hof_params_list, config, n_episodes, max_steps = args
    try:
        from envs.slimevolley_wrapper import SlimeVolleyWrapper
        from neat.network import NetworkEvaluator

        env = SlimeVolleyWrapper()
        evaluator = NetworkEvaluator(config, use_jax=False)
        fwd = evaluator.make_forward(genome_params)

        if not hof_params_list:
            # Bootstrap: no hall-of-fame yet → play vs built-in AI
            fitness = env.evaluate_genome(fwd, n_episodes=1, max_steps=max_steps)
        else:
            k = min(n_episodes, len(hof_params_list))
            replace = k > len(hof_params_list)
            idxs = np.random.choice(len(hof_params_list), size=k, replace=replace)
            scores = []
            for idx in idxs:
                hof_fwd = evaluator.make_forward(hof_params_list[int(idx)])
                r1, _ = env.evaluate_selfplay(fwd, hof_fwd, n_episodes=1, max_steps=max_steps)
                scores.append(r1)
            fitness = float(np.mean(scores))

        env.close()
        return fitness
    except Exception:
        return -5.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parallel_evaluate_vs_builtin(population, config) -> None:
    """
    Assign fitness to every genome by playing against the built-in AI.
    Uses ProcessPoolExecutor for reliable per-task timeouts on Windows.
    Falls back to sequential evaluation when n_workers == 1.
    """
    args_list = [
        (g.to_network_params(), config, config.eval_episodes, config.max_episode_steps, config.eval_seeds)
        for g in population.genomes
    ]
    _run_parallel(args_list, population, _worker_vs_builtin, config.n_workers)


def _run_parallel(args_list, population, worker_fn, n_workers) -> None:
    """Shared parallel-or-sequential dispatch used by both evaluation functions."""
    n_workers = min(n_workers, os.cpu_count() or 1)
    fitnesses = [-5.0] * len(args_list)

    if n_workers == 1:
        for i, a in enumerate(args_list):
            fitnesses[i] = worker_fn(a)
    else:
        # Per-task timeout: each genome eval gets 120 s max (normal ~3-30 s).
        # as_completed with outer timeout of 600 s guards the whole generation.
        # ProcessPoolExecutor handles killed workers cleanly unlike mp.Pool on Windows.
        PER_TASK_TIMEOUT = 120    # seconds per genome evaluation
        GEN_TIMEOUT      = 600    # seconds for entire generation

        executor = ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
        )
        try:
            future_to_idx = {
                executor.submit(worker_fn, arg): i
                for i, arg in enumerate(args_list)
            }
            try:
                for future in as_completed(future_to_idx, timeout=GEN_TIMEOUT):
                    idx = future_to_idx[future]
                    try:
                        fitnesses[idx] = future.result(timeout=PER_TASK_TIMEOUT)
                    except Exception:
                        fitnesses[idx] = -5.0
            except concurrent.futures.TimeoutError:
                print(
                    "\n[WARNING] Generation eval timed out "
                    f"({GEN_TIMEOUT}s) — assigning fallback fitness for stragglers.",
                    flush=True,
                )
        except KeyboardInterrupt:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            # cancel_futures=True kills stuck workers immediately instead of
            # waiting for them (which caused the 55-minute hang at gen 165).
            executor.shutdown(wait=False, cancel_futures=True)

    for genome, fitness in zip(population.genomes, fitnesses):
        genome.fitness = fitness


def parallel_evaluate_selfplay(
    population, hall_of_fame: list, config
) -> None:
    """
    Assign fitness to every genome via self-play against hall-of-fame opponents.
    Falls back to sequential evaluation when n_workers == 1.
    """
    hof_params = [g.to_network_params() for g in hall_of_fame]

    args_list = [
        (
            g.to_network_params(),
            hof_params,
            config,
            config.eval_episodes,
            config.max_episode_steps,
        )
        for g in population.genomes
    ]
    _run_parallel(args_list, population, _worker_selfplay, config.n_workers)


def _make_cmaes_fitness_fn(config, evaluator):
    """Return a fitness_fn(genome) -> float for the env_type in config."""
    env_type = getattr(config, "env_type", "volleyball")
    seeds = config.eval_seeds or []
    n_ep = config.cmaes_eval_episodes
    max_steps = config.max_episode_steps

    if env_type == "bipedal":
        from envs.bipedal_wrapper import BipedalWrapper
        env = BipedalWrapper(render=False)
    elif env_type == "cartpole":
        from envs.cartpole_wrapper import CartPoleWrapper
        env = CartPoleWrapper(render=False)
    elif env_type == "lunarlander":
        from envs.lunarlander_wrapper import LunarLanderWrapper
        env = LunarLanderWrapper(render=False)
    elif env_type == "pong_ram":
        from envs.pong_ram_wrapper import PongRamWrapper
        env = PongRamWrapper(render=False)
    elif env_type == "pong_features":
        from envs.pong_ram_wrapper import PongRamWrapper
        env = PongRamWrapper(render=False, features_only=True)
    elif env_type == "volleyball_survival":
        from envs.volleyball_survival_wrapper import VolleyballSurvivalWrapper
        env = VolleyballSurvivalWrapper(render=False)
    else:
        from envs.slimevolley_wrapper import SlimeVolleyWrapper
        env = SlimeVolleyWrapper()

    def fitness_fn(genome):
        params = genome.to_network_params()
        if params is None:
            return -5.0
        fwd = evaluator.make_forward(params)
        if env_type in ("bipedal", "cartpole", "lunarlander", "pong_ram", "pong_features"):
            return env.evaluate_genome(
                fwd,
                n_episodes=n_ep,
                max_steps=max_steps,
                seeds=seeds[:n_ep] if seeds else None,
            )
        elif env_type == "volleyball_survival":
            # Survival curriculum uses its own shaped reward components.
            return env.evaluate_genome(
                fwd,
                n_episodes=n_ep,
                max_steps=max_steps,
                seeds=seeds[:n_ep] if seeds else None,
            )
        else:
            return env.evaluate_genome(
                fwd,
                n_episodes=n_ep,
                max_steps=max_steps,
                shaping_weight=config.fitness_shaping_weight,
                ball_proximity_weight=config.ball_proximity_weight,
                seeds=seeds[:n_ep] if seeds else None,
            )

    return fitness_fn, env


def apply_cmaes_to_elites(population, config) -> None:
    """
    Apply CMA-ES weight refinement to the top config.cmaes_n_top genomes.

    Runs sequentially in the main process (no subprocess overhead).  Call
    this every config.cmaes_apply_interval generations.

    Each elite's weights are updated in-place with the best weights found
    by (1+λ)-CMA-ES.  Topology is held fixed; only connection weights change.
    Supports all env_types: bipedal, cartpole, lunarlander, pong_ram, volleyball.
    """
    if not config.cmaes_apply_to_elites or config.cmaes_n_top <= 0:
        return

    from neat.weight_optimizers import cmaes_per_genome
    from neat.network import NetworkEvaluator

    top_genomes = sorted(
        population.genomes, key=lambda g: g.fitness, reverse=True
    )[: config.cmaes_n_top]

    evaluator = NetworkEvaluator(config, use_jax=False)
    fitness_fn, env = _make_cmaes_fitness_fn(config, evaluator)

    for genome in top_genomes:
        snapshot = genome.copy()
        before = genome.fitness
        cmaes_per_genome(genome, fitness_fn, config)
        after = genome.fitness

        if config.cmaes_reject_degraded and after < before - config.cmaes_drop_tolerance:
            genome.nodes = snapshot.nodes
            genome.connections = snapshot.connections
            genome.fitness = before
            print(
                f"    [CMA-ES] genome {id(genome) % 10000:04d}: "
                f"{before:.1f} -> {after:.1f} (reverted)"
            )
        else:
            print(
                f"    [CMA-ES] genome {id(genome) % 10000:04d}: "
                f"{before:.1f} -> {after:.1f}"
            )

    env.close()


# ---------------------------------------------------------------------------
# Worker: evaluate one genome on a gym environment (CartPole / LunarLander)
# ---------------------------------------------------------------------------

def _worker_gym(args):
    """Evaluate a single genome on CartPole-v1 or LunarLander-v2.  Runs in a worker."""
    genome_params, config, n_episodes, max_steps, seeds = args
    env_type = getattr(config, "env_type", "volleyball")
    try:
        from neat.network import NetworkEvaluator
        evaluator = NetworkEvaluator(config, use_jax=False)
        fwd = evaluator.make_forward(genome_params)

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
        elif env_type == "pong_features":
            from envs.pong_ram_wrapper import PongRamWrapper
            env = PongRamWrapper(render=False, features_only=True)
        else:
            return 0.0  # unknown env type

        fitness = env.evaluate_genome(
            fwd,
            n_episodes=n_episodes,
            max_steps=max_steps,
            seeds=seeds if seeds else None,
        )
        env.close()
        return float(fitness)
    except Exception:
        return 0.0  # fallback: neutral score for crashed workers


def parallel_evaluate_gym(population, config) -> None:
    """
    Assign fitness to every genome on CartPole-v1 or LunarLander-v2.
    Dispatches based on config.env_type.
    Falls back to sequential evaluation when n_workers == 1.
    """
    args_list = [
        (
            g.to_network_params(),
            config,
            config.eval_episodes,
            config.max_episode_steps,
            config.eval_seeds,
        )
        for g in population.genomes
    ]
    _run_parallel(args_list, population, _worker_gym, config.n_workers)
