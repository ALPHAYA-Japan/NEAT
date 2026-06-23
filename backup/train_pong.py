"""
Pong-RAM NEAT training.

128-byte RAM observation, 6 discrete actions.  An adversarial game
against the Atari built-in opponent — closest non-volleyball analogue
to the competitive volleyball task.

Fitness = mean episode score (range −21 to +21).
Solved threshold: mean score >= 20 (near-perfect).

Prerequisites
-------------
    pip install ale-py gymnasium[atari]
    AutoROM --accept-license   # downloads Atari ROMs legally

Usage
-----
    python train_pong.py
    python train_pong.py --pop 150 --gens 1000 --workers 6
    python train_pong.py --resume checkpoints_pong/pong_gen_0100.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

from neat.config import NEATConfig
from neat.population import Population
from neat.parallel_eval import parallel_evaluate_gym

SOLVED_THRESHOLD = 20.0   # out of 21


def train_pong(config: NEATConfig, resume: str | None = None) -> Population:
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

    features_mode = getattr(config, "env_type", "pong_ram") == "pong_features"
    print("=" * 60)
    print("NEAT Training — Pong-RAM" + (" [5-feature mode]" if features_mode else " [128 RAM mode]"))
    print(f"  Population : {config.population_size}")
    print(f"  Max gens   : {config.max_generations}")
    print(f"  Episodes   : {config.eval_episodes}")
    print(f"  Workers    : {config.n_workers}")
    print(f"  Inputs     : {config.n_inputs} ({'ball/paddle features' if features_mode else 'raw RAM bytes'})")
    print("=" * 60)

    try:
        for gen in range(start_gen, start_gen + config.max_generations):
            t0 = time.time()

            parallel_evaluate_gym(population, config)

            elapsed = time.time() - t0
            population.record_stats()
            population.print_summary(eval_time_s=elapsed)

            best = population.get_best_genome()

            if best.fitness >= SOLVED_THRESHOLD:
                print(f"\n*** Pong-RAM SOLVED at generation {gen}! "
                      f"(best fitness = {best.fitness:.1f}) — continuing training ***")

            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(config.checkpoint_dir, f"pong_gen_{gen:04d}.pkl")
                best_path = os.path.join(config.checkpoint_dir, f"best_pong_gen_{gen:04d}.pkl")
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "pong_interrupted.pkl")
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
        print(f"Resume with:  python train_pong.py --resume {ckpt}")
        return population

    ckpt = os.path.join(config.checkpoint_dir, "pong_final.pkl")
    population.save_checkpoint(ckpt)
    best = population.get_best_genome()
    print(f"\nFinal checkpoint: {ckpt}")
    print(f"Best score: {best.fitness:.1f} / 21  "
          f"({'SOLVED' if best.fitness >= SOLVED_THRESHOLD else 'not solved'})")
    return population


def _parse_args():
    p = argparse.ArgumentParser(description="NEAT Pong-RAM training")
    p.add_argument("--resume",     type=str,   default=None)
    p.add_argument("--pop",        type=int,   default=150)
    p.add_argument("--gens",       type=int,   default=1000)
    p.add_argument("--episodes",   type=int,   default=3,
                   help="Episodes per genome (Pong episodes are long; 1-3 recommended)")
    p.add_argument("--selection",  type=str,   default="tournament")
    p.add_argument("--threshold",  type=float, default=3.0)
    p.add_argument("--workers",    type=int,   default=4)
    p.add_argument("--prob-add-node",          type=float, default=0.03)
    p.add_argument("--prob-add-connection",    type=float, default=0.05)
    p.add_argument("--prob-toggle-connection", type=float, default=0.01)
    p.add_argument("--weight-new-conn-sigma",  type=float, default=0.1)
    p.add_argument("--elitism",    type=int,   default=2)
    p.add_argument("--adaptive-threshold", action="store_true")
    p.add_argument("--target-species", type=int, default=8)
    p.add_argument("--inject-gens", type=int,  default=0)
    p.add_argument("--inject-n",    type=int,  default=20)
    p.add_argument("--features", action="store_true",
                   help="Use 5-feature input (ball/paddle) instead of 128 raw RAM bytes")
    p.add_argument("--max-nodes",  type=int,   default=None,
                   help="Max node slots. Default: 150 for RAM mode, 30 for features mode")
    p.add_argument("--ckpt-dir",   type=str,   default="results/checkpoints/pong_1")
    p.add_argument("--results",    type=str,   default="results")
    args = p.parse_args()

    if args.features:
        n_inputs = 5
        env_type = "pong_features"
        max_nodes = args.max_nodes if args.max_nodes is not None else 30
    else:
        n_inputs = 128
        env_type = "pong_ram"
        max_nodes = args.max_nodes if args.max_nodes is not None else 150

    cfg = NEATConfig(
        n_inputs=n_inputs,
        n_outputs=6,
        env_type=env_type,
        output_activation="identity",   # argmax — monotone, so activation doesn't matter
        population_size=args.pop,
        max_generations=args.gens,
        max_nodes=max_nodes,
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
        max_episode_steps=10_000,
        stagnation_injection_gens=args.inject_gens,
        stagnation_injection_n=args.inject_n,
        n_workers=args.workers,
        checkpoint_dir=args.ckpt_dir,
        results_dir=args.results,
    )
    return cfg, args.resume


if __name__ == "__main__":
    cfg, resume = _parse_args()
    train_pong(cfg, resume=resume)
