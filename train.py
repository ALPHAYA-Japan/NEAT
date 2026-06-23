"""
Unified NEAT training script — XOR, CartPole, LunarLander, BipedalWalker, Pong.

Usage
-----
    python train.py xor
    python train.py cartpole --workers 6
    python train.py lunarlander --workers 6 --gens 500 --shaping-weight 1.0 --shaping-decay 0.998
    python train.py bipedal --workers 6 --gens 1000 --cmaes
    python train.py pong --workers 6 --gens 1000
    python train.py pong --features            # 5-feature input instead of 128 RAM bytes

    # Resume from checkpoint
    python train.py cartpole --resume results/checkpoints/cartpole/cartpole_gen_0050.pkl
    python train.py bipedal  --resume results/checkpoints/bipedal/bipedal_gen_0100.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

from neat.config import NEATConfig
from neat.network import NetworkEvaluator
from neat.population import Population
from neat.parallel_eval import parallel_evaluate_gym, apply_cmaes_to_elites
from envs.xor_wrapper import XORWrapper


# ---------------------------------------------------------------------------
# Per-environment constants
# ---------------------------------------------------------------------------

_ENV_CONFIGS = {
    # env_name: (n_inputs, n_outputs, output_activation, max_episode_steps, solved_threshold, default_gens, default_max_nodes)
    "xor":         (2,   1, "sigmoid",  1,      15.9,  300,   20),
    "cartpole":    (4,   1, "sigmoid",  500,    475.0,  300,   30),
    "lunarlander": (8,   4, "identity", 1000,   200.0,  500,   50),
    "bipedal":     (24,  4, "tanh",     1600,   300.0, 1000,   60),
    "pong":        (128, 6, "identity", 10_000, 20.0,  1000,  150),
    "pong_features":(5,  6, "identity", 10_000, 20.0,  1000,   30),
}

_ENV_TYPE_MAP = {
    "xor":          "xor",
    "cartpole":     "cartpole",
    "lunarlander":  "lunarlander",
    "bipedal":      "bipedal",
    "pong":         "pong_ram",
    "pong_features":"pong_features",
}

_ENV_LABEL = {
    "xor":          "XOR Benchmark",
    "cartpole":     "CartPole-v1",
    "lunarlander":  "LunarLander-v2",
    "bipedal":      "BipedalWalker-v3",
    "pong":         "Pong-RAM [128 RAM mode]",
    "pong_features":"Pong-RAM [5-feature mode]",
}


# ---------------------------------------------------------------------------
# XOR helpers
# ---------------------------------------------------------------------------

def _print_truth_table(genome, evaluator: NetworkEvaluator, wrapper: XORWrapper) -> None:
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
# Core training loop
# ---------------------------------------------------------------------------

def train(config: NEATConfig, env_key: str, resume: str | None = None, args=None) -> Population:
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)

    solved_threshold = _ENV_CONFIGS[env_key][4]
    env_label        = _ENV_LABEL[env_key]
    env_type         = config.env_type   # canonical string stored in config
    is_xor           = env_key == "xor"
    # Pong continues training after solving; all others exit early
    exit_on_solve    = env_key != "pong" and env_key != "pong_features"

    # ----- load or initialise population ------------------------------------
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

    # ----- header -----------------------------------------------------------
    print("=" * 60)
    print(f"NEAT Training — {env_label}")
    print(f"  Population : {config.population_size}")
    print(f"  Max gens   : {config.max_generations}")
    if not is_xor:
        print(f"  Episodes   : {config.eval_episodes}")
        print(f"  Workers    : {config.n_workers}")
    print(f"  Solved at  : {solved_threshold}")
    
    # Print CLI arguments if provided
    if args:
        print(f"  Elitism    : {args.elitism}")
        print(f"  Selection  : {args.selection}")
        print(f"  Threshold  : {args.threshold}")
        if args.adaptive_threshold:
            print(f"  Target species : {args.target_species}")
        print(f"  Max nodes  : {args.max_nodes if args.max_nodes is not None else 'default'}")
        print(f"  Prob add node      : {args.prob_add_node}")
        print(f"  Prob add conn      : {args.prob_add_connection}")
        print(f"  Prob toggle conn   : {args.prob_toggle_connection}")
        print(f"  New conn sigma     : {args.weight_new_conn_sigma}")
        if args.cmaes:
            print(f"  CMA-ES enabled (sigma: {args.cmaes_sigma}, interval: {args.cmaes_interval}, top: {args.cmaes_top})")
    print("=" * 60)

    # ----- XOR setup (single-process, direct eval) --------------------------
    if is_xor:
        xor_wrapper  = XORWrapper()
        xor_evaluator = NetworkEvaluator(config, use_jax=False)

    try:
        gen_range = range(config.max_generations + 1) if is_xor else range(start_gen + 1, start_gen + config.max_generations + 1)

        for gen in gen_range:
            t0 = time.time()

            # --- evaluate ---------------------------------------------------
            if is_xor:
                for genome in population.genomes:
                    params = genome.to_network_params()
                    if params is None:
                        genome.fitness = 0.0
                        continue
                    fwd = xor_evaluator.make_forward(params)
                    genome.fitness = xor_wrapper.evaluate_genome(fwd)
            else:
                parallel_evaluate_gym(population, config)

            elapsed = time.time() - t0
            population.record_stats()
            population.print_summary(eval_time_s=elapsed)

            best = population.get_best_genome()

            # --- optional CMA-ES elite refinement ---------------------------
            if (not is_xor
                    and config.cmaes_apply_to_elites
                    and gen % config.cmaes_apply_interval == 0):
                print(f"  [CMA-ES] Refining top {config.cmaes_n_top} genomes "
                      f"({config.cmaes_inner_generations} inner gens, "
                      f"σ={config.cmaes_sigma0})...")
                apply_cmaes_to_elites(population, config)
                best = population.get_best_genome()

            # --- solved? ----------------------------------------------------
            if best.fitness >= solved_threshold:
                msg = f"\n*** {env_label} SOLVED at generation {gen}! (best fitness = {best.fitness:.4f}) ***"
                if exit_on_solve:
                    print(msg)
                    if is_xor:
                        _print_truth_table(best, xor_evaluator, xor_wrapper)
                    ckpt = os.path.join(config.checkpoint_dir,
                                        f"{env_type}_solved_gen_{gen:04d}.pkl")
                    best_path = os.path.join(config.checkpoint_dir,
                                             f"best_{env_type}_solved_gen_{gen:04d}.pkl")
                    population.save_checkpoint(ckpt)
                    with open(best_path, "wb") as f:
                        pickle.dump(best, f)
                    print(f"  [checkpoint saved → {ckpt}]")
                    return population
                else:
                    print(msg + " — continuing training ***")

            # --- periodic checkpoint ----------------------------------------
            if gen % config.checkpoint_interval == 0:
                ckpt = os.path.join(config.checkpoint_dir, f"{env_type}_gen_{gen:04d}.pkl")
                best_path = os.path.join(config.checkpoint_dir, f"best_{env_type}_gen_{gen:04d}.pkl")
                population.save_checkpoint(ckpt)
                with open(best_path, "wb") as f:
                    pickle.dump(best, f)
                print(f"  [checkpoint saved → {ckpt}]")

            population.evolve()

            # --- shaping decay ----------------------------------------------
            if not is_xor and config.fitness_shaping_decay < 1.0:
                config.fitness_shaping_weight = max(
                    0.0,
                    config.fitness_shaping_weight * config.fitness_shaping_decay,
                )

    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, f"{env_type}_interrupted.pkl")
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
        if not is_xor:
            print(f"Resume with:  python train.py {env_key} --resume {ckpt}")
        return population

    # --- final checkpoint ---------------------------------------------------
    ckpt = os.path.join(config.checkpoint_dir, f"{env_type}_final.pkl")
    population.save_checkpoint(ckpt)
    best = population.get_best_genome()
    print(f"\nFinal checkpoint: {ckpt}")
    solved = best.fitness >= solved_threshold
    print(f"Best fitness: {best.fitness:.4f}  ({'SOLVED' if solved else 'not solved'})")
    if is_xor:
        _print_truth_table(best, xor_evaluator, xor_wrapper)
    return population


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_config(args) -> tuple[NEATConfig, str | None]:
    env_key = args.env
    # Handle pong --features flag
    if env_key == "pong" and getattr(args, "features", False):
        env_key = "pong_features"

    n_inputs, n_outputs, out_act, max_steps, _, _, default_max_nodes = _ENV_CONFIGS[env_key]
    env_type = _ENV_TYPE_MAP[env_key]

    # Default checkpoint dir uses the canonical env_type name
    default_ckpt = f"results/checkpoints/{env_type if env_key != 'pong' else 'pong_1'}"

    cfg_kwargs = dict(
        n_inputs=n_inputs,
        n_outputs=n_outputs,
        env_type=env_type,
        output_activation=out_act,
        population_size=args.pop,
        max_generations=args.gens,
        max_nodes=args.max_nodes if args.max_nodes is not None else default_max_nodes,
        compatibility_threshold=args.threshold,
        adaptive_threshold=args.adaptive_threshold,
        target_species=args.target_species,
        selection_strategy=args.selection,
        elitism=args.elitism,
        prob_add_node=args.prob_add_node,
        prob_add_connection=args.prob_add_connection,
        prob_toggle_connection=args.prob_toggle_connection,
        weight_new_connection_sigma=args.weight_new_conn_sigma,
        eval_episodes=1 if env_key == "xor" else args.episodes,
        max_episode_steps=max_steps,
        fitness_shaping_weight=getattr(args, "shaping_weight", 0.0),
        fitness_shaping_decay=getattr(args, "shaping_decay", 1.0),
        stagnation_injection_gens=args.inject_gens,
        stagnation_injection_n=args.inject_n,
        n_workers=1 if env_key == "xor" else args.workers,
        checkpoint_dir=args.ckpt_dir if args.ckpt_dir else default_ckpt,
        results_dir=args.results,
    )

    # BipedalWalker: crossover_rate
    if env_key == "bipedal":
        cfg_kwargs.update(crossover_rate=args.crossover_rate)

    # CMA-ES: available for all environments
    cfg_kwargs.update(
        cmaes_apply_to_elites=args.cmaes,
        cmaes_apply_interval=args.cmaes_interval,
        cmaes_n_top=args.cmaes_top,
        cmaes_sigma0=args.cmaes_sigma,
        cmaes_inner_generations=args.cmaes_inner_gens,
        cmaes_eval_episodes=args.cmaes_episodes,
    )

    return NEATConfig(**cfg_kwargs), env_key


def _parse_args():
    p = argparse.ArgumentParser(
        description="Unified NEAT training — XOR, CartPole, LunarLander, BipedalWalker, Pong",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument("env", choices=["xor", "cartpole", "lunarlander", "bipedal", "pong"],
                   help="Environment to train on")
    p.add_argument("--resume",   type=str, default=None,
                   help="Resume from a checkpoint file")

    # --- population / speciation ---
    p.add_argument("--pop",       type=int,   default=150,   help="Population size")
    p.add_argument("--gens",      type=int,   default=None,
                   help="Max generations (default depends on env)")
    p.add_argument("--threshold", type=float, default=3.0,
                   help="Compatibility threshold for speciation")
    p.add_argument("--selection", type=str,   default="tournament",
                   help="Selection strategy (tournament|fitness_proportionate|rank|truncation)")
    p.add_argument("--elitism",   type=int,   default=2,
                   help="Elite survivors per species (copied without mutation)")
    p.add_argument("--adaptive-threshold", action="store_true",
                   help="Auto-adjust compatibility threshold toward --target-species")
    p.add_argument("--target-species", type=int, default=8,
                   help="Target species count when --adaptive-threshold is active")
    p.add_argument("--max-nodes", type=int,   default=None,
                   help="Max node slots (env-specific default if omitted)")

    # --- mutation ---
    p.add_argument("--prob-add-node",          type=float, default=0.03)
    p.add_argument("--prob-add-connection",    type=float, default=0.05)
    p.add_argument("--prob-toggle-connection", type=float, default=0.01)
    p.add_argument("--weight-new-conn-sigma",  type=float, default=0.1)
    p.add_argument("--crossover-rate",         type=float, default=0.75,
                   help="Fraction of offspring from crossover (bipedal only)")

    # --- evaluation / parallelism ---
    p.add_argument("--episodes",  type=int,   default=3,
                   help="Eval episodes per genome (ignored for xor)")
    p.add_argument("--workers",   type=int,   default=4,
                   help="Parallel worker processes (ignored for xor)")

    # --- shaping (lunarlander, bipedal) ---
    p.add_argument("--shaping-weight", type=float, default=0.0,
                   help="Survival shaping bonus weight (0=off)")
    p.add_argument("--shaping-decay",  type=float, default=1.0,
                   help="Per-gen multiplier for shaping-weight (e.g. 0.998)")

    # --- diversity injection ---
    p.add_argument("--inject-gens", type=int, default=0,
                   help="Inject diversity after N stagnant gens (0=off)")
    p.add_argument("--inject-n",    type=int, default=20,
                   help="Heavily-mutated genomes to inject per event")

    # --- CMA-ES (bipedal) ---
    p.add_argument("--cmaes",            action="store_true",
                   help="Enable CMA-ES weight refinement on top genomes (bipedal)")
    p.add_argument("--cmaes-interval",   type=int,   default=10,
                   help="Apply CMA-ES every N generations (default 10)")
    p.add_argument("--cmaes-top",        type=int,   default=3,
                   help="Number of top genomes to refine (default 3)")
    p.add_argument("--cmaes-sigma",      type=float, default=0.3,
                   help="Initial CMA-ES sigma (default 0.3)")
    p.add_argument("--cmaes-inner-gens", type=int,   default=30,
                   help="CMA-ES inner generations per genome (default 30)")
    p.add_argument("--cmaes-episodes",   type=int,   default=5,
                   help="Episodes for CMA-ES fitness eval (default 5)")

    # --- pong ---
    p.add_argument("--features", action="store_true",
                   help="(pong only) Use 5-feature input instead of 128 raw RAM bytes")

    # --- I/O ---
    p.add_argument("--ckpt-dir", type=str, default=None,
                   help="Checkpoint directory (default: results/checkpoints/<env>)")
    p.add_argument("--results",  type=str, default="results",
                   help="Results directory")

    args = p.parse_args()

    # Apply per-env default gens if not specified
    if args.gens is None:
        env_key = "pong_features" if args.env == "pong" and args.features else args.env
        args.gens = _ENV_CONFIGS[env_key][5]

    return args


if __name__ == "__main__":
    args  = _parse_args()
    cfg, env_key = _build_config(args)
    train(cfg, env_key, resume=args.resume, args=args)
