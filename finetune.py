"""
NES Weight Fine-Tuning — all environments.

Takes the best genome from any checkpoint and refines its weights using
Natural Evolution Strategies (NES / Mollified Gradient Descent).
The topology is frozen; only weights are optimised.

The environment is auto-detected from the checkpoint's config.env_type.

Usage
-----
    # Volleyball mirror (survival)
    python finetune.py --resume results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl --iters 100 --samples 128

    # CartPole
    python finetune.py --resume results/checkpoints/cartpole/cartpole_gen_0100.pkl --iters 50

    # BipedalWalker
    python finetune.py --resume results/checkpoints/bipedal/bipedal_gen_0590.pkl --iters 200 --samples 64
"""

import argparse
import os
import pickle
import time
import multiprocessing
import numpy as np

from neat.config import NEATConfig
from neat.population import Population
from neat.weight_optimizers import NESOptimizer, _set_weights
from neat.network import NetworkEvaluator

def _worker_sample_eval(args):
    """Worker function to evaluate a single perturbed weight set."""
    weight_vec, config, n_episodes, max_steps = args
    try:
        from neat.network import NetworkEvaluator
        # We need a temporary genome structure to use existing Evaluator
        # But for speed, we can manually initialize the network if we have the parameters
        evaluator = NetworkEvaluator(config, use_jax=False)
        
        # We'll use a trick: the first job in a generation passes the 'template' genome
        # to get the nodes/connections structure. For now, we assume the worker
        # can build the FWD function if it has the weights and the config.
        # However, NetworkEvaluator.make_forward takes params_dict.
        # Easier to just pass the fitness_fn directly in the main loop for now.
        return 0.0
    except Exception:
        return 0.0

class FineTuneManager:
    def __init__(self, config, population, n_samples):
        self.config = config
        self.pop = population
        self.n_samples = n_samples
        self.optimizer = NESOptimizer(config, sigma=0.02, lr=0.01)
        self.evaluator = NetworkEvaluator(config, use_jax=False)
        self.pool = multiprocessing.Pool(config.n_workers)

    def fitness_fn_batch(self, genome, weight_batch):
        """Evaluates a batch of weights in parallel."""
        # Get the mapping of flat weight index to matrix indices
        # NES optimizer uses weights in the order of genome.connections.values()
        conns = list(genome.connections.values())
        
        jobs = []
        for w in weight_batch:
            # Create a fresh params dict for this weight set
            params = genome.to_network_params()
            wm = params['weight_matrix']
            
            # Map flat NES weights back into the connectivity matrix
            for idx, conn in enumerate(conns):
                if conn.enabled:
                    # Connection weights in standard NEAT are floats
                    wm[conn.out_node, conn.in_node] = float(w[idx])
            
            jobs.append((params, self.config, 1, self.config.max_episode_steps))
        
        results = self.pool.map(_worker_finetune, jobs)
        return np.array(results)

def _make_env(config):
    """Return the right evaluation wrapper based on config.env_type."""
    env_type = getattr(config, "env_type", "volleyball")
    if env_type == "xor":
        from envs.xor_wrapper import XORWrapper
        return XORWrapper()
    elif env_type == "cartpole":
        from envs.cartpole_wrapper import CartPoleWrapper
        return CartPoleWrapper(render=False)
    elif env_type == "lunarlander":
        from envs.lunarlander_wrapper import LunarLanderWrapper
        return LunarLanderWrapper(render=False)
    elif env_type == "bipedal":
        from envs.bipedal_wrapper import BipedalWrapper
        return BipedalWrapper(render=False)
    elif env_type in ("pong_ram", "pong_features"):
        from envs.pong_ram_wrapper import PongRamWrapper
        return PongRamWrapper(render=False, features_only=(env_type == "pong_features"))
    elif env_type == "volleyball_survival":
        from envs.volleyball_survival_wrapper import VolleyballSurvivalWrapper
        return VolleyballSurvivalWrapper()
    else:  # "volleyball" — use mirror-survival fitness
        from train_volley_mirror import VolleyMirrorWrapper
        return VolleyMirrorWrapper()


def _worker_finetune(args):
    params, config, n_episodes, max_steps = args
    from neat.network import NetworkEvaluator
    env_type = getattr(config, "env_type", "volleyball")
    try:
        evaluator = NetworkEvaluator(config, use_jax=False)
        fwd = evaluator.make_forward(params)
        env = _make_env(config)
        if env_type == "xor":
            fitness = env.evaluate_genome(fwd)
        elif env_type in ("volleyball", "volleyball_survival"):
            fitness = env.evaluate_genome(fwd, n_episodes=n_episodes, max_steps=max_steps)
        else:
            fitness = env.evaluate_genome(fwd, n_episodes=n_episodes)
        if hasattr(env, "close"):
            env.close()
        return float(fitness)
    except Exception:
        return 0.0

def finetune(resume_path, n_iters=100, n_samples=64):
    # Load population
    with open(resume_path, "rb") as f:
        pop = pickle.load(f)
    config = pop.config
    env_type = getattr(config, "env_type", "volleyball")

    ckpt_dir = f"results/checkpoints/finetune_{env_type}"
    os.makedirs(ckpt_dir, exist_ok=True)

    best_genome = pop.best_genome
    print(f"Starting NES Fine-tuning")
    print(f"  Environment : {env_type}")
    print(f"  Genome      : {best_genome.genome_id}")
    print(f"  Connections : {best_genome.n_enabled_connections()}")
    print(f"  Init fitness: {best_genome.fitness:.3f}")
    print(f"  Checkpoint  : {ckpt_dir}/")

    manager = FineTuneManager(config, pop, n_samples)

    try:
        for i in range(n_iters):
            t0 = time.time()

            # 1. Compute Mollified Gradient
            grad = manager.optimizer.compute_gradient(
                best_genome,
                lambda weights: manager.fitness_fn_batch(best_genome, weights),
                n_samples=n_samples
            )

            # 2. Update Weights
            manager.optimizer.step(best_genome, grad)

            # 3. Evaluate new center
            best_genome.fitness = _worker_finetune((best_genome.to_network_params(), config, 3, config.max_episode_steps))

            elapsed = time.time() - t0
            print(f"Iter {i:3d} | Fitness: {best_genome.fitness:+.3f} | Grad Norm: {np.linalg.norm(grad):.4f} | t: {elapsed:.1f}s")

            if i % 5 == 0:
                save_path = os.path.join(ckpt_dir, f"finetune_iter_{i:04d}.pkl")
                with open(save_path, "wb") as f:
                    pickle.dump(best_genome, f)
                print(f"  Saved → {save_path}")
    except KeyboardInterrupt:
        print("\n\nInterrupted — saving genome...", flush=True)
        save_path = os.path.join(ckpt_dir, "finetune_interrupted.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(best_genome, f)
        print(f"Saved → {save_path}")
    finally:
        manager.pool.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, required=True, help="Checkpoint to fine-tune")
    parser.add_argument("--iters", type=int, default=100, help="Number of gradient steps")
    parser.add_argument("--samples", type=int, default=64, help="Samples per gradient estimate")
    args = parser.parse_args()
    
    finetune(args.resume, args.iters, args.samples)
