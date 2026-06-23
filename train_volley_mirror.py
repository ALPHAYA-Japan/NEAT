"""
SlimeVolley Cooperative Survival Training (Mirror Self-Play).

Based on Hardmaru's method:
1. Agent plays against its own twin.
2. Reward = length of episode (survival time).
3. Goal: Learn ball-tracking and physics before learning to 'win'.
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from typing import List, Optional, Tuple

import numpy as np

from envs.slimevolley_wrapper import SlimeVolleyWrapper
from neat.config import NEATConfig
from neat.population import Population
from neat.parallel_eval import parallel_evaluate_gym
from neat.population import Population

# --- Moving VolleyMirrorWrapper to top level for multiprocessing compatibility ---

class VolleyMirrorWrapper:
    def __init__(self):
        from envs.slimevolley_wrapper import SlimeVolleyWrapper
        self.wrapper = SlimeVolleyWrapper()
        self.env = self.wrapper.env # The underlying gym.Env

    def evaluate_genome(self, fwd, n_episodes: int = 1, max_steps: int = 3000, **kwargs) -> float:
        total_steps = 0
        for _ in range(n_episodes):
            obs_right = self.wrapper.reset()
            # In mirror play, both agents start with the same relative observation.
            obs_left = obs_right.copy()

            for steps in range(max_steps):
                act_right = (fwd(obs_right) > 0.5).astype(int).tolist()
                act_left = (fwd(obs_left) > 0.5).astype(int).tolist()
                
                # Pass both actions to the unwrapped environment.
                try:
                    obs_right, reward, done, info = self.env.unwrapped.step(act_right, act_left)
                except TypeError:
                    obs_right, reward, done, info = self.env.unwrapped.step((act_right, act_left))
                
                obs_left = np.array(info.get('otherObs', obs_right), dtype=np.float32)
                
                if done:
                    total_steps += steps
                    break
            else:
                total_steps += max_steps
        return total_steps / n_episodes

    def close(self):
        self.wrapper.close()

# We can't use the standard parallel_evaluate_gym because it expects a single-agent env.
# We need a custom evaluator for mirror play.

def _worker_mirror(args):
    genome_params, config, n_episodes, max_steps = args
    try:
        from neat.network import NetworkEvaluator
        evaluator = NetworkEvaluator(config, use_jax=False)
        fwd = evaluator.make_forward(genome_params)
        eval_env = VolleyMirrorWrapper()
        fitness = eval_env.evaluate_genome(fwd, n_episodes=n_episodes, max_steps=max_steps)
        eval_env.close()
        return float(fitness)
    except Exception as e:
        # print(f"Worker Error: {e}")
        return 0.0

def train_mirror(config: NEATConfig, resume_from: str | None = None):
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    if resume_from:
        print(f"Resuming from: {resume_from}")
        population = Population.load_checkpoint(resume_from)
        population.config = config
    else:
        population = Population(config)
        population.initialize()

    print("=" * 60)
    print("NEAT Training — Volley Mirror Survival")
    print(f"  Selection : {config.selection_strategy}")
    print(f"  Goal      : Stay alive for {config.max_episode_steps} steps")
    print("=" * 60)

    import multiprocessing
    pool = multiprocessing.Pool(config.n_workers)

    try:
        while population.generation < config.max_generations + 1000:
            gen = population.generation
            t0 = time.time()
            
            # Custom parallel eval for mirror
            jobs = []
            for g in population.genomes:
                jobs.append((g.to_network_params(), config, config.eval_episodes, config.max_episode_steps))
            
            results = pool.map(_worker_mirror, jobs)
            for g, fit in zip(population.genomes, results):
                g.fitness = fit

            elapsed = time.time() - t0
            population.record_stats()
            population.print_summary(eval_time_s=elapsed)

            # --- Fix: Save checkpoints using population.generation ---
            if gen % 10 == 0:
                os.makedirs(config.checkpoint_dir, exist_ok=True)
                population.save_checkpoint(os.path.join(config.checkpoint_dir, f"mirror_gen_{gen:04d}.pkl"))
            
            population.evolve()
    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "mirror_interrupted.pkl")
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
    finally:
        pool.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg = NEATConfig(
        n_inputs       = 12, 
        n_outputs      = 3, 
        env_type       = "volleyball",
        population_size= 150, 
        max_generations= 500,
        eval_episodes  = 1, 
        max_episode_steps= 3000,
        global_elitism_fraction = 0.33,
        checkpoint_dir = "results/checkpoints/volleyball_mirror"
    )
    train_mirror(cfg, resume_from=args.resume)
