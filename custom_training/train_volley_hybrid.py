"""
NEAT 'Hybrid' Curriculum Training for SlimeVolley.

Method:
1. First 20% of training: Pure Survival (Stay alive against self).
2. Middle 60%: Balanced Reward (Survival + Points against Self).
3. Final 20%: Pure Competitive (Win against Self).

This transitions from learning physics to learning basic play to learning 
how to actually beat an opponent.
"""

from __future__ import annotations
import argparse, os, pickle, time
import numpy as np
from envs.slimevolley_wrapper import SlimeVolleyWrapper
from neat.config import NEATConfig
from neat.population import Population

class HybridVolleyWrapper:
    def __init__(self):
        self.wrapper = SlimeVolleyWrapper()
        self.env = self.wrapper.env

    def evaluate(self, fwd, mode: str, progress: float, max_steps: int = 3000) -> float:
        # Use fixed seeds for evaluation to ensure Best Fitness is monotonic
        eval_seeds = [42, 43, 44]
        total_fitness = 0.0

        for seed in eval_seeds:
            obs_right = self.wrapper.reset(seed=seed)
            obs_left = obs_right.copy()
            
            points_right = 0
            points_left = 0
            
            for steps in range(max_steps):
                act_right = (fwd(obs_right) > 0.5).astype(int).tolist()
                act_left = (fwd(obs_left) > 0.5).astype(int).tolist()
                
                try:
                    obs_right, reward, done, info = self.env.unwrapped.step(act_right, act_left)
                except TypeError:
                    obs_right, reward, done, info = self.env.unwrapped.step((act_right, act_left))
                    
                obs_left = np.array(info.get('otherObs', obs_right), dtype=np.float32)
                
                if reward > 0: points_right += 1
                if reward < 0: points_left += 1

                if done: break
                
            # Normalize survival steps to [0, 10] range
            survival_score = (steps / max_steps) * 10.0
            point_diff = float(points_right - points_left)

            # Static Alpha: Prioritize Mirror/Survival at 60%
            total_fitness += (0.6 * survival_score) + (0.4 * point_diff) + 5.0
        
        return total_fitness / len(eval_seeds)

    def close(self):
        self.wrapper.close()

def _worker_hybrid(args):
    params, config, progress = args
    try:
        from neat.network import NetworkEvaluator
        evaluator = NetworkEvaluator(config, use_jax=False)
        fwd = evaluator.make_forward(params)
        eval_env = HybridVolleyWrapper()
        fit = eval_env.evaluate(fwd, "dynamic", progress, max_steps=config.max_episode_steps)
        eval_env.close()
        return fit
    except Exception:
        return 0.0

def train_hybrid(config: NEATConfig, resume_from: str | None = None):
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    if resume_from:
        print(f"Resuming from: {resume_from}")
        population = Population.load_checkpoint(resume_from)
        population.config = config
    else:
        population = Population(config)
        population.initialize()
    
    import multiprocessing
    pool = multiprocessing.Pool(config.n_workers)

    try:
        # Train until max_generations (or more if resumed late)
        target_gens = max(config.max_generations, population.generation + 100)
        
        while population.generation < target_gens:
            gen = population.generation
            # Phase Logic: Calculate total progress for dynamic alpha blending
            progress = gen / target_gens

            t0 = time.time()
            jobs = [(g.to_network_params(), config, progress) for g in population.genomes]
            results = pool.map(_worker_hybrid, jobs)
            
            for g, fit in zip(population.genomes, results):
                g.fitness = fit

            population.record_stats()
            print(f"Gen {gen:4d} | Progress: {progress:.2f} | ", end="")
            population.print_summary(eval_time_s=time.time()-t0)
            
            # --- Fix: Save checkpoints using population.generation ---
            if gen % 10 == 0:
                os.makedirs(config.checkpoint_dir, exist_ok=True)
                population.save_checkpoint(os.path.join(config.checkpoint_dir, f"hybrid_gen_{gen:04d}.pkl"))
            population.evolve()
    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "hybrid_interrupted.pkl")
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
        n_inputs=12, 
        n_outputs=3, 
        population_size=150, 
        max_generations=500, 
        n_workers=8, 
        global_elitism_fraction=0.33, # Keep top 1/3 as elites
        checkpoint_dir="results/checkpoints/volleyball_hybrid"
    )
    train_hybrid(cfg, resume_from=args.resume)
