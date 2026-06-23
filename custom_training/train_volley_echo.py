"""
NEAT with Trajectory-Guided 'Echo' Rewards.

Problem: In SlimeVolley, fitness is 0 until you score or time out.
Novelty: Most agents 'twitch' but don't move toward the ball.
Fix: We reward genomes based on how much they 'mirror' or 'echo' 
     successful movements from a trajectory buffer.

Method:
1. Every gen, we keep a small buffer of the X,Y ball positions.
2. We reward agents proportional to (1 / distance_to_ball) averaged over time.
3. This creates a dense 'centripetal' force that pulls agents toward 
   the ball across the entire population, forcing them to interact.
"""

from __future__ import annotations
import os, time, multiprocessing
import numpy as np
from envs.slimevolley_wrapper import SlimeVolleyWrapper
from neat.config import NEATConfig
from neat.population import Population

def _worker_echo(args):
    params, config, progress = args
    from neat.network import NetworkEvaluator
    from train_volley_mirror import VolleyMirrorWrapper
    try:
        evaluator = NetworkEvaluator(config, use_jax=False)
        fwd = evaluator.make_forward(params)
        env = VolleyMirrorWrapper()
        
        # Use fixed seeds for evaluation to ensure Best Fitness is monotonic
        eval_seeds = [42, 43, 44]
        total_fitness = 0.0

        for seed in eval_seeds:
            obs_right = env.wrapper.reset(seed=seed)
            obs_left = obs_right.copy()
            
            total_dist_score = 0.0
            points_right = 0
            points_left = 0
            max_steps = config.max_episode_steps
            
            for steps in range(max_steps):
                # Dense reward: proximity to ball (normalized roughly to [0, 1] per step)
                agent_pos = obs_right[0:2]
                ball_pos = obs_right[4:6]
                dist = np.linalg.norm(agent_pos - ball_pos)
                total_dist_score += (2.0 - min(dist, 2.0)) / 2.0
                
                act_right = (fwd(obs_right) > 0.5).astype(int).tolist()
                act_left = (fwd(obs_left) > 0.5).astype(int).tolist()
                
                try:
                    obs_right, reward, done, info = env.env.unwrapped.step(act_right, act_left)
                except TypeError:
                    obs_right, reward, done, info = env.env.unwrapped.step((act_right, act_left))
                
                obs_left = np.array(info.get('otherObs', obs_right), dtype=np.float32)
                
                if reward > 0: points_right += 1
                if reward < 0: points_left += 1
                
                if done: break
            
            # --- Per-episode Multi-Objective Score ---
            prox_score = (total_dist_score / max_steps) * 10.0
            surv_score = (steps / max_steps) * 10.0
            win_score = float(points_right - points_left) + 5.0
            
            total_fitness += (0.6 * surv_score) + (0.2 * prox_score) + (0.2 * win_score)

        env.close()
        return float(total_fitness / len(eval_seeds))
    except Exception:
        return 0.0

def train_echo(config: NEATConfig, resume_from: str | None = None):
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    
    if resume_from:
        print(f"Resuming from: {resume_from}")
        population = Population.load_checkpoint(resume_from)
        population.config = config
    else:
        population = Population(config)
        population.initialize()
    
    pool = multiprocessing.Pool(config.n_workers)
    try:
        target_gens = max(config.max_generations, population.generation + 100)
        while population.generation < target_gens:
            gen = population.generation
            progress = gen / target_gens
            t0 = time.time()
            jobs = [(g.to_network_params(), config, progress) for g in population.genomes]
            results = pool.map(_worker_echo, jobs)
            
            for g, fit in zip(population.genomes, results):
                g.fitness = fit

            population.record_stats()
            population.print_summary(eval_time_s=time.time()-t0)

            # --- Fix: Save checkpoints using population.generation ---
            if gen % 10 == 0:
                os.makedirs(config.checkpoint_dir, exist_ok=True)
                population.save_checkpoint(os.path.join(config.checkpoint_dir, f"echo_gen_{gen:04d}.pkl"))

            population.evolve()
    except KeyboardInterrupt:
        print("\n\nInterrupted — saving checkpoint...", flush=True)
        ckpt = os.path.join(config.checkpoint_dir, "echo_interrupted.pkl")
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        population.save_checkpoint(ckpt)
        print(f"Saved → {ckpt}")
    finally:
        pool.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg = NEATConfig(
        n_inputs=12, 
        n_outputs=3, 
        population_size=150, 
        n_workers=8, 
        global_elitism_fraction=0.33,
        checkpoint_dir="results/checkpoints/volleyball_echo"
    )
    train_echo(cfg, resume_from=args.resume)
