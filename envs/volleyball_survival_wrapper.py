"""
Volleyball Survival wrapper for NEAT.

Same environment as SlimeVolley-v0 but with a curriculum-friendly reward:
  • Competitive ±1 per life is REMOVED (or heavily down-weighted)
  • Ball proximity bonus rewards tracking the ball
  • Survival bonus rewards staying alive longer
  • Optional touch bonus rewards successfully hitting the ball

This is the ideal intermediate task between LunarLander-v2 and the full
competitive volleyball task: the observation space and action space are
IDENTICAL to train_vs_builtin.py, so a survival-trained checkpoint can be
loaded directly into the competitive training loop with --resume.

Fitness formula:
    fitness = proximity_weight * mean_proximity
            + survival_weight * survival_fraction
            + touch_weight * touches_per_episode
            - competitive_weight * lives_lost_fraction

Default weights put proximity first, making early training find the ball
before worrying about scoring.  Switch to competitive mode by calling
train_vs_builtin.py --resume <survival_checkpoint>.

Node layout (same as volleyball):
    n_inputs  = 12
    n_outputs = 3  (MultiBinary: left, right, jump)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Re-use the low-level gym helpers from the volleyball wrapper
from envs.slimevolley_wrapper import (
    _make_env,
    _reset_env,
    _step_env,
    _render_rgb,
)


class VolleyballSurvivalWrapper:
    """
    Curriculum-friendly volleyball wrapper.

    Reward is shaped toward ball-tracking and survival rather than
    winning lives.  Once the agent reliably tracks the ball, switch to
    full competitive training with train_vs_builtin.py --resume.

    Parameters
    ----------
    proximity_weight  : reward per step for being close to the ball [0, 1]
    survival_weight   : bonus proportional to fraction of max_steps survived
    touch_weight      : bonus per successful ball touch (obs reward > 0 indicates touch)
    competitive_weight: weight on raw ±1 competitive score (set to 0 for pure survival)
    render            : whether to collect rgb frames
    """

    def __init__(
        self,
        proximity_weight: float = 1.0,
        survival_weight: float = 0.5,
        touch_weight: float = 2.0,
        competitive_weight: float = 0.0,
        render: bool = False,
    ) -> None:
        env_mode = "rgb_array" if render else None
        self.env = _make_env(render_mode=env_mode)
        self._render = render
        self.proximity_weight = proximity_weight
        self.survival_weight = survival_weight
        self.touch_weight = touch_weight
        self.competitive_weight = competitive_weight

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate_genome(
        self,
        fwd,
        n_episodes: int = 3,
        max_steps: int = 3000,
        seeds: Optional[List[int]] = None,
        # allow passing these from config without error
        shaping_weight: float = 0.0,
        ball_proximity_weight: float = 0.0,
        **kwargs,
    ) -> float:
        """
        Run n_episodes and return mean shaped fitness.

        Observation layout (SlimeVolley state):
            [agent_x, agent_y, agent_vx, agent_vy,
             ball_x,  ball_y,  ball_vx,  ball_vy,
             opp_x,   opp_y,   opp_vx,   opp_vy]
        """
        total_fitness = 0.0

        for ep_idx in range(n_episodes):
            seed = seeds[ep_idx] if (seeds and ep_idx < len(seeds)) else None
            obs = _reset_env(self.env, seed=seed)
            done = False
            steps = 0
            ep_proximity = 0.0
            ep_touches = 0
            ep_competitive = 0.0

            while not done and steps < max_steps:
                action_probs = fwd(obs)
                action = (action_probs > 0.5).astype(int).tolist()
                obs, reward, done, _ = _step_env(self.env, action)
                steps += 1

                # Ball proximity: obs[0,1] = agent pos, obs[4,5] = ball pos
                dist = float(np.sqrt((obs[0] - obs[4]) ** 2 + (obs[1] - obs[5]) ** 2))
                ep_proximity += max(0.0, 1.0 - dist / 32.0)

                # Ball touch: the env gives +1 reward when our agent scores
                # and -1 when we lose a life — positive reward = touch/score
                if reward > 0:
                    ep_touches += 1
                ep_competitive += reward

            survival_frac = steps / max_steps

            ep_fitness = (
                self.proximity_weight  * (ep_proximity / steps)
                + self.survival_weight * survival_frac
                + self.touch_weight    * (ep_touches / n_episodes)
                + self.competitive_weight * (ep_competitive / n_episodes)
            )
            total_fitness += ep_fitness

        return total_fitness / n_episodes

    # ------------------------------------------------------------------
    # Recording (for evaluate_env.py)
    # ------------------------------------------------------------------

    def record_episode(
        self, fwd, max_steps: int = 3000
    ) -> Tuple[List[np.ndarray], float]:
        """Record one survival episode and return (frames, shaped_fitness)."""
        frames: List[np.ndarray] = []
        obs = _reset_env(self.env)
        done = False
        steps = 0
        ep_proximity = 0.0
        ep_touches = 0

        frame = _render_rgb(self.env)
        if frame is not None:
            frames.append(frame)

        while not done and steps < max_steps:
            action_probs = fwd(obs)
            action = (action_probs > 0.5).astype(int).tolist()
            obs, reward, done, _ = _step_env(self.env, action)
            steps += 1

            dist = float(np.sqrt((obs[0] - obs[4]) ** 2 + (obs[1] - obs[5]) ** 2))
            ep_proximity += max(0.0, 1.0 - dist / 32.0)
            if reward > 0:
                ep_touches += 1

            frame = _render_rgb(self.env)
            if frame is not None:
                frames.append(frame)

        survival_frac = steps / max_steps
        fitness = (
            self.proximity_weight  * (ep_proximity / max(steps, 1))
            + self.survival_weight * survival_frac
            + self.touch_weight    * ep_touches
        )
        return frames, fitness

    def close(self) -> None:
        self.env.close()
