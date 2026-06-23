"""
CartPole-v1 wrapper for NEAT.

Observation (4 inputs):
    [cart_position, cart_velocity, pole_angle, pole_angular_velocity]

Action (1 output):
    sigmoid(out[0]) >= 0.5  → push right (action 1)
    sigmoid(out[0]) <  0.5  → push left  (action 0)

Fitness:
    Mean episode reward (= mean steps survived).
    Maximum = 500.  Solved when mean >= 475.

Node layout:
    n_inputs  = 4
    n_outputs = 1
    use_bias  = True  →  output_offset = 5, output node at index 5
"""

from __future__ import annotations

import contextlib
import io
from typing import List, Optional, Tuple

import numpy as np

from envs.gym_utils import gym_reset as _reset_env, gym_step as _step_env, gym_render_rgb as _render_rgb


def _make_cartpole_env(render_mode: Optional[str] = None):
    """Create and return a CartPole-v1 gym environment."""
    with contextlib.redirect_stderr(io.StringIO()):
        import gym  # type: ignore

    for kwargs in [
        {"render_mode": render_mode, "disable_env_checker": True},
        {"disable_env_checker": True},
        {"render_mode": render_mode},
        {},
    ]:
        try:
            return gym.make("CartPole-v1", **kwargs)
        except (TypeError, Exception):
            continue
    raise RuntimeError("Cannot create CartPole-v1 environment.")


class CartPoleWrapper:
    """
    Evaluation harness for NEAT genomes on CartPole-v1.

    Parameters
    ----------
    render : bool
        If True, the environment is created in rgb_array mode so that
        record_episode() can capture frames.  Training should use render=False.
    """

    def __init__(self, render: bool = False) -> None:
        mode = "rgb_array" if render else None
        self.env = _make_cartpole_env(render_mode=mode)
        self._render = render

    # ------------------------------------------------------------------
    # Fitness evaluation
    # ------------------------------------------------------------------

    def evaluate_genome(
        self,
        fwd,
        n_episodes: int = 3,
        max_steps: int = 500,
        seeds: Optional[List[int]] = None,
        **kwargs,
    ) -> float:
        """
        Run n_episodes and return the mean episode reward.
        Reward = 1 per step; maximum = max_steps = 500.
        """
        total = 0.0
        for ep in range(n_episodes):
            seed = seeds[ep] if (seeds and ep < len(seeds)) else None
            obs = _reset_env(self.env, seed=seed)
            ep_reward = 0.0
            for _ in range(max_steps):
                out = fwd(obs)
                action = 1 if float(out[0]) >= 0.5 else 0
                obs, reward, done = _step_env(self.env, action)
                ep_reward += reward
                if done:
                    break
            total += ep_reward
        return total / n_episodes

    # ------------------------------------------------------------------
    # Recording (for evaluate_env.py)
    # ------------------------------------------------------------------

    def record_episode(
        self, fwd, max_steps: int = 500
    ) -> Tuple[List[np.ndarray], float]:
        """
        Record one episode and return (frames, episode_reward).
        The wrapper must be created with render=True for frames to be captured.
        """
        frames: List[np.ndarray] = []
        obs = _reset_env(self.env)
        ep_reward = 0.0

        # Capture initial frame
        frame = _render_rgb(self.env)
        if frame is not None:
            frames.append(frame)

        for _ in range(max_steps):
            out = fwd(obs)
            action = 1 if float(out[0]) >= 0.5 else 0
            obs, reward, done = _step_env(self.env, action)
            ep_reward += reward

            frame = _render_rgb(self.env)
            if frame is not None:
                frames.append(frame)

            if done:
                break

        return frames, ep_reward

    def close(self) -> None:
        self.env.close()
