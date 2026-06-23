"""
LunarLander-v2 wrapper for NEAT.

Observation (8 inputs):
    [x, y, vx, vy, angle, angular_velocity, left_leg_contact, right_leg_contact]

Action (4 outputs):
    argmax(out)  →  0 = do nothing
                    1 = fire left engine
                    2 = fire main engine
                    3 = fire right engine

Fitness:
    Mean episode reward.  Solved when mean >= 200.
    Typical random agent: −100 to −200.
    Typical crashed agent: −100 to −300 with large negative spikes.

Node layout:
    n_inputs  = 8
    n_outputs = 4
    use_bias  = True  →  output_offset = 9, output nodes at indices 9–12
"""

from __future__ import annotations

import contextlib
import io
from typing import List, Optional, Tuple

import numpy as np

from envs.gym_utils import gym_reset as _reset_env, gym_step as _step_env, gym_render_rgb as _render_rgb


def _make_lunarlander_env(render_mode: Optional[str] = None):
    """Create and return a LunarLander-v2 gym environment."""
    with contextlib.redirect_stderr(io.StringIO()):
        import gym  # type: ignore

    for env_id in ("LunarLander-v2", "LunarLander-v3"):
        for kwargs in [
            {"render_mode": render_mode, "disable_env_checker": True},
            {"disable_env_checker": True},
            {"render_mode": render_mode},
            {},
        ]:
            try:
                return gym.make(env_id, **kwargs)
            except (TypeError, Exception):
                continue

    raise RuntimeError(
        "Cannot create LunarLander environment. "
        "Install: pip install gym[box2d]  or  pip install gymnasium[box2d]"
    )


class LunarLanderWrapper:
    """
    Evaluation harness for NEAT genomes on LunarLander-v2.

    Parameters
    ----------
    render : bool
        If True, the environment is created in rgb_array mode so that
        record_episode() can capture frames.  Training should use render=False.
    """

    def __init__(self, render: bool = False) -> None:
        mode = "rgb_array" if render else None
        self.env = _make_lunarlander_env(render_mode=mode)
        self._render = render

    # ------------------------------------------------------------------
    # Fitness evaluation
    # ------------------------------------------------------------------

    def evaluate_genome(
        self,
        fwd,
        n_episodes: int = 3,
        max_steps: int = 1000,
        seeds: Optional[List[int]] = None,
        **kwargs,
    ) -> float:
        """
        Run n_episodes and return the mean episode reward.
        An episode ends on landing/crash or after max_steps steps.
        """
        total = 0.0
        for ep in range(n_episodes):
            seed = seeds[ep] if (seeds and ep < len(seeds)) else None
            obs = _reset_env(self.env, seed=seed)
            ep_reward = 0.0
            for _ in range(max_steps):
                out = fwd(obs)
                action = int(np.argmax(out))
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
        self, fwd, max_steps: int = 1000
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
            action = int(np.argmax(out))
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
