"""
BipedalWalker-v3 wrapper for NEAT.

Observation (24 inputs):
    Hull angle, angular velocity, horizontal/vertical speed,
    position, joint angles and speeds (hip, knee x2), leg contact flags,
    10 lidar readings.

Action (4 continuous outputs in [-1, 1]):
    [hip_1_torque, knee_1_torque, hip_2_torque, knee_2_torque]
    Each output node uses tanh activation; the raw tanh value is passed
    directly as the torque — no thresholding needed.

Fitness:
    Mean episode reward.  Solved threshold: >= 300.
    A stationary agent scores around -100 (fall penalty).
    A walking agent can reach 300+ with good gait.

Node layout:
    n_inputs  = 24
    n_outputs = 4
    use_bias  = True  →  output_offset = 25, output nodes at indices 25–28
    output_activation = "tanh"   (continuous torques, range [-1, 1])
"""

from __future__ import annotations

import contextlib
import io
from typing import List, Optional, Tuple

import numpy as np

from envs.gym_utils import gym_reset as _reset_env, gym_step as _step_env, gym_render_rgb as _render_rgb


def _make_bipedal_env(render_mode: Optional[str] = None):
    """Create and return a BipedalWalker-v3 gym environment."""
    with contextlib.redirect_stderr(io.StringIO()):
        import gym  # type: ignore

    for kwargs in [
        {"render_mode": render_mode, "disable_env_checker": True},
        {"disable_env_checker": True},
        {"render_mode": render_mode},
        {},
    ]:
        try:
            return gym.make("BipedalWalker-v3", **kwargs)
        except (TypeError, Exception):
            continue

    raise RuntimeError(
        "Cannot create BipedalWalker-v3 environment. "
        "Install: sudo apt-get install libbox2d-dev && pip install box2d-py"
    )


class BipedalWrapper:
    """
    Evaluation harness for NEAT genomes on BipedalWalker-v3.

    The output nodes should use tanh activation (set output_activation="tanh"
    in NEATConfig) so torques are naturally in [-1, 1].

    Parameters
    ----------
    render : bool
        If True, the environment is created in rgb_array mode for recording.
    """

    def __init__(self, render: bool = False) -> None:
        mode = "rgb_array" if render else None
        self.env = _make_bipedal_env(render_mode=mode)
        self._render = render

    # ------------------------------------------------------------------
    # Fitness evaluation
    # ------------------------------------------------------------------

    def evaluate_genome(
        self,
        fwd,
        n_episodes: int = 3,
        max_steps: int = 1600,
        seeds: Optional[List[int]] = None,
        **kwargs,
    ) -> float:
        """
        Run n_episodes and return the mean episode reward.
        Typical range: −100 (fallen, never moved) to 300+ (solved).
        """
        total = 0.0
        for ep in range(n_episodes):
            seed = seeds[ep] if (seeds and ep < len(seeds)) else None
            obs = _reset_env(self.env, seed=seed)
            ep_reward = 0.0
            for _ in range(max_steps):
                # Network outputs 4 tanh values in [-1, 1] directly as torques
                action = np.clip(fwd(obs), -1.0, 1.0)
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
        self, fwd, max_steps: int = 1600
    ) -> Tuple[List[np.ndarray], float]:
        """Record one episode and return (frames, episode_reward)."""
        frames: List[np.ndarray] = []
        obs = _reset_env(self.env)
        ep_reward = 0.0

        frame = _render_rgb(self.env)
        if frame is not None:
            frames.append(frame)

        for _ in range(max_steps):
            action = np.clip(fwd(obs), -1.0, 1.0)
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
