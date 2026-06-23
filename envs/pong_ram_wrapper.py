"""
Pong-RAM wrapper for NEAT.

Uses the RAM observation (128 bytes of Atari memory) rather than pixels,
so the network stays small enough for NEAT to evolve efficiently.

Observation (128 inputs):
    Raw RAM bytes normalised to [0, 1] by dividing by 255.

Action (6 outputs):
    argmax over 6 outputs → discrete Atari action:
        0 = NOOP
        1 = FIRE
        2 = RIGHT (paddle up)
        3 = LEFT  (paddle down)
        4 = RIGHTFIRE
        5 = LEFTFIRE
    In Pong only NOOP, RIGHT, LEFT are meaningful, but keeping all 6
    lets evolution discover fire if useful.

Fitness:
    Mean episode reward (points won − points lost).
    Solved threshold: mean >= 20 (perfect score = 21).
    Random agent: around −20.

Prerequisites:
    pip install ale-py gymnasium[atari]
    # Atari ROMs are auto-installed by ale-py >= 0.9 (uses AutoROM)
    AutoROM --accept-license

Node layout:
    n_inputs  = 128
    n_outputs = 6
    use_bias  = True  → output_offset = 129
"""

from __future__ import annotations

import contextlib
import io
import os
from typing import List, Optional, Tuple

import numpy as np

from envs.gym_utils import gym_render_rgb as _render_rgb

# ---------------------------------------------------------------------------
# Pong RAM feature extraction
# ---------------------------------------------------------------------------
# Verified ALE RAM addresses for Pong-v5:
_RAM_BALL_X    = 49   # ball x position  (raw 0-160)
_RAM_BALL_Y    = 54   # ball y position  (raw 0-255)
_RAM_PLAYER_Y  = 51   # right (player) paddle y (raw 0-255)
_RAM_OPPONENT_Y = 50  # left (opponent) paddle y (raw 0-255)

N_FEATURES = 5   # length of the compact feature vector


def _make_pong_env(render_mode: Optional[str] = None):
    """Create a Pong environment with RAM observations.

    Modern ALE (>=0.9 / gymnasium) exposes RAM via obs_type='ram' on the
    pixel env id.  Older gym builds used dedicated *-ram-* env ids.  We try
    both strategies so the wrapper works with either stack.
    """
    # --- Strategy 1: gymnasium + ALE >= 0.9 (obs_type='ram') ---
    # ALE writes its banner directly to fd 2 (C-level), so
    # contextlib.redirect_stderr is ineffective; suppress at the OS level.
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_fd2 = os.dup(2)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
        try:
            import ale_py          # noqa: F401
            import gymnasium as g  # type: ignore
            g.register_envs(ale_py)
            kwargs: dict = {"obs_type": "ram", "disable_env_checker": True}
            if render_mode is not None:
                kwargs["render_mode"] = render_mode
            env = g.make("ALE/Pong-v5", **kwargs)
        finally:
            os.dup2(saved_fd2, 2)
            os.close(saved_fd2)
        return env
    except Exception:
        pass

    # --- Strategy 2: legacy gym with dedicated RAM env ids ---
    with contextlib.redirect_stderr(io.StringIO()):
        import gym  # type: ignore

    for env_id in ("ALE/Pong-ram-v5", "Pong-ram-v4", "Pong-ramNoFrameskip-v4"):
        for kwargs in [
            {"render_mode": render_mode, "disable_env_checker": True},
            {"disable_env_checker": True},
            {"render_mode": render_mode},
            {},
        ]:
            try:
                return gym.make(env_id, **kwargs)
            except Exception:
                continue

    raise RuntimeError(
        "Cannot create Pong-RAM environment.\n"
        "Install with:\n"
        "  pip install ale-py gymnasium[atari] autorom[accept-rom-license]\n"
        "  AutoROM --accept-license"
    )


def _reset_env(env, seed: Optional[int] = None) -> np.ndarray:
    """Return normalised RAM observation across gym reset API versions."""
    if seed is not None:
        try:
            out = env.reset(seed=seed)
        except TypeError:
            try:
                env.seed(seed)
            except AttributeError:
                pass
            out = env.reset()
    else:
        out = env.reset()
    if isinstance(out, tuple):
        obs, _ = out
    else:
        obs = out
    return np.array(obs, dtype=np.float32) / 255.0


def _step_env(env, action: int) -> Tuple[np.ndarray, float, bool]:
    """Return (normalised_obs, reward, done) across gym step API versions."""
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, _ = out
        done = bool(terminated or truncated)
    else:
        obs, reward, done, _ = out
    return np.array(obs, dtype=np.float32) / 255.0, float(reward), bool(done)





class PongRamWrapper:
    """
    Evaluation harness for NEAT genomes on Pong-RAM.

    Parameters
    ----------
    render : bool
        If True, rgb_array mode is used to capture frames for GIF recording.
    features_only : bool
        If True, the 128-byte RAM observation is compressed to a 5-element
        feature vector [ball_x, ball_y, player_y, opp_y, ball_dx] before
        being passed to the network.  Use n_inputs=5 in NEATConfig.
        If False (default), the full normalised 128-byte RAM is used.
    """

    def __init__(self, render: bool = False, features_only: bool = False) -> None:
        mode = "rgb_array" if render else None
        self.env = _make_pong_env(render_mode=mode)
        self._render = render
        self.features_only = features_only
        self._prev_ball_x: float = 0.0

    def _transform_obs(self, norm_obs: np.ndarray) -> np.ndarray:
        """Return network input: either full RAM or 5-feature vector."""
        if not self.features_only:
            return norm_obs
        raw = np.round(norm_obs * 255.0).astype(np.int32)
        ball_x   = float(raw[_RAM_BALL_X])    / 160.0
        ball_y   = float(raw[_RAM_BALL_Y])    / 255.0
        player_y = float(raw[_RAM_PLAYER_Y])  / 255.0
        opp_y    = float(raw[_RAM_OPPONENT_Y]) / 255.0
        vel_x    = ball_x - self._prev_ball_x
        self._prev_ball_x = ball_x
        return np.array([ball_x, ball_y, player_y, opp_y, vel_x], dtype=np.float32)

    # ------------------------------------------------------------------
    # Fitness evaluation
    # ------------------------------------------------------------------

    def evaluate_genome(
        self,
        fwd,
        n_episodes: int = 3,
        max_steps: int = 10_000,
        seeds: Optional[List[int]] = None,
        **kwargs,
    ) -> float:
        """
        Run n_episodes and return the mean episode score (reward sum).
        Score range: −21 (lost every point) to +21 (won every point).
        """
        total = 0.0
        for ep in range(n_episodes):
            seed = seeds[ep] if (seeds and ep < len(seeds)) else None
            raw_obs = _reset_env(self.env, seed=seed)
            if self.features_only:
                # initialise prev to current so vel=0 on first step
                self._prev_ball_x = float(np.round(raw_obs[_RAM_BALL_X] * 255.0) / 160.0)
            obs = self._transform_obs(raw_obs)
            ep_reward = 0.0
            for _ in range(max_steps):
                out = fwd(obs)
                action = int(np.argmax(out))
                raw_obs, reward, done = _step_env(self.env, action)
                obs = self._transform_obs(raw_obs)
                ep_reward += reward
                if done:
                    break
            total += ep_reward
        return total / n_episodes

    # ------------------------------------------------------------------
    # Recording (for evaluate_env.py)
    # ------------------------------------------------------------------

    def record_episode(
        self, fwd, max_steps: int = 10_000
    ) -> Tuple[List[np.ndarray], float]:
        """Record one episode and return (frames, episode_reward)."""
        frames: List[np.ndarray] = []
        raw_obs = _reset_env(self.env)
        if self.features_only:
            self._prev_ball_x = float(np.round(raw_obs[_RAM_BALL_X] * 255.0) / 160.0)
        obs = self._transform_obs(raw_obs)
        ep_reward = 0.0

        frame = _render_rgb(self.env)
        if frame is not None:
            frames.append(frame)

        for _ in range(max_steps):
            out = fwd(obs)
            action = int(np.argmax(out))
            raw_obs, reward, done = _step_env(self.env, action)
            obs = self._transform_obs(raw_obs)
            ep_reward += reward

            frame = _render_rgb(self.env)
            if frame is not None:
                frames.append(frame)

            if done:
                break

        return frames, ep_reward

    def close(self) -> None:
        self.env.close()
