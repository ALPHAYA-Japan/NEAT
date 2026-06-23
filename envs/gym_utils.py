"""
Shared low-level gym helpers for standard (non-volleyball) environments.

Imported by cartpole_wrapper, lunarlander_wrapper, bipedal_wrapper, and
pong_ram_wrapper to avoid duplicating the same gym API compatibility shims.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def gym_reset(env, seed: Optional[int] = None) -> np.ndarray:
    """Return initial observation across gym reset API versions (0.21–0.26+)."""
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
        return np.array(obs, dtype=np.float32)
    return np.array(out, dtype=np.float32)


def gym_step(env, action) -> Tuple[np.ndarray, float, bool]:
    """Return (obs, reward, done) across gym step API versions (0.21–0.26+)."""
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, _ = out
        done = bool(terminated or truncated)
    else:
        obs, reward, done, _ = out
    return np.array(obs, dtype=np.float32), float(reward), bool(done)


def gym_render_rgb(env) -> Optional[np.ndarray]:
    """Return an RGB frame across gym render API versions, or None if unavailable."""
    try:
        frame = env.render()
        if frame is not None:
            return np.array(frame, dtype=np.uint8)
    except Exception:
        pass
    try:
        frame = env.render(mode="rgb_array")
        if frame is not None:
            return np.array(frame, dtype=np.uint8)
    except Exception:
        pass
    return None


def run_episode(
    env,
    fwd,
    max_steps: int,
    seed: Optional[int],
    record: bool,
    step_fn=None,
    reset_fn=None,
) -> Tuple[List[np.ndarray], float]:
    """
    Run one episode and return (frames, total_reward).

    Parameters
    ----------
    env       : gym environment (already created)
    fwd       : callable obs -> action_array
    max_steps : hard cap on steps
    seed      : optional RNG seed for env.reset
    record    : if True, capture RGB frames via gym_render_rgb
    step_fn   : optional replacement for gym_step (e.g. for pong_ram normalisation)
    reset_fn  : optional replacement for gym_reset (e.g. for pong_ram normalisation)
    """
    _step = step_fn if step_fn is not None else gym_step
    _reset = reset_fn if reset_fn is not None else gym_reset

    obs = _reset(env, seed=seed)
    frames: List[np.ndarray] = []
    total_reward = 0.0
    done = False
    steps = 0

    if record:
        frame = gym_render_rgb(env)
        if frame is not None:
            frames.append(frame)

    while not done and steps < max_steps:
        action = fwd(obs)
        obs, reward, done = _step(env, action)
        total_reward += reward
        steps += 1
        if record:
            frame = gym_render_rgb(env)
            if frame is not None:
                frames.append(frame)

    return frames, total_reward
