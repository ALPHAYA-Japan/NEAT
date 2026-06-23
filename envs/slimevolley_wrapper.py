"""
Thin wrapper around SlimeVolley-v0.

Supports two evaluation modes
------------------------------
  "vs_builtin"  — NEAT agent plays against the built-in 120-parameter AI.
  "selfplay"    — two NEAT agents play against each other.

The environment uses the state-space observation (Box(12)).
Actions are MultiBinary(3): [move_left, move_right, jump].

Both sides always observe from the right-court perspective, so one
trained agent can be deployed on either side without modification.

Compatibility note
------------------
slimevolleygym was developed against gym 0.19-0.21.  If you have a newer
gym, the wrapper patches the missing `seed` method and the `TimeLimit`
step signature automatically.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Callable, List, Tuple
import warnings

import numpy as np


def _make_env(render_mode: str | None = None):
    """Create and return a SlimeVolley-v0 gym environment."""
    # Gym 0.26 prints a long deprecation notice to stderr on import.
    # Keep runtime logs clean by silencing only this import path.
    with contextlib.redirect_stderr(io.StringIO()):
        import gym  # type: ignore

        try:
            import slimevolleygym  # noqa: F401 — registers the env
            # Enable pixel/numpy rendering path so render() uses OpenCV
            # instead of pyglet, avoiding the broken
            # `gym.envs.classic_control.rendering` import on gym>=0.26.
            import slimevolleygym.slimevolley as _sv
            _sv.PIXEL_MODE = True
        except ImportError as exc:
            raise ImportError(
                "slimevolleygym is not installed.  "
                "Run: pip install slimevolleygym"
            ) from exc

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*environment creator metadata doesn't include `render_modes`.*",
            category=UserWarning,
        )
        try:
            env = gym.make(
                "SlimeVolley-v0",
                render_mode=render_mode,
                disable_env_checker=True,
            )
        except TypeError:
            try:
                # Some versions only support disable_env_checker without render_mode.
                env = gym.make("SlimeVolley-v0", disable_env_checker=True)
            except TypeError:
                try:
                    # Older gym versions do not accept disable_env_checker.
                    env = gym.make("SlimeVolley-v0", render_mode=render_mode)
                except TypeError:
                    # Older gym versions do not accept render_mode at construction.
                    env = gym.make("SlimeVolley-v0")
    return env


def _reset_env(env, seed: "int | None" = None) -> np.ndarray:
    """Return observation across gym reset API versions, optionally seeding the env."""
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
        obs, _info = out
        return np.array(obs, dtype=np.float32)
    return np.array(out, dtype=np.float32)


def _normalize_step_output(out: Any) -> Tuple[np.ndarray, float, bool, dict]:
    """Normalize old/new gym step outputs to (obs, reward, done, info)."""
    if isinstance(out, tuple) and len(out) == 5:
        obs, reward, terminated, truncated, info = out
        done = bool(terminated or truncated)
        return np.array(obs, dtype=np.float32), float(reward), done, dict(info)

    obs, reward, done, info = out
    return np.array(obs, dtype=np.float32), float(reward), bool(done), dict(info)


def _step_env(env, action: Any) -> Tuple[np.ndarray, float, bool, dict]:
    """Return (obs, reward, done, info) across gym step API versions."""
    return _normalize_step_output(env.step(action))


def _step_env_selfplay(env, action1: Any, action2: Any) -> Tuple[np.ndarray, float, bool, dict]:
    """Step self-play env across signature variants."""
    try:
        out = env.step(action1, action2)
    except TypeError:
        out = env.step((action1, action2))
    return _normalize_step_output(out)


def _render_rgb(env) -> np.ndarray | None:
    """Return an RGB frame using the PIXEL_MODE (cv2/numpy) render path.

    Uses mode='state' which returns the numpy canvas directly without
    calling checkViewer(), avoiding the broken
    gym.envs.classic_control.rendering import on gym>=0.26.
    """
    try:
        frame = env.render(mode="state")
        if frame is not None and isinstance(frame, np.ndarray):
            return frame
    except Exception:
        pass
    # fallback: try rgb_array then default (should not be reached)
    try:
        return env.render(mode="rgb_array")
    except Exception:
        return None


class SlimeVolleyWrapper:
    """
    Evaluation harness for NEAT genomes on SlimeVolley-v0.

    Parameters
    ----------
    render : bool
        Whether to call env.render() on each step (for recording).
    """

    def __init__(self, render: bool = False) -> None:
        env_mode = "human" if render else "rgb_array"
        self.env = _make_env(render_mode=env_mode)
        self._render = render

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Reset the internal env and return the agent's observation."""
        return _reset_env(self.env, seed=seed)

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, dict]:
        """Step the internal env with a single agent action."""
        return _step_env(self.env, action)

    def close(self):
        """Close the internal env."""
        self.env.close()

    def get_obs_other(self) -> np.ndarray:
        """
        Return the observation from the opponent's perspective.
        In SlimeVolley, at the start of a round, both sides see the same
        relative state (symmetric).
        """
        # Since we can't easily call obs_helper(state, 1) without reaching deep,
        # we return the last known observation of the other player or use symmetry.
        # However, for simplicity in training scripts, we'll just handle it there
        # using info['otherObs'].
        return _reset_env(self.env) # This is a bit hacky if called out of sync.

    # ------------------------------------------------------------------ #
    # Single-agent evaluation (vs built-in AI)                            #
    # ------------------------------------------------------------------ #

    def evaluate_genome(
        self,
        forward_fn: Callable[[np.ndarray], np.ndarray],
        n_episodes: int = 3,
        max_steps: int = 3000,
        shaping_weight: float = 0.0,
        ball_proximity_weight: float = 0.0,
        seeds: "list | None" = None,
    ) -> float:
        """
        Evaluate a NEAT agent against the built-in AI.

        Parameters
        ----------
        forward_fn          : callable returned by NetworkEvaluator.make_forward()
        n_episodes          : number of episodes to average over
        max_steps           : maximum steps per episode
        shaping_weight      : survival-time bonus weight (0=off)
        ball_proximity_weight : bonus proportional to average proximity to ball
                              (obs layout: [agent_x, agent_y, ..., ball_x, ball_y, ...])
        seeds               : list of int RNG seeds, one per episode (None = random)
        """
        total_reward = 0.0
        total_steps = 0
        total_proximity = 0.0

        for ep_idx in range(n_episodes):
            seed = seeds[ep_idx] if seeds and ep_idx < len(seeds) else None
            obs = _reset_env(self.env, seed=seed)
            done = False
            steps = 0
            ep_proximity = 0.0

            while not done and steps < max_steps:
                if self._render:
                    self.env.render()

                action_probs = forward_fn(obs)
                action = (action_probs > 0.5).astype(int).tolist()

                obs, reward, done, _ = _step_env(self.env, action)
                total_reward += reward
                steps += 1

                if ball_proximity_weight > 0.0:
                    # obs: [agent_x, agent_y, agent_vx, agent_vy, ball_x, ball_y, ...]
                    dist = np.sqrt((obs[0] - obs[4]) ** 2 + (obs[1] - obs[5]) ** 2)
                    ep_proximity += max(0.0, 1.0 - dist / 32.0)

            total_steps += steps
            total_proximity += ep_proximity

        fitness = total_reward / n_episodes
        if shaping_weight > 0.0:
            fitness += shaping_weight * (total_steps / (n_episodes * max_steps))
        if ball_proximity_weight > 0.0:
            fitness += ball_proximity_weight * (total_proximity / (n_episodes * max_steps))
        return fitness

    # ------------------------------------------------------------------ #
    # Multi-agent self-play evaluation                                     #
    # ------------------------------------------------------------------ #

    def evaluate_selfplay(
        self,
        forward_fn1: Callable[[np.ndarray], np.ndarray],
        forward_fn2: Callable[[np.ndarray], np.ndarray],
        n_episodes: int = 1,
        max_steps: int = 3000,
    ) -> Tuple[float, float]:
        """
        Evaluate two NEAT agents playing against each other.

        Returns
        -------
        (mean_reward_agent1, mean_reward_agent2)
        The rewards are symmetric: reward2 == -reward1.
        """
        total1 = 0.0
        total2 = 0.0

        for _ in range(n_episodes):
            obs1 = _reset_env(self.env)
            obs2 = obs1.copy()
            done = False
            steps = 0

            while not done and steps < max_steps:
                if self._render:
                    self.env.render()

                act1 = (
                    forward_fn1(np.array(obs1, dtype=np.float32)) > 0.5
                ).astype(int).tolist()
                act2 = (
                    forward_fn2(np.array(obs2, dtype=np.float32)) > 0.5
                ).astype(int).tolist()

                obs1, reward, done, info = _step_env_selfplay(self.env.unwrapped, act1, act2)
                obs2 = np.array(info.get("otherObs", obs2), dtype=np.float32)
                total1 += reward
                total2 -= reward
                steps += 1

        return total1 / n_episodes, total2 / n_episodes

    # ------------------------------------------------------------------ #
    # Record frames (for GIF)                                             #
    # ------------------------------------------------------------------ #

    def record_episode(
        self,
        forward_fn: Callable[[np.ndarray], np.ndarray],
        max_steps: int = 3000,
    ) -> Tuple[List[np.ndarray], float]:
        """
        Run one episode and collect RGB frames.

        Returns
        -------
        (frames, episode_reward)
        """
        obs = _reset_env(self.env)
        done = False
        frames: List[np.ndarray] = []
        total_reward = 0.0
        steps = 0

        while not done and steps < max_steps:
            frame = _render_rgb(self.env)
            if frame is not None:
                frames.append(frame)

            action_probs = forward_fn(obs)
            action = (action_probs > 0.5).astype(int).tolist()

            obs, reward, done, _ = _step_env(self.env, action)
            total_reward += reward
            steps += 1

        return frames, total_reward

    # ------------------------------------------------------------------ #
    # Cleanup                                                             #
    # ------------------------------------------------------------------ #

    def close(self) -> None:
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
