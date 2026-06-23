"""
Universal NEAT genome evaluator — all environments, two modes.

Modes
-----
  (default) fast    Print per-episode rewards without recording.
                    Volleyball uses multiprocessing; all other envs are sequential.

  --gif PATH        Record a GIF (or PNG for XOR) to PATH.
                    If PATH is a directory (trailing / or already exists as a
                    directory), the filename is derived from the checkpoint stem
                    with an auto-incrementing integer suffix to avoid clobbering
                    existing files:  <stem>_0.gif, <stem>_1.gif, …
    --outcomes      (volleyball only) also hunt for Win / Loss / Draw episodes
                    and save them alongside the main GIF.
                    Directory mode: <stem>_<n>_winning.gif, <stem>_<n>_losing.gif,
                                    <stem>_<n>_draw.gif  (same n as the main file).
                    File mode:      <base>_winning.gif, <base>_losing.gif,
                                    <base>_draw.gif  (derived from PATH).

The environment is auto-detected from the checkpoint's config.env_type.
Use --env to override.

Usage
-----
    # Fast eval — print rewards, no file output
    python draw_evaluation.py results/checkpoints/cartpole/cartpole_gen_0100.pkl
    python draw_evaluation.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl --episodes 20

    # Record GIF / PNG — explicit output path
    python draw_evaluation.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl --gif results/evaluation/volleyball/agent.gif
    python draw_evaluation.py results/checkpoints/xor/best_xor_solved_gen_0042.pkl --gif results/evaluation/xor/xor_eval.png

    # Record GIF — directory mode (auto-named, never overwrites)
    python draw_evaluation.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl \\
        --gif results/evaluation/volleyball/
    # → results/evaluation/volleyball/mirror_gen_1490_0.gif  (increments on repeat)

    # Record GIF + hunt for outcomes (volleyball only)
    python draw_evaluation.py results/checkpoints/volleyball_selfplay/selfplay_gen_0500.pkl \\
        --gif results/evaluation/volleyball/agent.gif --outcomes
    # → agent.gif + agent_winning.gif, agent_losing.gif, agent_draw.gif

    # Outcomes + directory mode
    python draw_evaluation.py results/checkpoints/volleyball_selfplay/selfplay_gen_0500.pkl \\
        --gif results/evaluation/volleyball/ --outcomes
    # → selfplay_gen_0500_0.gif + selfplay_gen_0500_0_winning.gif, …_losing.gif, …_draw.gif

    # Override env type
    python draw_evaluation.py results/checkpoints/cartpole/cartpole_gen_0100.pkl \\
        --env cartpole --gif results/evaluation/cartpole/my_run.gif --episodes 5
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import pickle
import sys

# Add parent directory to sys.path for imports (tools/ is a subdirectory)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress SDL display errors in headless environments before any gym import
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def _load_checkpoint(path: str):
    """
    Load a checkpoint and return (genome, config).

    Handles both Population checkpoints (saved by population.save_checkpoint)
    and bare Genome checkpoints (saved as best_* by training scripts).
    """
    with open(path, "rb") as f:
        obj = pickle.load(f)

    from neat.population import Population
    from neat.genome import Genome

    if isinstance(obj, Population):
        genome = obj.get_best_genome()
        if genome is None:
            raise ValueError("Population checkpoint has no genomes.")
        print(f"Loaded Population checkpoint (gen {obj.generation}).")
    elif isinstance(obj, Genome):
        genome = obj
        print("Loaded Genome checkpoint.")
    else:
        raise ValueError(f"Unknown checkpoint type: {type(obj)}")

    return genome, genome.config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_env_type(config, override: str | None) -> str:
    if override:
        return override.lower()
    return getattr(config, "env_type", "volleyball")


def _print_genome_info(genome) -> None:
    print(f"\nGenome info:")
    print(f"  {genome}")
    print(f"  Hidden nodes : {genome.n_hidden_nodes()}")
    print(f"  Connections  : {genome.n_enabled_connections()}")
    counts = genome.activation_counts()
    if counts:
        print(f"  Activations  : {counts}")


def _upscale_frame(frame, scale: int):
    """
    Upscale a frame using high-quality cubic interpolation.
    Falls back to nearest-neighbor if PIL not available.
    """
    if scale <= 1:
        return frame
    try:
        from PIL import Image
        import numpy as np
        # Convert to PIL, upscale with LANCZOS (high-quality), convert back
        h, w = frame.shape[:2]
        img = Image.fromarray(frame)
        img = img.resize((w * scale, h * scale), Image.Resampling.LANCZOS)
        return np.array(img)
    except ImportError:
        # Fallback: nearest-neighbor with numpy
        import numpy as np
        return np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)


def _save_gif(frames: list, output_path: str, fps: int = 30, scale: int = 1) -> None:
    if not frames:
        print("\nNo frames captured — GIF not saved.")
        print("Tip: make sure a display or virtual framebuffer is available.")
        return
    try:
        import imageio  # type: ignore
    except ImportError:
        print("\nimageio not installed.  Run:  pip install imageio imageio-ffmpeg")
        return
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    # Stream frames one at a time to avoid holding a full scaled copy in RAM.
    if scale > 1:
        import numpy as np
        with imageio.get_writer(output_path, fps=fps) as writer:
            for f in frames:
                writer.append_data(_upscale_frame(f, scale))
    else:
        imageio.mimsave(output_path, frames, fps=fps)
    print(f"GIF saved → {output_path}  ({len(frames)} frames @ {fps} fps, {scale}x scale)")


def _resolve_gif_path(
    checkpoint_path: str,
    gif_arg: str,
    outcomes: bool,
    env_type: str,
) -> tuple[str, dict | None]:
    """
    Resolve the output path(s) for --gif.

    If *gif_arg* ends with a path separator or names an existing directory,
    the output filename is derived from the checkpoint stem with an
    auto-incrementing integer suffix so existing files are never overwritten::

        <dir>/<stem>_0.gif, <dir>/<stem>_1.gif, …

    With ``--outcomes`` the three outcome files share the same suffix index::

        <dir>/<stem>_0_winning.gif, <dir>/<stem>_0_losing.gif, …

    If *gif_arg* is a full file path it is returned unchanged.

    Returns (main_path, outcome_paths_or_None) where outcome_paths_or_None is
    a dict {"winning": …, "losing": …, "draw": …} when *outcomes* is True.
    """
    is_dir = gif_arg.endswith("/") or gif_arg.endswith(os.sep) or os.path.isdir(gif_arg)

    if not is_dir:
        if outcomes:
            base, ext = os.path.splitext(gif_arg)
            ext = ext or ".gif"
            return gif_arg, {
                "winning": f"{base}_winning{ext}",
                "losing":  f"{base}_losing{ext}",
                "draw":    f"{base}_draw{ext}",
            }
        return gif_arg, None

    # --- directory mode ---
    dir_path = gif_arg.rstrip("/").rstrip(os.sep) or "."
    stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    ext = ".png" if env_type == "xor" else ".gif"

    n = 0
    while True:
        main = os.path.join(dir_path, f"{stem}_{n}{ext}")
        if outcomes:
            w = os.path.join(dir_path, f"{stem}_{n}_winning{ext}")
            l = os.path.join(dir_path, f"{stem}_{n}_losing{ext}")
            d = os.path.join(dir_path, f"{stem}_{n}_draw{ext}")
            if not (os.path.exists(main) or os.path.exists(w)
                    or os.path.exists(l) or os.path.exists(d)):
                return main, {"winning": w, "losing": l, "draw": d}
        else:
            if not os.path.exists(main):
                return main, None
        n += 1


# ---------------------------------------------------------------------------
# Default output paths
# ---------------------------------------------------------------------------

_DEFAULT_OUTPUT = {
    "xor":                 "results/evaluation/xor/xor_eval.png",
    "cartpole":            "results/evaluation/cartpole/cartpole_eval.gif",
    "lunarlander":         "results/evaluation/lunarlander/lunarlander_eval.gif",
    "bipedal":             "results/evaluation/bipedal/bipedal_eval.gif",
    "volleyball_survival": "results/evaluation/volleyball/volleyball_survival_eval.gif",
    "pong_ram":            "results/evaluation/pong/pong_ram_eval.gif",
    "pong_features":       "results/evaluation/pong/pong_features_eval.gif",
    "volleyball":          "results/evaluation/volleyball/volleyball_eval.gif",
}


# ---------------------------------------------------------------------------
# GIF-mode per-environment recorders
# ---------------------------------------------------------------------------

def _gif_xor(genome, config, output_path: str) -> None:
    from neat.network import NetworkEvaluator
    from envs.xor_wrapper import XORWrapper

    if not output_path.lower().endswith(".png"):
        output_path = os.path.splitext(output_path)[0] + ".png"

    evaluator = NetworkEvaluator(config, use_jax=False)
    params = genome.to_network_params()
    if params is None:
        print("ERROR: genome is cyclic — cannot evaluate.")
        return
    fwd = evaluator.make_forward(params)

    wrapper = XORWrapper()
    fitness = wrapper.evaluate_genome(fwd)
    rows = wrapper.evaluate_truth_table(fwd)
    n_correct = sum(1 for r in rows if r[4])

    print(f"\nXOR results  (fitness = {fitness:.4f} / 16.0):")
    print("  A   B  | Target | Predicted |  OK?")
    print("  " + "-" * 36)
    for a, b, target, pred, correct in rows:
        mark = "✓" if correct else "✗"
        print(f"  {int(a)}   {int(b)}  |   {int(target)}    |  {pred:.4f}   |  {mark}")
    print(f"\n  {n_correct}/4 correct")

    fig = wrapper.record_visualization(fwd)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    print(f"\nVisualization saved → {output_path}")
    try:
        import matplotlib.pyplot as plt
        plt.close(fig)
    except Exception:
        pass


def _gif_gym(genome, config, env_type: str, output_path: str, n_episodes: int, scale: int = 1) -> None:
    from neat.network import NetworkEvaluator

    if not output_path.lower().endswith(".gif"):
        output_path = os.path.splitext(output_path)[0] + ".gif"

    evaluator = NetworkEvaluator(config, use_jax=True)
    params = genome.to_network_params()
    if params is None:
        print("ERROR: genome is cyclic — cannot evaluate.")
        return
    fwd = evaluator.make_forward(params)

    if env_type == "cartpole":
        from envs.cartpole_wrapper import CartPoleWrapper
        env = CartPoleWrapper(render=True)
        max_steps = 500
    elif env_type == "lunarlander":
        from envs.lunarlander_wrapper import LunarLanderWrapper
        env = LunarLanderWrapper(render=True)
        max_steps = 1000
    elif env_type == "bipedal":
        from envs.bipedal_wrapper import BipedalWrapper
        env = BipedalWrapper(render=True)
        max_steps = 1600
    elif env_type == "pong_ram":
        from envs.pong_ram_wrapper import PongRamWrapper
        env = PongRamWrapper(render=True)
        max_steps = 10_000
    elif env_type == "pong_features":
        from envs.pong_ram_wrapper import PongRamWrapper
        env = PongRamWrapper(render=True, features_only=True)
        max_steps = 10_000
    else:
        print(f"ERROR: unknown env_type '{env_type}' for gym recorder.")
        return

    all_frames, total_reward = [], 0.0
    for ep in range(n_episodes):
        frames, reward = env.record_episode(fwd, max_steps=max_steps)
        all_frames.extend(frames)
        total_reward += reward
        print(f"  Episode {ep + 1:2d}: reward = {reward:+.1f}  ({len(frames)} frames)")
    env.close()
    print(f"\nMean reward over {n_episodes} episodes: {total_reward / n_episodes:+.3f}")
    _save_gif(all_frames, output_path, scale=scale)


def _gif_volleyball_survival(genome, config, output_path: str, n_episodes: int, scale: int = 1) -> None:
    from neat.network import NetworkEvaluator
    from envs.volleyball_survival_wrapper import VolleyballSurvivalWrapper

    if not output_path.lower().endswith(".gif"):
        output_path = os.path.splitext(output_path)[0] + ".gif"

    evaluator = NetworkEvaluator(config, use_jax=True)
    params = genome.to_network_params()
    if params is None:
        print("ERROR: genome is cyclic — cannot evaluate.")
        return
    fwd = evaluator.make_forward(params)

    env = VolleyballSurvivalWrapper(render=True)
    all_frames, total_fitness = [], 0.0
    for ep in range(n_episodes):
        frames, fitness = env.record_episode(fwd)
        all_frames.extend(frames)
        total_fitness += fitness
        print(f"  Episode {ep + 1:2d}: shaped fitness = {fitness:+.4f}  ({len(frames)} frames)")
    env.close()
    print(f"\nMean shaped fitness over {n_episodes} episodes: {total_fitness / n_episodes:+.4f}")
    _save_gif(all_frames, output_path, scale=scale)


def _gif_volleyball(
    genome,
    config,
    output_path: str,
    n_episodes: int,
    outcomes: bool = False,
    max_search_trials: int = 50,
    outcome_paths: dict | None = None,
    scale: int = 4,
) -> None:
    from neat.network import NetworkEvaluator
    from envs.slimevolley_wrapper import SlimeVolleyWrapper

    if not output_path.lower().endswith(".gif"):
        output_path = os.path.splitext(output_path)[0] + ".gif"

    evaluator = NetworkEvaluator(config, use_jax=True)
    params = genome.to_network_params()
    if params is None:
        print("ERROR: genome is cyclic — cannot evaluate.")
        return
    fwd = evaluator.make_forward(params)

    env = SlimeVolleyWrapper()
    all_frames, total_reward = [], 0.0

    if outcomes:
        # Record main evaluation GIF, then hunt for Win / Loss / Draw
        print(f"\nRecording main evaluation to {output_path}...")
        frames, reward = env.record_episode(fwd)
        _save_gif(frames, output_path, scale=scale)

        if outcome_paths is None:
            base = os.path.splitext(output_path)[0]
            outcome_paths = {
                "winning": f"{base}_winning.gif",
                "losing":  f"{base}_losing.gif",
                "draw":    f"{base}_draw.gif",
            }
        targets = {
            "winning": {"check": lambda r: r > 0,  "path": outcome_paths["winning"], "found": False},
            "losing":  {"check": lambda r: r < 0,  "path": outcome_paths["losing"],  "found": False},
            "draw":    {"check": lambda r: r == 0, "path": outcome_paths["draw"],     "found": False},
        }
        # The first episode might already match one of the targets
        for k, v in targets.items():
            if v["check"](reward):
                _save_gif(frames, v["path"], scale=scale)
                v["found"] = True

        print(f"\nSearching for outcome examples (up to {max_search_trials} trials)...")
        trials = 0
        while not all(t["found"] for t in targets.values()) and trials < max_search_trials:
            trials += 1
            frames, reward = env.record_episode(fwd)
            for k, v in targets.items():
                if not v["found"] and v["check"](reward):
                    print(f"  Found '{k}' case (reward={reward:+.1f}) on trial {trials}")
                    _save_gif(frames, v["path"], scale=scale)
                    v["found"] = True

        for k, v in targets.items():
            if not v["found"]:
                print(f"  Warning: could not find a '{k}' case after {trials} trials.")
    else:
        # Plain multi-episode recording
        print(f"\nRecording {n_episodes} episodes to {output_path}...")
        for ep in range(n_episodes):
            frames, reward = env.record_episode(fwd)
            all_frames.extend(frames)
            total_reward += reward
            print(f"  Episode {ep + 1:2d}: reward = {reward:+.1f}")
        print(f"\nMean reward: {total_reward / n_episodes:+.3f}")
        _save_gif(all_frames, output_path, scale=scale)

    env.close()


# ---------------------------------------------------------------------------
# Fast-mode (no file output) — multiprocessing for volleyball, sequential otherwise
# ---------------------------------------------------------------------------

def _worker_eval(args):
    """Multiprocessing worker for fast volleyball evaluation."""
    params, config, seed = args
    from neat.network import NetworkEvaluator
    from envs.slimevolley_wrapper import SlimeVolleyWrapper
    evaluator = NetworkEvaluator(config, use_jax=False)
    fwd = evaluator.make_forward(params)
    env = SlimeVolleyWrapper()
    reward = env.evaluate_genome(fwd, n_episodes=1, seeds=[seed])
    env.close()
    return reward


def _fast_eval(genome, config, env_type: str, n_episodes: int) -> None:
    from neat.network import NetworkEvaluator

    params = genome.to_network_params()
    if params is None:
        print("ERROR: genome is cyclic — cannot evaluate.")
        return

    # XOR has no episodes — just print truth table
    if env_type == "xor":
        from envs.xor_wrapper import XORWrapper
        evaluator = NetworkEvaluator(config, use_jax=False)
        fwd = evaluator.make_forward(params)
        wrapper = XORWrapper()
        fitness = wrapper.evaluate_genome(fwd)
        rows = wrapper.evaluate_truth_table(fwd)
        n_correct = sum(1 for r in rows if r[4])
        print(f"\nXOR truth table  (fitness = {fitness:.4f} / 16.0):")
        print("  A   B  | Target | Predicted |  OK?")
        print("  " + "-" * 36)
        for a, b, target, pred, correct in rows:
            mark = "✓" if correct else "✗"
            print(f"  {int(a)}   {int(b)}  |   {int(target)}    |  {pred:.4f}   |  {mark}")
        print(f"\n  {n_correct}/4 correct")
        return

    # Volleyball: parallel via multiprocessing
    if env_type == "volleyball":
        print(f"\nFast parallel eval ({n_episodes} episodes)...")
        seeds = list(range(n_episodes))
        jobs = [(params, config, s) for s in seeds]
        with multiprocessing.Pool(processes=min(n_episodes, multiprocessing.cpu_count())) as pool:
            rewards = pool.map(_worker_eval, jobs)
        for i, r in enumerate(rewards):
            print(f"  Episode {i + 1:2d}: reward = {r:+.1f}")
        print(f"\nMean reward over {n_episodes} episodes: {sum(rewards) / n_episodes:+.3f}")
        return

    # All other envs: sequential evaluate_genome calls
    evaluator = NetworkEvaluator(config, use_jax=False)
    fwd = evaluator.make_forward(params)

    if env_type == "cartpole":
        from envs.cartpole_wrapper import CartPoleWrapper
        env = CartPoleWrapper()
    elif env_type == "lunarlander":
        from envs.lunarlander_wrapper import LunarLanderWrapper
        env = LunarLanderWrapper()
    elif env_type == "bipedal":
        from envs.bipedal_wrapper import BipedalWrapper
        env = BipedalWrapper()
    elif env_type == "pong_ram":
        from envs.pong_ram_wrapper import PongRamWrapper
        env = PongRamWrapper()
    elif env_type == "pong_features":
        from envs.pong_ram_wrapper import PongRamWrapper
        env = PongRamWrapper(features_only=True)
    elif env_type == "volleyball_survival":
        from envs.volleyball_survival_wrapper import VolleyballSurvivalWrapper
        env = VolleyballSurvivalWrapper()
    else:
        print(f"ERROR: Unknown env_type '{env_type}'.")
        return

    print(f"\nEvaluating {n_episodes} episodes...")
    total = 0.0
    for ep in range(n_episodes):
        r = env.evaluate_genome(fwd, n_episodes=1)
        total += r
        print(f"  Episode {ep + 1:2d}: reward = {r:+.1f}")
    env.close()
    print(f"\nMean reward over {n_episodes} episodes: {total / n_episodes:+.3f}")


# ---------------------------------------------------------------------------
# Main dispatcher
# ---------------------------------------------------------------------------

def evaluate(
    checkpoint_path: str,
    env_override: str | None,
    output_path: str | None,
    n_episodes: int,
    gif: bool,
    outcomes: bool,
    max_search_trials: int,
    scale: int | None,
) -> None:
    genome, config = _load_checkpoint(checkpoint_path)
    env_type = _detect_env_type(config, env_override)
    _print_genome_info(genome)

    print(f"\nEnvironment : {env_type}")
    print(f"Episodes    : {n_episodes}")

    if gif:
        outcome_paths: dict | None = None
        if output_path is None:
            output_path = _DEFAULT_OUTPUT.get(env_type, "results/eval_output.gif")
        else:
            output_path, outcome_paths = _resolve_gif_path(
                checkpoint_path, output_path, outcomes, env_type
            )
        print(f"Output      : {output_path}")
        print()

        if env_type == "xor":
            _gif_xor(genome, config, output_path)
        elif env_type in ("cartpole", "lunarlander", "bipedal", "pong_ram", "pong_features"):
            # Pong-RAM/features are very small (160×210) — use larger default scale
            default_pong_scale = 6 if env_type in ("pong_ram", "pong_features") else 1
            _gif_gym(genome, config, env_type, output_path, n_episodes, scale=scale if scale is not None else default_pong_scale)
        elif env_type == "volleyball_survival":
            _gif_volleyball_survival(genome, config, output_path, n_episodes, scale=scale if scale is not None else 1)
        elif env_type == "volleyball":
            _gif_volleyball(genome, config, output_path, n_episodes, outcomes, max_search_trials, outcome_paths, scale=scale if scale is not None else 4)
        else:
            print(f"ERROR: Unknown env_type '{env_type}'.  "
                  "Choose from: xor, cartpole, lunarlander, bipedal, "
                  "volleyball_survival, pong_ram, pong_features, volleyball")
            sys.exit(1)
    else:
        print()
        _fast_eval(genome, config, env_type, n_episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a NEAT genome checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to a genome or population .pkl checkpoint",
    )
    parser.add_argument(
        "--gif",
        type=str,
        default=None,
        metavar="PATH",
        help="Record a GIF (or PNG for XOR) to PATH. "
             "Omit to run fast evaluation without recording.",
    )
    parser.add_argument(
        "--outcomes",
        action="store_true",
        help="(volleyball only) also hunt for Win/Loss/Draw episodes and save them",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        choices=["xor", "cartpole", "lunarlander", "bipedal",
                 "volleyball_survival", "pong_ram", "pong_features", "volleyball"],
        help="Override environment detection from the checkpoint config",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of episodes (default: 3)",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=None,
        metavar="N",
        help="Integer upscale factor for GIF frames (default: 4 for volleyball, 1 for others). "
             "Volleyball's native canvas is 84×168 px; use 4 for 336×672.",
    )
    parser.add_argument(
        "--max-search-trials",
        type=int,
        default=50,
        metavar="N",
        help="Max trials when hunting for outcome GIFs (default: 50)",
    )
    args = parser.parse_args()

    evaluate(
        checkpoint_path=args.checkpoint,
        env_override=args.env,
        output_path=args.gif,
        n_episodes=args.episodes,
        gif=args.gif is not None,
        outcomes=args.outcomes,
        max_search_trials=args.max_search_trials,
        scale=args.scale,
    )
