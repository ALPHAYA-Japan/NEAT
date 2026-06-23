# NEAT — From XOR to Neural Slime Volleyball

A from-scratch implementation of **Neuroevolution of Augmenting Topologies (NEAT)** in Python/JAX, applied to a progressive ladder of increasingly difficult problems.

---

## What is NEAT?

NEAT is an evolutionary algorithm that simultaneously evolves both the **weights** and **topology** of neural networks. Starting from minimal feed-forward networks, it grows structure over generations via:

- **Add node** — split a connection, insert a hidden neuron
- **Add connection** — wire two previously unconnected nodes
- **Change activation** — reassign a hidden node's activation function (`tanh`, `relu`, `sigmoid`, `sin`, `abs`, `identity`)
- **Perturb weights** — Gaussian noise on connection weights

Diversity is protected by **speciation**: genomes compete primarily within their species, giving new structural innovations time to optimise before facing the full population.

---

## Technical Highlights

### 1. Hybrid Reward Engineering (The 60/40 Anchor)
To solve the "forgetting" problem in adversarial environments, a static **60% Survival + 40% Point Difference** reward blend is used. This ensures the agent never loses the ability to track the ball and stay alive while exploring more aggressive scoring strategies.

### 2. Global Elitism (33%)
Standard NEAT applies elitism per species. This repo implements **Global Elitism**, where the top 33% of the entire population is preserved unchanged each generation. This creates a rock-solid performance floor and ensures catastrophic mutations can never reduce the "Best Fitness" between generations.

### 3. NES Weight Fine-Tuning (Mollified Gradient Descent)
Once a good topology is found via NEAT, **Natural Evolution Strategies (NES)** perform local weight optimisation. This acts as a "mollifier" that estimates gradients on the non-differentiable environment using population-based sampling (`finetune.py`). Works for all environments — the env is auto-detected from the checkpoint.

### 4. Reproducible Evaluation
A fixed set of evaluation seeds (`42, 43, 44`) is used during training to eliminate environment stochasticity from the fitness signal, ensuring improvements in the fitness curve represent actual skill gains.

---

## Repository Structure

```
NEAT/
├── neat/                             # Core NEAT algorithm
│   ├── config.py                     # All hyperparameters (NEATConfig dataclass)
│   ├── genes.py                      # NodeGene, ConnectionGene
│   ├── genome.py                     # Mutations, crossover, network encoding
│   ├── innovation.py                 # Innovation number tracker
│   ├── network.py                    # JAX-accelerated feed-forward evaluation
│   ├── species.py                    # Speciation & compatibility distance
│   ├── selection.py                  # Pluggable selection strategies
│   ├── weight_optimizers.py          # NES + CMA-ES + random perturbation
│   └── population.py                 # Evolution loop with 33% Global Elitism
├── envs/
│   ├── xor_wrapper.py                # XOR benchmark (no gym)
│   ├── cartpole_wrapper.py           # CartPole-v1
│   ├── lunarlander_wrapper.py        # LunarLander-v2
│   ├── bipedal_wrapper.py            # BipedalWalker-v3 (tanh continuous outputs)
│   ├── volleyball_survival_wrapper.py # SlimeVolley with curriculum shaping
│   ├── pong_ram_wrapper.py           # Pong-RAM (128-byte Atari RAM)
│   └── slimevolley_wrapper.py        # SlimeVolley-v0 (single-agent & self-play)
├── train.py                          # Unified trainer: XOR, CartPole, LunarLander, BipedalWalker, Pong
├── train_volley_survival.py          # Volleyball: curriculum shaping
├── train_volley.py                   # Volleyball: self-play + vs built-in AI
├── train_volley_mirror.py            # Volleyball: mirror survival
├── train_volley_echo.py              # Volleyball: echo proximity rewards
├── train_volley_hybrid.py            # Volleyball: 60/40 hybrid anchor
├── finetune.py                       # NES weight fine-tuning (all envs, auto-detected)
├── draw_evaluation.py                # Universal evaluator (all envs, fast + GIF modes)
├── draw_network.py                   # Genome topology diagram
├── draw_stats.py                     # Fitness / species / complexity curves
└── requirements.txt
```

---

## Installation

```bash
pip install -r requirements.txt
```

For **LunarLander-v2** and **BipedalWalker-v3** (Box2D physics):
```bash
sudo apt-get install swig libbox2d-dev
pip install box2d-py
```

For **Pong-RAM** (Atari emulator + ROMs):
```bash
pip install ale-py gymnasium[atari]
AutoROM --accept-license
```

> `gym==0.26.2` is pinned for Python 3.12 compatibility.  
> JAX is optional — the code falls back to NumPy automatically if not installed.

---

## Problem 1 — XOR

> **Difficulty**: trivial · **Time**: seconds · **Generations**: ~10–50

The classical NEAT benchmark. The simplest non-linearly separable problem — any network with at least one hidden node can solve it. Used to validate that speciation, topology growth, and crossover are all working correctly before committing to slower tasks.

| | |
|:---:|:---:|
| <img src="results/networks/xor/network_xor.png" width="340" height="220"/> | <img src="results/evaluation/xor/xor_eval.png" width="340" height="220"/> |
| Network topology | Truth table evaluation |

**Key parameters**

| | |
|---|---|
| Inputs | 2 (A, B) |
| Outputs | 1 |
| Fitness | `(4 − Σerror²)²` ∈ [0, 16] |
| Solved at | fitness ≥ 15.9 |
| Checkpoint dir | `results/checkpoints/xor/` |

```bash
# Default — stops automatically when solved
python train.py xor

# Custom settings
python train.py xor --pop 150 --gens 300 --threshold 3.0
```

| Option | Default | Description |
|---|---|---|
| `--pop` | 150 | Population size |
| `--gens` | 300 | Max generations |
| `--threshold` | 3.0 | Compatibility threshold for speciation |
| `--selection` | `tournament` | `tournament` \| `fitness_proportionate` \| `rank` |
| `--prob-add-node` | 0.03 | Probability of add-node mutation |
| `--prob-add-connection` | 0.05 | Probability of add-connection mutation |
| `--max-nodes` | 20 | Max node slots in the weight matrix |
| `--ckpt-dir` | `results/checkpoints/xor` | Checkpoint directory |

When solved, saves `results/checkpoints/xor/xor_solved_gen_NNNN.pkl`.

---

## Problem 2 — CartPole-v1

> **Difficulty**: easy · **Time**: minutes · **Generations**: ~50–200

Balance a pole on a cart. A good environment for tuning hyperparameters (adaptive threshold, injection, shaping decay) before committing to the slower volleyball task.

| | |
|:---:|:---:|
| <img src="results/networks/cartpole/network_cartpole.png" width="340" height="220"/> | <img src="results/evaluation/cartpole/cartpole_eval.gif" width="340" height="220"/> |
| Network topology | Agent balancing |

**Key parameters**

| | |
|---|---|
| Inputs | 4 (position, velocity, angle, angular velocity) |
| Outputs | 1 (left / right) |
| Fitness | Mean steps survived ∈ [1, 500] |
| Solved at | mean steps ≥ 475 |
| Checkpoint dir | `results/checkpoints/cartpole/` |

```bash
# Default — stops when mean reward ≥ 475
python train.py cartpole --workers 6

# Resume from checkpoint
python train.py cartpole --resume results/checkpoints/cartpole/cartpole_gen_0050.pkl

# Full custom run
python train.py cartpole --pop 150 --gens 300 --episodes 5 --workers 6 \
  --adaptive-threshold --target-species 6 --inject-gens 30 --inject-n 20
```

| Option | Default | Description |
|---|---|---|
| `--resume` | — | Resume from a checkpoint file |
| `--pop` | 150 | Population size |
| `--gens` | 300 | Max generations |
| `--episodes` | 3 | Eval episodes per genome per generation |
| `--selection` | `tournament` | Selection strategy |
| `--threshold` | 3.0 | Compatibility threshold |
| `--workers` | 4 | Parallel worker processes |
| `--elitism` | 2 | Elites per species copied without mutation |
| `--adaptive-threshold` | off | Auto-adjust threshold toward `--target-species` |
| `--target-species` | 8 | Target species count |
| `--inject-gens` | 0 | Inject diversity after N stagnant gens (0 = off) |
| `--inject-n` | 20 | Heavily-mutated genomes injected per event |
| `--max-nodes` | 30 | Max node slots |
| `--ckpt-dir` | `results/checkpoints/cartpole` | Checkpoint directory |

---

## Problem 3 — LunarLander-v2

> **Difficulty**: medium · **Time**: tens of minutes · **Generations**: ~200–500

Land a rocket between two flags. Four discrete actions chosen by argmax over four output nodes. Stochastic physics makes multi-episode averaging important.

| | |
|:---:|:---:|
| <img src="results/networks/lunarlander/network_lunarlander.png" width="340" height="220"/> | <img src="results/evaluation/lunarlander/lunarlander_eval.gif" width="340" height="220"/> |
| Network topology | Agent landing |

**Key parameters**

| | |
|---|---|
| Inputs | 8 (x, y, vx, vy, θ, ω, leg_L, leg_R) |
| Outputs | 4 (argmax → discrete action) |
| Fitness | Mean episode reward |
| Solved at | mean reward ≥ 200 |
| Checkpoint dir | `results/checkpoints/lunarlander/` |

```bash
# Default — stops when mean reward ≥ 200
python train.py lunarlander --workers 6

# Resume
python train.py lunarlander --resume results/checkpoints/lunarlander/lunarlander_gen_0100.pkl

# With shaping decay (survival bonus early, switches to reward-only)
python train.py lunarlander --workers 6 --gens 500 --episodes 5 \
  --shaping-weight 1.0 --shaping-decay 0.998 \
  --adaptive-threshold --target-species 8 --inject-gens 40 --inject-n 20
```

| Option | Default | Description |
|---|---|---|
| `--resume` | — | Resume from a checkpoint file |
| `--pop` | 150 | Population size |
| `--gens` | 500 | Max generations |
| `--episodes` | 3 | Eval episodes per genome |
| `--shaping-weight` | 0.0 | Survival bonus weight (try 1.0 for early training) |
| `--shaping-decay` | 1.0 | Per-gen multiplier on shaping weight (e.g. 0.998) |
| `--workers` | 4 | Parallel worker processes |
| `--max-nodes` | 50 | Max node slots |
| `--ckpt-dir` | `results/checkpoints/lunarlander` | Checkpoint directory |

> Requires Box2D: `sudo apt-get install swig libbox2d-dev && pip install box2d-py`

---

## Problem 4 — BipedalWalker-v3

> **Difficulty**: hard · **Time**: hours · **Generations**: ~300–1000

Walk a 2D bipedal robot as far as possible. Unlike all other problems here, BipedalWalker uses **4 continuous torque outputs** — the network must coordinate multi-joint timing. The `output_activation` is automatically set to `tanh` (range [−1, 1]).

| | |
|:---:|:---:|
| <img src="results/networks/bipedal/network_bipedal.png" width="340" height="220"/> | <img src="results/evaluation/bipedal/bipedal_eval.gif" width="340" height="220"/> |
| Network topology | Agent walking |

**Key parameters**

| | |
|---|---|
| Inputs | 24 (hull angle/speed, joint angles/speeds, 10 lidar rays) |
| Outputs | 4 continuous torques via `tanh` |
| Fitness | Mean episode reward |
| Solved at | mean reward ≥ 300 |
| Checkpoint dir | `results/checkpoints/bipedal/` |

```bash
# Default — stops when mean reward ≥ 300
python train.py bipedal --workers 6

# Resume
python train.py bipedal --resume results/checkpoints/bipedal/bipedal_gen_0100.pkl

# Recommended for faster convergence
python train.py bipedal --workers 6 --gens 1000 --episodes 5 \
  --adaptive-threshold --target-species 8 --inject-gens 50 --inject-n 20

# With CMA-ES weight refinement
python train.py bipedal --workers 6 --gens 1000 --cmaes --cmaes-interval 10
```

| Option | Default | Description |
|---|---|---|
| `--resume` | — | Resume from a checkpoint |
| `--pop` | 150 | Population size |
| `--gens` | 1000 | Max generations |
| `--episodes` | 3 | Eval episodes per genome (use ≥ 3; stochastic terrain) |
| `--workers` | 4 | Parallel worker processes |
| `--cmaes` | off | Enable CMA-ES weight refinement on top genomes |
| `--cmaes-interval` | 10 | Apply CMA-ES every N generations |
| `--max-nodes` | 60 | Max node slots (24 inputs + 1 bias + 4 outputs = 29 base) |
| `--ckpt-dir` | `results/checkpoints/bipedal` | Checkpoint directory |

> `output_activation` is automatically `"tanh"` — no flag needed.  
> Requires Box2D: `sudo apt-get install swig libbox2d-dev && pip install box2d-py`

---

## Problem 5 — Pong-RAM

> **Difficulty**: hard · **Time**: hours · **Generations**: ~200–1000

Adversarial Atari Pong using 128-byte RAM observation. The network must discover which RAM bytes encode the ball and paddle positions from scratch. Structurally closest to competitive volleyball: sparse reward, fixed opponent, adversarial dynamics.

| | |
|:---:|:---:|
| <img src="results/networks/pong/network_pong_ram.png" width="340" height="220"/> | <img src="results/evaluation/pong/pong_ram_eval.gif" width="340" height="220"/> |
| Network topology | Agent playing |

**Key parameters**

| | |
|---|---|
| Inputs | 128 (raw Atari RAM bytes) |
| Outputs | 6 (argmax → discrete action) |
| Fitness | Mean episode score ∈ [−21, +21] |
| Solved at | mean score ≥ 20 |
| Checkpoint dir | `results/checkpoints/pong_1/` |

```bash
# Prerequisites
pip install ale-py gymnasium[atari]
AutoROM --accept-license

# Default run (128-byte RAM input)
python train.py pong --workers 6

# 5-feature input (ball/paddle positions — faster convergence)
python train.py pong --features --workers 6

# Resume
python train.py pong --resume results/checkpoints/pong_1/pong_gen_0100.pkl

# Recommended
python train.py pong --workers 6 --gens 1000 --episodes 2 \
  --adaptive-threshold --target-species 8 --inject-gens 50 --inject-n 20 \
  --max-nodes 180
```

| Option | Default | Description |
|---|---|---|
| `--pop` | 150 | Population size |
| `--gens` | 1000 | Max generations |
| `--episodes` | 3 | Episodes per genome (1–2 recommended; episodes are long) |
| `--workers` | 4 | Parallel worker processes |
| `--features` | off | Use 5-feature input instead of 128 raw RAM bytes |
| `--max-nodes` | 150 / 30 | Max node slots (150 for RAM mode, 30 for features mode) |
| `--ckpt-dir` | `results/checkpoints/pong_1` | Checkpoint directory |

> Pong episodes can be up to 10 000 steps. Use `--episodes 1` while exploring, then raise to 3 once the agent starts scoring.

---

## Problem 6 — SlimeVolley-v0

> **Difficulty**: very hard · **Time**: hours to days · **Generations**: 500–1000+

A 2D volleyball game. The agent controls a slime creature and must keep the ball in play against an opponent. The observation is a 12-dimensional state vector; actions are a 3-bit MultiBinary vector (move left, move right, jump).

This is the most complex case in the repo. Because the reward is extremely sparse (only ±1 when a point is scored), six different training strategies are implemented in a curriculum ladder.

| | |
|:---:|:---:|
| <img src="results/networks/volleyball/mirror_gen_1490_0.png" width="340" height="220"/> | <img src="results/evaluation/volleyball/mirror_gen_1490_5_winning.gif" width="340" height="220"/> |
| Evolved network topology | Agent playing |

**Environment**

| | |
|---|---|
| Inputs | 12 (agent pos/vel, opponent pos/vel, ball pos/vel) |
| Outputs | 3 MultiBinary (left, right, jump) |
| Episode length | ≤ 3000 steps; ends when either side loses 5 lives |
| Goal | Beat the built-in 120-parameter AI |

---

### Volleyball Strategy 1 — Classic Curriculum Shaping (`train_volley_survival.py`)

The original approach. A purely shaped reward teaches ball-tracking and survival before any competitive pressure is introduced. All reward component weights are tunable via CLI flags. **Checkpoints are directly compatible with `train_volley.py builtin --resume`** — the network architecture is identical.

$$\text{fitness} = w_p \cdot \text{proximity} + w_s \cdot \text{survival} + w_t \cdot \text{touches} + w_c \cdot \text{score}$$

| | |
|---|---|
| Checkpoint dir | `results/checkpoints/volleyball_survival/` |

```bash
# Default: proximity + survival + touches, no competitive penalty
python train_volley_survival.py --workers 8 --gens 300

# Resume
python train_volley_survival.py --resume results/checkpoints/volleyball_survival/survival_gen_0100.pkl

# Custom weights
python train_volley_survival.py --workers 8 --gens 300 \
  --proximity-weight 1.0 --survival-weight 0.3 --touch-weight 3.0 \
  --competitive-weight 0.0

# Feed into competitive Phase 2 after training
python train_volley.py builtin --resume results/checkpoints/volleyball_survival/survival_final.pkl \
  --workers 8 --shaping-weight 1.0 --shaping-decay 0.998 --ckpt-dir results/checkpoints/volleyball_vs_builtin
```

| Option | Default | Description |
|---|---|---|
| `--proximity-weight` | 1.0 | Reward for being close to ball (0–1 normalised per step) |
| `--survival-weight` | 0.5 | Bonus proportional to fraction of episode survived |
| `--touch-weight` | 2.0 | Bonus per successful ball touch |
| `--competitive-weight` | 0.0 | Weight on raw ±1 competitive score (0 = pure curriculum) |
| `--workers` | 4 | Parallel worker processes |
| `--ckpt-dir` | `results/checkpoints/volleyball_survival` | Checkpoint directory |

---

### Volleyball Strategy 2 — Hall-of-Fame Self-Play (`train_volley.py selfplay`)

Each genome plays against **past champions** stored in a rolling hall-of-fame. Bootstraps against the built-in AI when the hall-of-fame is empty. Promotes diversity and arms-race co-evolution dynamics.

| | |
|---|---|
| Checkpoint dir | `results/checkpoints/volleyball_selfplay/` |

```bash
# Fresh run
python train_volley.py selfplay

# Resume
python train_volley.py selfplay --resume results/checkpoints/volleyball_selfplay/selfplay_gen_0050.pkl --workers 8
```

---

### Volleyball Strategy 3 — vs. Built-in AI (`train_volley.py builtin`)

Evolves directly against the **internal 120-parameter hardcoded AI**. Pure competitive fitness: lives won minus lives lost. Usually seeded from a self-play or survival checkpoint.

| | |
|---|---|
| Checkpoint dir | `results/checkpoints/volleyball_vs_builtin/` |

```bash
# Seeded from self-play (recommended)
python train_volley.py builtin --resume results/checkpoints/volleyball_selfplay/selfplay_final.pkl --workers 8 \
  --shaping-weight 3.0 --shaping-decay 0.995 --ball-proximity 0.3 \
  --ckpt-dir results/checkpoints/volleyball_vs_builtin

# Fresh run
python train_volley.py builtin --pop 150 --gens 1000 --workers 8 \
  --shaping-weight 3.0 --shaping-decay 0.995 --ball-proximity 0.3 \
  --adaptive-threshold --target-species 8 --inject-gens 30 --inject-n 25 \
  --ckpt-dir results/checkpoints/volleyball_vs_builtin

# Resume an interrupted run
python train_volley.py builtin --resume-builtin results/checkpoints/volleyball_vs_builtin/builtin_gen_0150.pkl \
  --workers 8 --gens 500
```

| Option | Default | Description |
|---|---|---|
| `--resume` | — | Seed from any checkpoint (resets gen counter) |
| `--resume-builtin` | — | Resume interrupted builtin run (keeps gen counter) |
| `--pop` | 150 | Population size |
| `--gens` | 500 | Max generations |
| `--episodes` | 3 | Eval episodes per genome |
| `--shaping-weight` | 0.0 | Survival bonus weight (try 3.0 for early training) |
| `--shaping-decay` | 1.0 | Per-gen multiplier (e.g. 0.995 decays to ~0.5 by gen 140) |
| `--ball-proximity` | 0.0 | Ball-proximity reward weight (try 0.1–0.3) |
| `--adaptive-threshold` | off | Auto-adjust threshold toward `--target-species` |
| `--target-species` | 10 | Target species count |
| `--inject-gens` | 0 | Inject diversity after N stagnant gens (0 = off) |
| `--inject-n` | 30 | Heavily-mutated genomes injected per event |
| `--workers` | 4 | Parallel workers |
| `--ckpt-dir` | `results/checkpoints/volleyball_vs_builtin` | Checkpoint directory |

---

### Volleyball Strategy 4 — Mirror Survival (`train_volley_mirror.py`)

Both sides run the **same genome**. Fitness = mean episode length (pure survival). The symmetric setup removes all adversarial pressure and teaches physics and ball-tracking first, with no risk of reward collapse from losing points.

$$\text{fitness} = \frac{\text{steps survived}}{n\_episodes}$$

| | |
|---|---|
| Checkpoint dir | `results/checkpoints/volleyball_mirror/` |
| Global elitism | 33% |

```bash
# Fresh run
python train_volley_mirror.py

# Resume
python train_volley_mirror.py --resume results/checkpoints/volleyball_mirror/mirror_gen_0200.pkl
```

---

### Volleyball Strategy 5 — Echo Proximity (`train_volley_echo.py`)

Multi-objective reward evaluated on **fixed seeds [42, 43, 44]** per generation to eliminate stochastic noise from the fitness signal. A dense per-step "centripetal" proximity term pulls agents toward the ball every timestep, solving the sparse-reward cold-start problem.

$$\text{fitness} = 0.6 \times \text{survival} + 0.2 \times \text{proximity} + 0.2 \times \text{point\_diff}$$

| | |
|---|---|
| Checkpoint dir | `results/checkpoints/volleyball_echo/` |
| Eval seeds | 42, 43, 44 (fixed) |
| Global elitism | 33% |

```bash
# Fresh run
python train_volley_echo.py

# Resume
python train_volley_echo.py --resume results/checkpoints/volleyball_echo/echo_gen_0100.pkl
```

---

### Volleyball Strategy 6 — Hybrid 60/40 Anchor (`train_volley_hybrid.py`)

The most stable competitive training strategy. A static **60% survival + 40% competitive** blend prevents catastrophic forgetting when the agent transitions from ball-tracking to scoring. Survival and point-diff are placed on the same scale; the +5.0 offset prevents negative fitness from discouraging structural exploration.

$$\text{fitness} = 0.6 \times \underbrace{\frac{\text{steps}}{\text{max\_steps}} \times 10}_{\text{survival score}} + 0.4 \times \text{point\_diff} + 5.0$$

| | |
|---|---|
| Checkpoint dir | `results/checkpoints/volleyball_hybrid/` |
| Eval seeds | 42, 43, 44 (fixed) |
| Global elitism | 33% |

```bash
# Fresh run
python train_volley_hybrid.py

# Resume
python train_volley_hybrid.py --resume results/checkpoints/volleyball_hybrid/hybrid_gen_0200.pkl
```

---

### Volleyball Strategy 7 — NES Weight Fine-Tuning (`finetune.py`)

Not a NEAT training run. Takes the **best genome from any checkpoint** (any environment) and refines its weights using **Natural Evolution Strategies (NES)**. The topology is frozen; only weights are optimised via a population-based gradient estimate. The environment is auto-detected from `config.env_type`. Acts as a local search pass after NEAT has found a good topology.

| | |
|---|---|
| Checkpoint dir | `results/checkpoints/finetune_<env_type>/` |

```bash
# Volleyball mirror
python finetune.py --resume results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl \
  --iters 100 --samples 128

# CartPole
python finetune.py --resume results/checkpoints/cartpole/cartpole_gen_0100.pkl --iters 50

# BipedalWalker
python finetune.py --resume results/checkpoints/bipedal/bipedal_gen_0590.pkl --iters 200
```

| Option | Default | Description |
|---|---|---|
| `--resume` | required | Checkpoint containing the genome to fine-tune |
| `--iters` | 100 | Number of NES gradient steps |
| `--samples` | 64 | Perturbation samples per gradient estimate |

---

### Recommended Volleyball Curriculum

```
train_volley_mirror.py        ← Phase 1: Learn physics & ball tracking
       ↓
train_volley_echo.py          ← Phase 1b (optional): Dense proximity reward
       ↓
train_volley_hybrid.py        ← Phase 2: Competitive with 60/40 anchor
       ↓
finetune.py                   ← Phase 3: NES weight refinement on best topology
```

---

## Evaluation

### `draw_evaluation.py` — Universal Evaluator

Auto-detects the environment from the checkpoint's `config.env_type`. Accepts both `Population` checkpoints (`*_gen_NNNN.pkl`) and bare `Genome` checkpoints (`best_*_gen_NNNN.pkl`).

Two operating modes:

| Mode | Flag | Description |
|---|---|---|
| **Fast** | *(default)* | Print per-episode rewards. Volleyball uses multiprocessing; all other envs are sequential. No file output. |
| **GIF** | `--gif PATH` | Record a GIF to PATH (PNG for XOR). If PATH is a directory (trailing `/`), output is named `<stem>_<n>.gif` with auto-incrementing `n` to avoid overwriting. |
| **GIF + Outcomes** | `--gif PATH --outcomes` | (volleyball only) Hunt for Win / Loss / Draw episodes. Directory mode: `<stem>_<n>_winning.gif`, `…_losing.gif`, `…_draw.gif` (same `n`). File mode: `<base>_winning.gif`, etc. |

```bash
# Fast eval — print rewards, no file output
python draw_evaluation.py results/checkpoints/xor/best_xor_solved_gen_0042.pkl
python draw_evaluation.py results/checkpoints/cartpole/cartpole_gen_0100.pkl
python draw_evaluation.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl --episodes 20

# Record GIF / PNG (output path auto-set from env type)
python draw_evaluation.py results/checkpoints/xor/best_xor_solved_gen_0042.pkl --gif results/evaluation/xor/xor_eval.png
# → results/evaluation/xor/xor_eval.png

python draw_evaluation.py results/checkpoints/cartpole/best_cartpole_solved_gen_0060.pkl --gif results/evaluation/cartpole/cartpole_eval.gif
# → results/evaluation/cartpole/cartpole_eval.gif

python draw_evaluation.py results/checkpoints/lunarlander/best_lunarlander_gen_0200.pkl --gif results/evaluation/lunarlander/lunarlander_eval.gif
# → results/evaluation/lunarlander/lunarlander_eval.gif

python draw_evaluation.py results/checkpoints/bipedal/best_bipedal_gen_0300.pkl --gif results/evaluation/bipedal/bipedal_eval.gif
# → results/evaluation/bipedal/bipedal_eval.gif

python draw_evaluation.py results/checkpoints/pong_1/best_pong_gen_0200.pkl --gif results/evaluation/pong/pong_ram_eval.gif
# → results/evaluation/pong/pong_ram_eval.gif

python draw_evaluation.py results/checkpoints/volleyball_vs_builtin/best_builtin_gen_0150.pkl --gif results/evaluation/volleyball/volleyball_eval.gif
# → results/evaluation/volleyball/volleyball_eval.gif

# Directory mode — filename derived from checkpoint stem, never overwrites
python draw_evaluation.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl \
  --gif results/evaluation/volleyball/
# → results/evaluation/volleyball/mirror_gen_1490_0.gif (increments on repeat)

# Record main GIF and hunt for Win / Loss / Draw outcomes (volleyball only)
python draw_evaluation.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl \
  --gif results/evaluation/volleyball/agent.gif --outcomes
# → agent.gif + agent_winning.gif, agent_losing.gif, agent_draw.gif

# Outcomes + directory mode
python draw_evaluation.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl \
  --gif results/evaluation/volleyball/ --outcomes
# → mirror_gen_1490_0.gif + mirror_gen_1490_0_winning.gif, …_losing.gif, …_draw.gif

# Override env type and output path
python draw_evaluation.py results/checkpoints/cartpole/cartpole_gen_0100.pkl \
  --env cartpole --gif results/evaluation/cartpole/my_run.gif --episodes 5
```

| Option | Default | Description |
|---|---|---|
| `--gif PATH` | — | Record to PATH; omit for fast eval |
| `--outcomes` | off | Hunt for Win/Loss/Draw GIFs (volleyball only, requires `--gif`) |
| `--scale N` | 4 (volleyball), 1 (others) | Integer upscale factor — volleyball's native canvas is 84×168 px; default 4 → 336×672 |
| `--env` | auto | Override env detection (`xor`, `cartpole`, `lunarlander`, `bipedal`, `volleyball_survival`, `pong_ram`, `pong_features`, `volleyball`) |
| `--episodes` | 3 | Number of episodes |
| `--max-search-trials` | 50 | Max trials when hunting outcome GIFs |

---

## Visualization Files

### `draw_network.py` — Genome Topology Diagram

Draws the evolved neural network as a directed graph. Node colours encode activation function; edge thickness encodes `|weight|`; dashed edges are disabled connections. Input nodes are labelled with environment-specific semantic names.

| Colour | Activation |
|---|---|
| Dark grey | identity |
| Blue | tanh |
| Green | relu |
| Red | sigmoid |
| Purple | sin |
| Orange | abs |
| Teal | gaussian |
| Dark orange | square |

```bash
# Default behavior: auto-names based on checkpoint stem, ensures no overwrites
python draw_network.py results/checkpoints/xor/best_xor_solved_gen_0042.pkl
# → results/networks/xor/best_xor_solved_gen_0042_0.png

# Graphviz engine (much cleaner hierarchical layout)
# Requires 'pip install graphviz' and 'sudo apt install graphviz'
python draw_network.py results/checkpoints/cartpole/best_cartpole_gen_0080.pkl --engine graphviz

python draw_network.py results/checkpoints/cartpole/best_cartpole_gen_0080.pkl
# → results/networks/cartpole/best_cartpole_gen_0080_0.png

# Custom title or explicit output path
python draw_network.py results/checkpoints/cartpole/cartpole_gen_0100.pkl \
  --title "CartPole Gen 100" --save results/networks/cartpole/my_rendering.png
```

---

### `draw_stats.py` — Training Curves

Produces a 2×2 grid from any `Population` checkpoint:

| Panel | Content |
|---|---|
| Top-left | Best & mean fitness per generation |
| Top-right | Number of species per generation |
| Bottom-left | Mean hidden nodes (topology complexity growth) |
| Bottom-right | Mean enabled connections |

```bash
python draw_stats.py results/checkpoints/cartpole/cartpole_final.pkl
python draw_stats.py results/checkpoints/volleyball_mirror/mirror_gen_1490.pkl --save results/stats/volleyball/mirror_stats.png
```

---

## Configuration

All hyperparameters live in `neat/config.py` (`NEATConfig` dataclass).

```python
from neat.config import NEATConfig

config = NEATConfig(
    # Environment
    n_inputs=4,
    n_outputs=1,
    env_type="cartpole",              # "xor"|"cartpole"|"lunarlander"|"bipedal"|"volleyball"|"pong_ram"
    output_activation="sigmoid",      # "sigmoid" | "tanh" (use tanh for BipedalWalker)

    # Population
    population_size=150,
    max_nodes=30,                     # weight matrix size; must exceed max expected nodes
    global_elitism_fraction=0.33,     # top 33% preserved unchanged each generation

    # Speciation
    compatibility_threshold=3.0,
    adaptive_threshold=True,
    target_species=8,

    # Selection
    selection_strategy="tournament",  # "tournament"|"fitness_proportionate"|"rank"|"truncation"
    elitism=2,

    # Mutation
    prob_add_node=0.03,
    prob_add_connection=0.05,
    weight_new_connection_sigma=0.1,  # near-zero init keeps new connections silent

    # Evaluation
    eval_episodes=3,
    eval_seeds=[42, 43, 44],          # fixed seeds for reproducible fitness
    max_episode_steps=3000,

    # Parallelism
    n_workers=6,
)
```

---

## Recommended Full Workflow

1. **XOR** — validate speciation, topology growth, and crossover in seconds.
2. **CartPole** — tune hyperparameters (adaptive threshold, injection, shaping decay) in minutes.
3. **BipedalWalker** — validate continuous `tanh` outputs and multi-joint coordination.
4. **LunarLander** *(optional)* — validate discrete multi-output argmax under stochastic physics.
5. **Pong-RAM** *(optional)* — adversarial sparse-reward task; closest non-volleyball analogue.
6. **Volleyball Mirror** — learn physics and ball-tracking with zero adversarial pressure.
7. **Volleyball Hybrid / Echo** — introduce competitive scoring via 60/40 anchor.
8. **NES Fine-tuning** — local weight search on the best evolved topology.

---

## References

1. Stanley & Miikkulainen (2002) — [Evolving Neural Networks through Augmenting Topologies](https://nn.cs.utexas.edu/?stanley:ec02)
2. [Backprop-NEAT](https://blog.otoro.net/2016/05/07/backprop-neat/)
3. [Weight Agnostic Neural Networks (WANN)](https://weightagnostic.github.io/)
4. [slimevolleygym](https://github.com/hardmaru/slimevolleygym) — volleyball environment
5. Wierstra et al. (2014) — [Natural Evolution Strategies](https://jmlr.org/papers/v15/wierstra14a.html)
