# NEAT

From-scratch NEAT implementation evolving neural network topology and weights simultaneously. Includes 6 benchmark problems (XOR, CartPole, LunarLander, BipedalWalker, Pong-RAM, Volleyball) with multiple training strategies.

## Key Features

- **Topology Evolution**: Add nodes, add connections, change activation functions
- **Speciation**: Protects structural innovation; genomes compete within species
- **Global Elitism (33%)**: Top 33% preserved unchanged each generation
- **CMA-ES Weight Optimization**: For fast convergence on continuous control tasks
- **Fixed Eval Seeds [42,43,44]**: Reproducible fitness signals
- **Curriculum Training**: 7 strategies for volleyball (shaping, self-play, mirror, echo, 60/40 hybrid, finetune)

## Quick Start

```bash
pip install -r requirements.txt

# Train on XOR (seconds)
python train.py xor

# Train on CartPole (minutes)
python train.py cartpole --workers 6

# Evaluate checkpoint
python tools/draw_evaluation.py results/checkpoints/*/best_*.pkl --gif results/evaluation/*.gif

# Visualize network
python tools/draw_network.py results/checkpoints/*/best_*.pkl --engine graphviz

# Plot training curves
python tools/draw_stats.py results/checkpoints/*/best_*.pkl
```

---

## Problems

| Problem | Inputs | Outputs | Time | Difficulty | Checkpoint |
|---------|--------|---------|------|------------|-----------|
| **XOR** | 2 | 1 | seconds | trivial | `results/checkpoints/xor/` |
| **CartPole-v1** | 4 | 1 | minutes | easy | `results/checkpoints/cartpole/` |
| **LunarLander-v2** | 8 | 4 | tens of min | medium | `results/checkpoints/lunarlander/` |
| **BipedalWalker-v3** | 24 | 4 (tanh) | hours | hard | `results/checkpoints/bipedal/` |
| **SlimeVolley-v0** | 12 | 3 (MultiBinary) | hours–days | very hard | `results/checkpoints/volleyball_*` |
| **Pong-RAM** | 128 | 6 | hours | very hard | `results/checkpoints/pong_1/` |

### Problem 1 — XOR

```bash
python train.py xor
python train.py xor --pop 150 --gens 300 --threshold 3.0
```

Simplest NEAT benchmark. Solved in ~10–50 generations.

| | |
|:---:|:---:|
| <img src="results/networks/xor/network_xor.png" width="340" height="220"/> | <img src="results/evaluation/xor/xor_eval.png" width="340" height="220"/> |
| Network topology | Truth table evaluation |

---

### Problem 2 — CartPole-v1

```bash
python train.py cartpole
python train.py cartpole --workers 6 --resume results/checkpoints/cartpole/cartpole_gen_0050.pkl
```

Balance a pole. Good for tuning `--adaptive-threshold`, `--inject-gens`, `--shaping-decay`.

| | |
|:---:|:---:|
| <img src="results/networks/cartpole/network_cartpole.png" width="340" height="220"/> | <img src="results/evaluation/cartpole/cartpole_eval.gif" width="340" height="220"/> |
| Network topology | Agent balancing |

---

### Problem 3 — LunarLander-v2

```bash
python train.py lunarlander
python train.py lunarlander --workers 6 --gens 500 \
  --shaping-weight 1.0 --shaping-decay 0.998
```

Land a rocket. Requires Box2D: `sudo apt-get install swig libbox2d-dev && pip install box2d-py`

| | |
|:---:|:---:|
| <img src="results/networks/lunarlander/network_lunarlander.png" width="340" height="220"/> | <img src="results/evaluation/lunarlander/lunarlander_eval.gif" width="340" height="220"/> |
| Network topology | Agent landing |

---

### Problem 4 — BipedalWalker-v3

```bash
python train.py bipedal
python train.py bipedal --workers 6 --gens 1000 --cmaes --cmaes-interval 10
```

Walk a biped. Uses continuous `tanh` outputs. Requires Box2D.

| | |
|:---:|:---:|
| <img src="results/networks/bipedal/network_bipedal.png" width="340" height="220"/> | <img src="results/evaluation/bipedal/bipedal_eval.gif" width="340" height="220"/> |
| Network topology | Agent walking |
---

### Problem 5 — Pong-RAM

A very hard task. 

```bash
pip install ale-py gymnasium[atari]
AutoROM --accept-license

python train.py pong --workers 6
python train.py pong --features --workers 6  # 5-feature input (faster)
python tools/draw_evaluation.py results/checkpoints/pong_1/best_pong_gen_*.pkl --gif results/evaluation/pong.gif
```

Learn 128-byte Atari RAM from scratch. Adversarial, sparse reward. Closest to volleyball dynamics.

| | |
|:---:|:---:|
| <img src="results/networks/pong/network_pong_ram.png" width="340" height="220"/> | <img src="results/evaluation/pong/pong_ram_gen_2510_0.gif" width="340" height="220"/> |
| Network topology | Agent playing |
---

### Problem 6 — SlimeVolley-v0

A very hard task. 12D observations (agent/opponent/ball state), 3-bit MultiBinary actions. Sparse ±1 reward.

#### Recommended Curriculum

```bash
python train_volley_mirror.py --workers 8
```

| | |
|:---:|:---:|
| <img src="results/networks/volleyball/mirror_gen_1490_0.png" width="340" height="220"/> | <img src="results/evaluation/volleyball/mirror_gen_1490_5_winning.gif" width="340" height="220"/> |
| Evolved network topology | Agent playing |


---

## Evaluation & Visualization

| Tool | Purpose | Usage |
|------|---------|-------|
| **draw_evaluation.py** | Test checkpoint, record GIF | `python tools/draw_evaluation.py results/checkpoints/*/best_*.pkl --gif results/evaluation/*.gif --outcomes` |
| **draw_network.py** | Visualize topology | `python tools/draw_network.py results/checkpoints/*/best_*.pkl --engine graphviz --save results/networks/*.png` |
| **draw_stats.py** | Plot fitness, species, complexity curves | `python tools/draw_stats.py results/checkpoints/*/*.pkl --save results/stats/*.png` |

### `draw_evaluation.py` Options

| Option | Description |
|--------|-------------|
| `--gif PATH` | Output path (auto-names if PATH is directory) |
| `--outcomes` | Hunt for Win/Loss/Draw GIFs (volleyball only) |
| `--scale N` | Upscale factor (4 for volleyball, 1 for others) |
| `--episodes N` | Number of evaluation episodes |

### `draw_network.py` Options

| Option | Description |
|--------|-------------|
| `--engine {matplotlib,graphviz}` | Rendering engine (graphviz recommended) |
| `--save PATH` | Output path |
| `--title STR` | Custom title |

---

## Common Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--pop` | 150 | Population size |
| `--gens` | env-dependent | Max generations |
| `--workers` | 4 | Parallel processes |
| `--episodes` | 3 | Eval episodes per genome |
| `--elitism` | 2 | Elites per species (no mutation) |
| `--threshold` | 3.0 | Speciation compatibility threshold |
| `--adaptive-threshold` | off | Auto-adjust threshold |
| `--target-species` | 8 | Target species count |
| `--selection` | tournament | `tournament` \| `fitness_proportionate` \| `rank` \| `truncation` |
| `--prob-add-node` | 0.03 | Add-node mutation probability |
| `--prob-add-connection` | 0.05 | Add-connection mutation probability |
| `--max-nodes` | env-dependent | Max node slots in weight matrix |
| `--resume` | — | Resume from checkpoint |
| `--ckpt-dir` | auto | Checkpoint directory |
| `--results` | results | Results base directory |
| `--shaping-weight` | 0.0 | Survival bonus weight (for volleyball) |
| `--shaping-decay` | 1.0 | Decay per generation |
| `--inject-gens` | 0 | Inject diversity after N stagnant gens |
| `--inject-n` | 20 | Genomes to inject |
| `--cmaes` | off | Enable CMA-ES weight refinement |
| `--cmaes-sigma` | 0.3 | CMA-ES sigma |
| `--cmaes-interval` | 10 | CMA-ES every N generations |

See `neat/config.py` for all hyperparameters.
