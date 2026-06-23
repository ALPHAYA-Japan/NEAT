"""
Draw a NEAT genome as a directed graph.

Node colours encode activation function.
Edge thickness encodes |weight|.
Dashed edges are disabled connections.

Usage
-----
    python draw_network.py results/checkpoints/best_builtin_gen_0100.pkl
    # → saves to results/networks/volleyball/best_builtin_gen_0100_0.png

    # Use Graphviz engine (much cleaner hierarchical layout)
    python draw_network.py results/checkpoints/best_builtin_gen_0100.pkl --engine graphviz

    python draw_network.py results/checkpoints/best_builtin_gen_0100.pkl --save my_network.png
    # → saves to explicit file

    python draw_network.py results/checkpoints/selfplay_final.pkl --save results/networks/volleyball/
    # → saves to results/networks/volleyball/selfplay_final_0.png
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from typing import Optional

# Add parent directory to sys.path for imports (tools/ is a subdirectory)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")   # headless-safe default; overridden below if interactive
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from neat.genome import Genome

# ---------------------------------------------------------------------------
# Colour palette — one colour per activation function
# ---------------------------------------------------------------------------

ACT_COLORS = {
    "identity": "#95a5a6",
    "tanh":     "#3498db",
    "relu":     "#2ecc71",
    "sigmoid":  "#e74c3c",
    "sin":      "#9b59b6",
    "abs":      "#f39c12",
    "gaussian": "#1abc9c",
    "square":   "#e67e22",
}

NODE_COLORS = {
    "input":  "#2c3e50",
    "bias":   "#7f8c8d",
    "output": "#c0392b",
}


# ---------------------------------------------------------------------------
# Environment-specific input node labels
# ---------------------------------------------------------------------------

_ENV_INPUT_LABELS = {
    "xor": ["A", "B"],
    "cartpole": ["pos", "vel", "angle", "ang_vel"],
    "lunarlander": ["x", "y", "vx", "vy", "θ", "ω", "leg_L", "leg_R"],
    "bipedal": [
        "hull_angle", "hull_ω", "vx", "vy",
        "hip1_angle", "hip1_speed", "knee1_angle", "knee1_speed", "leg1_contact",
        "hip2_angle", "hip2_speed", "knee2_angle", "knee2_speed", "leg2_contact",
        "lidar_0", "lidar_1", "lidar_2", "lidar_3", "lidar_4",
        "lidar_5", "lidar_6", "lidar_7", "lidar_8", "lidar_9",
    ],
    "pong_ram": [f"ram_{i}" for i in range(128)],
    "volleyball_survival": [
        "ax", "ay", "avx", "avy",
        "bx", "by", "bvx", "bvy",
        "ox", "oy", "ovx", "ovy",
    ],
    "volleyball": [
        "ax", "ay", "avx", "avy",
        "bx", "by", "bvx", "bvy",
        "ox", "oy", "ovx", "ovy",
    ],
}


def _input_label(nid: int, genome: Genome) -> str:
    """Return a descriptive label for an input node based on env_type."""
    env_type = getattr(genome.config, "env_type", "volleyball")
    labels = _ENV_INPUT_LABELS.get(env_type, [])
    if nid < len(labels):
        return labels[nid]
    return str(nid)


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def _layer_positions(genome: Genome) -> dict:
    """
    Assign (x, y) positions:
      x = 0  for inputs/bias
      x = 2  for outputs
      x = 1  for hidden nodes
    y is spread uniformly within each column.
    """
    inputs  = sorted(nid for nid, n in genome.nodes.items() if n.node_type in ("input", "bias"))
    outputs = sorted(nid for nid, n in genome.nodes.items() if n.node_type == "output")
    hidden  = sorted(nid for nid, n in genome.nodes.items() if n.node_type == "hidden")

    pos = {}
    for i, nid in enumerate(inputs):
        pos[nid] = (0.0, i - len(inputs) / 2.0)
    for i, nid in enumerate(outputs):
        pos[nid] = (2.0, i - len(outputs) / 2.0)
    for i, nid in enumerate(hidden):
        pos[nid] = (1.0, i - len(hidden) / 2.0)
    return pos


# ---------------------------------------------------------------------------
# Main draw function
# ---------------------------------------------------------------------------

def draw_genome_graphviz(
    genome: Genome,
    title: str = "NEAT Network",
    save_path: Optional[str] = None,
) -> None:
    """
    Draw the genome using Graphviz 'dot' engine for a beautiful hierarchical layout.
    """
    try:
        import graphviz  # type: ignore
    except ImportError:
        print("\ngraphviz Python package not installed. Run: pip install graphviz")
        return

    # Check for 'dot' binary
    import subprocess
    try:
        subprocess.run(["dot", "-V"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        print("\nGraphviz 'dot' binary not found. Please install it on your system:")
        print("  Linux: sudo apt install graphviz")
        print("  macOS: brew install graphviz")
        print("Falling back to NetworkX...")
        return draw_genome(genome, title, save_path, show=False)

    dot = graphviz.Digraph(comment=title, format="png")
    dot.attr(rankdir="LR", splines="true", overlap="false", nodesep="0.4", ranksep="1.2")
    dot.attr(label=f"{title}\nNodes: {len(genome.nodes)} Hidden: {genome.n_hidden_nodes()} Connections: {genome.n_enabled_connections()} Fitness: {genome.fitness:+.3f}")
    dot.attr(labelloc="t", fontsize="12")

    # Define colors
    # Inputs: Dark Blue-Grey
    # Outputs: Deep Red
    # Hidden: Based on activation

    for nid, node in genome.nodes.items():
        if node.node_type == "input":
            label = _input_label(nid, genome)
            dot.node(str(nid), label, shape="box", style="filled", fillcolor=NODE_COLORS["input"], fontcolor="white")
        elif node.node_type == "bias":
            dot.node(str(nid), "bias", shape="box", style="filled", fillcolor=NODE_COLORS["bias"], fontcolor="white")
        elif node.node_type == "output":
            label = f"OUT {nid}"
            dot.node(str(nid), label, shape="octagon", style="filled", fillcolor=NODE_COLORS["output"], fontcolor="white")
        else:
            color = ACT_COLORS.get(node.activation, "#bdc3c7")
            # For hidden nodes, use circles and show activation type
            label = f"{nid}\n({node.activation[:3]})"
            dot.node(str(nid), label, shape="circle", style="filled", fillcolor=color)

    for conn in genome.connections.values():
        color = "#27ae60" if conn.weight >= 0 else "#c0392b"
        style = "solid" if conn.enabled else "dashed"
        width = str(min(5.0, 0.5 + abs(conn.weight) * 2.0))
        alpha = "ff" if conn.enabled else "44"
        
        dot.edge(
            str(conn.in_node), 
            str(conn.out_node), 
            color=f"{color}{alpha}", 
            style=style, 
            penwidth=width
        )

    if save_path:
        # graphviz.render adds the format extension, so we remove it from base
        path_base = os.path.splitext(save_path)[0]
        try:
            dot.render(path_base, cleanup=True)
            print(f"Network saved (Graphviz) → {save_path}")
        except Exception as e:
            print(f"Graphviz render failed: {e}")
    else:
        # Just print that we would have saved
        print("Graphviz rendering requires a save path.")


def draw_genome(
    genome: Genome,
    title: str = "NEAT Network",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    Draw the genome topology using matplotlib + networkx.

    Parameters
    ----------
    genome    : the genome to visualise
    title     : figure title
    save_path : if provided, save the figure to this path (PNG/SVG/PDF)
    show      : whether to call plt.show()
    """
    try:
        import networkx as nx  # type: ignore
    except ImportError:
        print("networkx not installed.  Run: pip install networkx")
        return

    G = nx.DiGraph()

    for nid in genome.nodes:
        G.add_node(nid)

    edge_weight  = {}
    edge_enabled = {}
    for conn in genome.connections.values():
        G.add_edge(conn.in_node, conn.out_node)
        edge_weight[(conn.in_node, conn.out_node)]  = conn.weight
        edge_enabled[(conn.in_node, conn.out_node)] = conn.enabled

    pos = _layer_positions(genome)

    fig, ax = plt.subplots(figsize=(14, 8))

    # --- Draw nodes ---
    for nid, node in genome.nodes.items():
        if node.node_type in NODE_COLORS:
            color = NODE_COLORS[node.node_type]
            shape = "s" if node.node_type in ("input", "bias") else "D"
            size  = 250
        else:
            color = ACT_COLORS.get(node.activation, "#bdc3c7")
            shape = "o"
            size  = 350

        nx.draw_networkx_nodes(
            G, pos,
            nodelist=[nid],
            node_color=color,
            node_shape=shape,
            node_size=size,
            ax=ax,
        )

    # --- Draw edges ---
    enabled  = [(u, v) for u, v in G.edges() if edge_enabled.get((u, v), True)]
    disabled = [(u, v) for u, v in G.edges() if not edge_enabled.get((u, v), True)]

    widths = [min(4.0, 0.5 + abs(edge_weight.get(e, 1.0))) for e in enabled]
    colors = [
        "#27ae60" if edge_weight.get(e, 0) >= 0 else "#c0392b"
        for e in enabled
    ]

    nx.draw_networkx_edges(
        G, pos, edgelist=enabled,
        width=widths, edge_color=colors,
        alpha=0.75, ax=ax, arrows=True,
        arrowsize=12, connectionstyle="arc3,rad=0.1",
    )
    nx.draw_networkx_edges(
        G, pos, edgelist=disabled,
        width=0.5, edge_color="#bdc3c7",
        alpha=0.3, ax=ax, arrows=True,
        style="dashed", arrowsize=8,
    )

    # --- Node labels ---
    labels = {}
    for nid, node in genome.nodes.items():
        if node.node_type == "hidden":
            labels[nid] = f"{nid}\n{node.activation[:3]}"
        elif node.node_type == "bias":
            labels[nid] = "bias"
        elif node.node_type == "input":
            labels[nid] = _input_label(nid, genome)
        else:
            labels[nid] = str(nid)

    nx.draw_networkx_labels(G, pos, labels, font_size=6, font_color="white", ax=ax)

    # --- Legend ---
    legend_elements = [
        mpatches.Patch(color=NODE_COLORS["input"],  label="Input"),
        mpatches.Patch(color=NODE_COLORS["bias"],   label="Bias"),
        mpatches.Patch(color=NODE_COLORS["output"], label="Output"),
    ]
    for act, col in ACT_COLORS.items():
        if any(n.activation == act for n in genome.nodes.values() if n.node_type == "hidden"):
            legend_elements.append(mpatches.Patch(color=col, label=f"Hidden ({act})"))

    ax.legend(handles=legend_elements, loc="upper left", fontsize=7, framealpha=0.8)

    # --- Title with stats ---
    stats_str = (
        f"Nodes: {len(genome.nodes)}  |  "
        f"Hidden: {genome.n_hidden_nodes()}  |  "
        f"Connections (on): {genome.n_enabled_connections()}  |  "
        f"Fitness: {genome.fitness:+.3f}"
    )
    ax.set_title(f"{title}\n{stats_str}", fontsize=10)
    ax.axis("off")

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Network saved → {save_path}")

    if show:
        try:
            matplotlib.use("TkAgg")
        except Exception:
            pass
        plt.show()

    plt.close()


def _resolve_save_path(checkpoint_path: str, save_arg: str) -> str:
    """
    Resolve the output path for --save.

    If save_arg is a directory (ends in / or exists), the filename is derived
    from the checkpoint stem with an auto-incrementing integer suffix.
    """
    is_dir = save_arg.endswith("/") or save_arg.endswith(os.sep) or os.path.isdir(save_arg)

    if not is_dir:
        return save_arg

    dir_path = save_arg.rstrip("/").rstrip(os.sep) or "."
    stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    ext = ".png"

    n = 0
    while True:
        path = os.path.join(dir_path, f"{stem}_{n}{ext}")
        if not os.path.exists(path):
            return path
        n += 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_genome(path: str) -> Genome:
    """Load a Genome or Population checkpoint and return the best genome."""
    with open(path, "rb") as f:
        obj = pickle.load(f)

    from neat.population import Population
    if isinstance(obj, Population):
        genome = obj.get_best_genome()
        if genome is None:
            raise ValueError("Population checkpoint contains no genomes.")
        print(f"Loaded Population checkpoint (gen {obj.generation}) — using best genome.")
        return genome
    elif isinstance(obj, Genome):
        return obj
    else:
        raise ValueError(f"Unknown checkpoint type: {type(obj)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualise a NEAT genome")
    parser.add_argument("genome", type=str, help="Path to genome or population .pkl file")
    parser.add_argument("--save", type=str, default=None, help="Save path (PNG/SVG/PDF)")
    parser.add_argument("--title", type=str, default=None, help="Figure title (auto-generated if omitted)")
    parser.add_argument(
        "--engine", 
        type=str, 
        choices=["matplotlib", "graphviz"], 
        default="matplotlib",
        help="Drawing engine (graphviz produces much cleaner hierarchical layouts)"
    )
    args = parser.parse_args()

    genome = _load_genome(args.genome)

    env_type = getattr(genome.config, "env_type", "volleyball")
    title = args.title or f"NEAT Network — {env_type.upper()}"

    # Resolve save path: defaults to results/networks/<env>/ and auto-names
    save = args.save
    if save is None:
        save = f"results/networks/{env_type}/"

    save = _resolve_save_path(args.genome, save)

    if args.engine == "graphviz":
        draw_genome_graphviz(genome, title, save)
    else:
        draw_genome(
            genome,
            title=title,
            save_path=save,
            show=False,
        )
