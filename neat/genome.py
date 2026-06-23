from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional

import numpy as np

from .config import NEATConfig
from .genes import ConnectionGene, NodeGene
from .innovation import InnovationTracker


class Genome:
    """
    A single individual in the NEAT population.

    Node ID scheme (fixed for SlimeVolley with bias=True):
      0..11  → input nodes      (activation: identity)
      12     → bias node        (activation: identity, value always 1.0)
      13..15 → output nodes     (activation: sigmoid)
      16+    → hidden nodes     (activation: evolved)

    The node ID equals the matrix index in to_network_params(), because
    IDs are assigned sequentially and never deleted.
    """

    def __init__(self, genome_id: int, config: NEATConfig) -> None:
        self.genome_id = genome_id
        self.config = config

        self.nodes: Dict[int, NodeGene] = {}
        self.connections: Dict[int, ConnectionGene] = {}  # innovation -> gene

        self.fitness: float = 0.0
        self.adjusted_fitness: float = 0.0
        self.novelty_score: float = 0.0  # Set by novelty.update_novelty_scores()

    # ------------------------------------------------------------------ #
    # Factory                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def create_minimal(
        cls, genome_id: int, config: NEATConfig, tracker: InnovationTracker
    ) -> "Genome":
        """
        Minimal genome: inputs (+ optional bias) fully connected to outputs.
        No hidden nodes.
        """
        g = cls(genome_id, config)

        # Input nodes
        for i in range(config.n_inputs):
            g.nodes[i] = NodeGene(i, "input", "identity")

        # Bias node
        if config.use_bias:
            g.nodes[config.n_inputs] = NodeGene(config.n_inputs, "bias", "identity")

        # Output nodes
        for i in range(config.n_outputs):
            out_id = config.output_offset + i
            g.nodes[out_id] = NodeGene(out_id, "output", config.output_activation)

        # Fully connected: every source (input + bias) → every output
        sources = list(range(config.n_inputs))
        if config.use_bias:
            sources.append(config.n_inputs)

        for src in sources:
            for out_id in range(config.output_offset, config.output_offset + config.n_outputs):
                innov = tracker.get_connection_innovation(src, out_id)
                w = np.random.normal(0.0, config.weight_init_sigma)
                g.connections[innov] = ConnectionGene(src, out_id, w, True, innov)

        return g

    # ------------------------------------------------------------------ #
    # Graph utilities                                                      #
    # ------------------------------------------------------------------ #

    def _get_topo_order(self) -> Optional[List[int]]:
        """
        Kahn's algorithm (BFS) for topological sort over enabled connections.
        Returns None if a cycle is detected (invalid feed-forward genome).
        """
        in_degree: Dict[int, int] = {nid: 0 for nid in self.nodes}
        adj: Dict[int, List[int]] = {nid: [] for nid in self.nodes}

        for conn in self.connections.values():
            if conn.enabled:
                adj[conn.in_node].append(conn.out_node)
                in_degree[conn.out_node] += 1

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        order: List[int] = []

        while queue:
            node = queue.pop(0)
            order.append(node)
            for neighbour in adj[node]:
                in_degree[neighbour] -= 1
                if in_degree[neighbour] == 0:
                    queue.append(neighbour)

        if len(order) != len(self.nodes):
            return None  # Cycle detected
        return order

    def _would_create_cycle(self, in_node: int, out_node: int) -> bool:
        """
        DFS from out_node: if we can reach in_node, adding this edge would
        create a cycle (violating the feed-forward constraint).
        """
        visited = set()
        stack = [out_node]
        while stack:
            node = stack.pop()
            if node == in_node:
                return True
            if node in visited:
                continue
            visited.add(node)
            for conn in self.connections.values():
                if conn.enabled and conn.in_node == node:
                    stack.append(conn.out_node)
        return False

    # ------------------------------------------------------------------ #
    # Mutations                                                            #
    # ------------------------------------------------------------------ #

    def mutate_weights(self) -> None:
        """Perturb or reset connection weights."""
        for conn in self.connections.values():
            if np.random.random() < self.config.prob_weight_perturb:
                if np.random.random() < self.config.prob_weight_reset:
                    conn.weight = np.random.normal(0.0, self.config.weight_init_sigma)
                else:
                    conn.weight += np.random.normal(0.0, self.config.weight_perturb_sigma)

    def mutate_add_connection(self, tracker: InnovationTracker) -> bool:
        """
        Add a new enabled connection between two previously unconnected nodes.
        If a disabled connection exists for that pair, re-enable it instead.
        Rejects pairs that would create a cycle (enforces feed-forward).

        hidden_conn_bias: probability to restrict the source pool to hidden
        nodes, encouraging hidden→hidden or hidden→output wiring (depth) over
        input→hidden wiring (width).
        """
        cfg = self.config
        max_nodes = cfg.max_nodes
        non_output = [
            nid for nid, n in self.nodes.items()
            if n.node_type != "output" and nid < max_nodes
        ]
        non_input_bias = [
            nid for nid, n in self.nodes.items()
            if n.node_type not in ("input", "bias") and nid < max_nodes
        ]

        # Hidden-connection bias: prefer hidden nodes as source to wire deeper.
        hidden_only_src = [
            nid for nid, n in self.nodes.items()
            if n.node_type == "hidden" and nid < max_nodes
        ]

        if not non_output or not non_input_bias:
            return False

        rng = np.random.default_rng()
        for _ in range(20):  # bounded retries
            # Choose source pool: hidden-only or full non_output
            if (hidden_only_src
                    and cfg.hidden_conn_bias > 0.0
                    and np.random.random() < cfg.hidden_conn_bias):
                src_pool = hidden_only_src
            else:
                src_pool = non_output

            in_node = int(rng.choice(src_pool))
            out_node = int(rng.choice(non_input_bias))

            if in_node == out_node:
                continue

            # Check for an existing gene (enabled or disabled)
            existing = next(
                (c for c in self.connections.values()
                 if c.in_node == in_node and c.out_node == out_node),
                None
            )
            if existing is not None:
                if not existing.enabled:
                    existing.enabled = True   # re-enable disabled connection
                    return True
                continue  # already enabled, try another pair

            # Enforce feed-forward
            if self._would_create_cycle(in_node, out_node):
                continue

            innov = tracker.get_connection_innovation(in_node, out_node)
            w = np.random.normal(0.0, cfg.weight_new_connection_sigma)
            self.connections[innov] = ConnectionGene(in_node, out_node, w, True, innov)
            return True

        return False  # failed to find a valid pair

    def mutate_add_node(self, tracker: InnovationTracker) -> bool:
        """
        Split an existing enabled connection by inserting a new hidden node.

        Concretely:
          - Disable the original connection  A -> B  (weight w)
          - Create hidden node H
          - Add  A -> H  (weight 1.0)
          - Add  H -> B  (weight w)   ← preserves the original function initially

        depth_split_bias: probability to prefer connections whose source is
        already a hidden node, growing the network deeper rather than wider.
        """
        # Respect fixed matrix capacity: hidden nodes are n_base_nodes..max_nodes-1.
        max_hidden = max(0, self.config.max_nodes - self.config.n_base_nodes)
        if self.n_hidden_nodes() >= max_hidden:
            return False

        enabled = [c for c in self.connections.values() if c.enabled]
        if not enabled:
            return False

        # Depth-split bias: prefer connections whose source is a hidden node.
        # This forces new nodes to be inserted deeper in the network rather
        # than always splitting shallow input→output connections.
        bias = self.config.depth_split_bias
        if bias > 0.0 and np.random.random() < bias:
            hidden_src = [
                c for c in enabled
                if c.in_node in self.nodes
                and self.nodes[c.in_node].node_type == "hidden"
            ]
            if hidden_src:
                enabled = hidden_src  # restrict pool to deep connections

        conn = enabled[np.random.randint(len(enabled))]

        new_node_id = tracker.get_or_create_split_node(conn.innovation)

        if new_node_id >= self.config.max_nodes:
            return False

        if new_node_id not in self.nodes:
            act = np.random.choice(self.config.allowed_activations)
            self.nodes[new_node_id] = NodeGene(new_node_id, "hidden", act)

        conn.enabled = False

        # A -> H with weight 1.0 preserves the split edge's function initially.
        innov1 = tracker.get_connection_innovation(conn.in_node, new_node_id)
        self.connections[innov1] = ConnectionGene(
            conn.in_node, new_node_id, 1.0, True, innov1
        )

        # H -> B
        innov2 = tracker.get_connection_innovation(new_node_id, conn.out_node)
        self.connections[innov2] = ConnectionGene(
            new_node_id, conn.out_node, conn.weight, True, innov2
        )

        return True

    def mutate_change_activation(self) -> bool:
        """Randomly reassign the activation function of a hidden node."""
        hidden = [n for n in self.nodes.values() if n.node_type == "hidden"]
        if not hidden:
            return False
        node = hidden[np.random.randint(len(hidden))]
        node.activation = np.random.choice(self.config.allowed_activations)
        return True

    def mutate_toggle_connection(self) -> bool:
        """Toggle enable/disable on a random connection gene."""
        if not self.connections:
            return False
        conn = list(self.connections.values())[
            np.random.randint(len(self.connections))
        ]
        conn.enabled = not conn.enabled
        return True

    def mutate(self, tracker: InnovationTracker) -> None:
        """Apply all mutation operators according to their configured probabilities."""
        self.mutate_weights()

        if np.random.random() < self.config.prob_add_connection:
            self.mutate_add_connection(tracker)

        if np.random.random() < self.config.prob_add_node:
            self.mutate_add_node(tracker)

        if np.random.random() < self.config.prob_change_activation:
            self.mutate_change_activation()

        if np.random.random() < self.config.prob_toggle_connection:
            self.mutate_toggle_connection()

    # ------------------------------------------------------------------ #
    # Crossover                                                            #
    # ------------------------------------------------------------------ #

    @classmethod
    def crossover(
        cls, parent1: "Genome", parent2: "Genome", child_id: int
    ) -> "Genome":
        """
        Produce a child genome from two parents.

        parent1 MUST be the more-fit parent (or equal).

        Rules:
          - Matching genes (same innovation): random choice from either parent.
            If disabled in either, 75% chance child gene is also disabled.
          - Disjoint / excess genes from parent1: inherited.
          - Disjoint / excess genes from parent2: ignored.
        """
        child = cls(child_id, parent1.config)

        all_innovations = set(parent1.connections) | set(parent2.connections)

        for innov in all_innovations:
            in_p1 = innov in parent1.connections
            in_p2 = innov in parent2.connections

            if in_p1 and in_p2:
                gene = (
                    parent1.connections[innov]
                    if np.random.random() < 0.5
                    else parent2.connections[innov]
                ).copy()
                # Disable if disabled in either parent (with 75% probability)
                if (
                    not parent1.connections[innov].enabled
                    or not parent2.connections[innov].enabled
                ):
                    gene.enabled = np.random.random() > 0.75
                child.connections[innov] = gene

            elif in_p1:
                # Disjoint / excess from the fitter parent → inherit
                child.connections[innov] = parent1.connections[innov].copy()
            # Genes only in parent2 are discarded

        # Inherit node genes from parent1; fill missing nodes from parent2
        for nid, node in parent1.nodes.items():
            child.nodes[nid] = node.copy()

        for conn in child.connections.values():
            for nid in (conn.in_node, conn.out_node):
                if nid not in child.nodes and nid in parent2.nodes:
                    child.nodes[nid] = parent2.nodes[nid].copy()

        return child

    # ------------------------------------------------------------------ #
    # Encoding for JAX network evaluation                                  #
    # ------------------------------------------------------------------ #

    def to_network_params(self) -> Optional[dict]:
        """
        Encode this genome as fixed-size NumPy arrays suitable for the
        JAX forward pass.

        Because node IDs are sequential (never deleted), node_id == matrix_index.

        Returns None if the genome contains a cycle (invalid feed-forward).
        """
        from .network import ACT_FN_INDEX  # avoid circular import at module level

        max_nodes = self.config.max_nodes
        topo_order = self._get_topo_order()
        if topo_order is None:
            return None  # Cyclic genome — skip evaluation

        weight_matrix = np.zeros((max_nodes, max_nodes), dtype=np.float32)
        act_fn_ids = np.zeros(max_nodes, dtype=np.int32)

        for conn in self.connections.values():
            if (
                conn.enabled
                and conn.out_node < max_nodes
                and conn.in_node < max_nodes
            ):
                weight_matrix[conn.out_node, conn.in_node] = conn.weight

        for nid, node in self.nodes.items():
            if nid < max_nodes:
                act_fn_ids[nid] = ACT_FN_INDEX.get(node.activation, 0)

        # Pad topological order to max_nodes with sentinel -1
        # Nodes with IDs >= max_nodes cannot be represented in the fixed-size
        # weight matrix so they are silently dropped (they have no valid
        # connections in the matrix either).
        topo_padded = np.full(max_nodes, -1, dtype=np.int32)
        j = 0
        for nid in topo_order:
            if j >= max_nodes:
                break
            if nid < max_nodes:
                topo_padded[j] = nid
                j += 1

        return {
            "weight_matrix": weight_matrix,
            "act_fn_ids": act_fn_ids,
            "topo_order": topo_padded,
        }

    # ------------------------------------------------------------------ #
    # Statistics                                                           #
    # ------------------------------------------------------------------ #

    def n_hidden_nodes(self) -> int:
        return sum(1 for n in self.nodes.values() if n.node_type == "hidden")

    def n_enabled_connections(self) -> int:
        return sum(1 for c in self.connections.values() if c.enabled)

    def activation_counts(self) -> dict:
        counts: dict = {}
        for n in self.nodes.values():
            if n.node_type == "hidden":
                counts[n.activation] = counts.get(n.activation, 0) + 1
        return counts

    # ------------------------------------------------------------------ #
    # Utilities                                                            #
    # ------------------------------------------------------------------ #

    def copy(self) -> "Genome":
        return deepcopy(self)

    def __repr__(self) -> str:
        return (
            f"Genome(id={self.genome_id}, "
            f"hidden={self.n_hidden_nodes()}, "
            f"conns={self.n_enabled_connections()}, "
            f"fitness={self.fitness:.4f})"
        )
