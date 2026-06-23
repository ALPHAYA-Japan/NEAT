from dataclasses import dataclass


@dataclass
class NodeGene:
    """Represents a single neuron in the genome."""
    node_id: int
    node_type: str      # "input" | "bias" | "output" | "hidden"
    activation: str     # activation function name (see network.ACT_FN_INDEX)

    def copy(self) -> "NodeGene":
        return NodeGene(self.node_id, self.node_type, self.activation)

    def __repr__(self) -> str:
        return f"Node(id={self.node_id}, type={self.node_type}, act={self.activation})"


@dataclass
class ConnectionGene:
    """Represents a directed weighted connection between two nodes."""
    in_node: int
    out_node: int
    weight: float
    enabled: bool
    innovation: int     # Historical marking — unique per (in_node, out_node) structural event

    def copy(self) -> "ConnectionGene":
        return ConnectionGene(
            self.in_node, self.out_node,
            self.weight, self.enabled, self.innovation
        )

    def __repr__(self) -> str:
        status = "ON" if self.enabled else "OFF"
        return (
            f"Conn({self.in_node}->{self.out_node}, "
            f"w={self.weight:.3f}, {status}, innov={self.innovation})"
        )
