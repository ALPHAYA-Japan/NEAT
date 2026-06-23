class InnovationTracker:
    """
    Tracks innovation numbers and node IDs for structural mutations.

    Key property: within a single generation, the same structural mutation
    (same in_node -> out_node connection, or same connection being split)
    always receives the same innovation number / node ID.  This ensures
    that crossover can correctly align matching genes across genomes.

    The generation-level cache is cleared via reset_generation_cache() at
    the start of each generation.  The global counters (_innovation_counter
    and _node_id_counter) never decrease.
    """

    def __init__(self, start_node_id: int = 0):
        self._innovation_counter: int = 0
        self._node_id_counter: int = start_node_id

        # Per-generation caches (reset each generation)
        self._connection_cache: dict[tuple, int] = {}  # (in, out) -> innov
        self._split_cache: dict[int, int] = {}          # split_innov -> new_node_id

    # ------------------------------------------------------------------
    # Connection innovations
    # ------------------------------------------------------------------

    def get_connection_innovation(self, in_node: int, out_node: int) -> int:
        """Return the innovation number for (in_node -> out_node), creating one if needed."""
        key = (in_node, out_node)
        if key not in self._connection_cache:
            self._innovation_counter += 1
            self._connection_cache[key] = self._innovation_counter
        return self._connection_cache[key]

    # ------------------------------------------------------------------
    # Node IDs for add-node mutations
    # ------------------------------------------------------------------

    def get_or_create_split_node(self, connection_innovation: int) -> int:
        """
        Return the hidden node ID to use when splitting the connection with
        the given innovation number.  Consistent within a generation.
        """
        if connection_innovation not in self._split_cache:
            self._node_id_counter += 1
            self._split_cache[connection_innovation] = self._node_id_counter
        return self._split_cache[connection_innovation]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset_generation_cache(self) -> None:
        """Call once at the start of each generation before any mutations."""
        self._connection_cache.clear()
        self._split_cache.clear()
