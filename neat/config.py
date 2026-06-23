from dataclasses import dataclass, field
from typing import List


@dataclass
class NEATConfig:
    # ------------------------------------------------------------------ #
    # Environment                                                          #
    # ------------------------------------------------------------------ #
    n_inputs: int = 12          # SlimeVolley observation dim
    n_outputs: int = 3          # SlimeVolley action dim  (MultiBinary)
    use_bias: bool = True

    # ------------------------------------------------------------------ #
    # Population                                                           #
    # ------------------------------------------------------------------ #
    population_size: int = 150
    max_generations: int = 500
    max_nodes: int = 100        # Padded size for JAX weight matrix

    # ------------------------------------------------------------------ #
    # Speciation                                                           #
    # ------------------------------------------------------------------ #
    compatibility_threshold: float = 2.0
    c1: float = 1.0             # Excess genes coefficient
    c2: float = 1.0             # Disjoint genes coefficient
    c3: float = 0.1             # Avg weight difference coefficient (lower = topology-driven speciation)
    stagnation_limit: int = 15  # Generations without improvement before culling

    # ------------------------------------------------------------------ #
    # Reproduction                                                         #
    # ------------------------------------------------------------------ #
    elitism: int = 2                        # Elite survivors per species (no mutation)
    global_elitism_fraction: float = 0.0    # Fraction of ENTIRE population to keep as global elites
    survival_threshold: float = 0.2        # Top fraction allowed to reproduce
    crossover_rate: float = 0.75           # Fraction of offspring from crossover
    interspecies_crossover_rate: float = 0.001  # NOTE: feature not yet implemented

    # ------------------------------------------------------------------ #
    # Selection strategy (pluggable)                                       #
    # ------------------------------------------------------------------ #
    selection_strategy: str = "fitness_proportionate"
    # Options: "fitness_proportionate" | "tournament" | "rank" | "truncation"
    tournament_size: int = 3
    truncation_fraction: float = 0.4

    # ------------------------------------------------------------------ #
    # Mutation probabilities                                               #
    # ------------------------------------------------------------------ #
    prob_weight_perturb: float = 0.80
    prob_weight_reset: float = 0.10       # Conditional on weight being mutated
    weight_perturb_sigma: float = 0.5
    weight_init_sigma: float = 1.0
    weight_new_connection_sigma: float = 0.1  # Near-zero init for mutated-in connections

    prob_add_connection: float = 0.05
    prob_add_node: float = 0.03
    prob_change_activation: float = 0.10
    prob_toggle_connection: float = 0.01

    # Depth-growth bias
    # depth_split_bias: probability that add_node picks a connection whose
    #   source is already a hidden node (pushing new nodes deeper).
    #   0.0 = uniform random (standard NEAT, grows wide)
    #   0.7 = 70% chance to split a hidden-source connection (grows deep)
    depth_split_bias: float = 0.0
    # hidden_conn_bias: probability that add_connection targets a hidden→hidden
    #   or hidden→output pair instead of input→anything.
    #   0.0 = uniform (standard NEAT)
    #   0.6 = 60% chance to wire hidden nodes together
    hidden_conn_bias: float = 0.0

    # ------------------------------------------------------------------ #
    # Activation functions                                                 #
    # ------------------------------------------------------------------ #
    allowed_activations: List[str] = field(
        default_factory=lambda: ["tanh", "relu", "sigmoid", "sin", "identity", "abs"]
    )
    default_hidden_activation: str = "tanh"
    output_activation: str = "sigmoid"   # Fixed for MultiBinary actions

    # ------------------------------------------------------------------ #
    # Weight optimizer (pluggable)                                         #
    # ------------------------------------------------------------------ #
    weight_optimizer: str = "random_perturbation"
    # Options: "random_perturbation" | "cmaes_per_species" | "backprop"

    # CMA-ES options (used only if weight_optimizer == "cmaes_per_species")
    cmaes_sigma0: float = 0.3
    cmaes_inner_generations: int = 5

    # ------------------------------------------------------------------ #
    # Evaluation                                                           #
    # ------------------------------------------------------------------ #
    eval_episodes: int = 3              # Episodes per genome per generation
    max_episode_steps: int = 3000       # SlimeVolley default
    fitness_shaping_weight: float = 0.0 # Survival-time bonus (0=off, 1.0=recommended for early training)
    fitness_shaping_decay: float = 1.0  # Per-gen multiplier on shaping_weight (e.g. 0.998 for slow decay)
    ball_proximity_weight: float = 0.0  # Dense shaping: bonus proportional to average proximity to ball

    # ------------------------------------------------------------------ #
    # Parallelisation                                                      #
    # ------------------------------------------------------------------ #
    n_workers: int = 4                  # Worker processes for parallel eval
    # Set to 1 to disable multiprocessing (useful for debugging)

    # ------------------------------------------------------------------ #
    # Self-play                                                            #
    # ------------------------------------------------------------------ #
    hall_of_fame_size: int = 5          # Rolling buffer of past best genomes

    # ------------------------------------------------------------------ #
    # Adaptive speciation                                                  #
    # ------------------------------------------------------------------ #
    adaptive_threshold: bool = False      # Auto-adjust compatibility_threshold to keep species near target
    target_species: int = 10             # Desired species count when adaptive_threshold=True
    threshold_delta: float = 0.05        # Additive adjustment step per generation

    # ------------------------------------------------------------------ #
    # Diversity injection                                                  #
    # ------------------------------------------------------------------ #
    stagnation_injection_gens: int = 0    # Global gens without improvement before injecting diversity (0=off)
    stagnation_injection_n: int = 30      # Heavily-mutated genomes to inject on global stagnation

    # ------------------------------------------------------------------ #
    # Deterministic evaluation seeds                                       #
    # ------------------------------------------------------------------ #
    eval_seeds: List[int] = field(default_factory=list)  # Fixed RNG seeds per episode; [] = random each time

    # ------------------------------------------------------------------ #
    # Phase-2 hall-of-fame opponent                                        #
    # ------------------------------------------------------------------ #
    phase2_hof_opponent_prob: float = 0.0  # Fraction of episodes using a past-best-NEAT opponent

    # ------------------------------------------------------------------ #
    # CMA-ES elite refinement                                              #
    # ------------------------------------------------------------------ #
    cmaes_apply_to_elites: bool = False   # Apply CMA-ES weight refinement to top genomes after each eval
    cmaes_apply_interval: int = 10        # Apply CMA-ES every N generations
    cmaes_n_top: int = 3                  # Number of top genomes to refine with CMA-ES
    cmaes_eval_episodes: int = 5          # Episodes for CMA-ES inner fitness evaluations (fewer = faster)
    cmaes_reject_degraded: bool = True    # Revert CMA-ES update if refined fitness drops too much
    cmaes_drop_tolerance: float = 0.0     # Allowed drop before rollback (0.0 = no drop allowed)

    # ------------------------------------------------------------------ #
    # Novelty search                                                        #
    # ------------------------------------------------------------------ #
    novelty_weight: float = 0.0           # Novelty bonus weight (0=disabled, 0.2=mild, 1.0=strong)
    novelty_k: int = 15                   # k-nearest neighbours for novelty score
    novelty_archive_size: int = 200       # Maximum size of behaviour archive

    # ------------------------------------------------------------------ #
    # Complexity penalty                                                   #
    # ------------------------------------------------------------------ #
    complexity_hidden_penalty: float = 0.0  # Penalty per hidden node subtracted from fitness
    complexity_conn_penalty: float = 0.0    # Penalty per enabled connection subtracted from fitness

    # ------------------------------------------------------------------ #
    # Fitness stabilizer                                                   #
    # ------------------------------------------------------------------ #
    stabilizer_interval: int = 0            # Re-evaluate top genomes every N gens (0=off)
    stabilizer_top_k: int = 5               # Number of top genomes to re-evaluate
    stabilizer_extra_episodes: int = 5      # Extra episodes per re-evaluated genome
    stabilizer_blend: float = 0.5           # New fitness blend: (1-b)*old + b*re_eval
    stabilizer_seed_base: int = 1337        # Base seed for deterministic stabilizer seeds

    # ------------------------------------------------------------------ #
    # MAP-Elites                                                            #
    # ------------------------------------------------------------------ #
    map_elites_enabled: bool = False      # Replace speciation with a MAP-Elites quality-diversity grid
    map_elites_n_bins: int = 8            # Grid resolution per axis (n_hidden_nodes × extra_connections)

    # ------------------------------------------------------------------ #
    # Environment type                                                      #
    # ------------------------------------------------------------------ #
    env_type: str = "volleyball"          # "volleyball" | "cartpole" | "lunarlander" | "xor" | "pong_ram" | "pong_features"

    # ------------------------------------------------------------------ #
    # Checkpointing & I/O                                                  #
    # ------------------------------------------------------------------ #
    checkpoint_interval: int = 10
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"

    # ------------------------------------------------------------------ #
    # Derived (read-only properties)                                       #
    # ------------------------------------------------------------------ #
    @property
    def n_bias(self) -> int:
        return 1 if self.use_bias else 0

    @property
    def output_offset(self) -> int:
        """Matrix index of the first output node."""
        return self.n_inputs + self.n_bias

    @property
    def n_base_nodes(self) -> int:
        """Total number of non-hidden nodes."""
        return self.n_inputs + self.n_bias + self.n_outputs
