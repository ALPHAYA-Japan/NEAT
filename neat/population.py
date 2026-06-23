"""
Population management for NEAT.

Responsibilities
----------------
* Initialise a minimal population
* Speciate genomes into species based on compatibility distance δ
* Run one full generation of evolution:
    - stagnation update + culling
    - explicit fitness sharing
    - offspring count allocation (proportional to species adjusted fitness)
    - elite preservation
    - crossover + mutation to fill the new population
* Checkpoint save/load
* Aggregate statistics collection
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import NEATConfig
from .genome import Genome
from .innovation import InnovationTracker
from .selection import select
from .species import Species, compatibility_distance


class Population:
    def __init__(self, config: NEATConfig) -> None:
        self.config = config
        self.generation: int = 0
        self.genomes: List[Genome] = []
        self.species: List[Species] = []

        # Innovation tracker owned by the population
        self.tracker = InnovationTracker(start_node_id=config.n_base_nodes - 1)

        # ID counters
        self._next_genome_id: int = 0
        self._next_species_id: int = 0

        # Training statistics (one entry per completed generation)
        self.stats: Dict[str, List] = {
            "best_fitness":       [],
            "mean_fitness":       [],
            "n_species":          [],
            "mean_hidden_nodes":  [],
            "mean_connections":   [],
        }

        # Global stagnation tracking for diversity injection
        self._global_best: float = -float("inf")
        self._global_stagnation: int = 0

        # MAP-Elites grid: (x_bin, y_bin) -> best Genome in that cell
        self._map_elite_grid: Dict[Tuple[int, int], Genome] = {}

    @property
    def best_genome(self) -> Genome:
        """Return the genome with the highest fitness."""
        if not self.genomes:
            raise ValueError("Population is empty")
        return max(self.genomes, key=lambda g: g.fitness)

    # ------------------------------------------------------------------ #
    # Initialisation                                                       #
    # ------------------------------------------------------------------ #

    def initialize(self) -> None:
        """Create the initial minimal population and run first speciation."""
        self.tracker.reset_generation_cache()
        self.genomes = [
            Genome.create_minimal(i, self.config, self.tracker)
            for i in range(self.config.population_size)
        ]
        self._next_genome_id = self.config.population_size
        self.speciate()

    # ------------------------------------------------------------------ #
    # Speciation                                                           #
    # ------------------------------------------------------------------ #

    def speciate(self) -> None:
        """
        Assign every genome to a species via compatibility distance δ.

        Algorithm
        ---------
        For each genome, compare against the representative of every existing
        species.  Assign to the first species within threshold; otherwise
        create a new species with this genome as representative.

        Representatives are updated to a random member at the end.
        """
        cfg = self.config

        for s in self.species:
            s.clear_members()

        for genome in self.genomes:
            placed = False
            for sp in self.species:
                d = compatibility_distance(
                    genome, sp.representative, cfg.c1, cfg.c2, cfg.c3
                )
                if d < cfg.compatibility_threshold:
                    sp.add_member(genome)
                    placed = True
                    break

            if not placed:
                sp = Species(self._next_species_id, genome)
                self._next_species_id += 1
                sp.add_member(genome)
                self.species.append(sp)

        # Remove extinct species
        self.species = [s for s in self.species if s.members]

        # Update representatives to a random surviving member
        for sp in self.species:
            sp.representative = sp.members[np.random.randint(len(sp.members))]

        # Adaptive compatibility threshold: nudge toward target_species count
        if cfg.adaptive_threshold and self.species:
            n_sp = len(self.species)
            if n_sp > cfg.target_species:
                cfg.compatibility_threshold += cfg.threshold_delta
            elif n_sp < cfg.target_species:
                cfg.compatibility_threshold = max(0.1, cfg.compatibility_threshold - cfg.threshold_delta)

    # ------------------------------------------------------------------ #
    # Fitness sharing                                                      #
    # ------------------------------------------------------------------ #

    def _compute_fitness_sharing(self) -> None:
        # Shift all fitness values so the minimum maps to 1.0 before dividing
        # by species size.  Without this, negative fitness inverts the sharing
        # ordering (larger species get higher adjusted fitness) and the fallback
        # total_adj==0 guard sets every species to exactly 1 offspring.
        all_fitnesses = [g.fitness for sp in self.species for g in sp.members]
        if not all_fitnesses:
            return
        min_fit = min(all_fitnesses)
        offset = max(0.0, -min_fit + 1.0)   # guarantee adjusted_fitness > 0
        for sp in self.species:
            sp.adjust_fitness(offset=offset)

    # ------------------------------------------------------------------ #
    # One generation of evolution                                          #
    # ------------------------------------------------------------------ #

    def evolve(self) -> None:
        """
        Advance the population by one generation.

        Steps
        -----
        1. Reset innovation cache for this generation
        2. Update stagnation counters; cull stagnant species
        3. Compute fitness sharing (adjusted fitness)
        4. Allocate offspring counts proportionally
        5. For each species: preserve elite, produce offspring
        6. Trim / pad to exact population size
        7. Speciate the new population
        """
        cfg = self.config

        # MAP-Elites mode uses a completely different reproduction strategy
        if cfg.map_elites_enabled:
            self._evolve_map_elites()
            return

        self.tracker.reset_generation_cache()

        # Track global stagnation using current (just-evaluated) fitnesses
        if self.genomes:
            current_best = max(g.fitness for g in self.genomes)
            if current_best > self._global_best + 0.01:
                self._global_best = current_best
                self._global_stagnation = 0
            else:
                self._global_stagnation += 1

        # --- 1. Stagnation update ---
        for sp in self.species:
            sp.update_stagnation()

        # --- 2. Cull stagnant species (always keep the top 2) ---
        if len(self.species) > 2:
            sorted_sp = sorted(self.species, key=lambda s: s.best_fitness, reverse=True)
            self.species = [
                s for i, s in enumerate(sorted_sp)
                if s.stagnation < cfg.stagnation_limit or i < 2
            ]

        # --- 3. Fitness sharing ---
        self._compute_fitness_sharing()

        # --- 4. Offspring allocation ---
        total_adj = sum(
            sum(g.adjusted_fitness for g in sp.members)
            for sp in self.species
        )
        if total_adj <= 0.0:
            total_adj = 1.0  # avoid division by zero

        new_genomes: List[Genome] = []

        # --- 4. Global Elite Preservation ---
        # Ensure the absolute top fraction of the population is preserved
        n_global_elites = max(1, int(round(cfg.global_elitism_fraction * cfg.population_size)))
        
        # Sort ALL genomes in population by fitness
        all_sorted = sorted(self.genomes, key=lambda g: g.fitness, reverse=True)
        
        for i in range(n_global_elites):
            elite = all_sorted[i].copy()
            elite.genome_id = self._next_genome_id
            self._next_genome_id += 1
            new_genomes.append(elite)

        for sp in self.species:
            sp_adj = sum(g.adjusted_fitness for g in sp.members)
            # Adjust offspring count to account for global elite(s) already added
            n_offspring = max(
                1,
                int(round(sp_adj / total_adj * cfg.population_size))
            )

            # Sort members: best first
            members = sorted(sp.members, key=lambda g: g.fitness, reverse=True)

            # --- 5a. Elite preservation (no mutation) ---
            # We already added the global best; here we add species-level elites
            for i in range(min(cfg.elitism, len(members))):
                elite = members[i].copy()
                elite.genome_id = self._next_genome_id
                self._next_genome_id += 1
                new_genomes.append(elite)

            # --- 5b. Culling: only top survival_threshold fraction reproduces ---
            n_survive = max(1, int(len(members) * cfg.survival_threshold))
            survivors = members[:n_survive]

            # --- 5c. Offspring via crossover + mutation ---
            n_needed = max(0, n_offspring - cfg.elitism)
            for _ in range(n_needed):
                child = self._produce_offspring(survivors, cfg)
                child.genome_id = self._next_genome_id
                self._next_genome_id += 1
                new_genomes.append(child)

        # --- 6. Trim / pad ---
        target = cfg.population_size
        if len(new_genomes) > target:
            # Keep the best by fitness
            new_genomes.sort(key=lambda g: g.fitness, reverse=True)
            new_genomes = new_genomes[:target]

        while len(new_genomes) < target:
            # Fill with mutated copies of the global best
            best = max(new_genomes, key=lambda g: g.fitness)
            child = best.copy()
            child.genome_id = self._next_genome_id
            self._next_genome_id += 1
            child.mutate(self.tracker)
            new_genomes.append(child)

        # Inject diversity if globally stagnant for too long
        if (cfg.stagnation_injection_gens > 0
                and self._global_stagnation >= cfg.stagnation_injection_gens):
            self._inject_diversity(new_genomes)
            self._global_stagnation = 0

        self.genomes = new_genomes
        self.generation += 1

        # --- 7. Speciate ---
        self.speciate()

    # ------------------------------------------------------------------ #
    # Offspring production helper                                          #
    # ------------------------------------------------------------------ #

    def _produce_offspring(
        self, survivors: List[Genome], cfg: NEATConfig
    ) -> Genome:
        """Produce a single offspring from the list of survivors."""
        use_crossover = (
            len(survivors) > 1
            and np.random.random() < cfg.crossover_rate
        )

        if use_crossover:
            parents = select(
                survivors, 2,
                cfg.selection_strategy,
                tournament_size=cfg.tournament_size,
                truncation_fraction=cfg.truncation_fraction,
            )
            p1, p2 = parents[0], parents[1]
            # Ensure p1 is the fitter parent for gene inheritance
            if p1.fitness < p2.fitness:
                p1, p2 = p2, p1
            child = Genome.crossover(p1, p2, child_id=-1)  # ID assigned by caller
        else:
            parent = select(
                survivors, 1,
                cfg.selection_strategy,
                tournament_size=cfg.tournament_size,
                truncation_fraction=cfg.truncation_fraction,
            )[0]
            child = parent.copy()

        child.mutate(self.tracker)
        return child

    # ------------------------------------------------------------------ #
    # Diversity injection                                                  #
    # ------------------------------------------------------------------ #

    def _inject_diversity(self, new_genomes: List[Genome]) -> None:
        """Replace the worst N genomes with heavily-mutated clones of top genomes."""
        cfg = self.config
        n = min(cfg.stagnation_injection_n, len(new_genomes) // 3)
        if n == 0:
            return
        top = sorted(new_genomes, key=lambda g: g.fitness, reverse=True)[:5]
        worst_idx = sorted(range(len(new_genomes)), key=lambda i: new_genomes[i].fitness)[:n]
        for idx in worst_idx:
            parent = top[np.random.randint(len(top))]
            child = parent.copy()
            child.genome_id = self._next_genome_id
            self._next_genome_id += 1
            for _ in range(3):  # 3x mutations for heavy perturbation
                child.mutate(self.tracker)
            new_genomes[idx] = child

    # ------------------------------------------------------------------ #
    # MAP-Elites                                                           #
    # ------------------------------------------------------------------ #

    def _get_map_elites_bin(self, genome: Genome) -> Tuple[int, int]:
        """Map a genome to a (x, y) grid cell based on its structural complexity."""
        cfg = self.config
        nh = genome.n_hidden_nodes()
        nc = max(0, genome.n_enabled_connections() - (cfg.n_inputs + cfg.n_bias) * cfg.n_outputs)
        n_bins = cfg.map_elites_n_bins
        x = min(nh * n_bins // max(1, 35), n_bins - 1)
        y = min(nc * n_bins // max(1, 100), n_bins - 1)
        return (x, y)

    def _update_map_elites_grid(self) -> None:
        """Update grid with any genome that beats the current cell occupant."""
        for genome in self.genomes:
            cell = self._get_map_elites_bin(genome)
            existing = self._map_elite_grid.get(cell)
            if existing is None or genome.fitness > existing.fitness:
                self._map_elite_grid[cell] = genome

    def _evolve_map_elites(self) -> None:
        """
        One MAP-Elites generation.

        Grid cells are indexed by (n_hidden_nodes_bin, extra_connections_bin).
        Each cell keeps the best-ever genome found with that topology profile.
        Offspring are sampled uniformly from all filled cells.
        """
        cfg = self.config
        self.tracker.reset_generation_cache()

        # Track global stagnation
        if self.genomes:
            current_best = max(g.fitness for g in self.genomes)
            if current_best > self._global_best + 0.01:
                self._global_best = current_best
                self._global_stagnation = 0
            else:
                self._global_stagnation += 1

        # Update grid with evaluated population
        self._update_map_elites_grid()

        if not self._map_elite_grid:
            self.speciate()
            self.generation += 1
            return

        parents = list(self._map_elite_grid.values())
        new_genomes: List[Genome] = []

        # Preserve all grid elites unchanged
        for g in parents:
            elite = g.copy()
            elite.genome_id = self._next_genome_id
            self._next_genome_id += 1
            new_genomes.append(elite)

        # Fill remaining slots with mutated offspring from random grid cells
        while len(new_genomes) < cfg.population_size:
            p1 = parents[np.random.randint(len(parents))]
            if len(parents) > 1 and np.random.random() < cfg.crossover_rate:
                p2 = parents[np.random.randint(len(parents))]
                fitter, weaker = (p1, p2) if p1.fitness >= p2.fitness else (p2, p1)
                child = Genome.crossover(fitter, weaker, self._next_genome_id)
            else:
                child = p1.copy()
                child.genome_id = self._next_genome_id
            self._next_genome_id += 1
            child.mutate(self.tracker)
            new_genomes.append(child)

        if len(new_genomes) > cfg.population_size:
            new_genomes.sort(key=lambda g: g.fitness, reverse=True)
            new_genomes = new_genomes[: cfg.population_size]

        # Inject diversity if stagnant
        if (cfg.stagnation_injection_gens > 0
                and self._global_stagnation >= cfg.stagnation_injection_gens):
            self._inject_diversity(new_genomes)
            self._global_stagnation = 0

        self.genomes = new_genomes
        self.generation += 1

        # Speciate for stats and HoF compatibility
        self.speciate()

    # ------------------------------------------------------------------ #
    # Statistics                                                           #
    # ------------------------------------------------------------------ #

    def record_stats(self) -> None:
        fitnesses = [g.fitness for g in self.genomes]
        self.stats["best_fitness"].append(max(fitnesses))
        self.stats["mean_fitness"].append(float(np.mean(fitnesses)))
        self.stats["n_species"].append(len(self.species))
        self.stats["mean_hidden_nodes"].append(
            float(np.mean([g.n_hidden_nodes() for g in self.genomes]))
        )
        self.stats["mean_connections"].append(
            float(np.mean([g.n_enabled_connections() for g in self.genomes]))
        )

    def get_best_genome(self) -> Optional[Genome]:
        if not self.genomes:
            return None
        return max(self.genomes, key=lambda g: g.fitness)

    def print_summary(self, eval_time_s: float | None = None) -> None:
        best = self.get_best_genome()
        if best is None:
            return
        fitnesses = [g.fitness for g in self.genomes]
        mean_hidden = np.mean([g.n_hidden_nodes() for g in self.genomes])
        max_hidden  = max(g.n_hidden_nodes() for g in self.genomes)
        msg = (
            f"Gen {self.generation:4d} | "
            f"Mean/Best: {np.mean(fitnesses):+.3f}/{best.fitness:+.3f}| "
            f"Species: {len(self.species):3d} | "
            f"Hiddens(mean/max): {mean_hidden:.2f}/{max_hidden:d} | "
            f"Conns: {best.n_enabled_connections():3d}"
        )
        if eval_time_s is not None:
            msg += f"|  t: {eval_time_s:.1f}s"
        print(msg)

    # ------------------------------------------------------------------ #
    # Checkpointing                                                        #
    # ------------------------------------------------------------------ #

    def save_checkpoint(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load_checkpoint(cls, path: str) -> "Population":
        with open(path, "rb") as f:
            return pickle.load(f)
