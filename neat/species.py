from __future__ import annotations

from typing import List

import numpy as np

from .genome import Genome


# ---------------------------------------------------------------------------
# Compatibility distance
# ---------------------------------------------------------------------------

def compatibility_distance(
    g1: Genome,
    g2: Genome,
    c1: float = 1.0,
    c2: float = 1.0,
    c3: float = 0.4,
) -> float:
    """
    δ = c1·E + c2·D + c3·W̄

    E  : excess gene count
    D  : disjoint gene count
    W̄  : average weight difference of matching genes

    Note: the original NEAT paper divided E and D by N (larger genome size) to
    normalise for genome length.  We intentionally do NOT normalise here because
    all genomes in this problem start at 39 connections, making N≥39 throughout
    training.  Dividing by N=39 reduces a 1-node structural innovation to δ≈0.05,
    which is completely invisible against the default threshold and prevents any
    speciation protection for topological novelty.  Without normalisation a
    single-node addition yields δ≈2.2, allowing a threshold of 2.0 to correctly
    isolate structural variants into their own species.
    """
    innov1 = set(g1.connections)
    innov2 = set(g2.connections)

    if not innov1 and not innov2:
        return 0.0

    max1 = max(innov1, default=0)
    max2 = max(innov2, default=0)
    boundary = min(max1, max2)  # innovations beyond this are "excess"

    symmetric_diff = innov1 ^ innov2
    disjoint = sum(1 for i in symmetric_diff if i <= boundary)
    excess   = sum(1 for i in symmetric_diff if i > boundary)

    matching = innov1 & innov2
    if matching:
        w_diff = float(np.mean([
            abs(g1.connections[i].weight - g2.connections[i].weight)
            for i in matching
        ]))
    else:
        w_diff = 0.0

    return c1 * excess + c2 * disjoint + c3 * w_diff


# ---------------------------------------------------------------------------
# Species
# ---------------------------------------------------------------------------

class Species:
    """
    A group of genetically similar genomes that compete primarily among
    themselves (fitness sharing).
    """

    def __init__(self, species_id: int, representative: Genome) -> None:
        self.species_id = species_id
        self.representative = representative
        self.members: List[Genome] = []

        self.best_fitness: float = -float("inf")
        self.stagnation: int = 0

    # ------------------------------------------------------------------
    # Membership
    # ------------------------------------------------------------------

    def add_member(self, genome: Genome) -> None:
        self.members.append(genome)

    def clear_members(self) -> None:
        self.members = []

    # ------------------------------------------------------------------
    # Fitness sharing
    # ------------------------------------------------------------------

    def adjust_fitness(self, offset: float = 0.0) -> None:
        """
        Explicit fitness sharing: each member's adjusted fitness is divided
        by the species size, preventing any single species from dominating.

        `offset` must be added BEFORE division so that the result is positive.
        Without it, dividing negative fitness by species size inverts the
        ordering: a 10-member species with fitness -5 gets adjusted=-0.5 which
        is *better* than a 1-member species with fitness -3 (adjusted=-3).
        """
        n = max(len(self.members), 1)
        for genome in self.members:
            genome.adjusted_fitness = (genome.fitness + offset) / n

    # ------------------------------------------------------------------
    # Stagnation tracking
    # ------------------------------------------------------------------

    def update_stagnation(self) -> None:
        """
        Increment the stagnation counter if there has been no improvement
        in best fitness this generation.
        """
        if self.members:
            current_best = max(g.fitness for g in self.members)
            if current_best > self.best_fitness:
                self.best_fitness = current_best
                self.stagnation = 0
            else:
                self.stagnation += 1

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Species(id={self.species_id}, "
            f"size={len(self.members)}, "
            f"best={self.best_fitness:.3f}, "
            f"stagnation={self.stagnation})"
        )
