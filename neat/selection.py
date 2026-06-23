"""
Pluggable selection strategies.

All strategies receive a list of Genome objects (a species's survivors)
and return a list of n_select genomes (with replacement allowed).

Configure via NEATConfig.selection_strategy:
  "fitness_proportionate"   Roulette wheel (P ∝ adjusted_fitness)
  "tournament"              Pick tournament_size candidates, take the best
  "rank"                    P ∝ rank (robust to fitness scale issues)
  "truncation"              Only the top truncation_fraction can reproduce
"""

from __future__ import annotations

from typing import List

import numpy as np

from .genome import Genome


# ---------------------------------------------------------------------------
# Individual strategies
# ---------------------------------------------------------------------------

def fitness_proportionate(population: List[Genome], n_select: int) -> List[Genome]:
    """Roulette-wheel selection proportional to adjusted_fitness."""
    fitnesses = np.array([max(g.adjusted_fitness, 0.0) for g in population])
    total = fitnesses.sum()
    if total == 0.0:
        probs = np.ones(len(population)) / len(population)
    else:
        probs = fitnesses / total
    indices = np.random.choice(len(population), size=n_select, p=probs, replace=True)
    return [population[i] for i in indices]


def tournament(
    population: List[Genome], n_select: int, tournament_size: int = 3
) -> List[Genome]:
    """Tournament selection: draw k candidates, keep the best."""
    selected: List[Genome] = []
    k = min(tournament_size, len(population))
    for _ in range(n_select):
        contestants = [
            population[i]
            for i in np.random.choice(len(population), size=k, replace=False)
        ]
        selected.append(max(contestants, key=lambda g: g.adjusted_fitness))
    return selected


def rank_based(population: List[Genome], n_select: int) -> List[Genome]:
    """
    Rank-based selection.  Genomes are sorted by adjusted_fitness; selection
    probability is proportional to rank (1 = worst, N = best).
    """
    sorted_pop = sorted(population, key=lambda g: g.adjusted_fitness)
    ranks = np.arange(1, len(sorted_pop) + 1, dtype=float)
    probs = ranks / ranks.sum()
    indices = np.random.choice(len(sorted_pop), size=n_select, p=probs, replace=True)
    return [sorted_pop[i] for i in indices]


def truncation(
    population: List[Genome], n_select: int, fraction: float = 0.4
) -> List[Genome]:
    """
    Truncation selection: only the top `fraction` of the population can
    reproduce.  Offspring are sampled uniformly from that elite.
    """
    n_elite = max(1, int(len(population) * fraction))
    elite = sorted(population, key=lambda g: g.adjusted_fitness, reverse=True)[:n_elite]
    indices = np.random.choice(len(elite), size=n_select, replace=True)
    return [elite[i] for i in indices]


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def select(
    population: List[Genome],
    n_select: int,
    strategy: str = "fitness_proportionate",
    **kwargs,
) -> List[Genome]:
    """
    Select n_select genomes from population using the specified strategy.

    kwargs are forwarded to the strategy (e.g. tournament_size, fraction).
    """
    if not population:
        raise ValueError("Cannot select from an empty population.")
    if n_select <= 0:
        return []

    if strategy == "fitness_proportionate":
        return fitness_proportionate(population, n_select)
    elif strategy == "tournament":
        return tournament(population, n_select, kwargs.get("tournament_size", 3))
    elif strategy == "rank":
        return rank_based(population, n_select)
    elif strategy == "truncation":
        return truncation(population, n_select, kwargs.get("truncation_fraction", 0.4))
    else:
        raise ValueError(f"Unknown selection strategy: '{strategy}'")
