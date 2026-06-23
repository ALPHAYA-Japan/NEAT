"""
Novelty Search for NEAT.

Behavior descriptor: the concatenated action-output vectors of a genome on a
fixed bank of 24 probe observations sampled uniformly from [-1, 1]^12.

No environment interaction is needed — just forward passes on the fixed probe
set.  This makes novelty computation fast (~milliseconds per genome) and
deterministic across runs.

Usage
-----
    from neat.novelty import update_novelty_scores

    novelty_archive = []   # persists across generations
    ...
    # After parallel evaluation, in the training loop:
    update_novelty_scores(population.genomes, novelty_archive, config)
    for g in population.genomes:
        g.fitness += config.novelty_weight * g.novelty_score
"""

from __future__ import annotations

from typing import List

import numpy as np

from .config import NEATConfig
from .genome import Genome
from .network import NetworkEvaluator

# ---------------------------------------------------------------------------
# Fixed probe observation bank
# ---------------------------------------------------------------------------

_N_PROBES = 24
_PROBE_RNG = np.random.default_rng(seed=42)  # deterministic across runs
PROBE_OBS: np.ndarray = _PROBE_RNG.uniform(-1.0, 1.0, (_N_PROBES, 12)).astype(np.float32)


# ---------------------------------------------------------------------------
# Behavior descriptor
# ---------------------------------------------------------------------------

def _behavior_vector(genome: Genome, config: NEATConfig) -> np.ndarray:
    """
    Return a (N_PROBES × n_outputs,) float vector representing the genome's
    behavior on the fixed probe observations.
    """
    params = genome.to_network_params()
    if params is None:
        return np.zeros(_N_PROBES * config.n_outputs, dtype=np.float32)
    evaluator = NetworkEvaluator(config, use_jax=False)
    fwd = evaluator.make_forward(params)
    return np.concatenate([fwd(obs) for obs in PROBE_OBS]).astype(np.float32)


# ---------------------------------------------------------------------------
# Novelty score computation
# ---------------------------------------------------------------------------

def update_novelty_scores(
    genomes: List[Genome],
    archive: List[np.ndarray],
    config: NEATConfig,
) -> None:
    """
    Compute novelty scores for every genome and set ``genome.novelty_score``.

    Novelty is the mean L2 distance to the k nearest neighbours in behaviour
    space, searching both the current population and the historical archive.

    After scoring, descriptors of the current population are appended to the
    archive (trimmed to ``config.novelty_archive_size``).

    Parameters
    ----------
    genomes : population to score
    archive : list of np.ndarray behaviour descriptors from past generations
              (mutated in-place — pass the same list every generation)
    config  : NEATConfig
    """
    k = config.novelty_k

    # Compute descriptors for this generation's population
    descriptors = [_behavior_vector(g, config) for g in genomes]

    # k-NN search against population + archive
    all_descs = np.array(descriptors + archive, dtype=np.float32)  # (M, D)

    for genome, desc in zip(genomes, descriptors):
        diffs = all_descs - desc[np.newaxis, :]          # (M, D)
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))     # (M,)

        # Select k+1 nearest (the +1 excludes self at distance ~0)
        k_real = min(k + 1, len(dists))
        idx = np.argpartition(dists, k_real - 1)[:k_real]
        knn = np.sort(dists[idx])
        knn = knn[knn > 1e-9][:k]  # drop self

        genome.novelty_score = float(np.mean(knn)) if len(knn) > 0 else 0.0

    # Update archive
    archive.extend(descriptors)
    if len(archive) > config.novelty_archive_size:
        del archive[: len(archive) - config.novelty_archive_size]
