"""
Weight optimisation strategies.

Currently active:
  cmaes_per_genome  — (1+λ)-CMA-ES, topology fixed, called from parallel_eval

Experimental (not wired into training):
  backprop          — JAX auto-diff gradient descent (Backprop-NEAT style)
"""

from __future__ import annotations

from typing import List

import numpy as np

from .config import NEATConfig
from .genome import Genome


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_weights(genome: Genome) -> np.ndarray:
    return np.array([c.weight for c in genome.connections.values()])


def _set_weights(genome: Genome, weights: np.ndarray) -> None:
    for conn, w in zip(genome.connections.values(), weights):
        conn.weight = float(w)


def cmaes_per_genome(
    genome: Genome,
    fitness_fn,          # callable: Genome -> float
    config: NEATConfig,
    lam: int = 10,
) -> None:
    """
    (1 + λ)-CMA-ES to optimise the weights of a single genome whose topology
    is held fixed.

    Parameters
    ----------
    genome      : the genome whose weights are optimised in-place
    fitness_fn  : function that takes a Genome and returns a scalar fitness
    config      : NEATConfig
    lam         : offspring per generation (lambda)
    """
    sigma = config.cmaes_sigma0
    theta = _get_weights(genome)
    n = len(theta)
    if n == 0:
        return

    best_fitness = fitness_fn(genome)

    for _ in range(config.cmaes_inner_generations):
        # Generate λ offspring by adding Gaussian noise
        noise = np.random.randn(lam, n) * sigma
        offspring_weights = theta + noise

        # Evaluate offspring
        fitnesses = []
        for w in offspring_weights:
            _set_weights(genome, w)
            fitnesses.append(fitness_fn(genome))

        best_idx = int(np.argmax(fitnesses))
        if fitnesses[best_idx] > best_fitness:
            best_fitness = fitnesses[best_idx]
            theta = offspring_weights[best_idx]

        # Adapt sigma (1/5 success rule)
        success_rate = sum(f > best_fitness for f in fitnesses) / lam
        if success_rate > 0.2:
            sigma *= 1.2
        else:
            sigma *= 0.82

    _set_weights(genome, theta)
    genome.fitness = best_fitness


# ---------------------------------------------------------------------------
# Mollifier-based Gradient Optimizer (Evolutionary Strategies / NES)
# ---------------------------------------------------------------------------

class NESOptimizer:
    """
    Natural Evolution Strategies (NES) Optimizer.
    Implemented as a 'mollifier' on the non-differentiable fitness landscape.
    """
    def __init__(self, config: NEATConfig, sigma: float = 0.05, lr: float = 0.01):
        self.config = config
        self.sigma = sigma  # Mollifier width (kernel size)
        self.lr = lr

    def compute_gradient(
        self,
        genome: Genome,
        fitness_fn_batch,  # Function that takes list of weight vectors and returns list of fitnesses
        n_samples: int = 64
    ) -> np.ndarray:
        """
        Estimate the gradient of the mollified fitness function at the current weights.
        """
        theta = _get_weights(genome)
        n_params = len(theta)
        if n_params == 0:
            return np.zeros(0)

        # 1. Sample perturbations (Antithetic Sampling for variance reduction)
        half_samples = n_samples // 2
        eps = np.random.randn(half_samples, n_params)
        eps = np.concatenate([eps, -eps], axis=0) # Total n_samples

        # 2. Evaluate all perturbed weight vectors
        perturbed_weights = theta + eps * self.sigma
        fitnesses = fitness_fn_batch(perturbed_weights)
        fitnesses = (fitnesses - np.mean(fitnesses)) / (np.std(fitnesses) + 1e-8) # Normalize

        # 3. Calculate the gradient estimate
        # Grad = E[ fitness(theta + eps*sigma) * eps / sigma ]
        gradient = np.dot(eps.T, fitnesses) / (n_samples * self.sigma)
        return gradient

    def step(self, genome: Genome, gradient: np.ndarray) -> None:
        """Apply the computed gradient and update genome weights."""
        theta = _get_weights(genome)
        new_theta = theta + self.lr * gradient
        _set_weights(genome, new_theta)


# ---------------------------------------------------------------------------
# Experimental: Backprop (JAX auto-diff) — not wired into training loop
# ---------------------------------------------------------------------------

def backprop(
    genome: Genome,
    obs_batch: np.ndarray,
    target_batch: np.ndarray,
    config: NEATConfig,
) -> None:
    """
    Backprop-NEAT: use JAX gradients to update weights of a fixed-topology
    genome supervised by a reference policy (e.g. the internal built-in AI).

    Parameters
    ----------
    genome        : genome whose weights are updated in-place
    obs_batch     : observations collected from the environment
    target_batch  : target actions (e.g. produced by the built-in AI)
    config        : NEATConfig
    """
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        # Fall back to random perturbation if JAX unavailable
        random_perturbation(genome, config)
        return

    from .network import NetworkEvaluator

    params = genome.to_network_params()
    if params is None:
        return

    evaluator = NetworkEvaluator(config, use_jax=True)

    # Represent weights as a flat vector for gradient computation
    wm_init = params["weight_matrix"].copy()
    act_ids = jnp.array(params["act_fn_ids"])
    topo    = jnp.array(params["topo_order"])
    obs_j   = jnp.array(obs_batch, dtype=jnp.float32)
    tgt_j   = jnp.array(target_batch, dtype=jnp.float32)

    def loss_fn(wm_flat):
        wm = wm_flat.reshape(wm_init.shape)
        # Vectorised forward over the batch
        preds = jax.vmap(
            lambda obs: evaluator._jit_forward(wm, act_ids, topo, obs)
        )(obs_j)
        # Binary cross-entropy
        preds_clipped = jnp.clip(preds, 1e-7, 1.0 - 1e-7)
        return -jnp.mean(
            tgt_j * jnp.log(preds_clipped)
            + (1.0 - tgt_j) * jnp.log(1.0 - preds_clipped)
        )

    wm_flat = jnp.array(wm_init.flatten())
    grad_fn = jax.jit(jax.grad(loss_fn))

    lr = config.backprop_lr
    for _ in range(config.backprop_steps):
        grad = grad_fn(wm_flat)
        wm_flat = wm_flat - lr * grad

    # Write updated weights back to genome
    wm_updated = np.array(wm_flat).reshape(wm_init.shape)
    for conn in genome.connections.values():
        if conn.enabled and conn.out_node < config.max_nodes and conn.in_node < config.max_nodes:
            conn.weight = float(wm_updated[conn.out_node, conn.in_node])
        backprop(genome_or_list, obs_batch, target_batch, config)

    else:
        raise ValueError(f"Unknown weight_optimizer: '{strategy}'")
