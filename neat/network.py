"""
JAX-accelerated feed-forward network evaluation for NEAT genomes.

Design
------
* A single @jax.jit compiled function is shared by ALL genomes in the
  population.  The shapes are fixed (max_nodes × max_nodes), so JAX
  only traces / compiles once per session.

* make_forward(params) converts params to JAX arrays ONCE per genome
  (not on every step), then returns a lightweight closure that calls
  the compiled function.  This avoids per-step NumPy->JAX conversion
  overhead over a 3000-step episode.

* Falls back to NumPy transparently when JAX is not installed.

Activation function table
--------------------------
  0  identity     x
  1  tanh         tanh(x)
  2  relu         max(0, x)
  3  sigmoid      1 / (1 + exp(-x))
  4  sin          sin(x)
  5  abs          |x|
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Activation function registry (shared between NumPy and JAX paths)
# ---------------------------------------------------------------------------

ACT_FN_INDEX: Dict[str, int] = {
    "identity": 0,
    "tanh":     1,
    "relu":     2,
    "sigmoid":  3,
    "sin":      4,
    "abs":      5,
}

INDEX_TO_ACT: Dict[int, str] = {v: k for k, v in ACT_FN_INDEX.items()}

# ---------------------------------------------------------------------------
# NumPy activation helper
# ---------------------------------------------------------------------------

def _apply_act_numpy(x: float, act_name: str) -> float:
    if act_name == "tanh":     return float(np.tanh(x))
    if act_name == "relu":     return float(np.maximum(0.0, x))
    if act_name == "sigmoid":  return float(1.0 / (1.0 + np.exp(-np.clip(x, -500, 500))))
    if act_name == "sin":      return float(np.sin(x))
    if act_name == "abs":      return float(np.abs(x))
    return float(x)  # identity

# ---------------------------------------------------------------------------
# JAX availability check
# ---------------------------------------------------------------------------

try:
    import jax
    import jax.numpy as jnp
    _JAX_AVAILABLE = True
except ImportError:
    _JAX_AVAILABLE = False


# ---------------------------------------------------------------------------
# NetworkEvaluator
# ---------------------------------------------------------------------------

class NetworkEvaluator:
    """
    Wraps the compiled forward pass for a single NEAT network.

    Parameters
    ----------
    config : NEATConfig
        Must match the config used to build the genomes being evaluated.
    use_jax : bool
        Enable JAX acceleration.  Automatically disabled if JAX is not
        installed.
    """

    def __init__(self, config, use_jax: bool = True) -> None:
        self.config = config
        self.use_jax = use_jax and _JAX_AVAILABLE

        n_in   = config.n_inputs
        n_bias = config.n_bias         # 1 if use_bias else 0
        offset = config.output_offset  # n_inputs + n_bias

        # Fixed indices (same for every genome given this config)
        self._input_slice  = slice(0, n_in)
        self._bias_idx     = n_in if config.use_bias else None
        self._output_slice = slice(offset, offset + config.n_outputs)

        # Boolean skip-mask: True for nodes whose value is set externally
        # (inputs and bias) and must NOT be overwritten by the forward pass.
        skip_np = np.zeros(config.max_nodes, dtype=bool)
        skip_np[:n_in] = True
        if config.use_bias:
            skip_np[n_in] = True
        self._skip_np = skip_np

        if self.use_jax:
            self._skip_jax    = jnp.array(skip_np)
            self._out_jax     = jnp.arange(offset, offset + config.n_outputs)
            self._jit_forward = self._build_jax_forward()

    # ------------------------------------------------------------------
    # JAX compiled forward
    # ------------------------------------------------------------------

    def _build_jax_forward(self) -> Callable:
        """
        Build a single @jax.jit function parameterised by (wm, act_ids,
        topo_order, obs).  Compiled once; reused for the entire population.
        """
        skip_mask = self._skip_jax
        out_idx   = self._out_jax
        bias_idx  = self._bias_idx
        n_in      = self.config.n_inputs
        use_bias  = self.config.use_bias

        def _apply_act(x, act_id):
            return jax.lax.switch(
                act_id,
                [
                    lambda x: x,                         # 0 identity
                    jnp.tanh,                            # 1 tanh
                    lambda x: jnp.maximum(0.0, x),      # 2 relu
                    jax.nn.sigmoid,                      # 3 sigmoid
                    jnp.sin,                             # 4 sin
                    jnp.abs,                             # 5 abs
                ],
                x,
            )

        @jax.jit
        def forward(wm, act_ids, topo_order, obs):
            """
            wm         : (max_nodes, max_nodes) float32
            act_ids    : (max_nodes,)           int32
            topo_order : (max_nodes,)           int32  (-1 = padding)
            obs        : (n_inputs,)            float32
            returns    : (n_outputs,)           float32  — raw sigmoid outputs
            """
            node_vals = jnp.zeros(wm.shape[0])
            node_vals = node_vals.at[:n_in].set(obs)
            if use_bias:
                node_vals = node_vals.at[bias_idx].set(1.0)

            def step(node_vals, node_idx):
                # Clamp -1 padding to 0 so indexing is safe
                safe_idx = jnp.maximum(node_idx, 0)

                valid       = node_idx >= 0
                should_skip = skip_mask[safe_idx]
                do_compute  = jnp.logical_and(valid, ~should_skip)

                pre_act   = jnp.dot(wm[safe_idx], node_vals)
                activated = _apply_act(pre_act, act_ids[safe_idx])
                new_val   = jnp.where(do_compute, activated, node_vals[safe_idx])
                return node_vals.at[safe_idx].set(new_val), None

            node_vals, _ = jax.lax.scan(step, node_vals, topo_order)
            return node_vals[out_idx]

        return forward

    # ------------------------------------------------------------------
    # make_forward — per-genome closure
    # ------------------------------------------------------------------

    def make_forward(self, params: Optional[dict]) -> Callable:
        """
        Pre-convert genome params to JAX arrays once, then return a fast
        per-step callable  obs -> action_probs.

        Parameters
        ----------
        params : dict returned by Genome.to_network_params(), or None.

        Returns
        -------
        A callable (obs: np.ndarray) -> (n_outputs,) np.ndarray.
        For an invalid (cyclic) genome, returns a zero-action function.
        """
        if params is None:
            n_out = self.config.n_outputs

            def _null(obs):
                return np.zeros(n_out, dtype=np.float32)

            return _null

        if self.use_jax:
            wm_jax   = jnp.array(params["weight_matrix"])
            act_jax  = jnp.array(params["act_fn_ids"])
            topo_jax = jnp.array(params["topo_order"])
            _jit     = self._jit_forward

            def _fwd_jax(obs):
                result = _jit(
                    wm_jax, act_jax, topo_jax,
                    jnp.array(obs, dtype=jnp.float32)
                )
                return np.array(result, dtype=np.float32)

            return _fwd_jax

        # NumPy fallback
        wm       = params["weight_matrix"]
        act_ids  = params["act_fn_ids"]
        topo     = params["topo_order"]
        skip     = self._skip_np
        out_sl   = self._output_slice
        n_in     = self.config.n_inputs
        bias_idx = self._bias_idx
        use_bias = self.config.use_bias

        def _fwd_numpy(obs):
            node_vals = np.zeros(wm.shape[0], dtype=np.float32)
            node_vals[:n_in] = obs
            if use_bias:
                node_vals[bias_idx] = 1.0

            for node_idx in topo:
                if node_idx < 0:
                    break
                if node_idx >= wm.shape[0]:  # safety: node beyond matrix size
                    continue
                if skip[node_idx]:
                    continue
                pre_act = float(np.dot(wm[node_idx], node_vals))
                act_name = INDEX_TO_ACT.get(int(act_ids[node_idx]), "identity")
                node_vals[node_idx] = _apply_act_numpy(pre_act, act_name)

            return node_vals[out_sl].copy()

        return _fwd_numpy
