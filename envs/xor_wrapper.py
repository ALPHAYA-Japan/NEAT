"""
XOR benchmark wrapper for NEAT.

Not a gym environment — XOR is a pure function over 4 input patterns.
This wrapper provides the same interface as the gym wrappers so the
training loop can call evaluate_genome() uniformly.

Fitness definition (standard NEAT-XOR):
    error   = sum over all 4 patterns of (output − target)²
    fitness = (4 − error)²        range [0, 16]
    "solved" threshold ≈ 15.9  (error < ~0.05 per pattern)

Node layout for this environment:
    n_inputs  = 2  (input_a, input_b)
    n_outputs = 1  (XOR result)
    use_bias  = True  (bias node at index 2, output node at index 3)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


# XOR truth table: [[input_a, input_b, target], ...]
XOR_PATTERNS: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)


class XORWrapper:
    """Evaluation harness for NEAT genomes on the XOR benchmark."""

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate_genome(self, fwd, **kwargs) -> float:
        """
        Evaluate a forward function on all 4 XOR patterns.

        Returns
        -------
        fitness : float in [0, 16].
            Perfect solution scores 16.0; "solved" threshold is >= 15.9.
        """
        total_error = 0.0
        for row in XOR_PATTERNS:
            obs = row[:2]
            target = float(row[2])
            out = fwd(obs)
            pred = float(np.clip(out[0], 0.0, 1.0))
            total_error += (pred - target) ** 2
        return float((4.0 - total_error) ** 2)

    # ------------------------------------------------------------------
    # Diagnostic helpers
    # ------------------------------------------------------------------

    def evaluate_truth_table(self, fwd) -> List[Tuple[float, float, float, float, bool]]:
        """
        Return (a, b, target, predicted, correct) for every pattern.
        "correct" means round(predicted) == target.
        """
        results = []
        for row in XOR_PATTERNS:
            a, b, target = float(row[0]), float(row[1]), float(row[2])
            out = fwd(np.array([a, b], dtype=np.float32))
            pred = float(out[0])
            correct = abs(round(pred) - target) < 0.01
            results.append((a, b, target, pred, correct))
        return results

    # ------------------------------------------------------------------
    # Visualisation for evaluate_env.py
    # ------------------------------------------------------------------

    def record_visualization(self, fwd):
        """
        Build and return a matplotlib Figure showing the truth table
        with colour-coded rows (green = correct, red = wrong).

        Called by evaluate_env.py; saves the figure as a PNG.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = self.evaluate_truth_table(fwd)
        fitness = self.evaluate_genome(fwd)
        n_correct = sum(1 for r in rows if r[4])

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.axis("off")

        col_labels = ["A", "B", "Target", "Predicted", "Correct?"]
        table_data = [
            [
                str(int(r[0])),
                str(int(r[1])),
                str(int(r[2])),
                f"{r[3]:.4f}",
                "✓" if r[4] else "✗",
            ]
            for r in rows
        ]

        tbl = ax.table(
            cellText=table_data,
            colLabels=col_labels,
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(12)
        tbl.scale(1, 2)

        for i, row in enumerate(rows):
            colour = "#d4edda" if row[4] else "#f8d7da"
            for j in range(len(col_labels)):
                tbl[(i + 1, j)].set_facecolor(colour)

        ax.set_title(
            f"XOR Truth Table  |  {n_correct}/4 correct  |  fitness = {fitness:.4f} / 16.0",
            fontsize=13,
            pad=20,
        )
        fig.tight_layout()
        return fig

    def close(self) -> None:
        pass
