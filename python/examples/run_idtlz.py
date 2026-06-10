"""
Example: Run MOEA/D-LNA on IDTLZ2 (inverted) to demonstrate adaptation.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.moead_lna import MOEADLNA
from problems.dtlz import idtlz2, DTLZ_FUNCTIONS
from metrics.quality import inverted_generational_distance
from plots.visualization import plot_pareto_front, plot_convergence, plot_weight_vectors


def main():
    n_obj = 3
    n_var = 10
    n_pop = 120
    n_gen = 300

    def problem_fn(x):
        return idtlz2(x, n_obj)

    lower = np.zeros(n_var)
    upper = np.ones(n_var)

    print("Running MOEA/D-LNA on IDTLZ2 (Inverted DTLZ2)...")
    print(f"  Objectives: {n_obj}, Variables: {n_var}")
    print(f"  Population: {n_pop}, Generations: {n_gen}")

    algo = MOEADLNA(
        n_obj=n_obj,
        n_pop=n_pop,
        n_gen=n_gen,
        t_on=30,
        t_off=250,
        delta=0.9,
        nr=2,
        seed=42,
        verbose=True,
    )

    result = algo.solve(
        problem=problem_fn,
        n_var=n_var,
        lower=lower,
        upper=upper,
    )

    archive_objs = result["archive"]
    print(f"\nResults:")
    print(f"  Archive size: {len(archive_objs)}")
    print(f"  Final weights: {result['weights'].shape}")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "images")
    os.makedirs(out_dir, exist_ok=True)

    plot_pareto_front(
        np.atleast_2d(archive_objs),
        title="MOEA/D-LNA on IDTLZ2 (Inverted PF)",
        save_path=os.path.join(out_dir, "IDTLZ2_pareto.png"),
    )

    plot_weight_vectors(
        result["weights"],
        save_path=os.path.join(out_dir, "IDTLZ2_weights.png"),
    )

    if len(result["history"].get("igd", [])) > 0:
        plot_convergence(
            result["history"],
            title="Convergence on IDTLZ2",
            save_path=os.path.join(out_dir, "IDTLZ2_convergence.png"),
        )

    print(f"  Plots saved to {out_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
