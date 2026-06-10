"""
Example: Running MOEA/D-LNA on DTLZ2 and DTLZ7 problems.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.moead_lna import MOEADLNA
from problems.dtlz import dtlz2, dtlz7, DTLZ_FUNCTIONS
from metrics.quality import inverted_generational_distance, hypervolume
from plots.visualization import plot_pareto_front, plot_convergence


def create_problem_wrapper(func, n_obj):
    def wrapper(x):
        return func(x, n_obj)

    wrapper.__name__ = func.__name__
    return wrapper


def generate_true_pf(name, n_obj, n_points=1000):
    """Generate true Pareto front for common problems using known structure."""
    if name == "DTLZ2":
        pf = np.zeros((n_points, n_obj))
        rng = np.random.default_rng(42)
        for i in range(n_points):
            r = rng.dirichlet(np.ones(n_obj))
            pf[i] = r / np.sqrt(np.sum(r ** 2))
        return pf
    elif name == "DTLZ7":
        pf = np.zeros((n_points, n_obj))
        pf[:, : n_obj - 1] = np.random.rand(n_points, n_obj - 1)
        g = 1
        h = n_obj - np.sum(pf[:, : n_obj - 1] / (1 + g) * (1 + np.sin(3 * np.pi * pf[:, : n_obj - 1])), axis=1)
        pf[:, n_obj - 1] = (1 + g) * h
        return pf
    return None


def main():
    print("=" * 60)
    print("MOEA/D-LNA Example")
    print("=" * 60)

    configs = [
        {"name": "DTLZ2", "n_obj": 3, "n_var": 10, "n_pop": 120, "n_gen": 300},
        {"name": "DTLZ7", "n_obj": 3, "n_var": 10, "n_pop": 120, "n_gen": 300},
    ]

    for cfg in configs:
        print(f"\n--- Running on {cfg['name']} ({cfg['n_obj']} objectives) ---")

        func = DTLZ_FUNCTIONS[cfg["name"]]
        problem_fn = create_problem_wrapper(func, cfg["n_obj"])

        lower = np.zeros(cfg["n_var"])
        upper = np.ones(cfg["n_var"])

        algo = MOEADLNA(
            n_obj=cfg["n_obj"],
            n_pop=cfg["n_pop"],
            n_gen=cfg["n_gen"],
            t_on=50,
            t_off=200,
            delta=0.9,
            nr=2,
            seed=42,
            verbose=True,
        )

        result = algo.solve(
            problem=problem_fn,
            n_var=cfg["n_var"],
            lower=lower,
            upper=upper,
        )

        archive_objs = result["archive"]
        print(f"  Archive size: {len(archive_objs)}")
        print(f"  Population size: {len(result['population'])}")

        pf_true = generate_true_pf(cfg["name"], cfg["n_obj"])
        if pf_true is not None and len(archive_objs) > 0:
            igd = inverted_generational_distance(
                np.atleast_2d(archive_objs),
                np.atleast_2d(pf_true),
            )
            print(f"  IGD: {igd:.6f}")

        # Save plots
        out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "images")
        os.makedirs(out_dir, exist_ok=True)

        plot_pareto_front(
            np.atleast_2d(archive_objs),
            pf_true=np.atleast_2d(pf_true) if pf_true is not None else None,
            title=f"MOEA/D-LNA on {cfg['name']}",
            save_path=os.path.join(out_dir, f"{cfg['name']}_pareto.png"),
        )

        if len(result["history"].get("igd", [])) > 0:
            plot_convergence(
                result["history"],
                title=f"Convergence on {cfg['name']}",
                save_path=os.path.join(out_dir, f"{cfg['name']}_convergence.png"),
            )

        print(f"  Plots saved to {out_dir}")

    print("\nDone!")


if __name__ == "__main__":
    main()
