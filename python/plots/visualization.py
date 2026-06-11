"""
Plotting utilities for MOEA/D-LNA results.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D


def plot_pareto_front(
    front: np.ndarray,
    pf_true: np.ndarray = None,
    title: str = "Pareto Front",
    label: str = "MOEA/D-LNA",
    save_path: str = None,
    show: bool = False,
    max_points: int = 500,
):
    front = np.atleast_2d(front)
    M = front.shape[1]

    # Subsample if too many points for cleaner visualization
    if len(front) > max_points:
        idx = np.linspace(0, len(front) - 1, max_points, dtype=int)
        front_plot = front[idx]
    else:
        front_plot = front

    fig = plt.figure(figsize=(10, 8))

    if M == 2:
        ax = fig.add_subplot(111)
        if pf_true is not None:
            pf_true = np.atleast_2d(pf_true)
            ax.scatter(pf_true[:, 0], pf_true[:, 1], c="lightgray", s=5, alpha=0.3, label="True PF")
        ax.scatter(front_plot[:, 0], front_plot[:, 1], c="red", s=20, edgecolors="black",
                   linewidth=0.3, alpha=0.8, label=label)
        ax.set_xlabel("$f_1$", fontsize=14)
        ax.set_ylabel("$f_2$", fontsize=14)
        ax.legend()
    elif M == 3:
        ax = fig.add_subplot(111, projection="3d")
        if pf_true is not None:
            pf_true = np.atleast_2d(pf_true)
            if len(pf_true) > 800:
                pf_idx = np.linspace(0, len(pf_true) - 1, 800, dtype=int)
                pf_plot = pf_true[pf_idx]
            else:
                pf_plot = pf_true
            ax.scatter(pf_plot[:, 0], pf_plot[:, 1], pf_plot[:, 2],
                       c="lightgray", s=5, alpha=0.3, label="True PF")
        ax.scatter(front_plot[:, 0], front_plot[:, 1], front_plot[:, 2],
                   c="red", s=20, edgecolors="black", linewidth=0.3, alpha=0.8, label=label)
        ax.set_xlabel("$f_1$", fontsize=12)
        ax.set_ylabel("$f_2$", fontsize=12)
        ax.set_zlabel("$f_3$", fontsize=12)
        ax.legend()
    else:
        n_plots = min(M, 6)
        n_cols = min(3, n_plots)
        n_rows = int(np.ceil(n_plots / n_cols))
        for i in range(1, n_plots):
            ax = fig.add_subplot(n_rows, n_cols, i)
            ax.scatter(front_plot[:, 0], front_plot[:, i], c="red", s=10, alpha=0.7)
            ax.set_xlabel("$f_1$")
            ax.set_ylabel(f"$f_{i+1}$")

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_convergence(
    history: dict,
    title: str = "Convergence",
    save_path: str = None,
):
    fig, ax = plt.subplots(figsize=(10, 6))

    if "igd" in history and len(history["igd"]) > 0:
        ax.plot(history["generation"], history["igd"], "b-", linewidth=2, label="IGD")

    ax.set_xlabel("Generation", fontsize=14)
    ax.set_ylabel("IGD", fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_weight_vectors(
    weights: np.ndarray,
    save_path: str = None,
):
    M = weights.shape[1]
    fig = plt.figure(figsize=(10, 8))

    if M == 2:
        ax = fig.add_subplot(111)
        ax.scatter(weights[:, 0], weights[:, 1], c="blue", s=20, alpha=0.7)
        ax.set_xlabel("$w_1$", fontsize=14)
        ax.set_ylabel("$w_2$", fontsize=14)
        ax.set_title("Weight Vectors", fontsize=16)
    elif M == 3:
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(weights[:, 0], weights[:, 1], weights[:, 2], c="blue", s=20, alpha=0.7)
        ax.set_xlabel("$w_1$", fontsize=12)
        ax.set_ylabel("$w_2$", fontsize=12)
        ax.set_zlabel("$w_3$", fontsize=12)
        ax.set_title("Weight Vectors", fontsize=16)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_comparison(
    front_lna: np.ndarray,
    front_original: np.ndarray,
    pf_true: np.ndarray = None,
    problem_name: str = "Problem",
    save_path: str = None,
    max_points: int = 500,
):
    front_lna = np.atleast_2d(front_lna)
    front_original = np.atleast_2d(front_original)
    M = front_lna.shape[1]

    def subsample(f, n):
        if len(f) > n:
            idx = np.linspace(0, len(f) - 1, n, dtype=int)
            return f[idx]
        return f

    fig = plt.figure(figsize=(16, 7))

    if M == 3:
        # True PF
        if pf_true is not None:
            pf_true = np.atleast_2d(pf_true)
            pf_plot = subsample(pf_true, 800)

        ax1 = fig.add_subplot(121, projection="3d")
        if pf_true is not None:
            ax1.scatter(pf_plot[:, 0], pf_plot[:, 1], pf_plot[:, 2],
                        c="lightgray", s=5, alpha=0.3, label="True PF")
        lna_plot = subsample(front_lna, max_points)
        ax1.scatter(lna_plot[:, 0], lna_plot[:, 1], lna_plot[:, 2],
                    c="red", s=20, edgecolors="black", linewidth=0.3, alpha=0.8, label="MOEA/D-LNA")
        ax1.set_xlabel("$f_1$", fontsize=11)
        ax1.set_ylabel("$f_2$", fontsize=11)
        ax1.set_zlabel("$f_3$", fontsize=11)
        ax1.set_title("MOEA/D-LNA", fontsize=14)
        ax1.legend(fontsize=9)

        ax2 = fig.add_subplot(122, projection="3d")
        if pf_true is not None:
            ax2.scatter(pf_plot[:, 0], pf_plot[:, 1], pf_plot[:, 2],
                        c="lightgray", s=5, alpha=0.3, label="True PF")
        orig_plot = subsample(front_original, max_points)
        ax2.scatter(orig_plot[:, 0], orig_plot[:, 1], orig_plot[:, 2],
                    c="blue", s=20, edgecolors="black", linewidth=0.3, alpha=0.8, label="MOEA/D Original")
        ax2.set_xlabel("$f_1$", fontsize=11)
        ax2.set_ylabel("$f_2$", fontsize=11)
        ax2.set_zlabel("$f_3$", fontsize=11)
        ax2.set_title("MOEA/D Original", fontsize=14)
        ax2.legend(fontsize=9)
    else:
        ax1 = fig.add_subplot(121)
        if pf_true is not None:
            pf_true = np.atleast_2d(pf_true)
            ax1.scatter(pf_true[:, 0], pf_true[:, 1], c="lightgray", s=5, alpha=0.3, label="True PF")
        lna_plot = subsample(front_lna, max_points)
        ax1.scatter(lna_plot[:, 0], lna_plot[:, 1], c="red", s=20, alpha=0.8, label="MOEA/D-LNA")
        ax1.set_xlabel("$f_1$", fontsize=12)
        ax1.set_ylabel("$f_2$", fontsize=12)
        ax1.set_title("MOEA/D-LNA", fontsize=14)
        ax1.legend()

        ax2 = fig.add_subplot(122)
        if pf_true is not None:
            ax2.scatter(pf_true[:, 0], pf_true[:, 1], c="lightgray", s=5, alpha=0.3, label="True PF")
        orig_plot = subsample(front_original, max_points)
        ax2.scatter(orig_plot[:, 0], orig_plot[:, 1], c="blue", s=20, alpha=0.8, label="MOEA/D Original")
        ax2.set_xlabel("$f_1$", fontsize=12)
        ax2.set_ylabel("$f_2$", fontsize=12)
        ax2.set_title("MOEA/D Original", fontsize=14)
        ax2.legend()

    plt.suptitle(f"{problem_name} — MOEA/D-LNA vs MOEA/D Original", fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_comparison_convergence(
    history_lna: dict,
    history_original: dict,
    problem_name: str = "Problem",
    save_path: str = None,
):
    fig, ax = plt.subplots(figsize=(10, 6))

    if history_lna.get("igd"):
        ax.plot(history_lna["generation"], history_lna["igd"],
                "r-", linewidth=2, label="MOEA/D-LNA")
    if history_original.get("igd"):
        ax.plot(history_original["generation"], history_original["igd"],
                "b--", linewidth=2, label="MOEA/D Original")

    ax.set_xlabel("Generation", fontsize=14)
    ax.set_ylabel("IGD", fontsize=14)
    ax.set_title(f"Convergence — {problem_name}", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
