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
    save_path: str = None,
    show: bool = False,
):
    front = np.atleast_2d(front)
    M = front.shape[1]

    fig = plt.figure(figsize=(10, 8))

    if M == 2:
        ax = fig.add_subplot(111)
        if pf_true is not None:
            ax.scatter(pf_true[:, 0], pf_true[:, 1], c="lightgray", s=10, alpha=0.5, label="True PF")
        ax.scatter(front[:, 0], front[:, 1], c="red", s=30, edgecolors="black", linewidth=0.5, label="MOEA/D-LNA")
        ax.set_xlabel("$f_1$", fontsize=14)
        ax.set_ylabel("$f_2$", fontsize=14)
        ax.legend()
    elif M == 3:
        ax = fig.add_subplot(111, projection="3d")
        if pf_true is not None:
            ax.scatter(pf_true[:, 0], pf_true[:, 1], pf_true[:, 2], c="lightgray", s=10, alpha=0.5, label="True PF")
        ax.scatter(front[:, 0], front[:, 1], front[:, 2], c="red", s=30, edgecolors="black", linewidth=0.5, label="MOEA/D-LNA")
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
            ax.scatter(front[:, 0], front[:, i], c="red", s=10, alpha=0.7)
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
