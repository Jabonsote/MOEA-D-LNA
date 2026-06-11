"""Generate all result images for the README: MOEA/D-LNA vs MOEA/D Original."""
import numpy as np
import sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.moead_lna import MOEADLNA
from core.moead_original import MOEADOriginal
from problems.dtlz import dtlz2, dtlz7, idtlz2
from plots.visualization import (
    plot_pareto_front, plot_convergence,
    plot_comparison, plot_comparison_convergence,
)
from metrics.quality import inverted_generational_distance

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "images")
os.makedirs(OUT, exist_ok=True)


def gen_pf(name, n_obj, n_points=1500):
    rng = np.random.default_rng(42)
    if name == "DTLZ2":
        pf = rng.dirichlet(np.ones(n_obj), n_points)
        pf = pf / np.sqrt(np.sum(pf**2, axis=1, keepdims=True))
        return pf
    elif name == "DTLZ7":
        pf = np.zeros((n_points, n_obj))
        pf[:, :n_obj-1] = rng.random((n_points, n_obj-1))
        g = 1
        h = n_obj - np.sum(pf[:, :n_obj-1]/(1+g)*(1+np.sin(3*np.pi*pf[:, :n_obj-1])), axis=1)
        pf[:, n_obj-1] = (1+g)*h
        return pf
    elif name == "IDTLZ2":
        pf_base = rng.dirichlet(np.ones(n_obj), n_points)
        pf_base = pf_base / np.sqrt(np.sum(pf_base**2, axis=1, keepdims=True))
        return 1 - pf_base + np.max(pf_base, axis=1, keepdims=True)/2
    return None


def run_algo(AlgoClass, kwargs, fn, n_obj, n_var, pf):
    algo = AlgoClass(**kwargs)
    problem = lambda x, _n=n_obj, _f=fn: _f(x, _n)
    t0 = time.time()
    result = algo.solve(problem=problem, n_var=n_var,
                        lower=np.zeros(n_var), upper=np.ones(n_var), pf_true=pf)
    elapsed = time.time() - t0
    igd = inverted_generational_distance(np.array(result["archive"]), pf)
    return result, igd, elapsed


# ============================================================
# DTLZ2 — 3 obj, N=200, 300 gen (60k FE)
# ============================================================
print("=" * 50)
print("DTLZ2 (3 objectives, 60,000 FE)")
print("=" * 50)
pf2 = gen_pf("DTLZ2", 3)
n_obj, n_var, n_pop, n_gen = 3, 10, 200, 300

res_lna2, igd_lna2, t_lna2 = run_algo(
    MOEADLNA,
    dict(n_obj=n_obj, n_pop=n_pop, n_gen=n_gen, t_on=50, t_off=200,
         delta=0.9, nr=2, T=20, c=2, phi=0.07, delta_r=0.6, delta_c=0.6,
         seed=42, verbose=False),
    dtlz2, n_obj, n_var, pf2,
)
res_orig2, igd_orig2, t_orig2 = run_algo(
    MOEADOriginal,
    dict(n_obj=n_obj, n_pop=n_pop, n_gen=n_gen, delta=0.9, nr=2, T=20,
         seed=42, verbose=False),
    dtlz2, n_obj, n_var, pf2,
)

print(f"  MOEA/D-LNA:    IGD={igd_lna2:.6f} | Archive={len(res_lna2['archive'])} | Time={t_lna2:.1f}s")
print(f"  MOEA/D Original: IGD={igd_orig2:.6f} | Archive={len(res_orig2['archive'])} | Time={t_orig2:.1f}s")

plot_pareto_front(np.array(res_lna2["archive"]), pf_true=pf2,
                  title="MOEA/D-LNA on DTLZ2", label="MOEA/D-LNA",
                  save_path=os.path.join(OUT, "DTLZ2_pareto_lna.png"))
plot_pareto_front(np.array(res_orig2["archive"]), pf_true=pf2,
                  title="MOEA/D Original on DTLZ2", label="MOEA/D Original",
                  save_path=os.path.join(OUT, "DTLZ2_pareto_original.png"))
plot_comparison(np.array(res_lna2["archive"]), np.array(res_orig2["archive"]),
                pf_true=pf2, problem_name="DTLZ2",
                save_path=os.path.join(OUT, "DTLZ2_comparison.png"))
plot_comparison_convergence(res_lna2["history"], res_orig2["history"],
                           problem_name="DTLZ2",
                           save_path=os.path.join(OUT, "DTLZ2_convergence.png"))

# ============================================================
# DTLZ7 — 3 obj, N=200, 200 gen (40k FE)
# ============================================================
print("\n" + "=" * 50)
print("DTLZ7 (3 objectives, 40,000 FE)")
print("=" * 50)
pf7 = gen_pf("DTLZ7", 3)
n_obj, n_var, n_pop, n_gen = 3, 10, 200, 200

res_lna7, igd_lna7, t_lna7 = run_algo(
    MOEADLNA,
    dict(n_obj=n_obj, n_pop=n_pop, n_gen=n_gen, t_on=30, t_off=180,
         delta=0.9, nr=2, T=5, c=2, phi=0.07, delta_r=0.6, delta_c=0.6,
         seed=42, verbose=False),
    dtlz7, n_obj, n_var, pf7,
)
res_orig7, igd_orig7, t_orig7 = run_algo(
    MOEADOriginal,
    dict(n_obj=n_obj, n_pop=n_pop, n_gen=n_gen, delta=0.9, nr=2, T=20,
         seed=42, verbose=False),
    dtlz7, n_obj, n_var, pf7,
)

print(f"  MOEA/D-LNA:    IGD={igd_lna7:.6f} | Archive={len(res_lna7['archive'])} | Time={t_lna7:.1f}s")
print(f"  MOEA/D Original: IGD={igd_orig7:.6f} | Archive={len(res_orig7['archive'])} | Time={t_orig7:.1f}s")

plot_pareto_front(np.array(res_lna7["archive"]), pf_true=pf7,
                  title="MOEA/D-LNA on DTLZ7", label="MOEA/D-LNA",
                  save_path=os.path.join(OUT, "DTLZ7_pareto_lna.png"))
plot_pareto_front(np.array(res_orig7["archive"]), pf_true=pf7,
                  title="MOEA/D Original on DTLZ7", label="MOEA/D Original",
                  save_path=os.path.join(OUT, "DTLZ7_pareto_original.png"))
plot_comparison(np.array(res_lna7["archive"]), np.array(res_orig7["archive"]),
                pf_true=pf7, problem_name="DTLZ7",
                save_path=os.path.join(OUT, "DTLZ7_comparison.png"))
plot_comparison_convergence(res_lna7["history"], res_orig7["history"],
                           problem_name="DTLZ7",
                           save_path=os.path.join(OUT, "DTLZ7_convergence.png"))

# ============================================================
# IDTLZ2 — 3 obj, N=200, 300 gen (60k FE)
# ============================================================
print("\n" + "=" * 50)
print("IDTLZ2 (3 objectives, 60,000 FE)")
print("=" * 50)
pf_i2 = gen_pf("IDTLZ2", 3)
n_obj, n_var, n_pop, n_gen = 3, 10, 200, 300

res_lna_i2, igd_lna_i2, t_lna_i2 = run_algo(
    MOEADLNA,
    dict(n_obj=n_obj, n_pop=n_pop, n_gen=n_gen, t_on=50, t_off=200,
         delta=0.9, nr=2, T=20, c=2, phi=0.07, delta_r=0.6, delta_c=0.6,
         seed=42, verbose=False),
    idtlz2, n_obj, n_var, pf_i2,
)
res_orig_i2, igd_orig_i2, t_orig_i2 = run_algo(
    MOEADOriginal,
    dict(n_obj=n_obj, n_pop=n_pop, n_gen=n_gen, delta=0.9, nr=2, T=20,
         seed=42, verbose=False),
    idtlz2, n_obj, n_var, pf_i2,
)

print(f"  MOEA/D-LNA:    IGD={igd_lna_i2:.6f} | Archive={len(res_lna_i2['archive'])} | Time={t_lna_i2:.1f}s")
print(f"  MOEA/D Original: IGD={igd_orig_i2:.6f} | Archive={len(res_orig_i2['archive'])} | Time={t_orig_i2:.1f}s")

plot_pareto_front(np.array(res_lna_i2["archive"]), pf_true=pf_i2,
                  title="MOEA/D-LNA on IDTLZ2", label="MOEA/D-LNA",
                  save_path=os.path.join(OUT, "IDTLZ2_pareto_lna.png"))
plot_pareto_front(np.array(res_orig_i2["archive"]), pf_true=pf_i2,
                  title="MOEA/D Original on IDTLZ2", label="MOEA/D Original",
                  save_path=os.path.join(OUT, "IDTLZ2_pareto_original.png"))
plot_comparison(np.array(res_lna_i2["archive"]), np.array(res_orig_i2["archive"]),
                pf_true=pf_i2, problem_name="IDTLZ2",
                save_path=os.path.join(OUT, "IDTLZ2_comparison.png"))
plot_comparison_convergence(res_lna_i2["history"], res_orig_i2["history"],
                           problem_name="IDTLZ2",
                           save_path=os.path.join(OUT, "IDTLZ2_convergence.png"))

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)
print(f"{'Problem':<10} {'LNA IGD':<15} {'Original IGD':<15} {'Winner':<15}")
print("-" * 55)
for name, igd_l, igd_o in [
    ("DTLZ2", igd_lna2, igd_orig2),
    ("DTLZ7", igd_lna7, igd_orig7),
    ("IDTLZ2", igd_lna_i2, igd_orig_i2),
]:
    winner = "LNA" if igd_l < igd_o else "Original"
    print(f"{name:<10} {igd_l:<15.6f} {igd_o:<15.6f} {winner:<15}")

print(f"\nAll images saved to: {OUT}")
