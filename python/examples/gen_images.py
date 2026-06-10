"""Generate all result images for the README."""
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.moead_lna import MOEADLNA
from problems.dtlz import dtlz2, dtlz7, idtlz2
from plots.visualization import plot_pareto_front, plot_convergence
from metrics.quality import inverted_generational_distance

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "images")
os.makedirs(OUT, exist_ok=True)

def gen_pf(name, n_obj, n_points=1000):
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


def run_one(name, fn, n_obj, n_var, n_pop, n_gen, t_on, t_off, T, c, phi, delta_r, delta_c):
    algo = MOEADLNA(
        n_obj=n_obj, n_pop=n_pop, n_gen=n_gen,
        t_on=t_on, t_off=t_off, delta=0.9, nr=2,
        T=T, c=c, phi=phi, delta_r=delta_r, delta_c=delta_c,
        seed=42, verbose=False,
    )
    problem = lambda x, _n=n_obj, _f=fn: _f(x, _n)
    pf = gen_pf(name, n_obj)
    result = algo.solve(problem=problem, n_var=n_var,
                        lower=np.zeros(n_var), upper=np.ones(n_var), pf_true=pf)
    igd = inverted_generational_distance(np.array(result["archive"]), pf)
    print(f"  {name}: Archive={len(result['archive'])} | IGD={igd:.6f}")
    return result, pf


# DTLZ2 — 3 obj, 300 gen, standard params
print("=== DTLZ2 ===")
res2, pf2 = run_one("DTLZ2", dtlz2, 3, 10, 120, 300, 50, 200, 12, 2, 0.07, 0.6, 0.6)
plot_pareto_front(np.array(res2["archive"]), pf_true=pf2,
                  title="MOEA/D-LNA on DTLZ2",
                  save_path=os.path.join(OUT, "DTLZ2_pareto.png"))
if res2["history"].get("igd"):
    plot_convergence(res2["history"], title="Convergence on DTLZ2",
                     save_path=os.path.join(OUT, "DTLZ2_convergence.png"))

# DTLZ7 — 3 obj, 100 gen (10k FE), recommended LNA params
print("=== DTLZ7 ===")
res7, pf7 = run_one("DTLZ7", dtlz7, 3, 10, 100, 100, 30, 90, 3, 2, 0.07, 0.6, 0.6)
plot_pareto_front(np.array(res7["archive"]), pf_true=pf7,
                  title="MOEA/D-LNA on DTLZ7",
                  save_path=os.path.join(OUT, "DTLZ7_pareto.png"))
if res7["history"].get("igd"):
    plot_convergence(res7["history"], title="Convergence on DTLZ7",
                     save_path=os.path.join(OUT, "DTLZ7_convergence.png"))

# IDTLZ2 — 3 obj, 300 gen, standard params
print("=== IDTLZ2 ===")
res_i2, pf_i2 = run_one("IDTLZ2", idtlz2, 3, 10, 120, 300, 50, 200, 12, 2, 0.07, 0.6, 0.6)
plot_pareto_front(np.array(res_i2["archive"]), pf_true=pf_i2,
                  title="MOEA/D-LNA on IDTLZ2",
                  save_path=os.path.join(OUT, "IDTLZ2_pareto.png"))
if res_i2["history"].get("igd"):
    plot_convergence(res_i2["history"], title="Convergence on IDTLZ2",
                     save_path=os.path.join(OUT, "IDTLZ2_convergence.png"))

print("\nAll images generated in:", OUT)
