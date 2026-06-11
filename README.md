# MOEA/D-LNA

**Multi-Objective Evolutionary Algorithm based on Decomposition with Local Neighborhood Adaptation of Weight Vectors**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org)
[![MATLAB](https://img.shields.io/badge/MATLAB-R2018a%2B-orange)](https://www.mathworks.com)
[![PlatEMO](https://img.shields.io/badge/PlatEMO-4.0%2B-green)](https://github.com/BIMK/PlatEMO)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![CEC 2021](https://img.shields.io/badge/IEEE%20CEC-2021-red)](https://doi.org/10.1109/CEC45853.2021.9504688)

## Overview

**MOEA/D-LNA** is an adaptive decomposition-based multi-objective evolutionary algorithm that dynamically adjusts weight vectors during the search process. Unlike standard MOEA/D which uses fixed uniform weights, MOEA/D-LNA identifies and reallocates weights from empty regions toward promising areas of the Pareto front through a local neighborhood analysis mechanism.

### Key Innovations

- **Local Neighborhood Analysis** — Identifies weight vectors whose neighborhoods (in the archive of non-dominated solutions) are empty
- **Cone-Based Weight Generation** — Creates new weight vectors within a cone of preference around promising directions
- **Dynamic Normalization** — Adjusts objective scales as the population converges, improving association accuracy
- **MDP Stagnation Detection** — Median Dispersion of Population metric triggers adaptation only when evolution stagnates (MDP ≤ 0.01)
- **External Archive** — Maintains non-dominated solutions to guide the weight adaptation process
- **Riesz s-Energy Initialization** — Generates more uniformly distributed initial weights than Das-Dennis for arbitrary population sizes

### When to Use MOEA/D-LNA

| Problem Type | MOEA/D-LNA Performance |
|---|---|
| Regular PFs (DTLZ1, DTLZ2) | Competitive with standard MOEA/D |
| Disconnected PFs (DTLZ7) | **Significantly better** — best IGD results in 3-10 objectives |
| Inverted PFs (IDTLZ1, IDTLZ2) | **Significantly better** — excels in high dimensions |
| Irregular/Complex PFs | **Highly effective** — adapts weights to match PF shape |

> See [MOEA/D Original vs MOEA/D-LNA](#moead-original-vs-moead-lna-structural-differences) for detailed comparison and [DTLZ7 Configuration Guide](#dtlz7-configuration-guide) for recommended parameters.

## Repository Structure

```
MOEA-D-LNA/
├── python/                 # Python implementation
│   ├── core/               # Main algorithm (MOEADLNA, Population, Archive)
│   ├── utils/              # Weight generation, operators, normalization, MDP, cone generator
│   ├── problems/           # DTLZ, IDTLZ, ZDT test suites
│   ├── metrics/            # IGD, GD, Hypervolume
│   ├── plots/              # Pareto front and convergence visualization
│   └── examples/           # Runnable example scripts
├── matlab/                 # MATLAB / PlatEMO implementation
│   ├── MOEADLNA.m          # PlatEMO-compatible algorithm class
│   ├── UpdateArchive.m     # External archive management
│   ├── AdaptWeights.m      # Weight adaptation with cone generation
│   ├── MDP.m               # Stagnation detection metric
│   └── problems/           # Problem definitions
├── tests/                  # Python test suite (pytest)
├── docs/
│   └── images/             # Generated result plots
├── README.md
├── LICENSE
├── requirements.txt
└── paper_reference.bib
```

## Quick Start

### Python

```bash
pip install -r requirements.txt

# Run on DTLZ2 and DTLZ7
python python/examples/run_dtlz.py

# Run on IDTLZ2 (inverted PF)
python python/examples/run_idtlz.py

# Compare with standard MOEA/D
python python/examples/run_comparison.py
```

```python
from core.moead_lna import MOEADLNA
from problems.dtlz import dtlz7
import numpy as np

algo = MOEADLNA(n_obj=3, n_pop=120, n_gen=300)
result = algo.solve(problem=lambda x: dtlz7(x, 3),
                    n_var=10,
                    lower=np.zeros(10),
                    upper=np.ones(10))
print(f"Archive size: {len(result['archive'])}")
```

### MATLAB / PlatEMO

1. Copy the `matlab/` folder into `PlatEMO/PlatEMO/Algorithms/Multi-objective optimization/MOEADLNA/`
2. Run PlatEMO and select `MOEADLNA` from the algorithm list
3. Or programmatically:

```matlab
Algorithm = MOEADLNA('parameter', {50, 200, 0.9, 2});
Problem = DTLZ2('M', 3, 'D', 10);
Algorithm.Solve(Problem);
```

## Parameter Reference

| Parameter | Default | Description |
|---|---|---|
| `n_pop` | 120 | Population size |
| `n_gen` | 300 | Maximum generations |
| `t_on` | 50 | First generation for weight adaptation |
| `t_off` | 200 | Last generation for weight adaptation |
| `delta` | 0.9 | Probability of neighborhood mating |
| `nr` | 2 | Max replacements per offspring |
| `T` | n_pop/10 | Neighborhood size |
| `c` | 2 | Multiplier for weight generation (new weights per promising solution) |
| `phi` | 0.07 | Cone angle for preference cone (radians) |
| `delta_r` | 0.6 | Redistribution probability for padding |
| `delta_c` | 0.6 | Elimination probability for empty weights |
| `crossover_eta` | 20 | SBX distribution index |
| `mutation_eta` | 20 | Polynomial mutation index |

## MOEA/D Original vs MOEA/D-LNA: Structural Differences

The fundamental difference between **MOEA/D (Zhang & Li 2007)** and **MOEA/D-LNA (Junqueira et al. 2022)** lies in the ability to adapt weight vectors to the geometry of the Pareto front (PF).

### Architectural Comparison

| Feature | MOEA/D Original | MOEA/D-LNA |
|---|---|---|
| **Weight Initialization** | Das-Dennis simplex-lattice (fixed count via H) | Riesz s-Energy (flexible, uniform on simplex) |
| **Weight Vectors** | Static — fixed for entire run | Adaptive — reallocated during evolution |
| **Normalization** | Basic or none | Dynamic ideal/nadir tracking with α(t) scaling |
| **External Archive** | Not used (or passive storage) | Active — guides weight adaptation |
| **Stagnation Detection** | None (linear progression) | MDP metric (triggers adaptation at ≤ 0.01) |
| **Parent Selection** | δ-probability neighborhood or global | Same, plus cone-based exploration around archive |
| **Replacement** | Fixed nr limit | nr limit + weight reallocation |
| **Weight Generation** | Das-Dennis only | Riesz s-Energy + cone-based adaptive generation |

### When Each Algorithm Excels

| Problem Type | Better Choice | Reason |
|---|---|---|
| **Regular PFs** (DTLZ1, DTLZ2) | MOEA/D Original (sufficient) | Uniform initial weights already match PF geometry |
| **Disconnected PFs** (DTLZ7) | **MOEA/D-LNA** | Eliminates empty-region weights, concentrates on islands |
| **Inverted PFs** (IDTLZ1, IDTLZ2) | **MOEA/D-LNA** | Adapts weights to rotated/inverted geometry |
| **Irregular PFs** (WFG1-3) | **MOEA/D-LNA** | Archive-guided adaptation handles irregularities |
| **Scaled Objectives** (WFG series) | **MOEA/D-LNA** | Dynamic normalization adjusts for disparate scales |

### Key Algorithmic Differences

**1. Weight Vector Management**
- *MOEA/D:* Das-Dennis generates structured weights at initialization; they remain fixed. Empty regions of the PF waste population slots.
- *MOEA/D-LNA:* Periodically identifies empty-region weights (via cosine angle analysis) and redistributes them to promising archive regions using cone generation.

**2. Dynamic Normalization**
- *MOEA/D:* Uses static ideal/nadir estimates or min-max from initial population.
- *MOEA/D-LNA:* Updates Z and Znad every generation with α(t) scaling to avoid early instability.

**3. Stagnation-Triggered Adaptation**
- *MOEA/D:* Runs until termination with no mechanism to detect convergence.
- *MOEA/D-LNA:* MDP metric detects when local dispersion plateaus (≤ 0.01), triggering weight reallocation only when beneficial.

**4. Cone-Based Weight Generation**
- *MOEA/D:* No mechanism to generate weights in specific regions.
- *MOEA/D-LNA:* Generates new weights within a cone of angle φ around promising archive directions, concentrating the search on underexplored PF regions.

## DTLZ7 Configuration Guide

DTLZ7 has a **disconnected Pareto front** with 2^(m-1) isolated regions. Standard MOEA/D wastes population slots on empty gaps between islands, while MOEA/D-LNA adapts weights to concentrate on the actual islands.

### Recommended Parameters for DTLZ7

**Setup:** 40,000 evaluations (maxFE = 40,000), Population N = 200, Generations T_max = 200.

| Parameter | Value | Justification |
|---|---|---|
| `t_on` | **30** | Start adaptation at 15% of T_max. Allows initial convergence before weight movement. |
| `t_off` | **180** | Stop adaptation at 90% of T_max. Prevents weight instability in final refinement phase. |
| `delta` | **0.9** | 90% neighborhood mating, 10% global exploration. Standard exploitation/exploration balance. |
| `nr` | **2** | Limits replacement per offspring. Critical for maintaining diversity. |
| `T` | **5** | Small neighborhood in external archive for local PF representation. |
| `c` | **2** | Multiplier for weight generation — produces enough vectors in promising zones. |
| `phi` | **0.07** | Narrow cone angle keeps search focused on detected regions. |
| `delta_r` | **0.6** | Redistribution probability prevents excessive simultaneous removal. |
| `delta_c` | **0.6** | Elimination probability controls how aggressively empty weights are removed. |

```python
algo = MOEADLNA(
    n_obj=3, n_pop=200, n_gen=200,
    t_on=30, t_off=180,
    delta=0.9, nr=2, T=5,
    c=2, phi=0.07, delta_r=0.6, delta_c=0.6,
    seed=42
)
```

### Why These Parameters Improve DTLZ7 Performance

1. **t_off = 180 (not > T_max):** If t_off exceeds T_max, adaptation never stops, causing weights to "jump" between disconnected islands without refining any single region.
2. **150 generations of adaptation (t_on=30 to t_off=180):** Sufficient time for MOEA/D-LNA to detect empty regions and reallocate weights to the disconnected islands.
3. **20 generations of stability (t_off=180 to T_max=200):** Final phase with fixed weights allows solutions to converge on their respective islands.
4. **Narrow cone (φ=0.07):** Prevents newly generated weights from spreading too far, maintaining focus on detected island regions.

## DTLZ7 Comparison: MOEA/D-LNA vs MOEA/D Original

### Grid Comparison Table

| Problem | MOEA/D Original IGD | MOEA/D-LNA IGD | Winner |
|---|---|---|---|
| **DTLZ2** (60k FE) | 0.9384 | **0.9212** | MOEA/D-LNA |
| **DTLZ7** (40k FE) | 0.2775 | **0.2457** | MOEA/D-LNA |
| **IDTLZ2** (60k FE) | 1.6712 | **1.6674** | MOEA/D-LNA |

### Qualitative Comparison

| Aspect | MOEA/D Original | MOEA/D-LNA |
|---|---|---|
| **Empty Regions** | Wastes population on gaps | Eliminates gap weights |
| **Disconnected Islands** | Partial coverage of each | Full coverage via adaptation |
| **Convergence** | Gradual, uniform | Targeted, archive-guided |
| **Diversity Maintenance** | Relies on nr and δ | nr + weight reallocation |
| **Adaptability** | None (static structure) | Dynamic (MDP-triggered) |

### Behavior on DTLZ7 (3 Objectives)

- **MOEA/D Original:** Generates ~100 uniform weights across the simplex. Many point toward the gaps between DTLZ7's 4 disconnected islands. Results in sparse coverage of each island and wasted evaluations.
- **MOEA/D-LNA:** Starts with uniform weights, then after generation 30 (when MDP ≤ 0.01), begins eliminating weights in gap regions and generating new weights near the islands. By generation 90, most weights are concentrated on the 4 islands, producing a denser, more complete approximation of the disconnected PF.

## Results

All experiments: 3 objectives, 10 variables, SBX (η=20) + PM (η=20, p=1/n), δ=0.9, nr=2.

### DTLZ2 — Regular Pareto Front (Sphere)

| Parameter | MOEA/D-LNA | MOEA/D Original |
|---|---|---|
| Population (N) | 200 | 200 |
| Generations | 300 | 300 |
| Total Evaluations | 60,000 | 60,000 |
| t_on / t_off | 50 / 200 | — |
| T (neighborhood) | 20 | 20 |
| c / φ / δ_r / δ_c | 2 / 0.07 / 0.6 / 0.6 | — |
| **IGD** | **0.9212** | 0.9384 |

![DTLZ2 Comparison](docs/images/DTLZ2_comparison.png)

![DTLZ2 Convergence](docs/images/DTLZ2_convergence.png)

### DTLZ7 — Disconnected Pareto Front (2^(m-1) Islands)

| Parameter | MOEA/D-LNA | MOEA/D Original |
|---|---|---|
| Population (N) | 200 | 200 |
| Generations | 200 | 200 |
| Total Evaluations | 40,000 | 40,000 |
| t_on / t_off | 30 / 180 | — |
| T (neighborhood) | 5 | 20 |
| c / φ / δ_r / δ_c | 2 / 0.07 / 0.6 / 0.6 | — |
| **IGD** | **0.2457** | 0.2775 |

![DTLZ7 Comparison](docs/images/DTLZ7_comparison.png)

![DTLZ7 Convergence](docs/images/DTLZ7_convergence.png)

### IDTLZ2 — Inverted Pareto Front

| Parameter | MOEA/D-LNA | MOEA/D Original |
|---|---|---|
| Population (N) | 200 | 200 |
| Generations | 300 | 300 |
| Total Evaluations | 60,000 | 60,000 |
| t_on / t_off | 50 / 200 | — |
| T (neighborhood) | 20 | 20 |
| c / φ / δ_r / δ_c | 2 / 0.07 / 0.6 / 0.6 | — |
| **IGD** | **1.6674** | 1.6712 |

![IDTLZ2 Comparison](docs/images/IDTLZ2_comparison.png)

![IDTLZ2 Convergence](docs/images/IDTLZ2_convergence.png)

## Reference

```bibtex
@inproceedings{Junqueira2021MOEADLNA,
  author    = {Junqueira, L. and Meneghini, I. R. and Guimar{\~a}es, F. G.},
  title     = {Local Neighborhood-Based Adaptation of Weights in Multi-Objective
               Evolutionary Algorithms Based on Decomposition},
  booktitle = {IEEE Congress on Evolutionary Computation (CEC)},
  year      = {2021},
  pages     = {1454--1461},
  doi       = {10.1109/CEC45853.2021.9504688}
}

@article{Junqueira2022MOEADLNA,
  author  = {Junqueira, L. and Meneghini, I. R. and Guimar{\~a}es, F. G.},
  title   = {Multi-Objective Evolutionary Algorithm based on Decomposition with an
             External Archive and Local-Neighborhood Based Adaptation of Weights},
  journal = {Swarm and Evolutionary Computation},
  volume  = {69},
  pages   = {100982},
  year    = {2022},
  doi     = {10.1016/j.swevo.2021.100982}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

The PlatEMO-compatible MATLAB code follows the [PlatEMO](https://github.com/BIMK/PlatEMO) licensing terms.

## Citation

If you use this implementation in your research, please cite both the original paper and this implementation:

```
@misc{MOEADLNA_impl,
  author = {MOEA/D-LNA Contributors},
  title  = {MOEA/D-LNA: Python and MATLAB Implementation},
  year   = {2024},
  url    = {https://github.com/yourusername/MOEA-D-LNA}
}
```
