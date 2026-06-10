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
| `crossover_eta` | 20 | SBX distribution index |
| `mutation_eta` | 20 | Polynomial mutation index |

## Results

![DTLZ2 Pareto Front](docs/images/DTLZ2_pareto.png)
*MOEA/D-LNA on DTLZ2 (3 objectives)*

![DTLZ7 Pareto Front](docs/images/DTLZ7_pareto.png)
*MOEA/D-LNA on DTLZ7 (3 objectives, disconnected PF)*

![IDTLZ2 Pareto Front](docs/images/IDTLZ2_pareto.png)
*MOEA/D-LNA on IDTLZ2 (3 objectives, inverted PF)*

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
