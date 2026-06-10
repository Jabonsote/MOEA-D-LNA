"""
External archive of non-dominated solutions for MOEA/D-LNA.
"""

import numpy as np
from typing import List, Optional, Tuple
from utils.dominance import pareto_dominance


class ExternalArchive:
    def __init__(self, max_size: Optional[int] = None):
        self.objs: List[np.ndarray] = []
        self.decs: List[np.ndarray] = []
        self.max_size = max_size

    def update(self, obj: np.ndarray, dec: np.ndarray):
        obj = np.asarray(obj, dtype=float).flatten()
        dec = np.asarray(dec, dtype=float).flatten()

        dominated = False
        i = 0
        while i < len(self.objs):
            if pareto_dominance(self.objs[i], obj):
                dominated = True
                break
            i += 1

        if dominated:
            return

        i = 0
        while i < len(self.objs):
            if pareto_dominance(obj, self.objs[i]):
                self.objs.pop(i)
                self.decs.pop(i)
            else:
                i += 1

        self.objs.append(obj.copy())
        self.decs.append(dec.copy())

        if self.max_size is not None and len(self.objs) > self.max_size:
            self._prune()

    def _prune(self):
        while len(self.objs) > self.max_size:
            objs_arr = np.array(self.objs)
            min_dist = float("inf")
            remove_idx = 0
            for i in range(len(objs_arr)):
                dists = np.linalg.norm(objs_arr - objs_arr[i], axis=1)
                dists[i] = float("inf")
                nearest = np.min(dists)
                if nearest < min_dist:
                    min_dist = nearest
                    remove_idx = i
            self.objs.pop(remove_idx)
            self.decs.pop(remove_idx)

    def __len__(self) -> int:
        return len(self.objs)
