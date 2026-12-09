from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Route:
    edge: tuple
    anchor: int
    mirnas: tuple


@dataclass(frozen=True)
class VisibleGraph:
    pairs: tuple
    removed: int

    def index(self):
        by_circ, by_dis = {}, {}
        for c, d in self.pairs:
            by_circ.setdefault(c, []).append(d)
            by_dis.setdefault(d, []).append(c)
        return by_circ, by_dis


class FoldGraph:
    def __init__(self, train_positive, circ_aux, dis_aux):
        self.circ = tuple(frozenset(np.flatnonzero(row).tolist()) for row in circ_aux)
        self.dis = tuple(frozenset(np.flatnonzero(row).tolist()) for row in dis_aux)
        self.train = tuple(self.validate_pairs(train_positive))
        self.train_set = frozenset(self.train)
        if not self.train or len(self.train) != len(self.train_set):
            raise ValueError("Expected a nonempty set of unique training CDA edges")

        self.overlap = lru_cache(maxsize=32768)(self.aux_overlap)

    def validate_pairs(self, pairs):
        array = np.asarray(pairs)
        if array.ndim != 2 or array.shape[1] != 2 or array.dtype.kind not in "iu":
            raise ValueError("Expected an integer [N, 2] CDA pair array")
        if np.any(array < 0) or np.any(array >= (len(self.circ), len(self.dis))):
            raise ValueError("CDA pair index out of range")
        return [tuple(row) for row in array.tolist()]

    def visible(self, candidates, training):
        blocked = frozenset(candidates)
        overlap = blocked & self.train_set
        if not training and overlap:
            raise RuntimeError("A held-out candidate is present in the fold's training CDA graph")
        visible = tuple(edge for edge in self.train if edge not in overlap) if overlap else self.train
        if len(visible) != len(self.train) - len(overlap) or blocked.intersection(visible):
            raise RuntimeError("Batch CDA exclusion failed")
        return VisibleGraph(visible, len(overlap))

    def aux_overlap(self, kind, i, j):
        first = self.dis if kind == "disease" else self.circ
        second = self.circ if kind == "circRNA" else self.dis
        return tuple(sorted(first[i] & second[j]))

    def paths(self, candidates, visible):
        by_circ, by_dis = visible.index()
        allowed = frozenset(visible.pairs)
        direct, disease, circ = [], [], []
        for c, d in candidates:
            shared = self.overlap("direct", c, d)
            direct.append((Route((), 0, shared),) if shared else ())
            disease.append(tuple(Route((c, other), other, mirnas)
                                 for other in by_circ.get(c, ()) if other != d
                                 for mirnas in (self.overlap("disease", other, d),) if mirnas))
            circ.append(tuple(Route((other, d), other, mirnas)
                              for other in by_dis.get(d, ()) if other != c
                              for mirnas in (self.overlap("circRNA", other, c),) if mirnas))
        if any(record.edge not in allowed for group in (disease, circ)
               for case in group for record in case):
            raise RuntimeError("A route uses a CDA record outside the batch-visible graph")
        return direct, disease, circ
