"""Vertex importance for the shared-border arcs, and selection by importance.

Instead of re-running a simplifier for every tolerance, every arc vertex gets an
*importance* value once:

* DP  (Douglas-Peucker): the farthest-point distance at which the vertex is
  split off, capped by its ancestors' distances (min(d, parent)).  Keeping the
  vertices with importance > tol gives exactly the classic DP result for tol.
* VW  (Visvalingam-Whyatt): the "effective area" of the triangle formed with
  its neighbours at the moment it is removed, made monotone (a vertex removed
  later never gets a smaller value).  Keeping importance > A gives VW with
  area threshold A.

The ordering is also what progressive transmission sends: most important first.
End points of arcs (junctions) and the anchor of closed arcs have importance inf.

Small-island protection: after a selection, any ring with fewer than
`min_ring` vertices gets back its most important missing vertices.  Because the
change is made on the shared arc, neighbouring rings stay consistent.
"""
from __future__ import annotations

import heapq

import numpy as np

from simplify import Topology, _closed_split, _point_segment_dist


# ---------------------------------------------------------------------------
def dp_importance(coords: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Level-synchronous DP with tol = 0, recording the (ancestor-capped) split distance."""
    imp = np.zeros(len(coords))
    imp[starts] = np.inf
    imp[ends] = np.inf
    a = np.asarray(starts, np.int64)
    b = np.asarray(ends, np.int64)
    cap = np.full(len(a), np.inf)
    while True:
        m = (b - a) >= 2
        a, b, cap = a[m], b[m], cap[m]
        if len(a) == 0:
            break
        L = b - a - 1
        tot = int(L.sum())
        first = np.cumsum(L) - L
        grp = np.repeat(np.arange(len(a)), L)
        pos = np.arange(tot) - np.repeat(first, L) + np.repeat(a + 1, L)
        d = _point_segment_dist(coords[pos], coords[a[grp]], coords[b[grp]])
        dmax = np.maximum.reduceat(d, first)
        hit = np.flatnonzero(d == dmax[grp])
        _, firsthit = np.unique(grp[hit], return_index=True)
        split = pos[hit[firsthit]]
        v = np.minimum(dmax, cap)
        imp[split] = v
        a = np.concatenate([a, split])
        b = np.concatenate([split, b])
        cap = np.concatenate([v, v])
    return imp


def vw_importance(P: np.ndarray) -> np.ndarray:
    """Visvalingam-Whyatt effective area for one polyline (end points = inf)."""
    n = len(P)
    imp = np.full(n, np.inf)
    if n <= 2:
        return imp
    x, y = P[:, 0].tolist(), P[:, 1].tolist()
    prev = list(range(-1, n - 1))
    nxt = list(range(1, n + 1))

    def area(i):
        p, q = prev[i], nxt[i]
        return abs((x[p] - x[i]) * (y[q] - y[i]) - (x[q] - x[i]) * (y[p] - y[i])) * 0.5

    cur = [0.0] * n
    heap = []
    for i in range(1, n - 1):
        cur[i] = area(i)
        heap.append((cur[i], i))
    heapq.heapify(heap)
    removed = [False] * n
    level = 0.0
    while heap:
        ar, i = heapq.heappop(heap)
        if removed[i] or ar != cur[i]:
            continue                     # stale heap entry
        level = max(level, ar)           # monotone effective area
        imp[i] = level
        removed[i] = True
        p, q = prev[i], nxt[i]
        nxt[p], prev[q] = q, p
        for j in (p, q):
            if 0 < j < n - 1:
                cur[j] = area(j)
                heapq.heappush(heap, (cur[j], j))
    return imp


# ---------------------------------------------------------------------------
class ArcImportance:
    """Importance of every vertex of every topology arc, for one algorithm."""

    def __init__(self, topo: Topology, kind: str = "dp"):
        self.topo, self.kind = topo, kind
        xy = topo.ds.xy
        self.imp = []
        if kind == "dp":
            parts, coords_l, offs = [], [], 0
            for arc in topo.arcs:                     # same anchors as Topology.simplify
                if arc[0] == arc[-1]:
                    k = _closed_split(xy[arc[:-1]])
                    segs = [(0, k), (k, len(arc) - 1)]
                else:
                    segs = [(0, len(arc) - 1)]
                parts.append((offs, segs))
                coords_l.append(xy[arc])
                offs += len(arc)
            coords = np.concatenate(coords_l)
            starts = np.array([o + s for o, segs in parts for s, _ in segs])
            ends = np.array([o + e for o, segs in parts for _, e in segs])
            allimp = dp_importance(coords, starts, ends)
            for (o, _), arc in zip(parts, topo.arcs):
                self.imp.append(allimp[o:o + len(arc)])
        elif kind == "vw":
            for arc in topo.arcs:
                P = xy[arc]
                if arc[0] == arc[-1]:
                    k = _closed_split(P[:-1])
                    imp = np.concatenate([vw_importance(P[:k + 1]), vw_importance(P[k:])[1:]])
                else:
                    imp = vw_importance(P)
                self.imp.append(imp)
        else:
            raise ValueError(kind)
        self.flat = np.concatenate(self.imp)

    # -- selection ----------------------------------------------------------
    def threshold_for_budget(self, n_arc_vertices: int) -> float:
        """Threshold whose selection keeps (at most) n_arc_vertices arc vertices."""
        f = np.sort(self.flat)[::-1]
        if n_arc_vertices >= len(f):
            return -1.0
        return float(f[n_arc_vertices])

    def masks(self, threshold: float):
        if threshold <= 0 and self.kind == "dp" and threshold == 0:
            return [np.ones(len(i), bool) for i in self.imp]     # tolerance 0 = original
        return [(i > threshold) | np.isinf(i) for i in self.imp]

    def protect(self, masks, min_ring: int = 4):
        """Give rings with < min_ring vertices back their most important vertices."""
        topo = self.topo
        added = 0
        for key, seq in topo.ring_arcs.items():
            have = sum(int(masks[aid].sum()) - 1 for aid, _ in seq)
            if have >= min_ring:
                continue
            cand = []
            for aid, _ in seq:
                miss = np.flatnonzero(~masks[aid])
                cand += [(self.imp[aid][j], aid, j) for j in miss]
            cand.sort(reverse=True)
            for _, aid, j in cand[:max(0, min_ring - have)]:
                masks[aid][j] = True
                added += 1
        return masks, added

    def select(self, threshold: float, protect: bool = False, min_ring: int = 4, tol_label=None):
        masks = self.masks(threshold)
        added = 0
        if protect:
            masks, added = self.protect(masks, min_ring)
        sarcs = [arc[m] for arc, m in zip(self.topo.arcs, masks)]
        name = f"{self.kind}{'+protect' if protect else ''}"
        sm = self.topo.assemble(sarcs, name, tol_label if tol_label is not None else threshold)
        sm.protect_added = added
        sm.arc_masks = masks
        return sm
