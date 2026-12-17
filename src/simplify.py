"""Self-implemented Douglas-Peucker simplification, two strategies.

* independent : every ring of every township is simplified on its own.  A border
                shared by two townships is simplified twice, from different
                start points, so the two copies no longer coincide -> gaps and
                overlaps (slivers) appear between neighbours.
* shared      : rings are first decomposed into *arcs* (TopoJSON-style): maximal
                vertex chains between junctions.  Each arc is simplified once and
                re-used by every ring that contains it, so neighbours stay
                consistent.

Douglas-Peucker is implemented "level-synchronously": instead of a recursive
call per sub-interval, every open interval of every polyline is processed in
one vectorised numpy pass per recursion level.  The result is identical to the
classic recursive algorithm (point-to-segment distance, split at the farthest
point when its distance > tolerance).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from geometry import Dataset


# ---------------------------------------------------------------------------
# Douglas-Peucker on many polylines at once
# ---------------------------------------------------------------------------
def _point_segment_dist(p, a, b):
    ab = b - a
    ap = p - a
    L2 = np.einsum("ij,ij->i", ab, ab)
    t = np.where(L2 > 0, np.einsum("ij,ij->i", ap, ab) / np.where(L2 > 0, L2, 1), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + ab * t[:, None]
    d = p - proj
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def batch_douglas_peucker(coords: np.ndarray, starts: np.ndarray, ends: np.ndarray, tol: float) -> np.ndarray:
    """coords: (M,2); polyline i occupies coords[starts[i] : ends[i]+1].
    Returns a boolean keep-mask over coords (end points are always kept)."""
    keep = np.zeros(len(coords), bool)
    keep[starts] = True
    keep[ends] = True
    if tol <= 0:
        keep[:] = True
        return keep
    a = np.asarray(starts, np.int64)
    b = np.asarray(ends, np.int64)
    while True:
        m = (b - a) >= 2
        a, b = a[m], b[m]
        if len(a) == 0:
            break
        L = b - a - 1                                   # interior points of each interval
        tot = int(L.sum())
        first = np.cumsum(L) - L
        grp = np.repeat(np.arange(len(a)), L)
        pos = np.arange(tot) - np.repeat(first, L) + np.repeat(a + 1, L)
        d = _point_segment_dist(coords[pos], coords[a[grp]], coords[b[grp]])
        dmax = np.maximum.reduceat(d, first)
        # index of the (first) farthest point of each interval
        hit = np.flatnonzero(d == dmax[grp])
        _, firsthit = np.unique(grp[hit], return_index=True)
        split = pos[hit[firsthit]]
        go = dmax > tol
        keep[split[go]] = True
        a = np.concatenate([a[go], split[go]])
        b = np.concatenate([split[go], b[go]])
    return keep


def _closed_split(xy_ring: np.ndarray) -> int:
    """For a closed ring, DP needs two anchors: vertex 0 and the vertex farthest from it."""
    d = np.einsum("ij,ij->i", xy_ring - xy_ring[0], xy_ring - xy_ring[0])
    return int(np.argmax(d))


class _PolylineBatch:
    """Collects polylines given as vertex-id arrays, runs one batch DP, returns kept ids."""

    def __init__(self, xy):
        self.xy = xy
        self.parts = []

    def add(self, ids) -> int:
        self.parts.append(ids)
        return len(self.parts) - 1

    def run(self, tol):
        lens = np.array([len(p) for p in self.parts], np.int64)
        ends = np.cumsum(lens) - 1
        starts = ends - lens + 1
        allids = np.concatenate(self.parts) if self.parts else np.zeros(0, np.int64)
        keep = batch_douglas_peucker(self.xy[allids], starts, ends, tol)
        return [allids[s:e + 1][keep[s:e + 1]] for s, e in zip(starts, ends)]


@dataclass
class SimplifiedMap:
    method: str
    tol: float
    regions: list                     # per region: list of polygons, polygon = list of rings (id arrays)
    lines: list = field(default_factory=list)   # (ids, line_class) for border stroking; class 0 town,1 county,2 coast
    dropped_rings: int = 0

    @property
    def n_vertices(self) -> int:      # vertices as stored in GeoJSON (closing point not counted)
        return sum(len(r) for reg in self.regions for poly in reg for r in poly)

    def region_rings(self, i):
        for poly in self.regions[i]:
            yield from poly


# ---------------------------------------------------------------------------
# Strategy 1: independent per-ring simplification
# ---------------------------------------------------------------------------
def simplify_independent(ds: Dataset, tol: float) -> SimplifiedMap:
    batch = _PolylineBatch(ds.xy)
    plan = []                         # (region, poly, ring) -> (part_a, part_b)
    for reg in ds.regions:
        rp = []
        for poly in reg.polygons:
            pp = []
            for ring in poly:
                k = _closed_split(ds.xy[ring])
                pa = batch.add(ring[:k + 1])
                pb = batch.add(np.concatenate([ring[k:], ring[:1]]))
                pp.append((pa, pb))
            rp.append(pp)
        plan.append(rp)
    kept = batch.run(tol)
    regions, dropped = [], 0
    for rp in plan:
        polys = []
        for pp in rp:
            rings = []
            for k, (pa, pb) in enumerate(pp):
                ring = np.concatenate([kept[pa], kept[pb][1:-1]])
                if len(ring) < 3 or (k > 0 and not rings):
                    dropped += 1
                    continue
                rings.append(ring)
            if rings:
                polys.append(rings)
        regions.append(polys)
    lines = [(np.concatenate([r, r[:1]]), 0) for reg in regions for poly in reg for r in poly]
    return SimplifiedMap("independent", tol, regions, lines, dropped)


# ---------------------------------------------------------------------------
# Strategy 2: shared-border (topology preserving arcs)
# ---------------------------------------------------------------------------
class Topology:
    def __init__(self, ds: Dataset):
        self.ds = ds
        rings = [(ri, pi, k, ring) for ri, reg in enumerate(ds.regions)
                 for pi, poly in enumerate(reg.polygons) for k, ring in enumerate(poly)]
        # --- junctions: vertices with >= 3 distinct neighbours over all rings
        e0 = np.concatenate([r for *_, r in rings])
        e1 = np.concatenate([np.roll(r, -1) for *_, r in rings])
        edges = np.unique(np.sort(np.column_stack([e0, e1]), axis=1), axis=0)
        degree = np.bincount(edges.ravel(), minlength=len(ds.xy))
        is_junction = degree >= 3

        # --- cut every ring into arcs; identical arcs (either direction) share one id
        arc_index: dict = {}
        self.arcs: list = []           # vertex id arrays (start/end are junctions)
        self.arc_users: list = []      # region indices using the arc
        self.ring_arcs = {}            # (ri, pi, k) -> list of (arc_id, reversed)
        for ri, pi, k, ring in rings:
            jpos = np.flatnonzero(is_junction[ring])
            if len(jpos) == 0:                       # isolated ring (island / enclave): canonical start
                jpos = np.array([int(np.argmin(ring))])
            ring = np.roll(ring, -jpos[0])
            jpos = jpos - jpos[0]
            cuts = list(jpos) + [len(ring)]
            closed = np.concatenate([ring, ring[:1]])
            seq = []
            for s, e in zip(cuts[:-1], cuts[1:]):
                arc = closed[s:e + 1]
                fwd = tuple(arc.tolist())
                rev = fwd[::-1]
                key, is_rev = (fwd, False) if fwd <= rev else (rev, True)
                aid = arc_index.get(key)
                if aid is None:
                    aid = len(self.arcs)
                    arc_index[key] = aid
                    self.arcs.append(np.array(key, np.int64))
                    self.arc_users.append([])
                self.arc_users[aid].append(ri)
                seq.append((aid, is_rev))
            self.ring_arcs[(ri, pi, k)] = seq

        # --- classify arcs for drawing: coast / county border / township border
        self.arc_class = []
        for users in self.arc_users:
            if len(users) == 1:
                self.arc_class.append(2)
            else:
                counties = {ds.regions[u].county for u in users}
                self.arc_class.append(1 if len(counties) > 1 else 0)

    def stats(self) -> dict:
        n_users = np.array([len(u) for u in self.arc_users])
        return {"arcs": len(self.arcs),
                "shared_arcs": int((n_users == 2).sum()),
                "single_arcs": int((n_users == 1).sum()),
                "arcs_with_more_users": int((n_users > 2).sum()),
                "unique_arc_vertices": int(sum(len(a) for a in self.arcs))}

    def simplify(self, tol: float) -> SimplifiedMap:
        ds = self.ds
        batch = _PolylineBatch(ds.xy)
        parts = []
        for arc in self.arcs:
            if arc[0] == arc[-1]:                    # closed arc: split at farthest vertex
                k = _closed_split(ds.xy[arc[:-1]])
                parts.append((batch.add(arc[:k + 1]), batch.add(arc[k:])))
            else:
                parts.append((batch.add(arc), None))
        kept = batch.run(tol)
        sarcs = [kept[a] if b is None else np.concatenate([kept[a], kept[b][1:]]) for a, b in parts]
        return self.assemble(sarcs, "shared", tol)

    def assemble(self, sarcs, method: str, tol: float) -> SimplifiedMap:
        """Rebuild every township ring from simplified arcs (sarcs[i] = kept vertex ids of arc i)."""
        ds = self.ds
        regions, dropped = [], 0
        for ri, reg in enumerate(ds.regions):
            polys = []
            for pi, poly in enumerate(reg.polygons):
                rings = []
                for k in range(len(poly)):
                    pieces = []
                    for aid, rev in self.ring_arcs[(ri, pi, k)]:
                        a = sarcs[aid][::-1] if rev else sarcs[aid]
                        pieces.append(a[:-1])                    # drop end point (= next start)
                    ring = np.concatenate(pieces)
                    if len(ring) < 3 or (k > 0 and not rings):
                        dropped += 1
                        continue
                    rings.append(ring)
                if rings:
                    polys.append(rings)
            regions.append(polys)
        lines = [(a, c) for a, c in zip(sarcs, self.arc_class) if len(a) >= 2]
        return SimplifiedMap(method, tol, regions, lines, dropped)
