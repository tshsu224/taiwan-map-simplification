"""Compact encodings of the (simplified) topology - all self-implemented.

Pipeline (each step can be switched on/off to measure its effect):

  1. topology     : every shared border is stored once as an arc, rings refer to arcs
  2. quantisation : TM2 metres -> integers on a grid of step q metres (lossy)
  3. delta coding : an arc stores its first point and then the differences
  4. zigzag+varint: small signed integers -> 1-2 bytes instead of ~10 text characters
  5. Huffman      : canonical Huffman code over the resulting bytes (entropy coding)

Formats produced
  * TopoJSON-like text  (steps 1-3, JSON text)
  * TWM1 binary         (steps 1-4), optionally + Huffman (5) or + zlib (for reference)
  * progressive stream  : base layer + refinement layers ordered by DP importance;
                          each new vertex is coded as a residual from the midpoint of
                          its already-known neighbours (predictive coding).
"""
from __future__ import annotations

import heapq
import json
import struct

import numpy as np

MAGIC = b"TWM1"


# ---------------------------------------------------------------------------
# integer primitives
# ---------------------------------------------------------------------------
def zigzag(v):
    v = np.asarray(v, np.int64)
    return ((v << 1) ^ (v >> 63)).astype(np.uint64)


def unzigzag(u):
    u = np.asarray(u, np.uint64)
    return ((u >> np.uint64(1)).astype(np.int64)) ^ (-(u & np.uint64(1)).astype(np.int64))


def varint_encode(values) -> bytes:
    """Unsigned LEB128, vectorised."""
    v = np.asarray(values, np.uint64).ravel()
    if len(v) == 0:
        return b""
    nb = np.ones(len(v), np.int64)
    t = v >> np.uint64(7)
    while t.any():
        nb += (t > 0)
        t = t >> np.uint64(7)
    pos = np.cumsum(nb) - nb
    out = np.empty(int(nb.sum()), np.uint8)
    for k in range(int(nb.max())):
        m = nb > k
        byte = ((v[m] >> np.uint64(7 * k)) & np.uint64(0x7F)).astype(np.uint8)
        cont = (nb[m] > k + 1).astype(np.uint8) << 7
        out[pos[m] + k] = byte | cont
    return out.tobytes()


def varint_decode(buf: bytes) -> np.ndarray:
    b = np.frombuffer(buf, np.uint8)
    if len(b) == 0:
        return np.zeros(0, np.uint64)
    end = (b & 0x80) == 0
    gid = np.concatenate([[0], np.cumsum(end)[:-1]])
    start = np.concatenate([[0], np.flatnonzero(end)[:-1] + 1])
    k = np.arange(len(b)) - start[gid]
    parts = (b & 0x7F).astype(np.uint64) << (np.uint64(7) * k.astype(np.uint64))
    out = np.zeros(int(end.sum()), np.uint64)
    np.add.at(out, gid, parts)
    return out


def _str(s: str) -> list:
    b = s.encode("utf-8")
    return [len(b)] + list(b)


# ---------------------------------------------------------------------------
# canonical Huffman over bytes
# ---------------------------------------------------------------------------
def _code_lengths(freq) -> np.ndarray:
    syms = [(int(f), i) for i, f in enumerate(freq) if f > 0]
    L = np.zeros(256, np.int64)
    if len(syms) == 1:
        L[syms[0][1]] = 1
        return L
    heap = [(f, k, [s]) for k, (f, s) in enumerate(syms)]
    heapq.heapify(heap)
    k = len(heap)
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for s in s1 + s2:
            L[s] += 1
        heapq.heappush(heap, (f1 + f2, k, s1 + s2))
        k += 1
    return L


def _canonical_codes(L):
    order = sorted((int(L[s]), s) for s in range(256) if L[s] > 0)
    codes = np.zeros(256, np.int64)
    code, prev = 0, order[0][0]
    for i, (l, s) in enumerate(order):
        if i:
            code = (code + 1) << (l - prev)
        codes[s] = code
        prev = l
    return codes


def huffman_encode(data: bytes) -> bytes:
    sym = np.frombuffer(data, np.uint8)
    L = _code_lengths(np.bincount(sym, minlength=256))
    codes = _canonical_codes(L)
    lens = L[sym]
    tot = int(lens.sum())
    which = np.repeat(np.arange(len(sym)), lens)
    k = np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens)
    bits = ((codes[sym][which] >> (lens[which] - 1 - k)) & 1).astype(np.uint8)
    header = struct.pack("<I", len(sym)) + L.astype(np.uint8).tobytes()
    return header + np.packbits(bits).tobytes()


def huffman_decode(blob: bytes) -> bytes:
    n = struct.unpack("<I", blob[:4])[0]
    L = np.frombuffer(blob[4:260], np.uint8).astype(np.int64)
    codes = _canonical_codes(L)
    table = {(int(L[s]), int(codes[s])): s for s in range(256) if L[s] > 0}
    bits = np.unpackbits(np.frombuffer(blob[260:], np.uint8)).tolist()
    out = bytearray()
    code = ln = 0
    for bit in bits:
        code = (code << 1) | bit
        ln += 1
        s = table.get((ln, code))
        if s is not None:
            out.append(s)
            code = ln = 0
            if len(out) == n:
                break
    return bytes(out)


# ---------------------------------------------------------------------------
# quantisation
# ---------------------------------------------------------------------------
class Quantizer:
    def __init__(self, xy: np.ndarray, q: float):
        self.q = float(q)
        self.origin = np.floor(xy.min(axis=0))
        self.Q = np.round((xy - self.origin) / self.q).astype(np.int64)

    def dequantize(self, Q=None) -> np.ndarray:
        return (self.Q if Q is None else Q) * self.q + self.origin


def _ring_refs(topo):
    """Region structure: list per region of polygons of rings of signed arc refs."""
    out = []
    for ri, reg in enumerate(topo.ds.regions):
        polys = []
        for pi, poly in enumerate(reg.polygons):
            polys.append([[(~aid if rev else aid) for aid, rev in topo.ring_arcs[(ri, pi, k)]]
                          for k in range(len(poly))])
        out.append(polys)
    return out


def _structure_ints(topo, with_props=True) -> list:
    ints = [len(topo.ds.regions)]
    for reg, polys in zip(topo.ds.regions, _ring_refs(topo)):
        if with_props:
            ints += _str(reg.code) + _str(reg.county) + _str(reg.name)
        ints.append(len(polys))
        for rings in polys:
            ints.append(len(rings))
            for refs in rings:
                ints.append(len(refs))
                ints += zigzag(np.array(refs)).tolist()
    return ints


# ---------------------------------------------------------------------------
# TWM1 binary (single shot)
# ---------------------------------------------------------------------------
def encode_binary(topo, sarcs, quant: Quantizer) -> bytes:
    lens = np.array([len(a) for a in sarcs], np.int64)
    allids = np.concatenate(sarcs)
    Q = quant.Q[allids]
    D = Q.copy()
    first = np.cumsum(lens) - lens
    notfirst = np.ones(len(Q), bool)
    notfirst[first] = False
    D[notfirst] = Q[notfirst] - Q[np.flatnonzero(notfirst) - 1]
    # arc stream: len, then (x0, y0) absolute (non-negative), then zigzag deltas
    coord = np.where(notfirst[:, None], zigzag(D).astype(np.int64), D)
    head = varint_encode([int(round(quant.q * 1000))] + zigzag(quant.origin.astype(np.int64)).tolist() + [len(sarcs)])
    # interleave per arc: [len, x0, y0, dx, dy, ...]
    stream = np.empty(len(sarcs) + 2 * len(Q), np.uint64)
    pos_len = first * 2 + np.arange(len(sarcs))
    stream[pos_len] = lens.astype(np.uint64)
    mask = np.ones(len(stream), bool)
    mask[pos_len] = False
    stream[mask] = coord.ravel().astype(np.uint64)
    struct_bytes = varint_encode(np.array(_structure_ints(topo), np.uint64))
    return MAGIC + head + varint_encode(stream) + struct_bytes


def decode_binary(blob: bytes):
    """Returns (q, origin, arcs as (n,2) float arrays, regions[ props, polygons of rings of refs ])."""
    assert blob[:4] == MAGIC
    v = varint_decode(blob[4:])
    q = int(v[0]) / 1000
    origin = unzigzag(v[1:3]).astype(float)
    n_arcs = int(v[3])
    p = 4
    arcs = []
    for _ in range(n_arcs):
        n = int(v[p]); p += 1
        c = v[p:p + 2 * n].astype(np.int64).reshape(n, 2); p += 2 * n
        pts = c.copy()
        pts[1:] = unzigzag(c[1:].astype(np.uint64))
        arcs.append(np.cumsum(pts, axis=0) * q + origin)
    n_reg = int(v[p]); p += 1
    regions = []

    def rstr():
        nonlocal p
        n = int(v[p]); s = bytes(v[p + 1:p + 1 + n].astype(np.uint8).tolist()).decode("utf-8"); p += 1 + n
        return s
    for _ in range(n_reg):
        props = (rstr(), rstr(), rstr())
        polys = []
        npoly = int(v[p]); p += 1
        for _ in range(npoly):
            nr = int(v[p]); p += 1
            rings = []
            for _ in range(nr):
                na = int(v[p]); p += 1
                rings.append(unzigzag(v[p:p + na]).tolist()); p += na
            polys.append(rings)
        regions.append((props, polys))
    return q, origin, arcs, regions


def ring_coords(arcs, refs):
    pieces = [(arcs[~r][::-1] if r < 0 else arcs[r])[:-1] for r in refs]
    return np.concatenate(pieces)


# ---------------------------------------------------------------------------
# TopoJSON-like text
# ---------------------------------------------------------------------------
def encode_topojson(topo, sarcs, quant: Quantizer) -> bytes:
    arcs = []
    for a in sarcs:
        Q = quant.Q[a]
        d = np.vstack([Q[:1], np.diff(Q, axis=0)])
        arcs.append(d.tolist())
    geoms = []
    for reg, polys in zip(topo.ds.regions, _ring_refs(topo)):
        geoms.append({"type": "MultiPolygon", "arcs": polys,
                      "properties": {"TOWNCODE": reg.code, "COUNTYNAME": reg.county, "TOWNNAME": reg.name}})
    doc = {"type": "Topology",
           "transform": {"scale": [quant.q, quant.q], "translate": quant.origin.tolist()},
           "objects": {"towns": {"type": "GeometryCollection", "geometries": geoms}},
           "arcs": arcs}
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# progressive stream
# ---------------------------------------------------------------------------
def _neighbour_prediction(flatQ, known):
    """For every position, the midpoint of the nearest known vertex before and after it."""
    idx = np.arange(len(known))
    prev = np.maximum.accumulate(np.where(known, idx, -1))
    nxt = np.minimum.accumulate(np.where(known, idx, len(known))[::-1])[::-1]
    return (flatQ[prev] + flatQ[nxt]) // 2


class ProgressiveCodec:
    """Layers: base (junctions, anchors, structure, arc lengths) + one layer per threshold."""

    def __init__(self, topo, importance, quant: Quantizer, thresholds):
        self.topo, self.quant = topo, quant
        self.thresholds = list(thresholds)            # descending, e.g. [2000, 1000, ..., 0]
        self.lens = np.array([len(a) for a in topo.arcs])
        self.offs = np.cumsum(self.lens) - self.lens
        self.flat_ids = np.concatenate(topo.arcs)
        self.flatQ = quant.Q[self.flat_ids]
        self.imp = importance.flat

    def layer_masks(self):
        prev = np.isinf(self.imp)
        out = [prev.copy()]
        for t in self.thresholds:
            cur = prev | (self.imp > t) if t > 0 else np.ones_like(prev)
            out.append(cur)
            prev = cur
        return out                                        # cumulative known masks per layer

    def encode(self):
        masks = self.layer_masks()
        layers = []
        base_ints = [int(round(self.quant.q * 1000))] + zigzag(self.quant.origin.astype(np.int64)).tolist() \
            + [len(self.lens)] + self.lens.tolist()
        known = masks[0]
        pos0 = np.flatnonzero(known)
        base_ints += [len(pos0)] + (np.diff(np.concatenate([[-1], pos0])) - 1).tolist()
        Qb = self.flatQ[known]
        base_ints += zigzag(np.diff(np.vstack([[0, 0], Qb]), axis=0)).ravel().tolist()
        layers.append(MAGIC + varint_encode(np.array(base_ints, np.uint64))
                      + varint_encode(np.array(_structure_ints(self.topo), np.uint64)))
        for k in range(1, len(masks)):
            new = masks[k] & ~masks[k - 1]
            pos = np.flatnonzero(new)
            if len(pos) == 0:
                layers.append(b"")
                continue
            pred = _neighbour_prediction(self.flatQ, masks[k - 1])
            resid = self.flatQ[pos] - pred[pos]
            gaps = np.diff(np.concatenate([[-1], pos])) - 1           # global position gaps
            ints = np.column_stack([gaps, zigzag(resid[:, 0]).astype(np.int64),
                                    zigzag(resid[:, 1]).astype(np.int64)]).ravel()
            layers.append(varint_encode(np.concatenate([[len(pos)], ints]).astype(np.uint64)))
        return layers

    def decode(self, layers, upto=None):
        """Decode base + layers[1:upto]; returns flat quantised coords and known mask."""
        v = varint_decode(layers[0][4:])
        n_arcs = int(v[3])
        lens = v[4:4 + n_arcs].astype(np.int64)
        N = int(lens.sum())
        known = np.zeros(N, bool)
        p = 4 + n_arcs
        nb = int(v[p])
        pos0 = np.cumsum(v[p + 1:p + 1 + nb].astype(np.int64) + 1) - 1     # junctions + anchors
        known[pos0] = True
        p += 1 + nb
        d = unzigzag(v[p:p + 2 * nb]).reshape(nb, 2)
        Q = np.zeros((N, 2), np.int64)
        Q[known] = np.cumsum(d, axis=0)
        for layer in layers[1:upto]:
            if not layer:
                continue
            w = varint_decode(layer).astype(np.int64)
            n = int(w[0])
            t = w[1:].reshape(n, 3)
            pos = np.cumsum(t[:, 0] + 1) - 1
            pred = _neighbour_prediction(Q, known)
            Q[pos] = pred[pos] + np.column_stack([unzigzag(t[:, 1].astype(np.uint64)),
                                                  unzigzag(t[:, 2].astype(np.uint64))])
            known[pos] = True
        return Q, known
