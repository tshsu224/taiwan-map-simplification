"""Self-written 2D vector renderer.

* Paths are sets of closed sub-paths (outer rings, holes, islands, stroke quads).
* Filling uses a scanline algorithm with the NON-ZERO winding rule (even-odd is
  also available for comparison).
* Anti-aliasing is S x S supersampling: every pixel row is sampled by S
  sub-scanlines and every span end is snapped to one of S sub-pixel sample
  columns, so a pixel's coverage is (#samples inside) / S^2.

The scanline is vectorised with numpy instead of a per-pixel Python loop:

  1. every non-horizontal edge is expanded into its crossings with the
     sub-scanlines it spans (y sample = (k + 0.5) / S);
  2. crossings are sorted by (sub-scanline, x);
  3. a running sum of the edge directions (+1 upward / -1 downward) gives the
     winding number to the right of every crossing; with the non-zero rule the
     span [x_i, x_i+1) is inside when that winding number != 0;
  4. each inside span adds coverage to its row through a difference array
     (+ at the span start, - at the end), and a cumulative sum along x turns
     the differences into per-pixel coverage.

Shared edges of neighbouring polygons give bit-identical crossings because each
edge is normalised to point upward before its x intersection is computed.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Geometry -> edges
# ---------------------------------------------------------------------------
def rings_to_edges(rings) -> np.ndarray:
    """rings: iterable of (n,2) pixel-coordinate arrays (implicitly closed)."""
    rings = [r for r in rings if len(r) >= 2]
    if not rings:
        return np.zeros((0, 4))
    p = np.concatenate(rings)
    q = np.concatenate([np.roll(r, -1, axis=0) for r in rings])
    return np.column_stack([p, q])


def stroke_edges(polylines, width: float) -> np.ndarray:
    """Turn open polylines into one quad per segment (square caps).  All quads
    share the same orientation, so overlaps stay 'inside' under non-zero."""
    segs = [np.column_stack([pl[:-1], pl[1:]]) for pl in polylines if len(pl) >= 2]
    if not segs:
        return np.zeros((0, 4))
    s = np.concatenate(segs)
    p, q = s[:, :2], s[:, 2:]
    d = q - p
    L = np.hypot(d[:, 0], d[:, 1])
    ok = L > 1e-9
    p, q, d, L = p[ok], q[ok], d[ok], L[ok]
    h = width / 2
    u = d / L[:, None] * h
    n = np.column_stack([-u[:, 1], u[:, 0]])
    p0, q0 = p - u, q + u
    c1, c2, c3, c4 = p0 + n, q0 + n, q0 - n, p0 - n
    pts = np.stack([c1, c2, c3, c4], axis=1)            # (m,4,2)
    nxt = np.roll(pts, -1, axis=1)
    return np.concatenate([pts, nxt], axis=2).reshape(-1, 4)


# ---------------------------------------------------------------------------
# Scanline fill
# ---------------------------------------------------------------------------
def coverage(edges: np.ndarray, clip, S: int = 4, rule: str = "nonzero"):
    """Rasterise a path given by its edges inside the clip rectangle.

    clip = (cx0, cy0, cx1, cy1) integer pixel rectangle.
    Returns (bx0, by0, cov) with cov float32 in [0,1], or None if empty."""
    if len(edges) == 0:
        return None
    x0, y0, x1, y1 = edges[:, 0], edges[:, 1], edges[:, 2], edges[:, 3]
    bx0 = max(int(np.floor(min(x0.min(), x1.min()))), clip[0])
    by0 = max(int(np.floor(min(y0.min(), y1.min()))), clip[1])
    bx1 = min(int(np.ceil(max(x0.max(), x1.max()))) + 1, clip[2])
    by1 = min(int(np.ceil(max(y0.max(), y1.max()))) + 1, clip[3])
    if bx1 <= bx0 or by1 <= by0:
        return None
    w, h = bx1 - bx0, by1 - by0

    up = y1 > y0
    nonh = y1 != y0
    xa = np.where(up, x0, x1)[nonh]; ya = np.where(up, y0, y1)[nonh]
    xb = np.where(up, x1, x0)[nonh]; yb = np.where(up, y1, y0)[nonh]
    wind = np.where(up, 1, -1)[nonh].astype(np.int64)

    # sub-scanlines k with ya <= (k+0.5)/S < yb, limited to the clip rows
    k0 = np.maximum(np.ceil(ya * S - 0.5).astype(np.int64), by0 * S)
    k1 = np.minimum(np.ceil(yb * S - 0.5).astype(np.int64), by1 * S)
    cnt = np.maximum(k1 - k0, 0)
    tot = int(cnt.sum())
    if tot == 0:
        return None
    e = np.repeat(np.arange(len(cnt)), cnt)
    k = np.repeat(k0, cnt) + (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    ys = (k + 0.5) / S
    xs = xa[e] + (ys - ya[e]) * (xb[e] - xa[e]) / (yb[e] - ya[e])
    ws = wind[e]

    order = np.lexsort((xs, k))
    k, xs, ws = k[order], xs[order], ws[order]
    if rule == "nonzero":
        inside = np.cumsum(ws) != 0           # winding sums to 0 at the end of every sub-scanline
    else:                                      # even-odd
        inside = (np.arange(1, tot + 1) % 2) == 1
    i = np.flatnonzero(inside[:-1])
    a = np.clip(xs[i], bx0, bx1)
    b = np.clip(xs[i + 1], bx0, bx1)
    rows = k[i] // S - by0

    # snap to the S sample columns of each pixel: sample j at x = (j+0.5)/S
    pa = np.ceil(a * S - 0.5) / S
    pb = np.ceil(b * S - 0.5) / S
    ok = pb > pa
    pa, pb, rows = pa[ok], pb[ok], rows[ok]
    if len(pa) == 0:
        return None

    W2 = w + 2
    D = np.zeros(h * W2, np.float64)
    for p, sgn in ((pa, 1.0), (pb, -1.0)):
        j = np.floor(p).astype(np.int64)
        f = p - j
        base = rows * W2 + (j - bx0)
        D += np.bincount(base, weights=sgn * (1 - f), minlength=h * W2)
        D += np.bincount(base + 1, weights=sgn * f, minlength=h * W2)
    cov = np.cumsum(D.reshape(h, W2), axis=1)[:, :w] / S
    return bx0, by0, np.clip(cov, 0, 1).astype(np.float32)


# ---------------------------------------------------------------------------
# Canvas
# ---------------------------------------------------------------------------
class Canvas:
    def __init__(self, width: int, height: int, bg=(1.0, 1.0, 1.0), S: int = 4):
        self.w, self.h, self.S = width, height, S
        self.rgb = np.empty((height, width, 3), np.float32)
        self.rgb[:] = bg

    @property
    def full_clip(self):
        return (0, 0, self.w, self.h)

    def composite(self, cov_result, color, alpha: float = 1.0):
        if cov_result is None:
            return
        x0, y0, cov = cov_result
        a = (cov * alpha)[..., None]
        sub = self.rgb[y0:y0 + cov.shape[0], x0:x0 + cov.shape[1]]
        sub *= (1 - a)
        sub += a * np.asarray(color, np.float32)

    def fill(self, rings, color, clip=None, rule="nonzero", alpha=1.0):
        cov = coverage(rings_to_edges(rings), clip or self.full_clip, self.S, rule)
        self.composite(cov, color, alpha)
        return cov

    def stroke(self, polylines, width, color, clip=None, alpha=1.0):
        cov = coverage(stroke_edges(polylines, width), clip or self.full_clip, self.S, "nonzero")
        self.composite(cov, color, alpha)
        return cov

    def rect(self, x0, y0, x1, y1, color, clip=None):
        self.fill([np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)], color, clip)

    def rect_outline(self, x0, y0, x1, y1, width, color):
        pl = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], float)
        self.stroke([pl], width, color)

    def to_uint8(self) -> np.ndarray:
        return (np.clip(self.rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
