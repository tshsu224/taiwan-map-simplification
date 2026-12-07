"""Sanity tests for the renderer and Douglas-Peucker.  Run:  python test_core.py"""
import numpy as np

from renderer import Canvas, coverage, rings_to_edges
from simplify import batch_douglas_peucker


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def total_cov(rings, rule="nonzero", S=4, size=200):
    r = coverage(rings_to_edges(rings), (0, 0, size, size), S, rule)
    return 0.0 if r is None else float(r[2].sum())


def test_area():
    rng = np.random.default_rng(1)
    for _ in range(20):                       # random convex-ish polygons: coverage ~ exact area
        ang = np.sort(rng.uniform(0, 2 * np.pi, 12))
        rad = rng.uniform(30, 80, 12)
        p = np.column_stack([100 + rad * np.cos(ang), 100 + rad * np.sin(ang)])
        assert abs(total_cov([p], S=8) - poly_area(p)) / poly_area(p) < 0.01


def test_hole_nonzero():
    outer = np.array([[20, 20], [180, 20], [180, 180], [20, 180]], float)
    hole = np.array([[60, 60], [60, 140], [140, 140], [140, 60]], float)       # opposite orientation
    assert abs(total_cov([outer, hole]) - (160 ** 2 - 80 ** 2)) < 1
    same = hole[::-1]                                                            # same orientation
    assert abs(total_cov([outer, same], "nonzero") - 160 ** 2) < 1               # non-zero fills it
    assert abs(total_cov([outer, same], "evenodd") - (160 ** 2 - 80 ** 2)) < 1   # even-odd does not


def test_pentagram():
    ang = np.pi / 2 + np.arange(5) * 4 * np.pi / 5
    star = np.column_stack([100 + 90 * np.cos(ang), 100 + 90 * np.sin(ang)])
    nz, eo = total_cov([star], "nonzero"), total_cov([star], "evenodd")
    assert nz > eo * 1.2                    # centre pentagon filled only with non-zero


def test_shared_edge_partition():
    """Two polygons sharing an edge: coverages sum to exactly 1 along the edge (no seam)."""
    a = np.array([[10, 10], [120.3, 10], [95.7, 190], [10, 190]], float)
    b = np.array([[120.3, 10], [190, 10], [190, 190], [95.7, 190]], float)
    ra = coverage(rings_to_edges([a]), (0, 0, 200, 200), 4)
    rb = coverage(rings_to_edges([b]), (0, 0, 200, 200), 4)
    tot = np.zeros((200, 200))
    for x0, y0, c in (ra, rb):
        tot[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] += c
    inner = tot[11:189, 11:189]
    assert np.allclose(inner, 1.0, atol=1e-6)


def test_dp():
    t = np.linspace(0, 10, 101)
    line = np.column_stack([t, np.zeros_like(t)])
    keep = batch_douglas_peucker(line, np.array([0]), np.array([100]), 0.01)
    assert keep.sum() == 2                                 # collinear -> only end points
    zig = np.column_stack([t, np.where(np.arange(101) == 50, 5.0, 0.0)])
    keep = batch_douglas_peucker(zig, np.array([0]), np.array([100]), 1.0)
    assert keep.sum() == 5 and keep[50]                    # spike + its two neighbours + ends
    # batch result equals running each polyline separately
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(300, 2)).cumsum(axis=0)
    s, e = np.array([0, 100, 180]), np.array([99, 179, 299])
    kb = batch_douglas_peucker(pts, s, e, 2.0)
    for a, b in zip(s, e):
        ks = batch_douglas_peucker(pts[a:b + 1], np.array([0]), np.array([b - a]), 2.0)
        assert (kb[a:b + 1] == ks).all()


def test_canvas():
    c = Canvas(50, 50, bg=(1, 1, 1))
    c.rect(10, 10, 40, 40, (0, 0, 0))
    img = c.to_uint8()
    assert img[25, 25, 0] == 0 and img[5, 5, 0] == 255


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
