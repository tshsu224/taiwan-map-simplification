"""Tests for the extension modules.  Run:  python test_extensions.py
(the last three tests load the real township data, ~20 s)"""
from pathlib import Path

import numpy as np

from encoding import (ProgressiveCodec, Quantizer, decode_binary, encode_binary, huffman_decode,
                      huffman_encode, ring_coords, unzigzag, varint_decode, varint_encode, zigzag)
from importance import dp_importance, vw_importance
from metrics import ssim
from simplify import batch_douglas_peucker

ROOT = Path(__file__).resolve().parent.parent


def test_dp_importance_matches_dp():
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(500, 2)).cumsum(axis=0)
    s, e = np.array([0, 200]), np.array([199, 499])
    imp = dp_importance(pts, s, e)
    for tol in (0.5, 1, 2, 5, 10):
        assert ((imp > tol) | np.isinf(imp) == batch_douglas_peucker(pts, s, e, tol)).all()


def test_vw():
    t = np.linspace(0, 1, 50)
    line = np.column_stack([t, np.zeros_like(t)])
    imp = vw_importance(line)
    assert np.isinf(imp[0]) and np.isinf(imp[-1]) and np.allclose(imp[1:-1], 0)
    tri = np.array([[0, 0], [1, 0], [1.5, 2], [2, 0], [3, 0]], float)
    imp = vw_importance(tri)
    assert imp[2] == imp[1:-1].max()                         # the peak is removed last
    assert (np.diff(np.sort(imp[1:-1])) >= 0).all()


def test_varint_zigzag():
    v = np.array([0, 1, -1, 63, -64, 64, 300, -100000, 2 ** 40, -(2 ** 40)], np.int64)
    assert (unzigzag(varint_decode(varint_encode(zigzag(v)))) == v).all()
    assert len(varint_encode([5])) == 1 and len(varint_encode([300])) == 2


def test_huffman():
    rng = np.random.default_rng(0)
    data = bytes(rng.geometric(0.3, 5000).clip(0, 255).astype(np.uint8).tolist())
    enc = huffman_encode(data)
    assert huffman_decode(enc) == data
    assert len(enc) < len(data)
    assert huffman_decode(huffman_encode(b"aaaa")) == b"aaaa"


def test_ssim():
    rng = np.random.default_rng(1)
    a = rng.random((40, 50, 3))
    assert abs(ssim(a, a) - 1) < 1e-9
    assert ssim(a, np.clip(a + rng.normal(0, 0.2, a.shape), 0, 1)) < 0.9


def _real():
    from geometry import load_dataset
    from simplify import Topology
    from importance import ArcImportance
    ds = load_dataset(ROOT / "data" / "townships.geojson")
    topo = Topology(ds)
    return ds, topo, ArcImportance(topo, "dp")


def test_real_data_codecs():
    ds, topo, imp = _real()
    sm = imp.select(100)
    sarcs = [a[m] for a, m in zip(topo.arcs, sm.arc_masks)]
    quant = Quantizer(ds.xy, 1.0)
    blob = encode_binary(topo, sarcs, quant)
    q, origin, arcs, regions = decode_binary(blob)
    assert len(arcs) == len(sarcs) and len(regions) == len(ds.regions)
    for a_dec, a in zip(arcs, sarcs):                     # every vertex within q/sqrt(2) of the original
        assert np.abs(a_dec - ds.xy[a]).max() <= 0.5 + 1e-6
    (code, county, town), polys = regions[0]
    assert code == ds.regions[0].code and town == ds.regions[0].name
    ring = ring_coords(arcs, polys[0][0])
    assert len(ring) == len(sm.regions[0][0][0])
    assert huffman_decode(huffman_encode(blob)) == blob

    codec = ProgressiveCodec(topo, imp, quant, [1000, 100, 10, 0])
    layers = codec.encode()
    masks = codec.layer_masks()
    for k in range(1, len(layers) + 1):
        Q, known = codec.decode(layers, upto=k)
        assert (known == masks[k - 1]).all()
        assert (Q[known] == codec.flatQ[known]).all()       # lossless w.r.t. the quantised data


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
