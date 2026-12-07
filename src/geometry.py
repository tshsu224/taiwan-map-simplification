"""Geometry utilities: TWD97 TM2 projection, GeoJSON loading, shared vertex table.

All coordinates are converted once into a global vertex table so that every
ring is just an array of integer vertex ids.  Two neighbouring townships that
share a border therefore share the *same* ids, which is what the shared-border
(topology) simplification relies on.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# TWD97 / TM2 (Transverse Mercator, central meridian 121E) - self implemented
# Formulae from Snyder, "Map Projections - A Working Manual", p. 61.
# ---------------------------------------------------------------------------
_A = 6378137.0                      # GRS80 semi-major axis
_F = 1 / 298.257222101              # GRS80 flattening
_E2 = _F * (2 - _F)                 # eccentricity^2
_EP2 = _E2 / (1 - _E2)
_K0 = 0.9999
_LON0 = math.radians(121.0)
_FE = 250000.0


def _meridian_arc(phi: np.ndarray) -> np.ndarray:
    e2, e4, e6 = _E2, _E2 ** 2, _E2 ** 3
    return _A * ((1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
                 - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * phi)
                 + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * phi)
                 - (35 * e6 / 3072) * np.sin(6 * phi))


def tm2(lonlat: np.ndarray) -> np.ndarray:
    """Project (N,2) lon/lat degrees to TWD97 TM2 metres (x east, y north)."""
    lon = np.radians(lonlat[:, 0])
    phi = np.radians(lonlat[:, 1])
    s, c = np.sin(phi), np.cos(phi)
    t = np.tan(phi) ** 2
    cc = _EP2 * c ** 2
    a = (lon - _LON0) * c
    n = _A / np.sqrt(1 - _E2 * s ** 2)
    m = _meridian_arc(phi)
    x = _K0 * n * (a + (1 - t + cc) * a ** 3 / 6
                   + (5 - 18 * t + t ** 2 + 72 * cc - 58 * _EP2) * a ** 5 / 120)
    y = _K0 * (m + n * np.tan(phi) * (a ** 2 / 2 + (5 - t + 9 * cc + 4 * cc ** 2) * a ** 4 / 24
                                      + (61 - 58 * t + t ** 2 + 600 * cc - 330 * _EP2) * a ** 6 / 720))
    return np.column_stack([x + _FE, y])


def signed_area(xy: np.ndarray) -> float:
    """Shoelace formula; positive = counter-clockwise (y axis pointing north)."""
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
@dataclass
class Region:
    code: str
    county: str
    name: str
    props: dict
    # polygons[p][0] = outer ring (CCW), polygons[p][1:] = holes (CW); ring = int vertex ids
    polygons: list = field(default_factory=list)
    bbox: tuple = (0, 0, 0, 0)        # in projected metres (xmin, ymin, xmax, ymax)

    def rings(self):
        for poly in self.polygons:
            yield from poly


@dataclass
class Dataset:
    lonlat: np.ndarray                # (N,2) unique vertices, degrees
    xy: np.ndarray                    # (N,2) projected metres
    regions: list

    @property
    def n_ring_vertices(self) -> int:
        return sum(len(r) for reg in self.regions for r in reg.rings())


def _clean_ring(ids: np.ndarray) -> np.ndarray:
    if len(ids) > 1 and ids[0] == ids[-1]:
        ids = ids[:-1]                                    # drop GeoJSON closing point
    if len(ids) > 1:                                      # drop consecutive duplicates
        keep = np.ones(len(ids), bool)
        keep[1:] = ids[1:] != ids[:-1]
        if ids[-1] == ids[0] and len(ids) > 1:
            keep[-1] = False
        ids = ids[keep]
    return ids


def load_dataset(path: Path) -> Dataset:
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)

    # 1) collect every ring as a coordinate block
    blocks, layout = [], []          # layout: per feature -> list of polygons -> list of ring block indices
    for feat in gj["features"]:
        g = feat["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        flayout = []
        for poly in polys:
            playout = []
            for ring in poly:
                playout.append(len(blocks))
                blocks.append(np.asarray(ring, dtype=np.float64))
            flayout.append(playout)
        layout.append(flayout)

    allpts = np.concatenate(blocks)
    # 2) unique vertex table: identical coordinates -> identical id
    uniq, inverse = np.unique(allpts, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    xy = tm2(uniq)
    offsets = np.cumsum([0] + [len(b) for b in blocks])

    regions = []
    for feat, flayout in zip(gj["features"], layout):
        p = feat["properties"]
        polygons = []
        for playout in flayout:
            rings = []
            for k, bi in enumerate(playout):
                ids = _clean_ring(inverse[offsets[bi]:offsets[bi + 1]].astype(np.int64))
                if len(ids) < 3:
                    continue
                area = signed_area(xy[ids])
                want_ccw = (k == 0)
                if (area > 0) != want_ccw:
                    ids = ids[::-1].copy()
                if k == 0 or rings:      # holes only if the outer ring survived
                    rings.append(ids)
            if rings:
                polygons.append(rings)
        allids = np.concatenate([r for poly in polygons for r in poly])
        pts = xy[allids]
        regions.append(Region(code=p["TOWNCODE"], county=p["COUNTYNAME"], name=p["TOWNNAME"],
                              props=p, polygons=polygons,
                              bbox=(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())))
    return Dataset(lonlat=uniq, xy=xy, regions=regions)


def region_area_km2(ds: Dataset, reg: Region) -> float:
    return sum(signed_area(ds.xy[r]) for r in reg.rings()) / 1e6


def ll_bbox_to_xy(lon0, lat0, lon1, lat1):
    """Projected bounding box of a lon/lat rectangle (corners + edge midpoints)."""
    lons = np.array([lon0, lon1, lon0, lon1, (lon0 + lon1) / 2, (lon0 + lon1) / 2, lon0, lon1])
    lats = np.array([lat0, lat0, lat1, lat1, lat0, lat1, (lat0 + lat1) / 2, (lat0 + lat1) / 2])
    p = tm2(np.column_stack([lons, lats]))
    return p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
