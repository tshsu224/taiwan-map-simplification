"""Quality metrics of a simplified map relative to the unsimplified one.

* pixel_error      : rendered images compared pixel by pixel at screen resolution.
* measure_raster   : all townships rasterised on a fine metric grid (default 40 m
                     pixels x 4x4 samples = 10 m sampling), tile by tile, giving
                       - per-township IoU  = |A ∩ A'| / |A ∪ A'|
                       - overlap area      = area covered by >= 2 townships
                       - gap area          = inland area covered by no township
                     "Inland" excludes a band of width (tolerance + 2 px) along the
                     original coastline, so coastline simplification itself is not
                     counted as a gap between neighbours.
"""
from __future__ import annotations

import gzip
import json

import numpy as np

from geometry import Dataset, ll_bbox_to_xy
from mapstyle import KINMEN_LL, MAIN_LL, MATSU_LL, SEA, View
from renderer import coverage, rings_to_edges


# ---------------------------------------------------------------------------
THRESHOLDS = (16, 32, 64)        # per-channel difference (0-255) that counts as a "changed" pixel


def pixel_error(ref: np.ndarray, img: np.ndarray, map_mask: np.ndarray) -> dict:
    """ref/img float RGB (H,W,3).  Changed pixels are counted inside the map frames and
    expressed as % of the land pixels of the reference; MAE is over land pixels (0-255)."""
    land = map_mask & (np.abs(ref - np.asarray(SEA, np.float32)).max(axis=2) > 1 / 255)
    diff = np.abs(ref - img).max(axis=2) * 255
    n = max(int(land.sum()), 1)
    out = {f"changed{t}": 100.0 * int(((diff >= t) & map_mask).sum()) / n for t in THRESHOLDS}
    out["mae"] = float(np.abs(ref - img)[land].mean()) * 255
    return out


def _gauss_blur(img: np.ndarray, sigma: float = 1.5, radius: int = 5) -> np.ndarray:
    """Separable Gaussian filter (edge-replicated), written as a sum of shifted copies."""
    x = np.arange(-radius, radius + 1)
    w = np.exp(-x ** 2 / (2 * sigma ** 2))
    w /= w.sum()
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (radius, radius)
        p = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        acc = np.zeros_like(out, dtype=np.float64)
        for k, wk in enumerate(w):
            acc += wk * np.take(p, np.arange(k, k + n), axis=axis)
        out = acc
    return out


def ssim(ref: np.ndarray, img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Structural similarity (Wang et al. 2004) on luminance, 11x11 Gaussian window (sigma 1.5).
    ref/img float RGB in [0,1].  Returns the mean SSIM over mask (or the whole image)."""
    wts = np.array([0.299, 0.587, 0.114])
    x = ref.astype(np.float64) @ wts
    y = img.astype(np.float64) @ wts
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = _gauss_blur(x), _gauss_blur(y)
    sxx = _gauss_blur(x * x) - mx * mx
    syy = _gauss_blur(y * y) - my * my
    sxy = _gauss_blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(s[mask].mean() if mask is not None else s.mean())


def view_mask(shape, views) -> np.ndarray:
    m = np.zeros(shape, bool)
    for v in views:
        x0, y0, x1, y1 = v.clip
        m[y0:y1, x0:x1] = True
    return m


# ---------------------------------------------------------------------------
def geojson_bytes(ds: Dataset, smap, decimals: int = 6) -> bytes:
    fmt = f"[{{:.{decimals}f}},{{:.{decimals}f}}]"
    feats = []
    for reg, polys in zip(ds.regions, smap.regions):
        pj = []
        for poly in polys:
            rj = []
            for ring in poly:
                ll = ds.lonlat[np.concatenate([ring, ring[:1]])]
                rj.append("[" + ",".join(map(fmt.format, ll[:, 0], ll[:, 1])) + "]")
            pj.append("[" + ",".join(rj) + "]")
        props = json.dumps({"TOWNCODE": reg.code, "COUNTYNAME": reg.county, "TOWNNAME": reg.name},
                           ensure_ascii=False, separators=(",", ":"))
        feats.append('{"type":"Feature","properties":' + props
                     + ',"geometry":{"type":"MultiPolygon","coordinates":[' + ",".join(pj) + "]}}")
    return ('{"type":"FeatureCollection","features":[' + ",".join(feats) + "]}").encode("utf-8")


def gzip_size(b: bytes) -> int:
    return len(gzip.compress(b, compresslevel=6))


# ---------------------------------------------------------------------------
def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Square (Chebyshev) dilation with radius r, separable, via cumulative sums."""
    if r <= 0:
        return mask.copy()
    out = mask.astype(np.int32)
    for axis in (0, 1):
        c = np.cumsum(out, axis=axis)
        n = out.shape[axis]
        pad = [(0, 0), (0, 0)]
        pad[axis] = (1, 0)
        c = np.pad(c, pad)
        hi = np.clip(np.arange(n) + r + 1, 0, n)
        lo = np.clip(np.arange(n) - r, 0, n)
        out = (np.take(c, hi, axis=axis) - np.take(c, lo, axis=axis)) > 0
        out = out.astype(np.int32)
    return out.astype(bool)


def measure_raster(ds: Dataset, orig, maps: dict, px_m: float = 40.0, S: int = 4,
                   tile: int = 2048, log=print):
    """maps: key -> SimplifiedMap.  Returns dict key -> metrics and per-region IoU arrays."""
    keys = list(maps)
    nreg = len(ds.regions)
    inter = np.zeros((len(keys), nreg))
    union = np.zeros((len(keys), nreg))
    overlap = np.zeros(len(keys))
    gap = np.zeros(len(keys))
    land_px = 0.0
    max_tol = max(m.tol for m in maps.values())
    margin = int(np.ceil(max_tol / px_m)) + 4
    px_area = px_m * px_m / 1e6
    for ll in (MAIN_LL, KINMEN_LL, MATSU_LL):
        wx0, wy0, wx1, wy1 = ll_bbox_to_xy(*ll)
        nx = int(np.ceil((wx1 - wx0) / px_m))
        ny = int(np.ceil((wy1 - wy0) / px_m))
        for ty in range(0, ny, tile):
            for tx in range(0, nx, tile):
                cw, ch = min(tile, nx - tx), min(tile, ny - ty)
                # tile window incl. margin, in world coords
                vx0 = wx0 + (tx - margin) * px_m
                vy1 = wy1 - (ty - margin) * px_m
                W, H = cw + 2 * margin, ch + 2 * margin
                view = View(vx0, vy1, 1 / px_m, 0.0, 0.0, (0, 0, W, H),
                            (vx0, vy1 - H * px_m, vx0 + W * px_m, vy1))
                regs = [i for i, r in enumerate(ds.regions) if view.sees(r.bbox)]
                if not regs:
                    continue
                P = view.project(ds.xy)
                core = (slice(margin, margin + ch), slice(margin, margin + cw))

                def cov_of(smap, i):
                    if not smap.regions[i]:
                        return None
                    return coverage(rings_to_edges([P[r] for r in smap.region_rings(i)]), view.clip, S)

                ocov = {}
                Co = np.zeros((H, W), np.float32)
                for i in regs:
                    r = cov_of(orig, i)
                    if r is not None:
                        ocov[i] = r
                        bx, by, c = r
                        Co[by:by + c.shape[0], bx:bx + c.shape[1]] += c
                land = Co > 0.5
                land_px += float(Co[core].sum())
                if not land.any():
                    continue
                sea = ~land
                core_mask = np.zeros((H, W), bool)
                core_mask[core] = True
                interior_cache = {}
                for ki, key in enumerate(keys):
                    smap = maps[key]
                    C = np.zeros((H, W), np.float32)
                    for i in regs:
                        r = cov_of(smap, i)
                        o = ocov.get(i)
                        if r is not None:
                            bx, by, c = r
                            C[by:by + c.shape[0], bx:bx + c.shape[1]] += c
                        # IoU contribution of region i inside the tile core
                        if r is None and o is None:
                            continue
                        boxes = [b for b in (r, o) if b is not None]
                        x0 = max(min(b[0] for b in boxes), margin)
                        y0 = max(min(b[1] for b in boxes), margin)
                        x1 = min(max(b[0] + b[2].shape[1] for b in boxes), margin + cw)
                        y1 = min(max(b[1] + b[2].shape[0] for b in boxes), margin + ch)
                        if x1 <= x0 or y1 <= y0:
                            continue
                        A = np.zeros((y1 - y0, x1 - x0), np.float32)
                        B = np.zeros_like(A)
                        for arr, b in ((A, o), (B, r)):
                            if b is None:
                                continue
                            bx, by, c = b
                            sx0, sy0 = max(bx, x0), max(by, y0)
                            sx1, sy1 = min(bx + c.shape[1], x1), min(by + c.shape[0], y1)
                            if sx1 > sx0 and sy1 > sy0:
                                arr[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = c[sy0 - by:sy1 - by, sx0 - bx:sx1 - bx]
                        inter[ki, i] += float(np.minimum(A, B).sum())
                        union[ki, i] += float(np.maximum(A, B).sum())
                    rad = int(np.ceil(smap.tol / px_m)) + 2
                    if rad not in interior_cache:
                        interior_cache[rad] = land & ~_dilate(sea, rad) & core_mask
                    interior = interior_cache[rad]
                    overlap[ki] += float(np.maximum(C[core] - 1, 0).sum())
                    gap[ki] += float(np.maximum(1 - C, 0)[interior].sum())
                log(f"    raster tile {ll[:2]} ({tx},{ty}) regions={len(regs)}")
    iou = np.where(union > 0, inter / np.maximum(union, 1e-12), np.nan)
    out = {}
    for ki, key in enumerate(keys):
        v = iou[ki]
        out[key] = {"overlap_km2": overlap[ki] * px_area, "gap_km2": gap[ki] * px_area,
                    "iou_mean": float(np.nanmean(v)), "iou_min": float(np.nanmin(v)),
                    "iou_p05": float(np.nanpercentile(v, 5)), "iou_region": v}
    out["_land_km2"] = land_px * px_area
    return out
