"""Choropleth styling and map layout (main map + Kinmen / Matsu insets + legend).

Every shape on the map - township fills, borders, inset frames, legend swatches -
is drawn by renderer.py.  Only the text glyphs are drawn with PIL (font
rasterisation is outside the scope of the project).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry import Dataset, ll_bbox_to_xy
from renderer import Canvas, coverage, rings_to_edges

FONT = "C:/Windows/Fonts/msjh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msjhbd.ttc"

# lon/lat windows
MAIN_LL = (119.28, 21.87, 122.13, 25.67)      # Taiwan, Penghu, Wuqiu, Pengjia islet
KINMEN_LL = (118.18, 24.36, 118.52, 24.54)
MATSU_LL = (119.88, 25.92, 120.53, 26.40)

# population density classes (persons / km2), ColorBrewer YlOrRd-8
BREAKS = [50, 100, 300, 1000, 3000, 10000, 20000]
LABELS = ["< 50", "50 – 100", "100 – 300", "300 – 1,000", "1,000 – 3,000",
          "3,000 – 10,000", "10,000 – 20,000", "20,000 以上"]
PALETTE = ["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c", "#b10026"]
SEA = (0.93, 0.95, 0.97)
TOWN_LINE = (0.35, 0.35, 0.35)
COUNTY_LINE = (0.12, 0.12, 0.12)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def load_density(path: Path) -> dict:
    with open(path, encoding="utf-8-sig") as f:
        return {r["TOWNCODE"]: float(r["density"]) for r in csv.DictReader(f)}


def region_colors(ds: Dataset, density: dict):
    cls = [int(np.searchsorted(BREAKS, density[r.code], side="right")) for r in ds.regions]
    return [hex_rgb(PALETTE[c]) for c in cls], cls


# ---------------------------------------------------------------------------
@dataclass
class View:
    """Maps projected metres into a pixel rectangle (uniform scale, y flipped)."""
    xmin: float
    ymax: float
    scale: float          # px per metre
    left: float
    top: float
    clip: tuple           # integer pixel rect (x0, y0, x1, y1)
    world: tuple          # visible world bbox (xmin, ymin, xmax, ymax)

    @staticmethod
    def fit(world, rect):
        """world bbox -> pixel rect (x0, y0, x1, y1), centred, aspect kept."""
        wx0, wy0, wx1, wy1 = world
        x0, y0, x1, y1 = rect
        s = min((x1 - x0) / (wx1 - wx0), (y1 - y0) / (wy1 - wy0))
        left = x0 + ((x1 - x0) - (wx1 - wx0) * s) / 2
        top = y0 + ((y1 - y0) - (wy1 - wy0) * s) / 2
        clip = (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))
        # visible world = the whole pixel rect mapped back
        vis = (wx0 - (left - x0) / s, wy1 - (y1 - top) / s, wx0 + (x1 - left) / s, wy1 + (top - y0) / s)
        return View(wx0, wy1, s, left, top, clip, vis)

    def project(self, xy):
        return np.column_stack([(xy[:, 0] - self.xmin) * self.scale + self.left,
                                (self.ymax - xy[:, 1]) * self.scale + self.top])

    def sees(self, bbox):
        v = self.world
        return not (bbox[2] < v[0] or bbox[0] > v[2] or bbox[3] < v[1] or bbox[1] > v[3])


def draw_geometry(canvas: Canvas, ds: Dataset, smap, colors, view: View,
                  line_scale: float = 1.0, borders: bool = True):
    P = view.project(ds.xy)
    for i, reg in enumerate(ds.regions):
        if not view.sees(reg.bbox) or not smap.regions[i]:
            continue
        canvas.fill([P[r] for r in smap.region_rings(i)], colors[i], clip=view.clip)
    if not borders:
        return
    groups = {0: [], 1: []}
    for ids, cls in smap.lines:
        pl = P[ids]
        if pl[:, 0].max() < view.clip[0] or pl[:, 0].min() > view.clip[2] \
                or pl[:, 1].max() < view.clip[1] or pl[:, 1].min() > view.clip[3]:
            continue
        groups[0 if cls == 0 else 1].append(pl)
    w0 = 0.5 * line_scale
    canvas.stroke(groups[0], w0, TOWN_LINE, clip=view.clip, alpha=0.75)
    canvas.stroke(groups[1], 2 * w0, COUNTY_LINE, clip=view.clip, alpha=0.9)


# ---------------------------------------------------------------------------
class MapLayout:
    """Main map on the right, left column with Matsu / Kinmen insets and legend."""

    def __init__(self, H: int):
        pad = round(H * 0.02)
        main_w = ll_bbox_to_xy(*MAIN_LL)
        mh, mw = main_w[3] - main_w[1], main_w[2] - main_w[0]
        main_px_h = H - 2 * pad
        main_px_w = main_px_h * mw / mh
        col = round(H * 0.40)
        self.W, self.H, self.pad, self.col = int(round(col + main_px_w + 2 * pad)), H, pad, col
        self.main = View.fit(main_w, (col + pad, pad, col + pad + main_px_w, H - pad))
        iw = col - pad
        y = round(H * 0.105)
        self.insets = []
        for name, ll, maxh in (("連江縣（馬祖）", MATSU_LL, 0.22), ("金門縣", KINMEN_LL, 0.15)):
            wb = ll_bbox_to_xy(*ll)
            ih = min(iw * (wb[3] - wb[1]) / (wb[2] - wb[0]), H * maxh)
            rect = (pad, y + round(H * 0.03), pad + iw, y + round(H * 0.03) + ih)
            self.insets.append((name, View.fit(wb, rect), rect))
            y = rect[3] + round(H * 0.01)
        self.legend_top = y + round(H * 0.02)

    def views(self):
        return [self.main] + [v for _, v, _ in self.insets]


def render_map(ds, smap, colors, H=1000, S=4, borders=True, annotate=True, title=None, footnote=None):
    lay = MapLayout(H)
    cv = Canvas(lay.W, lay.H, bg=(1, 1, 1), S=S)
    # sea backgrounds
    for v in lay.views():
        cv.rect(*v.clip, SEA)
    line_scale = max(0.7, H / 1000)
    for v in lay.views():
        draw_geometry(cv, ds, smap, colors, v, line_scale, borders)
    for _, v, rect in lay.insets:
        cv.rect_outline(*rect, max(1.0, H / 800), (0.3, 0.3, 0.3))
    # legend swatches
    sw = round(H * 0.021)
    y = lay.legend_top + round(H * 0.035)
    swatches = []
    for k, col in enumerate(PALETTE[::-1]):
        y0 = y + k * round(sw * 1.25)
        cv.rect(lay.pad, y0, lay.pad + sw * 1.6, y0 + sw, hex_rgb(col))
        cv.rect_outline(lay.pad, y0, lay.pad + sw * 1.6, y0 + sw, 0.8, (0.4, 0.4, 0.4))
        swatches.append((y0, LABELS[::-1][k]))
    if not annotate:
        return cv, lay
    img = Image.fromarray(cv.to_uint8())
    d = ImageDraw.Draw(img)
    fs = max(10, round(H * 0.019))
    f = ImageFont.truetype(FONT, fs)
    fb = ImageFont.truetype(FONT_BOLD, round(fs * 1.35))
    d.text((lay.pad, lay.pad), title or "臺灣鄉鎮市區人口密度", font=fb, fill=(20, 20, 20))
    d.text((lay.pad, lay.pad + round(fs * 1.9)), "2025 年 10 月戶籍人口 ÷ 行政區面積", font=f, fill=(80, 80, 80))
    for name, v, rect in lay.insets:
        d.text((rect[0], rect[1] - round(fs * 1.35)), name, font=f, fill=(40, 40, 40))
    d.text((lay.pad, lay.legend_top), "人 / 平方公里", font=ImageFont.truetype(FONT_BOLD, fs), fill=(20, 20, 20))
    for y0, lab in swatches:
        d.text((lay.pad + sw * 2.0, y0 + (sw - fs) / 2 - 2), lab, font=f, fill=(30, 30, 30))
    fn = footnote or ""
    fsm = ImageFont.truetype(FONT, max(9, round(fs * 0.72)))
    lines = ["資料：內政部國土測繪中心 鄉鎮市區界線 (1140318)", "　　　內政部戶政司 村里人口 (11410)",
             "未繪出：東沙、南沙太平島（旗津區）、釣魚臺（頭城鎮）"]
    lh = round(fs * 0.95)
    for k, line in enumerate(lines):
        d.text((lay.pad, lay.H - lay.pad - lh * (len(lines) - k)), line, font=fsm, fill=(100, 100, 100))
    if fn:
        d.text((lay.col + lay.pad + 8, lay.H - lay.pad - round(fs * 1.5)), fn, font=f, fill=(60, 60, 60))
    return img, lay


def render_window(ds, smap, colors, ll_bbox, W=600, S=4, borders=True, line_scale=1.0):
    wb = ll_bbox_to_xy(*ll_bbox)
    H = int(round(W * (wb[3] - wb[1]) / (wb[2] - wb[0])))
    cv = Canvas(W, H, bg=SEA, S=S)
    view = View.fit(wb, (0, 0, W, H))
    draw_geometry(cv, ds, smap, colors, view, line_scale, borders)
    return cv


def coverage_sum_window(ds, smap, view: View, S=4):
    """Sum of every township's coverage per pixel (1 = covered exactly once)."""
    x0, y0, x1, y1 = view.clip
    C = np.zeros((y1 - y0, x1 - x0), np.float32)
    P = view.project(ds.xy)
    for i, reg in enumerate(ds.regions):
        if not view.sees(reg.bbox) or not smap.regions[i]:
            continue
        r = coverage(rings_to_edges([P[r] for r in smap.region_rings(i)]), view.clip, S)
        if r is None:
            continue
        bx, by, c = r
        C[by - y0:by - y0 + c.shape[0], bx - x0:bx - x0 + c.shape[1]] += c
    return C
