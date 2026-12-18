"""Step 3 - extension experiments (run after run_experiments.py).

    python src/run_extensions.py               # all sections (~15 min)
    python src/run_extensions.py --only A,C    # selected sections

  A  algorithms   : Douglas-Peucker vs Visvalingam-Whyatt at equal vertex budgets,
                    each with / without small-island protection
  B  encoding     : file formats, quantisation step, progressive transmission
  C  rendering    : anti-aliasing sample counts vs a 16x16 reference, timing, SSIM
  D  presentation : simplification / progressive-loading animations, comparison slider page

Outputs go to output/extensions/ (maps, charts, anim, viewer, results).
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoding import ProgressiveCodec, Quantizer, encode_binary, encode_topojson, huffman_encode  # noqa: E402
from geometry import Dataset, load_dataset  # noqa: E402
from importance import ArcImportance  # noqa: E402
from mapstyle import MapLayout, load_density, region_colors, render_map, render_window  # noqa: E402
from metrics import geojson_bytes, measure_raster, pixel_error, ssim, view_mask  # noqa: E402
from run_experiments import font, grid, label_image  # noqa: E402
from simplify import Topology  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "extensions"
H_EVAL = 1080
TOLS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
VARIANTS = ["dp", "vw", "dp+protect", "vw+protect"]
VAR_ZH = {"dp": "Douglas-Peucker", "vw": "Visvalingam-Whyatt", "dp+protect": "DP + 小島保護",
          "vw+protect": "VW + 小島保護"}
PENGHU = (119.30, 23.18, 119.75, 23.78)
MATSU_NS = (119.89, 26.13, 120.03, 26.25)
TAIPEI = (121.47, 25.00, 121.60, 25.10)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ctx:
    def __init__(self):
        log("loading")
        self.ds = load_dataset(ROOT / "data" / "townships.geojson")
        self.colors, _ = region_colors(self.ds, load_density(ROOT / "data" / "population_density.csv"))
        self.topo = Topology(self.ds)
        self.dp = ArcImportance(self.topo, "dp")
        self.vw = ArcImportance(self.topo, "vw")
        self.orig = self.topo.simplify(0)
        lay = MapLayout(H_EVAL)
        self.mask = view_mask((lay.H, lay.W), lay.views())
        cv, _ = render_map(self.ds, self.orig, self.colors, H=H_EVAL, annotate=False)
        self.ref = cv.rgb.copy()

    def variant(self, name, tol):
        """Simplification at the vertex budget of DP(tol)."""
        n = int(sum(m.sum() for m in self.dp.masks(tol)))
        protect = name.endswith("+protect")
        if name.startswith("dp"):
            return self.dp.select(tol, protect=protect, tol_label=tol)
        return self.vw.select(self.vw.threshold_for_budget(n), protect=protect, tol_label=tol)

    def quality(self, smap, ds=None):
        cv, _ = render_map(ds or self.ds, smap, self.colors, H=H_EVAL, annotate=False)
        pe = pixel_error(self.ref, cv.rgb, self.mask)
        return {"changed32": round(pe["changed32"], 4), "mae": round(pe["mae"], 4),
                "ssim": round(ssim(self.ref, cv.rgb, self.mask), 6)}


def arc_vertices(smap):
    return int(sum(m.sum() for m in smap.arc_masks))


# ---------------------------------------------------------------------------
def section_a(c: Ctx, res: dict):
    log("A: DP vs VW, island protection")
    rows, maps = [], {}
    for tol in TOLS:
        for v in VARIANTS:
            sm = c.variant(v, tol)
            maps[(v, tol)] = sm
            q = c.quality(sm)
            rows.append({"variant": v, "dp_tol_m": tol, "arc_vertices": arc_vertices(sm),
                         "vertices": sm.n_vertices, "rings_dropped": sm.dropped_rings,
                         "regions_lost": sum(1 for r in sm.regions if not r),
                         "protect_added": sm.protect_added, **q})
            log(f"  {v:11s} tol={tol:5}  arcV={rows[-1]['arc_vertices']:7d} dropped={sm.dropped_rings:4d} "
                f"changed={q['changed32']:.3f} ssim={q['ssim']:.4f}")
    log("  raster IoU / overlaps")
    meas = measure_raster(c.ds, c.orig, maps, px_m=40, S=4, log=lambda *a: None)
    meas.pop("_land_km2")
    for r in rows:
        m = meas[(r["variant"], r["dp_tol_m"])]
        r.update({"iou_mean": round(m["iou_mean"], 6), "iou_min": round(m["iou_min"], 6),
                  "iou_p05": round(m["iou_p05"], 6), "overlap_km2": round(m["overlap_km2"], 6),
                  "gap_km2": round(m["gap_km2"], 6)})
    res["A"] = rows

    # zoom comparison at the budget of DP 200 m
    cells = []
    for name, bb in (("澎湖", PENGHU), ("馬祖南竿、北竿", MATSU_NS)):
        for v in VARIANTS:
            sm = maps[(v, 200)]
            cv = render_window(c.ds, sm, c.colors, bb, W=420, line_scale=1.6)
            cells.append(label_image(Image.fromarray(cv.to_uint8()),
                                     f"{name}｜{VAR_ZH[v]}", size=17))
    g = grid(cells, cols=4)
    g.save(OUT / "maps" / "algorithms_zoom_200m.png")
    charts_a(rows)


def charts_a(rows):
    plt = _plt()
    colors = {"dp": "#1f6fb4", "vw": "#d9661f", "dp+protect": "#1f6fb4", "vw+protect": "#d9661f"}
    style = {"dp": "o-", "vw": "s-", "dp+protect": "o--", "vw+protect": "s--"}
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for v in VARIANTS:
        rr = [r for r in rows if r["variant"] == v]
        x = [r["arc_vertices"] for r in rr]
        kw = dict(color=colors[v], label=VAR_ZH[v], alpha=1 if "+" not in v else 0.75)
        axs[0, 0].plot(x, [r["changed32"] for r in rr], style[v], **kw)
        axs[0, 1].plot(x, [r["ssim"] for r in rr], style[v], **kw)
        axs[1, 0].plot(x, [r["iou_min"] for r in rr], style[v], **kw)
        axs[1, 1].plot(x, [r["rings_dropped"] for r in rr], style[v], **kw)
    titles = [("變動像素 %（1080p，越低越好）", "%"), ("SSIM（1080p，越高越好）", "SSIM"),
              ("最差鄉鎮的 IoU（越高越好）", "IoU"), ("消失的環（小島）數", "個")]
    for ax, (t, yl) in zip(axs.ravel(), titles):
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("保留的 arc 頂點數（log，往右越精簡）")
        ax.set_ylabel(yl)
        ax.set_title(t, loc="left", fontsize=12)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "charts" / "algorithms.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def section_b(c: Ctx, res: dict):
    log("B: encodings")
    ds, topo = c.ds, c.topo
    out = {"formats": [], "quantization": [], "progressive": {}}
    quant1 = Quantizer(ds.xy, 1.0)
    for tol in (0, 20, 100, 500):
        sm = c.dp.select(tol)
        sarcs = [a[m] for a, m in zip(topo.arcs, sm.arc_masks)]
        gj = geojson_bytes(ds, sm)
        tj = encode_topojson(topo, sarcs, quant1)
        bn = encode_binary(topo, sarcs, quant1)
        row = {"tol_m": tol, "vertices": sm.n_vertices, "arc_vertices": arc_vertices(sm),
               "GeoJSON": len(gj), "GeoJSON+gzip": len(gzip.compress(gj, 9)),
               "TopoJSON(q=1m)": len(tj), "TopoJSON+gzip": len(gzip.compress(tj, 9)),
               "TWM1 binary": len(bn), "TWM1+Huffman": len(huffman_encode(bn)),
               "TWM1+zlib": len(zlib.compress(bn, 9))}
        out["formats"].append(row)
        log("  formats", row)
    sm20 = c.dp.select(20)
    (OUT / "results" / "townships_dp20_q1m.twm").write_bytes(
        encode_binary(topo, [a[m] for a, m in zip(topo.arcs, sm20.arc_masks)], quant1))

    for tol in (5, 20, 100):
        sm = c.dp.select(tol)
        sarcs = [a[m] for a, m in zip(topo.arcs, sm.arc_masks)]
        for q in (0.1, 0.5, 1, 2, 5, 10, 20, 50, 100):
            quant = Quantizer(ds.xy, q)
            bn = encode_binary(topo, sarcs, quant)
            dsq = Dataset(ds.lonlat, quant.dequantize(), ds.regions)
            qual = c.quality(sm, dsq)
            row = {"tol_m": tol, "q_m": q, "bytes": len(bn), "bytes_huffman": len(huffman_encode(bn)), **qual}
            out["quantization"].append(row)
            log(f"  quant tol={tol} q={q}: {len(bn)} B  changed={qual['changed32']:.3f} ssim={qual['ssim']:.4f}")

    thresholds = [2000, 1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, 0]
    codec = ProgressiveCodec(topo, c.dp, quant1, thresholds)
    layers = codec.encode()
    dsq = Dataset(ds.lonlat, quant1.dequantize(), ds.regions)
    stages, cum = [], 0
    for k, layer in enumerate(layers):
        cum += len(layer)
        t = np.inf if k == 0 else thresholds[k - 1]
        sm = c.dp.select(t if np.isfinite(t) else 1e18)
        sarcs = [a[m] for a, m in zip(topo.arcs, sm.arc_masks)]
        single = len(encode_binary(topo, sarcs, quant1))
        qual = c.quality(sm, dsq)
        stages.append({"stage": "base" if k == 0 else f"≤{t} m", "tol_m": None if k == 0 else t,
                       "layer_bytes": len(layer), "cumulative_bytes": cum, "single_shot_bytes": single,
                       "arc_vertices": arc_vertices(sm), **qual})
        log(f"  progressive {stages[-1]['stage']:>8s}: +{len(layer):8d} B  cum={cum:9d}  single={single:9d} "
            f"ssim={qual['ssim']:.4f}")
    out["progressive"] = {"q_m": 1.0, "stages": stages}
    res["B"] = out
    charts_b(out)
    # stage strip
    cells = []
    for k in (0, 1, 3, 5, 7):
        t = np.inf if k == 0 else thresholds[k - 1]
        sm = c.dp.select(t if np.isfinite(t) else 1e18)
        img, _ = render_map(dsq, sm, c.colors, H=640, title="漸進式傳輸",
                            footnote=f"已接收 {stages[k]['cumulative_bytes'] / 1000:,.0f} KB"
                                     f"（{stages[k]['stage']}）")
        cells.append(img)
    grid(cells, cols=len(cells)).save(OUT / "maps" / "progressive_stages.png")


def charts_b(out):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    ax = axs[0]
    fmts = ["GeoJSON", "GeoJSON+gzip", "TopoJSON(q=1m)", "TopoJSON+gzip", "TWM1 binary", "TWM1+Huffman", "TWM1+zlib"]
    tols = [r["tol_m"] for r in out["formats"]]
    w = 0.8 / len(tols)
    for i, r in enumerate(out["formats"]):
        ax.bar(np.arange(len(fmts)) + i * w, [r[f] / 1000 for f in fmts], w, label=f"容許誤差 {r['tol_m']} m")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(fmts)) + w * (len(tols) - 1) / 2, fmts, rotation=25, ha="right")
    ax.set_ylabel("KB (log)")
    ax.set_title("各種格式的檔案大小", loc="left")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    ax = axs[1]
    for tol, col in zip((5, 20, 100), ("#9ecae1", "#2171b5", "#08306b")):
        rr = [r for r in out["quantization"] if r["tol_m"] == tol]
        ax.plot([r["bytes_huffman"] / 1000 for r in rr], [r["ssim"] for r in rr], "o-", color=col,
                label=f"DP {tol} m")
        for r in rr:
            ax.annotate(f"q={r['q_m']:g}", (r["bytes_huffman"] / 1000, r["ssim"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("TWM1 + Huffman 大小 KB (log)")
    ax.set_ylabel("SSIM（1080p）")
    ax.set_title("率失真：簡化容許誤差 × 量化步長 q", loc="left")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axs[2]
    st = out["progressive"]["stages"]
    ax.plot([s["cumulative_bytes"] / 1000 for s in st], [s["ssim"] for s in st], "o-", color="#1f6fb4",
            label="漸進式（累計接收量）")
    ax.plot([s["single_shot_bytes"] / 1000 for s in st], [s["ssim"] for s in st], "s--", color="#d9661f",
            label="一次傳送該層級的完整檔")
    for s in st[::2]:
        ax.annotate(s["stage"], (s["cumulative_bytes"] / 1000, s["ssim"]), fontsize=8, xytext=(4, -10),
                    textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("已傳送 KB (log)")
    ax.set_ylabel("SSIM（1080p）")
    ax.set_title("漸進式傳輸：收到多少資料、畫面品質多少", loc="left")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "charts" / "encoding.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def section_c(c: Ctx, res: dict):
    log("C: anti-aliasing")
    rows = []
    for scope in ("全臺 1080p", "臺北市放大"):
        imgs, times = {}, {}
        for S in (16, 1, 2, 4, 8):
            tt = []
            for _ in range(1 if S == 16 else 3):
                t0 = time.perf_counter()
                if scope.startswith("全臺"):
                    cv, _ = render_map(c.ds, c.orig, c.colors, H=H_EVAL, S=S, annotate=False)
                else:
                    cv = render_window(c.ds, c.orig, c.colors, TAIPEI, W=900, S=S, line_scale=1.2)
                tt.append(time.perf_counter() - t0)
            imgs[S], times[S] = cv.rgb.copy(), statistics.median(tt)
        ref = imgs[16]
        for S in (1, 2, 4, 8, 16):
            d = np.abs(imgs[S] - ref).max(axis=2) * 255
            rows.append({"scope": scope, "S": S, "samples_per_px": S * S, "render_s": round(times[S], 3),
                         "mae_vs_16": round(float(np.abs(imgs[S] - ref).mean() * 255), 4),
                         "pct_px_diff_ge8": round(float((d >= 8).mean() * 100), 4),
                         "ssim_vs_16": round(ssim(ref, imgs[S]), 6)})
            log("  ", rows[-1])
        if scope == "臺北市放大":
            # crop where 1 sample/px differs most from the reference (i.e. where the edges are)
            h, w = 60, 90
            dm = np.abs(imgs[1] - ref).sum(axis=2)
            I = np.pad(dm.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            win = I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w]
            y0, x0 = np.unravel_index(int(np.argmax(win)), win.shape)
            crops = []
            for S in (1, 2, 4, 8, 16):
                cr = Image.fromarray((np.clip(imgs[S][y0:y0 + h, x0:x0 + w], 0, 1) * 255).astype(np.uint8))
                cr = cr.resize((w * 6, h * 6), Image.NEAREST)
                crops.append(label_image(cr, f"{S}×{S} = {S * S} 取樣/像素", size=18))
            grid(crops, cols=5).save(OUT / "maps" / "antialiasing_crops.png")
    res["C"] = rows
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for scope, col in (("全臺 1080p", "#1f6fb4"), ("臺北市放大", "#d9661f")):
        rr = [r for r in rows if r["scope"] == scope and r["S"] < 16]
        axs[0].plot([r["samples_per_px"] for r in rr], [r["mae_vs_16"] for r in rr], "o-", color=col, label=scope)
        axs[1].plot([r["samples_per_px"] for r in rr], [r["render_s"] for r in rr], "o-", color=col, label=scope)
    for ax, t, yl in ((axs[0], "與 16×16 參考圖的平均誤差", "MAE (0–255)"), (axs[1], "繪製時間", "秒")):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64], ["1×1", "2×2", "4×4", "8×8"])
        ax.set_xlabel("每像素取樣數")
        ax.set_ylabel(yl)
        ax.set_title(t, loc="left")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "charts" / "antialiasing.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def section_d(c: Ctx, res: dict):
    log("D: animations and viewer")
    anim = OUT / "anim"
    # 全臺 1080p 一個像素約 400 m，100 m 以下畫面幾乎不變；共用邊界法保留交會點，
    # 3000–5000 m 以上頂點數不再下降（約 2,000 點）。因此從原圖直接跳到 100 m，
    # 再以較大間距到 5000 m，讓每一格的變化都看得出來。一輪 8 秒。
    frames = []
    for t in (0, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000):
        sm = c.dp.select(float(t))
        label = "原始（未簡化）" if t == 0 else f"容許誤差 {t:,} m"
        img, _ = render_map(c.ds, sm, c.colors, H=640, title="Douglas-Peucker 簡化",
                            footnote=f"{label}・{sm.n_vertices:,} 個頂點")
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
    n = len(frames)
    frames[0].save(anim / "simplification.gif", save_all=True, append_images=frames[1:] + frames[::-1][1:-1],
                   duration=[1200] + [450] * (n - 2) + [1400] + [150] * (n - 2), loop=0)

    st = res.get("B", {}).get("progressive", {}).get("stages")
    thresholds = [2000, 1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, 0]
    quant1 = Quantizer(c.ds.xy, 1.0)
    dsq = Dataset(c.ds.lonlat, quant1.dequantize(), c.ds.regions)
    frames = []
    for k in range(len(thresholds) + 1):
        t = 1e18 if k == 0 else thresholds[k - 1]
        sm = c.dp.select(t)
        kb = f"{st[k]['cumulative_bytes'] / 1000:,.0f} KB" if st else ""
        img, _ = render_map(dsq, sm, c.colors, H=640, title="漸進式傳輸",
                            footnote=f"已接收 {kb}・{'基礎層' if k == 0 else f'精細到 {t} m'}")
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
    frames[0].save(anim / "progressive.gif", save_all=True, append_images=frames[1:],
                   duration=[700] * (len(frames) - 1) + [2000], loop=0)

    viewer = OUT / "viewer"
    (viewer / "img").mkdir(parents=True, exist_ok=True)
    levels = [20, 100, 500, 2000]
    items = {"full": {}, "penghu": {}}
    for key, sm in [("orig", c.orig)] + [(f"{v}_{t}", c.variant(v, t)) for v in ("dp", "vw") for t in levels]:
        img, _ = render_map(c.ds, sm, c.colors, H=1000,
                            footnote="原始資料" if key == "orig" else f"{key.split('_')[0].upper()}・"
                            f"{sm.n_vertices:,} 個頂點")
        img.save(viewer / "img" / f"full_{key}.png", optimize=True)
        cv = render_window(c.ds, sm, c.colors, PENGHU, W=900, line_scale=1.6)
        Image.fromarray(cv.to_uint8()).save(viewer / "img" / f"penghu_{key}.png", optimize=True)
        items["full"][key] = items["penghu"][key] = sm.n_vertices
    (viewer / "index.html").write_text(VIEWER_HTML.replace("__COUNTS__", json.dumps(items["full"])),
                                       encoding="utf-8")


VIEWER_HTML = r"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>臺灣鄉鎮界線簡化：前後對比</title>
<style>
  :root { --fg:#1d2430; --muted:#5b6575; --line:#d9dee6; --accent:#1f6fb4; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Microsoft JhengHei","Noto Sans TC",system-ui,sans-serif; color:var(--fg); background:#f6f7f9; }
  header { padding:18px 24px 8px; }
  h1 { font-size:20px; margin:0 0 4px; }
  p.sub { margin:0; color:var(--muted); font-size:14px; }
  .controls { display:flex; flex-wrap:wrap; gap:18px; padding:12px 24px; align-items:center; font-size:14px; }
  .controls label { display:flex; gap:6px; align-items:center; }
  select { font:inherit; padding:4px 8px; border:1px solid var(--line); border-radius:6px; background:#fff; }
  .stage { position:relative; margin:0 24px 24px; background:#fff; border:1px solid var(--line); border-radius:8px;
           overflow:hidden; user-select:none; touch-action:none; cursor:ew-resize; max-width:1200px; }
  .stage img { display:block; width:100%; height:auto; }
  .stage img.top { position:absolute; inset:0; clip-path: inset(0 0 0 50%); }
  .bar { position:absolute; top:0; bottom:0; width:2px; background:var(--accent); left:50%; transform:translateX(-1px); }
  .knob { position:absolute; top:50%; left:50%; width:34px; height:34px; margin:-17px 0 0 -17px; border-radius:50%;
          background:var(--accent); color:#fff; display:grid; place-items:center; font-size:14px; box-shadow:0 1px 4px #0003; }
  .tag { position:absolute; top:10px; padding:3px 8px; font-size:13px; background:#ffffffd9; border:1px solid var(--line); border-radius:4px; }
  .tag.l { left:10px; } .tag.r { right:10px; }
  .stat { color:var(--muted); font-size:13px; }
</style></head><body>
<header>
  <h1>臺灣鄉鎮界線簡化：拖曳比較原圖與簡化圖</h1>
  <p class="sub">左邊是原始資料（1,147,634 個頂點），右邊是簡化後；拖曳中間的把手或用鍵盤左右鍵移動分隔線。所有圖都由專案自寫的繪圖器產生。</p>
</header>
<div class="controls">
  <label>範圍 <select id="scope"><option value="full">全臺</option><option value="penghu">澎湖群島放大</option></select></label>
  <label>演算法 <select id="alg"><option value="dp">Douglas-Peucker</option><option value="vw">Visvalingam-Whyatt（相同頂點數）</option></select></label>
  <label>容許誤差 <select id="tol"><option>20</option><option>100</option><option>500</option><option>2000</option></select> m</label>
  <span class="stat" id="stat"></span>
</div>
<div class="stage" id="stage" tabindex="0" aria-label="前後對比，用左右鍵移動分隔線">
  <img id="base" alt="原始資料"><img id="top" class="top" alt="簡化後">
  <div class="bar" id="bar"></div><div class="knob" id="knob">⇆</div>
  <span class="tag l">原始</span><span class="tag r" id="rtag">簡化後</span>
</div>
<script>
const counts = __COUNTS__;
const $ = id => document.getElementById(id);
let pos = 0.5;
function setPos(p) {
  pos = Math.min(1, Math.max(0, p));
  $("top").style.clipPath = `inset(0 0 0 ${pos * 100}%)`;
  $("bar").style.left = $("knob").style.left = `${pos * 100}%`;
}
function load() {
  const s = $("scope").value, a = $("alg").value, t = $("tol").value, key = `${a}_${t}`;
  $("base").src = `img/${s}_orig.png`;
  $("top").src = `img/${s}_${key}.png`;
  const n = counts[key], pct = (100 * n / counts.orig).toFixed(1);
  $("rtag").textContent = `${a.toUpperCase()} ${t} m`;
  $("stat").textContent = `頂點 ${n.toLocaleString()}（原始的 ${pct}%）`;
}
const stage = $("stage");
function fromEvent(e) { const r = stage.getBoundingClientRect(); setPos((e.clientX - r.left) / r.width); }
stage.addEventListener("pointerdown", e => { stage.setPointerCapture(e.pointerId); fromEvent(e); });
stage.addEventListener("pointermove", e => { if (e.buttons) fromEvent(e); });
stage.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft") setPos(pos - 0.02);
  if (e.key === "ArrowRight") setPos(pos + 0.02);
});
["scope", "alg", "tol"].forEach(id => $(id).addEventListener("change", load));
load(); setPos(0.5);
</script></body></html>
"""


# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    return plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="A,B,C,D")
    sections = set(ap.parse_args().only.upper().split(","))
    for d in ("maps", "charts", "anim", "viewer", "results"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    path = OUT / "results" / "extensions.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    c = Ctx()
    for name, fn in (("A", section_a), ("B", section_b), ("C", section_c), ("D", section_d)):
        if name in sections:
            fn(c, res)
            path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
