"""Step 2 - run every experiment and write all maps, charts and tables.

    python src/run_experiments.py            # full run (~15-25 min)
    python src/run_experiments.py --quick    # smoke test (~1-2 min)

Outputs (output/):
  maps/choropleth_original.png         output 1: full-resolution choropleth
  maps/choropleth_recommended.png      the map at the recommended tolerance
  maps/compare_levels.png              output 2: side-by-side tolerance levels
  maps/zoom_levels.png                 output 2: zoomed coastlines / islands
  maps/gaps_independent_vs_shared.png  output 4: slivers between neighbours
  charts/*.png                         output 3/4: metric curves
  results/metrics.csv|json             every number
  results/tables.md                    markdown tables used in the report
  geojson/*.geojson                    simplified data at the recommended tolerance
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import load_dataset, ll_bbox_to_xy  # noqa: E402
from mapstyle import (FONT, FONT_BOLD, MapLayout, View, coverage_sum_window, draw_geometry,  # noqa: E402
                      load_density, region_colors, render_map, render_window)
from metrics import geojson_bytes, gzip_size, measure_raster, pixel_error, view_mask  # noqa: E402
from renderer import Canvas  # noqa: E402
from simplify import Topology, simplify_independent  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
METHODS = ("independent", "shared")
METHOD_ZH = {"independent": "各區獨立簡化", "shared": "共用邊界簡化"}

ZOOMS = [("澎湖群島", (119.30, 23.18, 119.75, 23.78)),
         ("金門", (118.18, 24.38, 118.50, 24.53)),
         ("馬祖南竿、北竿", (119.89, 26.13, 120.03, 26.25)),
         ("東北角（基隆—鼻頭角）", (121.70, 25.05, 121.95, 25.20))]
GAP_WINDOW = ("臺中市中心", (120.62, 24.10, 120.74, 24.19))


ZOOM_TOLS = [0, 20, 100, 500]
LEVEL_TOLS = [0, 100, 500, 2000]
VISIBLE_THRESHOLD = 32     # a pixel "changes" when a channel differs by >= 32/255
VISIBLE_PCT = 1.0          # a level is "visually unchanged" if < 1 % of land pixels change


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def label_image(img: Image.Image, text: str, size=20, pad=8) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + size + 2 * pad), "white")
    out.paste(img, (0, size + 2 * pad))
    ImageDraw.Draw(out).text((pad, pad - 2), text, font=font(size, True), fill=(20, 20, 20))
    return out


def grid(images, cols, gap=12, bg="white"):
    rows = (len(images) + cols - 1) // cols
    cw = max(i.width for i in images)
    rh = [max(i.height for i in images[r * cols:(r + 1) * cols]) for r in range(rows)]
    out = Image.new("RGB", (cols * cw + (cols + 1) * gap, sum(rh) + (rows + 1) * gap), bg)
    y = gap
    for r in range(rows):
        for c in range(cols):
            k = r * cols + c
            if k < len(images):
                out.paste(images[k], (gap + c * (cw + gap), y))
        y += rh[r] + gap
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outputs-only", action="store_true",
                    help="rebuild tables, charts and maps from output/results/metrics.json")
    args = ap.parse_args()
    quick = args.quick
    TOLS = [0, 100, 1000] if quick else [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
    SCREENS = [720] if quick else [720, 1080, 1440, 2160]
    TIME_H = 1080
    TIME_RUNS = 1 if quick else 3
    RASTER_PX = 200 if quick else 40

    for d in ("maps", "charts", "results", "geojson"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    log("loading data")
    ds = load_dataset(ROOT / "data" / "townships.geojson")
    density = load_density(ROOT / "data" / "population_density.csv")
    colors, _ = region_colors(ds, density)
    topo = Topology(ds)
    tstats = topo.stats()
    log("topology", tstats)
    if args.outputs_only:
        with open(OUT / "results" / "metrics.json", encoding="utf-8") as f:
            make_outputs(json.load(f), ds, topo, colors)
        return

    # ------------------------------------------------------------------ simplify
    maps, rows = {}, {}
    orig_bytes = None
    for m in METHODS:
        for tol in TOLS:
            t0 = time.perf_counter()
            sm = simplify_independent(ds, tol) if m == "independent" else topo.simplify(tol)
            t_simp = time.perf_counter() - t0
            b = geojson_bytes(ds, sm)
            if tol == 0 and orig_bytes is None:
                orig_bytes = len(b)
            maps[(m, tol)] = sm
            rows[(m, tol)] = {"method": m, "tol_m": tol, "vertices": sm.n_vertices,
                              "rings_dropped": sm.dropped_rings,
                              "regions_lost": sum(1 for r in sm.regions if not r),
                              "simplify_s": round(t_simp, 3),
                              "geojson_MB": round(len(b) / 1e6, 3), "geojson_gzip_MB": round(gzip_size(b) / 1e6, 3)}
            log(f"simplified {m:11s} tol={tol:5}  vertices={sm.n_vertices:8d}  geojson={len(b) / 1e6:6.2f} MB")
    # vertices stored once per arc (what a TopoJSON file would contain)
    for tol in TOLS:
        rows[("shared", tol)]["arc_vertices"] = int(sum(len(a) for a, _ in maps[("shared", tol)].lines))

    # ------------------------------------------------------------------ render time + pixel error
    for H in SCREENS:
        lay = MapLayout(H)
        mask = view_mask((lay.H, lay.W), lay.views())
        for m in METHODS:
            ref = None
            for tol in TOLS:
                runs = TIME_RUNS if H == TIME_H or quick else 1
                times = []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    cv, _ = render_map(ds, maps[(m, tol)], colors, H=H, annotate=False)
                    times.append(time.perf_counter() - t0)
                if H == TIME_H or (quick and H == SCREENS[0]):
                    rows[(m, tol)]["render_s"] = round(statistics.median(times), 3)
                if tol == 0:
                    ref = cv.rgb.copy()
                pe = pixel_error(ref, cv.rgb, mask)
                for k, v in pe.items():
                    rows[(m, tol)][f"{k}_{H}"] = round(v, 4)
                log(f"render H={H} {m:11s} tol={tol:5}  {statistics.median(times):6.2f}s  "
                    + "  ".join(f"{k}={v:.3f}" for k, v in pe.items()))

    # ------------------------------------------------------------------ raster IoU / gaps / overlaps
    log("raster measurement")
    meas = measure_raster(ds, maps[("shared", 0)], maps, px_m=RASTER_PX, S=4, log=lambda *a: None)
    land_km2 = meas.pop("_land_km2")
    for key, v in meas.items():
        rows[key].update({k: (round(x, 6) if isinstance(x, float) else x)
                          for k, x in v.items() if k != "iou_region"})
        worst = int(np.nanargmin(v["iou_region"]))
        rows[key]["iou_min_region"] = ds.regions[worst].county + ds.regions[worst].name
        log(f"raster {key}  IoU mean={v['iou_mean']:.4f} min={v['iou_min']:.4f}  "
            f"gap={v['gap_km2']:.3f} overlap={v['overlap_km2']:.3f} km2")

    table = [rows[(m, t)] for m in METHODS for t in TOLS]
    summary = {"topology": tstats, "land_km2_measured": land_km2, "raster_px_m": RASTER_PX,
               "tolerances": TOLS, "screens": SCREENS, "rows": table,
               "original_vertices": ds.n_ring_vertices, "unique_vertices": len(ds.xy)}
    with open(OUT / "results" / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    make_outputs(summary, ds, topo, colors, maps)


def recommend(summary, threshold=VISIBLE_THRESHOLD, pct=VISIBLE_PCT):
    rows = {(r["method"], r["tol_m"]): r for r in summary["rows"]}
    rec = []
    for H in summary["screens"]:
        m_per_px = 1 / MapLayout(H).main.scale
        emp = 0                     # largest tolerance such that it and all smaller ones stay below pct
        for t in summary["tolerances"]:
            if rows[("shared", t)][f"changed{threshold}_{H}"] < pct:
                emp = t
            else:
                break
        rec.append({"screen_map_height_px": H, "m_per_px": round(m_per_px, 1),
                    "half_pixel_m": round(m_per_px / 2, 1), "empirical_max_tol_m": emp})
    return rec


def make_outputs(summary, ds, topo, colors, maps=None):
    maps = dict(maps or {})

    def get(m, tol):
        if (m, tol) not in maps:
            maps[(m, tol)] = simplify_independent(ds, tol) if m == "independent" else topo.simplify(tol)
        return maps[(m, tol)]

    rec = recommend(summary)
    rec_tol = next((r["empirical_max_tol_m"] for r in rec if r["screen_map_height_px"] == 1080),
                   rec[0]["empirical_max_tol_m"])
    summary.update({"visible_threshold": VISIBLE_THRESHOLD, "visible_pct": VISIBLE_PCT,
                    "recommendation": rec, "recommended_tol_1080": rec_tol})
    with open(OUT / "results" / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    table = summary["rows"]
    fields = list(dict.fromkeys(k for r in table for k in r))
    with open(OUT / "results" / "metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)
    write_tables(summary, OUT / "results" / "tables.md")
    make_charts(summary, OUT / "charts")

    # ------------------------------------------------------------------ maps
    log("maps")
    sm0 = get("shared", 0)
    img, _ = render_map(ds, sm0, colors, H=2000,
                        footnote=f"原始資料（未簡化）・{sm0.n_vertices:,} 個頂點")
    img.save(OUT / "maps" / "choropleth_original.png")
    smr = get("shared", rec_tol)
    img, _ = render_map(ds, smr, colors, H=2000,
                        footnote=f"共用邊界簡化，容許誤差 {rec_tol} m・{smr.n_vertices:,} 個頂點")
    img.save(OUT / "maps" / "choropleth_recommended.png")
    for m in METHODS:
        sm = get(m, rec_tol)
        (OUT / "geojson" / f"townships_{m}_{rec_tol}m.geojson").write_bytes(geojson_bytes(ds, sm))

    panels = []
    for tol in LEVEL_TOLS:
        sm = get("shared", tol)
        img, _ = render_map(ds, sm, colors, H=900, title=f"容許誤差 {tol} m",
                            footnote=f"{sm.n_vertices:,} 個頂點")
        panels.append(img)
    grid(panels, cols=len(panels)).save(OUT / "maps" / "compare_levels.png")

    cells = []
    for name, bb in ZOOMS:
        for tol in ZOOM_TOLS:
            sm = get("shared", tol)
            cv = render_window(ds, sm, colors, bb, W=420, line_scale=1.6)
            cells.append(label_image(Image.fromarray(cv.to_uint8()), f"{name}　{tol} m", size=18))
    grid(cells, cols=len(ZOOM_TOLS)).save(OUT / "maps" / "zoom_levels.png")

    gap_panels = []
    for tol in (100, 500):
        for m in METHODS:
            sm = get(m, tol)
            gap_panels.append(label_image(gap_image(ds, sm, get("shared", 0), colors, GAP_WINDOW[1]),
                                          f"{METHOD_ZH[m]}　容許誤差 {tol} m", size=20))
    g = grid(gap_panels, cols=2)
    legend = Image.new("RGB", (g.width, 46), "white")
    d = ImageDraw.Draw(legend)
    d.rectangle((14, 12, 40, 34), fill=(220, 30, 30)); d.text((48, 10), "重疊（被兩個鄉鎮同時覆蓋）", font=font(18), fill=(0, 0, 0))
    d.rectangle((330, 12, 356, 34), fill=(20, 60, 230)); d.text((364, 10), "空隙（沒有任何鄉鎮覆蓋）", font=font(18), fill=(0, 0, 0))
    d.text((640, 10), f"範圍：{GAP_WINDOW[0]}", font=font(18), fill=(80, 80, 80))
    out = Image.new("RGB", (g.width, g.height + legend.height), "white")
    out.paste(g, (0, 0)); out.paste(legend, (0, g.height))
    out.save(OUT / "maps" / "gaps_independent_vs_shared.png")
    log("done; recommended tolerance for 1080p:", rec_tol, "m")


def gap_image(ds, smap, orig, colors, ll_bbox, W=640):
    wb = ll_bbox_to_xy(*ll_bbox)
    H = int(round(W * (wb[3] - wb[1]) / (wb[2] - wb[0])))
    view = View.fit(wb, (0, 0, W, H))
    cv = Canvas(W, H, bg=(1, 1, 1), S=4)
    light = [tuple(0.55 + 0.45 * np.asarray(c)) for c in colors]
    draw_geometry(cv, ds, smap, light, view, line_scale=1.0, borders=False)
    C = coverage_sum_window(ds, smap, view)
    Co = coverage_sum_window(ds, orig, view)
    over = np.clip(C - 1, 0, 1)[..., None]
    gapa = (np.clip(1 - C, 0, 1) * (Co > 0.5))[..., None]
    cv.rgb[:] = cv.rgb * (1 - over) + over * np.array([0.86, 0.12, 0.12], np.float32)
    cv.rgb[:] = cv.rgb * (1 - gapa) + gapa * np.array([0.08, 0.24, 0.9], np.float32)
    # thin outlines of the simplified rings so the shapes stay readable
    P = view.project(ds.xy)
    outlines = [P[np.concatenate([r, r[:1]])] for i in range(len(ds.regions)) if view.sees(ds.regions[i].bbox)
                for r in smap.region_rings(i)]
    cv.stroke(outlines, 0.8, (0.25, 0.25, 0.25), alpha=0.8)
    return Image.fromarray(cv.to_uint8())


# ---------------------------------------------------------------------------
def write_tables(s, path):
    thr = s["visible_threshold"]
    rows = {(r["method"], r["tol_m"]): r for r in s["rows"]}
    T = s["tolerances"]
    L = ["## 頂點數、檔案大小、繪製時間", "",
         "| 容許誤差 (m) | 頂點數 (共用) | 頂點數 (獨立) | GeoJSON MB (共用) | gzip MB | 繪製時間 s (共用) | 繪製時間 s (獨立) | 消失的環 |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t in T:
        a, b = rows[("shared", t)], rows[("independent", t)]
        L.append(f"| {t} | {a['vertices']:,} | {b['vertices']:,} | {a['geojson_MB']:.2f} | {a['geojson_gzip_MB']:.2f} "
                 f"| {a.get('render_s', float('nan')):.2f} | {b.get('render_s', float('nan')):.2f} | {a['rings_dropped']} |")
    L += ["", f"## 視覺誤差（通道差 ≥ {thr}/255 的像素佔陸地像素 %，共用邊界法）", "",
          "| 容許誤差 (m) | " + " | ".join(f"{h}p" for h in s["screens"]) + " |",
          "|---:|" + "---:|" * len(s["screens"])]
    for t in T:
        L.append(f"| {t} | " + " | ".join(f"{rows[('shared', t)][f'changed{thr}_{h}']:.3f}" for h in s["screens"]) + " |")
    L += ["", "## IoU 與鄰接區域的空隙 / 重疊", "",
          "| 容許誤差 (m) | 平均 IoU | 最小 IoU（區） | 空隙 km² 獨立 | 重疊 km² 獨立 | 空隙 km² 共用 | 重疊 km² 共用 |",
          "|---:|---:|---|---:|---:|---:|---:|"]
    for t in T:
        a, b = rows[("shared", t)], rows[("independent", t)]
        L.append(f"| {t} | {a['iou_mean']:.4f} | {a['iou_min']:.3f}（{a['iou_min_region']}） | {b['gap_km2']:.3f} | "
                 f"{b['overlap_km2']:.3f} | {a['gap_km2']:.3f} | {a['overlap_km2']:.3f} |")
    L += ["", "## 建議容許誤差", "",
          "| 地圖高度 (px) | 每像素公尺 | 半像素 (m) | 實測：變動像素 < 1% 的最大容許誤差 (m) |", "|---:|---:|---:|---:|"]
    for r in s["recommendation"]:
        L.append(f"| {r['screen_map_height_px']} | {r['m_per_px']} | {r['half_pixel_m']} | {r['empirical_max_tol_m']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def make_charts(s, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    rows = {(r["method"], r["tol_m"]): r for r in s["rows"]}
    T = s["tolerances"]
    x = np.arange(len(T))
    plain = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")   # avoid mathtext minus glyph
    C_SH, C_IN = "#1f6fb4", "#d9661f"

    def setup(ax, ylabel, title):
        ax.yaxis.set_major_formatter(plain)
        ax.set_xticks(x, [str(t) for t in T])
        ax.set_xlabel("Douglas-Peucker 容許誤差 (m)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12, loc="left")
        ax.grid(alpha=0.3)

    def plain_symlog(ax):
        from matplotlib.ticker import FixedLocator, FuncFormatter
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(FixedLocator([0, 0.01, 0.1, 1, 10, 100, 1000, 10000]))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

    def series(key, m):
        return [rows[(m, t)].get(key, np.nan) for t in T]

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axs[0]
    ax.plot(x, series("vertices", "shared"), "o-", color=C_SH, label="共用邊界")
    ax.plot(x, series("vertices", "independent"), "s--", color=C_IN, label="各區獨立")
    ax.set_yscale("log"); setup(ax, "頂點數 (log)", "頂點數"); ax.legend()
    ax = axs[1]
    ax.plot(x, series("geojson_MB", "shared"), "o-", color=C_SH, label="GeoJSON")
    ax.plot(x, series("geojson_gzip_MB", "shared"), "^-", color="#5a9", label="GeoJSON (gzip)")
    ax.set_yscale("log"); setup(ax, "MB (log)", "檔案大小（共用邊界）"); ax.legend()
    ax = axs[2]
    ax.plot(x, series("render_s", "shared"), "o-", color=C_SH, label="共用邊界")
    ax.plot(x, series("render_s", "independent"), "s--", color=C_IN, label="各區獨立")
    setup(ax, "秒", "繪製一張 1080p 地圖的時間"); ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "size_and_speed.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axs[0]
    for H, c in zip(s["screens"], ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]):
        ax.plot(x, series(f"changed{s['visible_threshold']}_{H}", "shared"), "o-", color=c, label=f"{H}p 共用")
    ax.axhline(s["visible_pct"], color="gray", ls=":", lw=1)
    plain_symlog(ax); setup(ax, f"通道差 ≥ {s['visible_threshold']}/255 的像素 / 陸地像素 (%)", "像素誤差（共用邊界簡化）")
    ax.legend(fontsize=9)
    ax = axs[1]
    ax.plot(x, series("iou_mean", "shared"), "o-", color=C_SH, label="平均 IoU 共用")
    ax.plot(x, series("iou_min", "shared"), "o:", color=C_SH, label="最小 IoU 共用")
    ax.plot(x, series("iou_mean", "independent"), "s--", color=C_IN, label="平均 IoU 獨立")
    ax.plot(x, series("iou_min", "independent"), "s:", color=C_IN, label="最小 IoU 獨立")
    setup(ax, "IoU", "各鄉鎮與原始形狀的 IoU"); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(outdir / "accuracy.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(x, series("gap_km2", "independent"), "s-", color="#2050d0", label="空隙 各區獨立")
    ax.plot(x, series("overlap_km2", "independent"), "s-", color="#d02020", label="重疊 各區獨立")
    ax.plot(x, series("gap_km2", "shared"), "o--", color="#2050d0", alpha=0.6, label="空隙 共用邊界")
    ax.plot(x, series("overlap_km2", "shared"), "o--", color="#d02020", alpha=0.6, label="重疊 共用邊界")
    plain_symlog(ax)
    setup(ax, "面積 km²", "鄰接鄉鎮之間的空隙與重疊"); ax.legend()
    fig.tight_layout(); fig.savefig(outdir / "gaps_overlaps.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
