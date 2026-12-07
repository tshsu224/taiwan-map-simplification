"""Step 1 - download the raw open data and build the project inputs.

Outputs
  data/townships.geojson      368 township polygons (full resolution, WGS84/TWD97 lon-lat)
  data/population_density.csv TOWNCODE, county, town, population, area_km2, density

Sources
  * 鄉(鎮、市、區)界線 (TWD97 經緯度) 1140318, 內政部國土測繪中心, via data.gov.tw dataset 7441
    (mirror on TGOS).  Distributed as an ESRI shapefile, converted here to GeoJSON.
  * 村里戶數、單一年齡人口 (ODRP014), 內政部戶政司 open-data API, month 11410 (2025-10).
    Village populations are summed per township (first 8 digits of district_code == TOWNCODE).
"""
from __future__ import annotations

import csv
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import shapefile  # pyshp - only used to *read* the shapefile container

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import load_dataset, region_area_km2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TOWN_ZIP = RAW / "town_1140318.zip"
TOWN_URL = ("https://www.tgos.tw/tgos/VirtualDir/Product/3fe61d4a-ca23-4f45-8aca-4a536f40f290/"
            + urllib.parse.quote("鄉(鎮、市、區)界線1140318.zip"))
POP_MONTH = "11410"
POP_URL = "https://www.ris.gov.tw/rs-opendata/api/v1/datastore/ODRP014/{month}?page={page}"


def download(url: str, dest: Path):
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "multimedia-course-project"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())


def shapefile_to_geojson(zip_path: Path, out_path: Path):
    ext = RAW / "town_shp"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(ext)
    shp = next(ext.glob("TOWN_MOI_*.shp"))
    reader = shapefile.Reader(str(shp.with_suffix("")), encoding="utf-8")  # .cpg declares UTF-8
    fields = [f[0] for f in reader.fields[1:]]
    features = []
    for sr in reader.iterShapeRecords():
        props = dict(zip(fields, sr.record))
        geom = sr.shape.__geo_interface__          # Polygon / MultiPolygon with holes grouped
        features.append({"type": "Feature", "properties": props, "geometry": geom})
    gj = {"type": "FeatureCollection",
          "name": shp.stem,
          "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3824"}},
          "features": features}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(gj, f, ensure_ascii=False, separators=(",", ":"))
    print(f"  wrote {out_path.name}: {len(features)} features, {out_path.stat().st_size / 1e6:.1f} MB")


def fetch_population() -> dict:
    pop = defaultdict(int)
    names = {}
    page, total_pages = 1, 1
    while page <= total_pages:
        url = POP_URL.format(month=POP_MONTH, page=page)
        print(f"  population page {page}")
        with urllib.request.urlopen(url, timeout=120) as r:
            d = json.loads(r.read().decode("utf-8"))
        total_pages = int(d["totalPage"])
        for row in d["responseData"]:
            code = row["district_code"][:8]
            pop[code] += int(row["people_total"])
            names[code] = row["site_id"]
        page += 1
    return pop, names


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    geojson = ROOT / "data" / "townships.geojson"
    if not TOWN_ZIP.exists():
        download(TOWN_URL, TOWN_ZIP)
    if not geojson.exists():
        shapefile_to_geojson(TOWN_ZIP, geojson)

    pop, popnames = fetch_population()
    ds = load_dataset(geojson)
    rows, missing = [], []
    for reg in ds.regions:
        area = region_area_km2(ds, reg)
        p = pop.get(reg.code)
        if p is None:
            missing.append(f"{reg.code} {reg.county}{reg.name}")
            continue
        rows.append({"TOWNCODE": reg.code, "COUNTYNAME": reg.county, "TOWNNAME": reg.name,
                     "population": p, "area_km2": round(area, 4), "density": round(p / area, 2)})
    if missing:
        print("  WARNING: no population for", missing)
    out = ROOT / "data" / "population_density.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {out.name}: {len(rows)} townships, total population {sum(r['population'] for r in rows):,}")


if __name__ == "__main__":
    main()
