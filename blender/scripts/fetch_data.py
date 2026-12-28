#!/usr/bin/env python
"""
STEP 1 of 2 - download real-world data for a square area and convert it to
local metres (x = east, y = north, origin = the centre point) in data/scene.json.

Data sources (all free, no API keys):
  * Buildings ...... Overture Maps (OpenStreetMap + Google Open Buildings AI + Microsoft ML footprints)
  * Heights ........ Google Open Buildings 2.5D Temporal (AI-estimated height per 0.5 m pixel, 2023)
  * Roads / water .. OpenStreetMap via Overpass API
  * Terrain ........ AWS Terrain Tiles (Terrarium, SRTM based)
  * Ground photo ... Esri World Imagery (satellite)
  * Trees .......... detected from the satellite photo (green-vegetation index)

Run:   python scripts/fetch_data.py            (defaults = Beed, Shivaji Maharaj statue, 500 m)
Then:  blender -b -P scripts/build_city.py
"""
import argparse
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")

import numpy as np
import rasterio
import rasterio.features
import rasterio.transform
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, box, shape
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "cache")
TEX = os.path.join(DATA, "textures")
UA = {"User-Agent": "blender-city-builder/1.0 (personal 3D project)"}

ap = argparse.ArgumentParser()
ap.add_argument("--lat", type=float, default=18.9900894)   # Shri Chhatrapati Shivaji Maharaj statue, Beed (OSM node 11841899158)
ap.add_argument("--lon", type=float, default=75.7531415)
ap.add_argument("--size", type=float, default=500.0)       # square side in metres
ap.add_argument("--name", default="Beed - Chhatrapati Shivaji Maharaj Chowk")
ap.add_argument("--zoom", type=int, default=19)            # satellite zoom (19 = ~0.28 m/px)
ap.add_argument("--ortho-px", type=int, default=2048)      # ground texture resolution
ap.add_argument("--height-year", type=int, default=2023)
ap.add_argument("--refresh", action="store_true", help="ignore cached downloads")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

LAT, LON, SIZE = args.lat, args.lon, args.size
HALF = SIZE / 2.0
ZONE = int((LON + 180) // 6) + 1
EPSG = (32600 if LAT >= 0 else 32700) + ZONE
TO_UTM = Transformer.from_crs(4326, EPSG, always_xy=True)
TO_LL = Transformer.from_crs(EPSG, 4326, always_xy=True)
CX, CY = TO_UTM.transform(LON, LAT)
SQUARE = box(-HALF, -HALF, HALF, HALF)
RNG = random.Random(args.seed)

# lon/lat bounding box of the square plus a margin (for downloads)
_m = HALF + 60
_c = [TO_LL.transform(CX + sx * _m, CY + sy * _m) for sx in (-1, 1) for sy in (-1, 1)]
W, E = min(c[0] for c in _c), max(c[0] for c in _c)
S, N = min(c[1] for c in _c), max(c[1] for c in _c)
TAG = f"{LAT:.5f}_{LON:.5f}_{int(SIZE)}"

T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:6.1f}s] {msg}", flush=True)


def http_get(url, data=None, timeout=90, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def cached(path, fetch):
    if os.path.exists(path) and not args.refresh:
        with open(path, "rb") as f:
            return f.read()
    b = fetch()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b)
    return b


def to_local(g):
    """lon/lat shapely geometry -> local metres."""
    def f(c):
        x, y = TO_UTM.transform(c[:, 0], c[:, 1])
        return np.column_stack([np.asarray(x) - CX, np.asarray(y) - CY])
    return shapely.transform(g, f)


def polys(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if g.geom_type in ("MultiPolygon", "GeometryCollection"):
        out = []
        for p in g.geoms:
            out += polys(p)
        return out
    return []


def lines(g):
    if g is None or g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g]
    if g.geom_type in ("MultiLineString", "GeometryCollection"):
        out = []
        for p in g.geoms:
            out += lines(p)
        return out
    return []


def triangulate(poly):
    tris = []
    for t in shapely.constrained_delaunay_triangles(poly).geoms:
        c = list(t.exterior.coords)[:3]
        (x1, y1), (x2, y2), (x3, y3) = c
        a = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
        if abs(a) < 1e-6:
            continue
        if a < 0:
            c = [c[0], c[2], c[1]]
        tris.append(c)
    return tris


class MeshAcc:
    """Collects 2D triangles into a shared-vertex mesh."""
    def __init__(self):
        self.v, self.f, self.idx = [], [], {}

    def vid(self, x, y):
        k = (round(x, 3), round(y, 3))
        i = self.idx.get(k)
        if i is None:
            i = self.idx[k] = len(self.v)
            self.v.append(k)
        return i

    def add_poly(self, poly):
        for t in triangulate(poly):
            ids = [self.vid(*p) for p in t]
            if len(set(ids)) == 3:
                self.f.append(ids)

    def out(self):
        return {"verts": [list(v) for v in self.v], "faces": self.f}


def ll2px(lon, lat, z):
    n = 256.0 * (2 ** z)
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    s = np.sin(np.radians(lat))
    y = (0.5 - np.log((1 + s) / (1 - s)) / (4 * np.pi)) * n
    return x, y


def bilinear(img, x, y):
    x = np.clip(x, 0, img.shape[1] - 1.001)
    y = np.clip(y, 0, img.shape[0] - 1.001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    if img.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def gaussian(a, sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, r, mode="edge")
    p = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 0, p)
    return np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 1, p)


# --------------------------------------------------------------------------- buildings
def fetch_buildings():
    path = os.path.join(CACHE, f"overture_buildings_{TAG}.geojson")
    if not os.path.exists(path) or args.refresh:
        exe = os.path.join(os.path.dirname(sys.executable), "overturemaps")
        subprocess.run([exe, "download", f"--bbox={W},{S},{E},{N}", "-f", "geojson",
                        "--type=building", "-o", path], check=True)
    with open(path, encoding="utf-8") as f:
        fc = json.load(f)
    out = []
    for feat in fc["features"]:
        p = feat["properties"]
        if p.get("is_underground"):
            continue
        g = to_local(shape(feat["geometry"]))
        if not g.is_valid:
            g = shapely.make_valid(g)
        g = g.intersection(SQUARE)
        src = (p.get("sources") or [{}])[0].get("dataset", "?")
        for poly in polys(g):
            poly = poly.simplify(0.15)
            if poly.is_empty or poly.area < 6.0 or poly.geom_type != "Polygon":
                continue
            out.append({"poly": orient(poly, 1.0), "src": src,
                        "height": p.get("height"), "floors": p.get("num_floors")})
    return out


def find_height_tiles():
    cache = os.path.join(CACHE, f"height_tiles_{TAG}_{args.height_year}.json")
    if os.path.exists(cache) and not args.refresh:
        with open(cache) as f:
            return json.load(f)
    import s2sphere
    from rasterio.warp import transform_bounds
    tokens = set()
    for x, y in [(0, 0), (-HALF, -HALF), (HALF, -HALF), (-HALF, HALF), (HALF, HALF)]:
        lon, lat = TO_LL.transform(CX + x, CY + y)
        cid = s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(lat, lon))
        tokens.add(cid.parent(7).to_token())
    names = []
    for tok in tokens:
        page = None
        while True:
            u = ("https://storage.googleapis.com/storage/v1/b/open-buildings-temporal-data/o?prefix="
                 f"v1/geotiffs/{tok}_{args.height_year}_06_30/&maxResults=1000")
            if page:
                u += "&pageToken=" + page
            j = json.loads(http_get(u))
            names += [i["name"] for i in j.get("items", []) if i["name"].endswith(".tif")]
            page = j.get("nextPageToken")
            if not page:
                break
    sq = (CX - HALF, CY - HALF, CX + HALF, CY + HALF)

    def check(name):
        url = "https://storage.googleapis.com/open-buildings-temporal-data/" + name
        try:
            with rasterio.open("/vsicurl/" + url) as ds:
                b = transform_bounds(f"EPSG:{EPSG}", ds.crs, *sq)
                bb = ds.bounds
                if b[0] < bb.right and b[2] > bb.left and b[1] < bb.top and b[3] > bb.bottom:
                    return url
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(16) as ex:
        urls = [u for u in ex.map(check, names) if u]
    os.makedirs(CACHE, exist_ok=True)
    with open(cache, "w") as f:
        json.dump(urls, f)
    return urls


def read_heights():
    """Returns (height, presence, transform) rasters in local metres, 0.5 m pixels."""
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import from_bounds
    res = 0.5
    x0, y0, x1, y1 = CX - HALF - 5, CY - HALF - 5, CX + HALF + 5, CY + HALF + 5
    w, h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    height = np.zeros((h, w), np.float32)
    pres = np.zeros((h, w), np.float32)
    npy = os.path.join(CACHE, f"heights_{TAG}_{args.height_year}.npz")
    if os.path.exists(npy) and not args.refresh:
        z = np.load(npy)
        height, pres = z["height"], z["pres"]
    else:
        urls = find_height_tiles()
        log(f"  height tiles: {len(urls)}")
        for url in urls:
            with rasterio.open("/vsicurl/" + url) as src:
                ds = src if src.crs.to_epsg() == EPSG else WarpedVRT(src, crs=f"EPSG:{EPSG}")
                d = list(ds.descriptions)
                ib, ip = d.index("building_height") + 1, d.index("building_presence") + 1
                win = from_bounds(x0, y0, x1, y1, ds.transform)
                a = ds.read([ib, ip], window=win, boundless=True, fill_value=0,
                            out_shape=(2, h, w)).astype(np.float32)
                sc, of = ds.scales, ds.offsets
                hb = a[0] * sc[ib - 1] + of[ib - 1]
                height = np.maximum(height, hb)
                pres = np.maximum(pres, a[1] * sc[ip - 1] + of[ip - 1])
        np.savez_compressed(npy, height=height, pres=pres)
    tr = rasterio.transform.from_origin(x0 - CX, y1 - CY, res, res)
    return height, pres, tr


def _erode(m, it):
    for _ in range(it):
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    return m


def _dilate(m, it):
    for _ in range(it):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m


def gap_fill(blds, height, pres, tr):
    """Buildings the AI height map sees but no footprint dataset has -> extra blocks."""
    covered = rasterio.features.rasterize(((b["poly"].buffer(1.5), 1) for b in blds),
                                          out_shape=height.shape, transform=tr, fill=0, dtype="uint8")
    m = (pres > 0.5) & (height > 2.5) & (covered == 0)
    m = _dilate(_erode(m, 3), 3)                       # drop slivers thinner than ~3 m
    added = 0
    for geom, _ in rasterio.features.shapes(m.astype(np.uint8), mask=m, transform=tr):
        for poly in polys(shape(geom).simplify(1.0).buffer(0).intersection(SQUARE)):
            if poly.area < 30:
                continue
            blds.append({"poly": orient(poly, 1.0), "src": "Google 2.5D gap-fill",
                         "height": None, "floors": None})
            added += 1
    return added


def assign_heights(blds):
    height, pres, tr = read_heights()
    valid = height[pres > 0.5]
    if valid.size:
        log(f"  height raster: {valid.size} building pixels, median {np.median(valid):.1f} m, "
            f"p95 {np.percentile(valid, 95):.1f} m, max {valid.max():.1f} m")
    n_gap = gap_fill(blds, height, pres, tr)
    log(f"  gap-fill: +{n_gap} buildings detected only by the AI height map")
    labels = rasterio.features.rasterize(((b["poly"], i + 1) for i, b in enumerate(blds)),
                                         out_shape=height.shape, transform=tr, fill=0, dtype="int32")
    flat_l, flat_h, flat_p = labels.ravel(), height.ravel(), pres.ravel()
    order = np.argsort(flat_l, kind="stable")
    sl = flat_l[order]
    starts = np.searchsorted(sl, np.arange(1, len(blds) + 2))
    inv = ~tr
    stats = {"ai": 0, "fallback": 0}
    for i, b in enumerate(blds):
        a, z = starts[i], starts[i + 1]
        idx = order[a:z]
        hv = flat_h[idx]
        sel = hv[(flat_p[idx] > 0.3) & (hv > 1.5)]
        hgt = None
        if b["height"]:
            hgt = float(b["height"])
        elif b["floors"]:
            hgt = float(b["floors"]) * 3.2
        elif sel.size >= 4:
            hgt = float(np.percentile(sel, 75))
        else:
            c = b["poly"].representative_point()
            col, row = inv * (c.x, c.y)
            row, col = int(row), int(col)
            if 0 <= row < height.shape[0] and 0 <= col < height.shape[1] and height[row, col] > 1.5:
                hgt = float(height[row, col])
        if hgt is None:
            stats["fallback"] += 1
            hgt = RNG.choice([3.5, 4.0, 6.5, 7.0])          # typical G / G+1
        else:
            stats["ai"] += 1
        b["h"] = round(min(max(hgt, 3.0), 80.0), 2)
    log(f"  heights: {stats['ai']} from data, {stats['fallback']} fallback")


# --------------------------------------------------------------------------- OpenStreetMap
OVERPASS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.private.coffee/api/interpreter"]


def fetch_osm():
    q = f"""[out:json][timeout:120][bbox:{S},{W},{N},{E}];
(
  way["highway"];
  way["railway"];
  way["waterway"];
  nwr["natural"="water"];
  nwr["landuse"="reservoir"];
  node["natural"="tree"];
  nwr["leisure"~"park|garden|playground|pitch"];
  nwr["tourism"="artwork"];
);
out geom;"""

    def fetch():
        last = None
        for s in OVERPASS:
            try:
                b = http_get(s, data=urllib.parse.urlencode({"data": q}).encode(), timeout=150, tries=2)
                json.loads(b)
                log(f"  overpass: {s.split('/')[2]}")
                return b
            except Exception as e:
                last = e
        raise RuntimeError(f"all Overpass servers failed: {last}")

    return json.loads(cached(os.path.join(CACHE, f"osm_{TAG}.json"), fetch))["elements"]


def way_geom(e):
    pts = [(p["lon"], p["lat"]) for p in e.get("geometry", []) if p]
    return pts


ROAD_W = {"motorway": 14, "trunk": 12, "primary": 11, "secondary": 9, "tertiary": 7.5,
          "unclassified": 6, "residential": 5.5, "living_street": 5, "service": 4,
          "pedestrian": 4, "track": 3, "road": 5, "busway": 6,
          "footway": 2, "path": 1.8, "cycleway": 2, "steps": 2, "bridleway": 2}
ROAD_SKIP = {"proposed", "construction", "platform", "elevator", "corridor", "abandoned", "razed"}


def build_osm(elements):
    roads, centerlines, water_polys, water_lines, osm_trees, parks = [], [], [], [], [], []
    for e in elements:
        t = e.get("tags", {})
        if e["type"] == "node":
            if t.get("natural") == "tree":
                x, y = TO_UTM.transform(e["lon"], e["lat"])
                if abs(x - CX) < HALF and abs(y - CY) < HALF:
                    osm_trees.append((x - CX, y - CY))
            continue
        if e["type"] == "way":
            pts = way_geom(e)
            if len(pts) < 2:
                continue
            hw = t.get("highway")
            if hw and hw not in ROAD_SKIP and t.get("area") != "yes":
                base = hw.replace("_link", "")
                if base not in ROAD_W:
                    continue
                wdt = ROAD_W[base]
                try:
                    wdt = max(1.5, float(t.get("width", "").split()[0]))
                except (ValueError, IndexError):
                    try:
                        wdt = max(wdt, float(t.get("lanes")) * 3.0)
                    except (TypeError, ValueError):
                        pass
                g = to_local(LineString(pts)).intersection(SQUARE)
                for ln in lines(g):
                    roads.append((ln, wdt, hw))
                    centerlines.append({"type": hw, "name": t.get("name:en") or t.get("name", ""),
                                        "width": wdt, "pts": [[round(x, 2), round(y, 2)] for x, y in ln.coords]})
                continue
            if t.get("waterway") in ("river", "stream", "canal", "drain", "ditch"):
                wdt = {"river": 12, "canal": 6, "stream": 3}.get(t["waterway"], 1.5)
                g = to_local(LineString(pts)).intersection(SQUARE)
                for ln in lines(g):
                    water_lines.append(ln.buffer(wdt / 2, quad_segs=3))
                continue
            closed = len(pts) >= 4 and pts[0] == pts[-1]
            if closed and (t.get("natural") == "water" or t.get("landuse") == "reservoir"):
                water_polys += polys(to_local(Polygon(pts)).buffer(0).intersection(SQUARE))
            elif closed and t.get("leisure") in ("park", "garden", "playground", "pitch"):
                parks += polys(to_local(Polygon(pts)).buffer(0).intersection(SQUARE))
        elif e["type"] == "relation" and (t.get("natural") == "water" or t.get("landuse") == "reservoir"):
            segs = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                    for m in e.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
            for p in polygonize(segs):
                water_polys += polys(to_local(p).buffer(0).intersection(SQUARE))
    return roads, centerlines, water_polys + water_lines, osm_trees, parks


def road_mesh(roads):
    if not roads:
        return None, {"verts": [], "faces": []}
    # draw order: wide roads are merged with narrow ones into one clean surface (no z-fighting at junctions)
    surf = unary_union([ln.buffer(w / 2.0, quad_segs=3) for ln, w, _ in roads]).intersection(SQUARE)
    surf = surf.simplify(0.05)
    cell = 10.0
    n = int(math.ceil(SIZE / cell))
    cells = [box(-HALF + i * cell, -HALF + j * cell, -HALF + (i + 1) * cell, -HALF + (j + 1) * cell)
             for i in range(n) for j in range(n)]
    cells = np.array(cells, dtype=object)
    shapely.prepare(surf)
    hits = cells[shapely.intersects(surf, cells)]
    acc = MeshAcc()
    for piece in shapely.intersection(surf, hits):
        for p in polys(piece):
            if p.area > 0.01:
                acc.add_poly(p)
    return surf, acc.out()


def water_mesh(wpolys):
    acc = MeshAcc()
    if wpolys:
        u = unary_union(wpolys)
        for p in polys(u):
            if p.area > 1:
                acc.add_poly(p)
    return acc.out()


# --------------------------------------------------------------------------- terrain
def terrain(step=5.0):
    z = 15
    n = int(round(SIZE / step)) + 1
    xs = np.linspace(-HALF, HALF, n)
    gx, gy = np.meshgrid(xs, xs)                       # row j -> y = xs[j] (south to north)
    lon, lat = TO_LL.transform(gx + CX, gy + CY)
    px, py = ll2px(lon, lat, z)
    tx0, tx1 = int(px.min() // 256), int(px.max() // 256)
    ty0, ty1 = int(py.min() // 256), int(py.max() // 256)
    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256), np.float32)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{tx}/{ty}.png"
            b = cached(os.path.join(CACHE, "terrain", f"{z}_{tx}_{ty}.png"), lambda: http_get(url))
            a = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.float32)
            el = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
            mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = el
    el = bilinear(mosaic, px - tx0 * 256 - 0.5, py - ty0 * 256 - 0.5)
    el = gaussian(el, 2.0)                             # remove SRTM noise / building bumps
    base = float(el[n // 2, n // 2])
    return {"n": n, "step": step, "origin": [-HALF, -HALF], "base_elevation_m": round(base, 2),
            "z": np.round(el - base, 3).tolist()}


# --------------------------------------------------------------------------- satellite
def ortho():
    res = args.ortho_px
    for z in (args.zoom, args.zoom - 1, args.zoom - 2):
        s = SIZE / res
        xs = -HALF + (np.arange(res) + 0.5) * s
        ys = HALF - (np.arange(res) + 0.5) * s
        gx, gy = np.meshgrid(xs, ys)
        lon, lat = TO_LL.transform(gx + CX, gy + CY)
        px, py = ll2px(lon, lat, z)
        tx0, tx1 = int(px.min() // 256), int(px.max() // 256)
        ty0, ty1 = int(py.min() // 256), int(py.max() // 256)
        jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

        def get(job):
            tx, ty = job
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{ty}/{tx}"
            b = cached(os.path.join(CACHE, "esri", f"{z}_{tx}_{ty}.jpg"), lambda: http_get(url))
            return job, np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))

        with ThreadPoolExecutor(8) as ex:
            tiles = list(ex.map(get, jobs))
        blank = sum(1 for _, a in tiles if a.std() < 6)
        if blank > 0.1 * len(tiles):
            log(f"  zoom {z}: {blank}/{len(tiles)} tiles unavailable, trying lower zoom")
            continue
        mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
        for (tx, ty), a in tiles:
            mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = a[:256, :256]
        img = bilinear(mosaic.astype(np.float32), px - tx0 * 256 - 0.5, py - ty0 * 256 - 0.5)
        log(f"  satellite zoom {z}: {len(tiles)} tiles, {SIZE / res:.2f} m/px texture")
        return np.clip(img, 0, 255).astype(np.uint8), z
    raise RuntimeError("no satellite imagery available")


def detect_trees(img, blds, road_surf, osm_trees, spacing=4.5, cap=1500):
    res = img.shape[0]
    s = SIZE / res
    rgb = img.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    exg = 2 * g - r - b
    veg = (exg > 14) & (g > r) & (g > b) & (g > 35) & (g < 200)
    tr = rasterio.transform.from_origin(-HALF, HALF, s, s)
    shapes = [(bd["poly"].buffer(0.8), 1) for bd in blds]
    if road_surf is not None and not road_surf.is_empty:
        shapes.append((road_surf, 1))
    blocked = rasterio.features.rasterize(shapes, out_shape=veg.shape, transform=tr, fill=0, dtype="uint8")
    veg &= blocked == 0
    f = max(1, int(round(1.0 / s)))                    # ~1 m cells
    m = res // f
    frac = veg[:m * f, :m * f].reshape(m, f, m, f).mean(axis=(1, 3))
    Image.fromarray((np.dstack([veg * 255] * 3)).astype(np.uint8)).save(os.path.join(DATA, "debug_vegetation_mask.png"))
    cand = [tuple(c) for c in np.argwhere(frac > 0.55)]
    RNG.shuffle(cand)
    grid, out = {}, []
    cs = spacing
    pts = [(x, y, True) for x, y in osm_trees] + [(-HALF + (c + 0.5) * f * s, HALF - (rw + 0.5) * f * s, False) for rw, c in cand]
    for x, y, from_osm in pts:
        k = (int((x + HALF) // cs), int((y + HALF) // cs))
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (ox, oy) in grid.get((k[0] + dx, k[1] + dy), ()):
                    if (ox - x) ** 2 + (oy - y) ** 2 < spacing ** 2:
                        ok = False
                        break
        if not ok:
            continue
        grid.setdefault(k, []).append((x, y))
        out.append([round(x, 2), round(y, 2), round(RNG.uniform(0.75, 1.3), 2),
                    RNG.randrange(3), round(RNG.uniform(0, 360), 1)])
        if len(out) >= cap:
            break
    return out


# --------------------------------------------------------------------------- facade textures
PALETTE = [(236, 232, 220), (240, 222, 178), (244, 236, 160), (236, 190, 176), (190, 220, 232),
           (200, 228, 196), (206, 206, 204), (222, 170, 130), (248, 248, 244), (176, 196, 222)]


def facade_textures():
    os.makedirs(TEX, exist_ok=True)
    rng = np.random.default_rng(3)
    for k, col in enumerate(PALETTE):
        S_ = 256
        base = np.array(col, np.float32)
        noise = rng.normal(0, 5, (S_, S_, 1)).astype(np.float32)
        img = np.clip(base + noise, 0, 255).astype(np.uint8)
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        dark = tuple(int(c * 0.72) for c in col)
        d.rectangle([0, S_ - 14, S_, S_], fill=dark)                       # floor slab band
        d.rectangle([62, 70, 194, 182], fill=tuple(int(c * 0.6) for c in col))  # window frame
        d.rectangle([70, 78, 186, 174], fill=(46, 58, 70))                  # glass
        d.rectangle([126, 78, 130, 174], fill=(90, 96, 100))                # mullion
        d.rectangle([56, 182, 200, 192], fill=dark)                         # sill / chajja
        d.rectangle([50, 56, 206, 64], fill=dark)                           # sunshade
        im.save(os.path.join(TEX, f"facade_{k}.png"))
    return len(PALETTE)


# --------------------------------------------------------------------------- street life (Beed look)
MAIN_RD = {"trunk", "primary", "secondary", "tertiary"}
DRIVE_RD = MAIN_RD | {"residential", "unclassified", "service", "living_street", "road"}
VEH_MAIN = [("moto", .44), ("auto", .17), ("car", .17), ("truck", .07), ("pickup", .09), ("bus", .06)]
VEH_MINOR = [("moto", .62), ("car", .18), ("auto", .14), ("pickup", .06)]
VEH_LEN = {"moto": 2.0, "moto_parked": 2.0, "auto": 2.7, "car": 4.2, "pickup": 4.8, "truck": 7.0, "bus": 11.0}


def _base(t):
    return t.replace("_link", "")


def _pick(mix):
    r, acc = RNG.random(), 0.0
    for k, p in mix:
        acc += p
        if r <= acc:
            return k
    return mix[-1][0]


def island_radius(road_surf):
    o = shapely.Point(0, 0)
    if road_surf is None or road_surf.is_empty or road_surf.contains(o):
        return 0.0
    return float(road_surf.distance(o))


def street_props(roads, blds, road_surf, island):
    bunion = unary_union([b["poly"] for b in blds])
    shapely.prepare(bunion)
    if road_surf is not None:
        shapely.prepare(road_surf)
    main = [(ln, w, t) for ln, w, t in roads if _base(t) in MAIN_RD]
    main_union = unary_union([ln for ln, _, _ in main]) if main else None
    for b in blds:
        b["shop"] = bool(main_union is not None and b["poly"].distance(main_union) < 14)

    def free(p, clear=1.0, road_gap=0.3):
        if not SQUARE.contains(p) or p.distance(shapely.Point(0, 0)) < island + 3:
            return False
        if bunion.intersects(p.buffer(clear)):
            return False
        return road_surf is None or not road_surf.intersects(p.buffer(road_gap))

    pole_lines, lights = [], []
    for ln, w, t in main:
        if ln.length < 25:
            continue
        for g in lines(ln.offset_curve(w / 2 + 1.0)):             # electric poles + wires on one side
            run = []
            for d in np.arange(32 * RNG.uniform(0.2, 0.8), g.length, 32):
                p = g.interpolate(d)
                if free(p):
                    run.append([round(p.x, 2), round(p.y, 2)])
                else:
                    if len(run) >= 2:
                        pole_lines.append(run)
                    run = []
            if len(run) >= 2:
                pole_lines.append(run)
        for g in lines(ln.offset_curve(-(w / 2 + 1.0))):          # street lights on the other side
            for d in np.arange(28 * RNG.uniform(0.2, 0.8), g.length, 28):
                p = g.interpolate(d)
                if free(p):
                    q = ln.interpolate(ln.project(p))
                    lights.append([round(p.x, 2), round(p.y, 2), round(math.degrees(math.atan2(q.y - p.y, q.x - p.x)), 1)])

    # vehicles (left-hand traffic), busier near the chowk
    veh, grid = [], {}
    for ln, w, t in roads:
        bt = _base(t)
        if bt not in DRIVE_RD or ln.length < 5:
            continue
        dens = {"trunk": .1, "primary": .1, "secondary": .075, "tertiary": .055}.get(bt, .018)
        d = RNG.expovariate(dens)
        while d < ln.length:
            p = ln.interpolate(d)
            boost = 2.5 if p.distance(shapely.Point(0, 0)) < 80 else 1.0
            a, b2 = ln.interpolate(max(d - 1, 0)), ln.interpolate(min(d + 1, ln.length))
            hd = math.atan2(b2.y - a.y, b2.x - a.x)
            kind = _pick(VEH_MAIN if bt in MAIN_RD else VEH_MINOR)
            if kind in ("bus", "truck") and w < 7:
                kind = "car"
            if RNG.random() < 0.5:
                hd += math.pi
            if kind == "moto" and RNG.random() < 0.3:              # parked at the road edge
                kind, off = "moto_parked", w / 2 - 0.7
                hd += math.radians(RNG.uniform(60, 120))
            else:
                off = max(0.7, w * 0.25) if w >= 6 else 0.6
            off += RNG.uniform(-0.4, 0.4)
            nx, ny = -math.sin(hd), math.cos(hd)
            if kind == "moto_parked":
                nx, ny = -math.sin(hd - math.radians(90)), math.cos(hd - math.radians(90))
            x, y = p.x + nx * off, p.y + ny * off
            q = shapely.Point(x, y)
            L = VEH_LEN[kind]
            k = (int(x // 6), int(y // 6))
            near = [o for dx in (-1, 0, 1) for dy in (-1, 0, 1) for o in grid.get((k[0] + dx, k[1] + dy), [])]
            if (SQUARE.contains(q) and not bunion.contains(q)
                    and all(math.hypot(ox - x, oy - y) > (L + ol) / 2 + 0.4 for ox, oy, ol in near)):
                grid.setdefault(k, []).append((x, y, L))
                veh.append([round(x, 2), round(y, 2), round(math.degrees(hd), 1), kind, RNG.randrange(5)])
            d += RNG.expovariate(dens * boost)

    # hoardings, a road sign and event flag poles around the chowk
    cands = []
    for r in (island + 13, island + 17, island + 21, island + 26):
        for a in range(0, 360, 5):
            p = shapely.Point(r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
            if free(p, clear=2.5, road_gap=1.2):
                cands.append((a, p))
    RNG.shuffle(cands)
    hoard, used = [], []
    for a, p in cands:
        if len(hoard) >= 3:
            break
        if all(min(abs(a - u), 360 - abs(a - u)) > 50 for u in used):
            used.append(a)
            hoard.append([round(p.x, 2), round(p.y, 2), round(math.degrees(math.atan2(-p.y, -p.x)), 1), len(hoard)])
    decor = [[round(p.x, 2), round(p.y, 2)] for a, p in cands
             if all(min(abs(a - u), 360 - abs(a - u)) > 20 for u in used)][:3]
    sign = min(cands, key=lambda c: min(abs(c[0] - 90), 360 - abs(c[0] - 90)), default=None)
    roadsign = [round(sign[1].x, 2), round(sign[1].y, 2), round(math.degrees(math.atan2(-sign[1].y, -sign[1].x)), 1)] if sign else None
    return {"pole_lines": pole_lines, "street_lights": lights, "vehicles": veh,
            "hoardings": hoard, "decor_poles": decor, "road_sign": roadsign}


def roof_props(blds):
    """Rooftop water tanks (Sintex) and stair rooms (mumty) - very typical in Beed."""
    tanks, rooms = [], []

    def rnd_pt(poly):
        if poly.is_empty:
            return None
        minx, miny, maxx, maxy = poly.bounds
        for _ in range(40):
            q = shapely.Point(RNG.uniform(minx, maxx), RNG.uniform(miny, maxy))
            if poly.contains(q):
                return q
        return None

    for i, b in enumerate(blds):
        p, h = b["poly"], b["h"]
        if h < 5.0 or p.area < 25:
            continue
        c = list(p.minimum_rotated_rectangle.exterior.coords)
        e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1])
        e2 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
        e = e1 if math.hypot(*e1) >= math.hypot(*e2) else e2
        ang = round(math.degrees(math.atan2(e[1], e[0])), 1)
        nt = 1 if p.area < 150 else (2 if p.area < 450 else 3)
        if p.area > 55 and RNG.random() < 0.7:
            q = rnd_pt(p.buffer(-2.2))
            if q:
                rooms.append([round(q.x, 2), round(q.y, 2), ang, i])
                tanks.append([round(q.x, 2), round(q.y, 2), round(RNG.uniform(0.6, 0.8), 2), round(RNG.uniform(1.0, 1.4), 2), i, 1])
                nt -= 1
        for _ in range(nt):
            q = rnd_pt(p.buffer(-1.0))
            if q:
                tanks.append([round(q.x, 2), round(q.y, 2), round(RNG.uniform(0.55, 0.8), 2), round(RNG.uniform(1.0, 1.5), 2), i, 0])
    return tanks, rooms


SIGNS = [((200, 30, 30), (165, 18, 18), (255, 255, 255), "श्री गणेश मेडिकल", "MEDICAL & GENERAL STORES"),
         ((20, 60, 160), (12, 40, 120), (255, 255, 255), "साई किराणा स्टोअर्स", "KIRANA & GENERAL STORES"),
         ((252, 206, 30), (240, 180, 10), (150, 0, 0), "जय भवानी हॉटेल", "PURE VEG - TEA - NASHTA"),
         ((20, 120, 60), (10, 90, 45), (255, 255, 255), "महालक्ष्मी कापड दुकान", "SAREES - DRESS MATERIAL"),
         ((246, 246, 240), (225, 225, 220), (200, 20, 20), "मोबाईल शॉपी", "MOBILE - RECHARGE - ACCESSORIES"),
         ((240, 120, 20), (220, 95, 10), (255, 255, 255), "न्यू स्वीट मार्ट", "SWEETS & FARSAN"),
         ((120, 20, 40), (90, 12, 28), (255, 214, 90), "समर्थ ज्वेलर्स", "GOLD & SILVER"),
         ((20, 30, 80), (10, 18, 55), (255, 255, 255), "बालाजी हार्डवेअर", "HARDWARE - PAINTS - SANITARY"),
         ((0, 150, 180), (0, 120, 150), (255, 255, 255), "शिवशक्ती ऑटो पार्ट्स", "AUTO PARTS & SERVICE"),
         ((110, 40, 140), (85, 25, 110), (255, 255, 255), "ओम साई फोटो स्टुडिओ", "PHOTO - XEROX - PRINTING")]
HOARDINGS = [((255, 150, 20), (255, 205, 70), (140, 10, 10), "हार्दिक शुभेच्छा!", "बीड शहर"),
             ((20, 70, 170), (60, 140, 230), (255, 255, 255), "मेगा सेल - ५०% पर्यंत सूट", "इलेक्ट्रॉनिक्स - मोबाईल - फर्निचर"),
             ((20, 120, 60), (90, 180, 90), (255, 255, 255), "नवीन प्लॉट्स उपलब्ध", "आजच संपर्क करा")]
ROADSIGN = ((20, 110, 60), (20, 110, 60), (255, 255, 255), "बस स्थानक", "BUS STAND")


def make_boards():
    """Signboards are drawn by Windows (correct Marathi text shaping) via scripts/make_signs.ps1."""
    spec = [{"path": os.path.join(TEX, f"sign_{k}.png"), "w": 1024, "h": 192, "bg1": a, "bg2": b, "fg": f,
             "l1": l1, "l2": l2, "split": 0.66} for k, (a, b, f, l1, l2) in enumerate(SIGNS)]
    spec += [{"path": os.path.join(TEX, f"hoarding_{k}.png"), "w": 1024, "h": 448, "bg1": a, "bg2": b, "fg": f,
              "l1": l1, "l2": l2, "split": 0.62} for k, (a, b, f, l1, l2) in enumerate(HOARDINGS)]
    a, b, f, l1, l2 = ROADSIGN
    spec.append({"path": os.path.join(TEX, "roadsign.png"), "w": 512, "h": 256, "bg1": a, "bg2": b, "fg": f,
                 "l1": l1, "l2": l2, "split": 0.6})
    if all(os.path.exists(s["path"]) for s in spec) and not args.refresh:
        return
    os.makedirs(TEX, exist_ok=True)
    p = os.path.join(CACHE, "boards.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, ensure_ascii=False)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    os.path.join(ROOT, "scripts", "make_signs.ps1"), "-Spec", p], check=True)


def shop_textures():
    """Ground-floor shop front, 6 m wide x 3.6 m high: signboard + rolling shutters / open shop."""
    rng = np.random.default_rng(11)
    for k in range(len(SIGNS)):
        W_, H_ = 512, 512
        im = Image.new("RGB", (W_, H_), (120, 120, 118))
        im.paste(Image.open(os.path.join(TEX, f"sign_{k}.png")).convert("RGB").resize((W_, 128)), (0, 0))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 128, W_, 142], fill=(95, 95, 92))
        for bay in range(2):
            x0 = bay * 256
            d.rectangle([x0, 142, x0 + 12, H_], fill=(150, 148, 140))
            if rng.random() < 0.5:
                d.rectangle([x0 + 12, 142, x0 + 256, H_], fill=(160, 163, 165))
                for y in range(146, H_, 9):
                    d.line([x0 + 12, y, x0 + 256, y], fill=(118, 121, 124), width=2)
                d.rectangle([x0 + 100, H_ - 40, x0 + 168, H_ - 30], fill=(90, 90, 90))
            else:
                d.rectangle([x0 + 12, 142, x0 + 256, H_], fill=(52, 44, 38))
                for sy in range(160, H_ - 90, 48):
                    d.rectangle([x0 + 20, sy + 34, x0 + 248, sy + 38], fill=(110, 90, 70))
                    x = x0 + 22
                    while x < x0 + 240:
                        w = int(rng.integers(10, 26))
                        h = int(rng.integers(14, 34))
                        d.rectangle([x, sy + 34 - h, min(x + w, x0 + 246), sy + 34],
                                    fill=tuple(int(v) for v in rng.integers(40, 240, 3)))
                        x += w + 3
                d.rectangle([x0 + 20, H_ - 70, x0 + 248, H_], fill=(140, 120, 95))
        im.save(os.path.join(TEX, f"shop_{k}.png"))
    return len(SIGNS)


# --------------------------------------------------------------------------- main
def main():
    os.makedirs(CACHE, exist_ok=True)
    log(f"centre {LAT}, {LON}  ->  EPSG:{EPSG}  ({SIZE:.0f} m x {SIZE:.0f} m)")

    with ThreadPoolExecutor(4) as ex:                  # independent downloads in parallel
        f_bld = ex.submit(fetch_buildings)
        f_osm = ex.submit(fetch_osm)
        f_ter = ex.submit(terrain)
        f_img = ex.submit(ortho)
        blds = f_bld.result(); log(f"buildings: {len(blds)} footprints")
        osm = f_osm.result(); log(f"osm: {len(osm)} elements")
        ter = f_ter.result(); log(f"terrain: {ter['n']}x{ter['n']} grid, base {ter['base_elevation_m']} m a.s.l.")
        img, zoom = f_img.result()

    assign_heights(blds)
    roads, centerlines, wpolys, osm_trees, parks = build_osm(osm)
    road_surf, rmesh = road_mesh(roads)
    log(f"roads: {len(roads)} segments -> {len(rmesh['faces'])} triangles")
    wmesh = water_mesh(wpolys)
    log(f"water: {len(wmesh['faces'])} triangles")

    Image.fromarray(img).save(os.path.join(DATA, "ortho.jpg"), quality=92)
    island = island_radius(road_surf)
    log(f"roundabout island radius: {island:.1f} m")
    trees = [t for t in detect_trees(img, blds, road_surf, osm_trees) if math.hypot(t[0], t[1]) > island + 0.5]
    log(f"trees: {len(trees)} (from satellite vegetation + {len(osm_trees)} OSM)")
    props = street_props(roads, blds, road_surf, island)
    tanks, rooms = roof_props(blds)
    log(f"street life: {len(props['vehicles'])} vehicles, {sum(len(p) for p in props['pole_lines'])} electric poles, "
        f"{len(props['street_lights'])} street lights, {len(props['hoardings'])} hoardings, "
        f"{sum(b['shop'] for b in blds)} shop-front buildings, {len(tanks)} water tanks, {len(rooms)} stair rooms")
    nfac = facade_textures()
    make_boards()
    nshop = shop_textures()

    buildings = []
    for i, b in enumerate(blds):
        p = b["poly"]
        ext = [[round(x, 3), round(y, 3)] for x, y in list(p.exterior.coords)[:-1]]
        holes = [[[round(x, 3), round(y, 3)] for x, y in list(r.coords)[:-1]] for r in p.interiors]
        buildings.append({"id": i, "h": b["h"], "src": b["src"], "outer": ext, "holes": holes,
                          "roof": [[[round(x, 3), round(y, 3)] for x, y in t] for t in triangulate(p)],
                          "facade": RNG.randrange(nfac), "shop": b.get("shop", False)})

    scene = {
        "meta": {"name": args.name, "lat": LAT, "lon": LON, "size_m": SIZE, "epsg": EPSG,
                 "utm_origin": [round(CX, 3), round(CY, 3)], "satellite_zoom": zoom,
                 "axes": "x = east, y = north, z = up, metres; origin = centre point",
                 "credits": ["Buildings: Overture Maps Foundation (ODbL) - OpenStreetMap, Google Open Buildings, Microsoft ML Buildings",
                             "Building heights: Google Open Buildings 2.5D Temporal (CC BY 4.0)",
                             "Roads/water: (c) OpenStreetMap contributors (ODbL)",
                             "Terrain: AWS Terrain Tiles / Mapzen (SRTM)",
                             "Satellite: Esri World Imagery (Esri, Maxar, Earthstar Geographics)"]},
        "landmark": {"name": "Shri Chhatrapati Shivaji Maharaj statue", "x": 0.0, "y": 0.0, "island_r": round(island, 2)},
        "n_shop_textures": nshop, "roof_tanks": tanks, "roof_rooms": rooms, **props,
        "terrain": ter, "buildings": buildings, "roads": rmesh, "road_centerlines": centerlines,
        "water": wmesh, "trees": trees,
        "parks": [[[round(x, 2), round(y, 2)] for x, y in list(p.exterior.coords)[:-1]] for p in parks],
    }
    with open(os.path.join(DATA, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(scene, f, ensure_ascii=False, separators=(",", ":"))
    hs = [b["h"] for b in buildings]
    log(f"done -> data/scene.json  ({len(buildings)} buildings, height median {np.median(hs):.1f} m, max {max(hs):.1f} m)")


if __name__ == "__main__":
    main()
