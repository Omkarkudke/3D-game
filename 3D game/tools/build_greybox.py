#!/usr/bin/env python3
"""
Build the Beed greybox from the OpenStreetMap extract + hand-placed details.

Inputs  (data/):   osm/beed_center_osm_raw.json, beed_landmarks.json, play_area.geojson
Outputs (build/greybox/):  beed_greybox.glb  (Unity via glTFast, Blender, browsers)
                           beed_greybox.obj + .mtl + textures/  (Unity native import)
        (preview/):        greybox_data.js  (the same GLB, embedded for the browser preview)
        (data/):           chowk_details.json  (what was hand-placed, from which reference photo, how accurate)

Coordinates in the 3D files follow glTF: 1 unit = 1 metre, +Y up, +X = east, -Z = north.
Origin (0,0,0) = Chhatrapati Shivaji Maharaj statue.

Run:  python tools/build_greybox.py      Needs: numpy, shapely, pillow
      python tools/build_greybox.py --game    packs the playable game (beed-game/city_data.js) instead
"""
import base64
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meshkit import MeshSet, ensure_ccw, g, triangulate_polygon, write_glb, write_obj  # noqa: E402
import details_shivaji_chowk as chowk  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OSM_PATH = ROOT / "data/osm/beed_center_osm_raw.json"
LANDMARKS_PATH = ROOT / "data/beed_landmarks.json"
AREA_PATH = ROOT / "data/play_area.geojson"
OUT_DIR = ROOT / "build/greybox"
PREVIEW_DIR = ROOT / "preview"
GAME = "--game" in sys.argv

FLOOR_H = 3.2
PARAPET = 0.6
DETAIL_RADIUS = 450          # medians / lights / markings within this distance of the statue
ROADS = {                    # highway -> (width m, height m, mesh)
    "trunk": (16.0, 0.12, "Road_Major"), "trunk_link": (8.0, 0.12, "Road_Major"),
    "primary": (12.0, 0.11, "Road_Major"), "primary_link": (7.0, 0.11, "Road_Major"),
    "secondary": (10.0, 0.10, "Road_Major"), "secondary_link": (6.0, 0.10, "Road_Major"),
    "tertiary": (8.0, 0.09, "Road_Minor"), "tertiary_link": (6.0, 0.09, "Road_Minor"),
    "unclassified": (6.0, 0.08, "Road_Minor"),
    "residential": (5.0, 0.06, "Road_Lane"), "living_street": (4.0, 0.06, "Road_Lane"),
    "service": (3.5, 0.05, "Road_Lane"), "pedestrian": (4.0, 0.05, "Road_Lane"),
    "footway": (2.0, 0.04, "Road_Lane"), "path": (1.6, 0.04, "Road_Lane"),
}
LANES = {"residential", "living_street", "service", "pedestrian", "footway", "path"}
MAJOR = {"trunk", "primary", "secondary"}

BUILDING_PALETTE = ["Bld_1", "Bld_2", "Bld_3", "Bld_4", "Bld_5", "Bld_6", "Bld_7", "Bld_8"]
SIGN_PALETTE = ["Shop_Sign_1", "Shop_Sign_2", "Shop_Sign_3", "Shop_Sign_4", "Shop_Sign_5", "Shop_Sign_6"]
MATERIALS = {
    "Ground_Outside": "#8d877b", "Ground": "#cdc6b5", "Park": "#97ba7f",
    "Road_Major": "#45484d", "Road_Minor": "#56595e", "Road_Lane": "#6c6f74", "Road_Marking": "#f1f1ec",
    "Kerb_Black": "#232427", "Kerb_White": "#f0efea", "Median_Fill": "#8a9a68",
    # typical central-Beed wall colours: cream, off-white, pale yellow, peach, pink, sky, mint, cement
    "Bld_1": "#efe3c8", "Bld_2": "#f2efe8", "Bld_3": "#f0dc9c", "Bld_4": "#eec9a8",
    "Bld_5": "#e9c4c4", "Bld_6": "#bfd5e2", "Bld_7": "#cfe0bd", "Bld_8": "#cfccc4",
    "Window": {"color": "#3d4b57", "rough": 0.35}, "Shutter": {"color": "#8c9297", "metal": 0.3, "rough": 0.6},
    "Door": "#6d4c35", "Concrete": "#bdb7ab", "Water_Tank": "#1f2124",
    "Shop_Sign_1": "#c0392b", "Shop_Sign_2": "#2266aa", "Shop_Sign_3": "#f1c40f",
    "Shop_Sign_4": "#27ae60", "Shop_Sign_5": "#f6f4ee", "Shop_Sign_6": "#e67e22",
    "Tree_Trunk": "#6b5440", "Tree_A": "#5d8a45", "Tree_B": "#4e7a3b", "Tree_C": "#73a052", "Cypress": "#3f6b35",
    "Landmark_Island": "#b8ae98", "Landmark_Karanja": "#4f9fc6",
}
MATERIALS.update(chowk.MATERIALS)


def h01(key):
    return int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def lines_of(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return list(geom.geoms)
    return [x for x in getattr(geom, "geoms", []) if isinstance(x, LineString)]


def polys_of(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [x for x in getattr(geom, "geoms", []) if isinstance(x, Polygon)]


# ================================================================== load
lmdata = json.loads(LANDMARKS_PATH.read_text(encoding="utf-8"))
LAT0, LON0 = lmdata["origin"]["lat"], lmdata["origin"]["lon"]
KX, KY = lmdata["origin"]["metres_per_deg_lon"], lmdata["origin"]["metres_per_deg_lat"]
LM = {l["id"]: l for l in lmdata["landmarks"]}


def to_local(lat, lon):
    return ((lon - LON0) * KX, (lat - LAT0) * KY)


area_feat = json.loads(AREA_PATH.read_text(encoding="utf-8"))["features"][0]
area = Polygon([to_local(lat, lon) for lon, lat in area_feat["geometry"]["coordinates"][0]])
area_p = prep(area)
osm = json.loads(OSM_PATH.read_text(encoding="utf-8"))
statue = (LM["shivaji_statue"]["local_m"]["x_east"], LM["shivaji_statue"]["local_m"]["z_north"])
CENTER = Point(statue)

ms = MeshSet(MATERIALS)
stats = {"buildings": 0, "buildings_height_from_osm": 0, "road_ways": 0, "parks": 0, "trees": 0,
         "street_lights": 0, "median_m": 0}

# ---- roads
roads = []
for e in osm["elements"]:
    t = e.get("tags", {})
    hw = t.get("highway")
    if e["type"] != "way" or hw not in ROADS or not e.get("geometry") or t.get("area") == "yes":
        continue
    line = LineString([to_local(p["lat"], p["lon"]) for p in e["geometry"]])
    w, h, group = ROADS[hw]
    oneway = t.get("oneway") == "yes" and t.get("junction") != "roundabout"
    if oneway and w > 6:
        w = round(w * 0.6, 1)                  # dual carriageways are mapped as two one-way ways
    for ln in lines_of(line.intersection(area)):
        roads.append({"id": e["id"], "hw": hw, "w": w, "h": h, "group": group, "oneway": oneway, "line": ln, "tags": t})
if GAME:                                       # the game build lives in ../beed-game
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "beed-game/tools"))
    import build_game
    build_game.add_roads(roads, area, ROADS)
    build_game.split_highways(roads)
stats["road_ways"] = len({r["id"] for r in roads})
road_union = unary_union([r["line"].buffer(r["w"] / 2) for r in roads])
road_major_union = prep(unary_union([r["line"].buffer(r["w"] / 2 + 1.0) for r in roads if r["hw"] not in LANES]))
road_union_p = prep(road_union)

# ---- buildings
buildings = []
for e in osm["elements"]:
    t = e.get("tags", {})
    if "building" not in t or e["type"] != "way" or not e.get("geometry") or len(e["geometry"]) < 4:
        continue
    if t.get("building") == "roof":           # bus-stand roof etc. handled as open structures later
        continue
    poly = Polygon([to_local(p["lat"], p["lon"]) for p in e["geometry"]])
    if not poly.is_valid:
        poly = poly.buffer(0)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda p: p.area)
    if poly.is_empty or poly.area < 6 or not area_p.contains(poly.centroid):
        continue
    poly = poly.simplify(0.15, preserve_topology=True)
    height = None
    try:
        if "height" in t:
            height = float(str(t["height"]).replace("m", "").strip())
        elif "building:levels" in t:
            height = float(t["building:levels"]) * FLOOR_H + PARAPET
    except ValueError:
        height = None
    if height is not None:
        stats["buildings_height_from_osm"] += 1
        levels = max(1, round((height - PARAPET) / FLOOR_H))
    else:
        u, a = h01(e["id"]), poly.area
        if a < 40:
            levels = 1 if u < 0.6 else 2
        elif a > 1500:
            levels = 1 if u < 0.5 else 2
        else:
            levels = 1 if u < 0.2 else 2 if u < 0.6 else 3 if u < 0.9 else 4
        height = levels * FLOOR_H + PARAPET
    material = "Bld_2" if poly.area > 1500 else BUILDING_PALETTE[int(h01(f"c{e['id']}") * len(BUILDING_PALETTE))]
    buildings.append({"id": e["id"], "poly": poly, "height": height, "levels": levels, "material": material, "tags": t})

# ---- parks
parks = []
for e in osm["elements"]:
    t = e.get("tags", {})
    if e["type"] != "way" or not e.get("geometry") or len(e["geometry"]) < 4:
        continue
    if t.get("leisure") in ("park", "pitch", "garden", "playground") or t.get("landuse") in ("grass", "recreation_ground"):
        poly = Polygon([to_local(p["lat"], p["lon"]) for p in e["geometry"]]).buffer(0)
        parks.append({"name": t.get("name", ""), "poly": poly})

# ---- roundabout / island
ring_pts = []
for e in osm["elements"]:
    if e.get("tags", {}).get("junction") == "roundabout" and e.get("geometry"):
        ring_pts += [to_local(p["lat"], p["lon"]) for p in e["geometry"]]
if ring_pts:
    icx, icy = float(np.mean([p[0] for p in ring_pts])), float(np.mean([p[1] for p in ring_pts]))
    ring_r = float(np.mean([math.hypot(p[0] - icx, p[1] - icy) for p in ring_pts]))
else:
    icx, icy, ring_r = statue[0], statue[1], 20.0
island_r = max(ring_r - ROADS["trunk"][0] / 2 + 0.5, 4.0)
stats["roundabout_ring_radius_m"] = round(ring_r, 1)
stats["statue_island_radius_m"] = round(island_r, 1)

# ---- OSM points of interest used by the detail pass
pois = {}
chowk_osm = ROOT / "data/osm/beed_chowk_pois.json"
if chowk_osm.exists():
    for e in json.loads(chowk_osm.read_text(encoding="utf-8"))["elements"]:
        t = e.get("tags", {})
        lat = e.get("lat") or e.get("center", {}).get("lat")
        lon = e.get("lon") or e.get("center", {}).get("lon")
        if t.get("name") and lat:
            pois[t["name"]] = to_local(lat, lon)

# ================================================================== medians (dual carriageways near the chowk)
def compute_medians():
    ow = [r for r in roads if r["oneway"] and r["hw"] in MAJOR and r["line"].distance(CENTER) < DETAIL_RADIUS]
    raw = []
    for r in ow:
        others = [o for o in ow if o["id"] != r["id"]]
        if not others:
            continue
        line, cur = r["line"], []
        for d in np.arange(0, line.length, 2.0):
            p = line.interpolate(d)
            dc = p.distance(Point(icx, icy))
            hit = None
            if ring_r + 9 < dc < DETAIL_RADIUS:
                best = min(others, key=lambda o: o["line"].distance(p))
                dd = best["line"].distance(p)
                if 3.0 < dd < 40:
                    q = best["line"].interpolate(best["line"].project(p))
                    width = dd - r["w"] / 2 - best["w"] / 2
                    if width >= 0.8:
                        hit = ((p.x + q.x) / 2, (p.y + q.y) / 2, width)
            if hit:
                cur.append(hit)
            else:
                if len(cur) >= 3:
                    raw.append(cur)
                cur = []
        if len(cur) >= 3:
            raw.append(cur)
    # drop duplicates (each median is found from both carriageways)
    meds, taken = [], []
    for seq in sorted(raw, key=len, reverse=True):
        keep = [s for s in seq if all(math.hypot(s[0] - t[0], s[1] - t[1]) > 2.5 for t in taken)]
        if len(keep) >= 3:
            meds.append({"pts": [(s[0], s[1]) for s in keep], "widths": [s[2] for s in keep]})
            taken += keep
    return meds


medians = compute_medians()

# ================================================================== detail context + building tweaks
keepouts = []


def free_spot(x, y, r, tries=60):
    blockers = unary_union([road_union] + [b["poly"] for b in buildings] + keepouts)
    bp = prep(blockers.buffer(0.5))
    for k in range(tries):
        rad = k * 1.5
        for a in np.linspace(0, 2 * math.pi, max(1, k * 2), endpoint=False):
            px, py = x + rad * math.cos(a), y + rad * math.sin(a)
            c = Point(px, py).buffer(r)
            if area_p.contains(c) and not bp.intersects(c):
                return (px, py)
    return None


def nudge_off_roads(x, y, L, W, yaw):
    for k in range(0, 30):
        for a in np.linspace(0, 2 * math.pi, max(1, k * 2), endpoint=False):
            px, py = x + 0.8 * k * math.cos(a), y + 0.8 * k * math.sin(a)
            if not road_union_p.intersects(chowk.rect(px, py, L, W, yaw)):
                return (px, py)
    return (x, y)


bashir_lines = [r["line"] for r in roads if r["hw"] == "tertiary" and r["line"].distance(Point(LM["bashirganj"]["local_m"]["x_east"],
                                                                                              LM["bashirganj"]["local_m"]["z_north"])) < 15]
if bashir_lines:
    c = list(bashir_lines[0].coords)
    bashir_yaw = math.atan2(c[-1][1] - c[0][1], c[-1][0] - c[0][0])
else:
    bashir_yaw = 0.0

ctx = SimpleNamespace(ms=ms, materials=MATERIALS, roads=roads, buildings=buildings, parks=parks, medians=medians,
                      area=area, keepouts=keepouts, landmarks=LM, statue=statue, island_center=(icx, icy),
                      island_r=island_r, ring_r=ring_r, pois=pois, out_dir=OUT_DIR, free_spot=free_spot,
                      nudge_off_roads=nudge_off_roads, bashirganj_yaw=bashir_yaw)
chowk.modify_buildings(ctx)

if GAME:                                       # fill gaps with real footprints OpenStreetMap doesn't have
    chowk.make_sign_texture = lambda path, *a, **k: path       # reuse the sign images already built (they need Windows fonts)
    stats["buildings_extra"] = build_game.add_extra_buildings(buildings, area, road_union, parks, CENTER, h01,
                                                              FLOOR_H, PARAPET)
    STREET = build_game.street.place(buildings, area, road_union, CENTER, osm, to_local, h01, PARAPET, parks)
    street = STREET

# ================================================================== ground + parks
minx, miny, maxx, maxy = area.bounds
pad = 600
outer = [(minx - pad, miny - pad), (maxx + pad, miny - pad), (maxx + pad, maxy + pad), (minx - pad, maxy + pad)]
ms("Ground_Outside").flat_polygon(outer, -0.3, [(0, 1, 2), (0, 2, 3)])
pts, tris = triangulate_polygon(area)
ms("Ground").flat_polygon(pts, 0.0, tris)
apts = ensure_ccw(list(area.exterior.coords)[:-1])
for i in range(len(apts)):
    (x0, y0), (x1, y1) = apts[i], apts[(i + 1) % len(apts)]
    ms("Ground").wall_quad(x0, y0, x1, y1, -0.3, 0.0)
for p in parks:
    for part in polys_of(p["poly"].intersection(area)):
        if part.area >= 20:
            pts, tris = triangulate_polygon(part)
            ms("Park").flat_polygon(pts, 0.02, tris)
            stats["parks"] += 1

# ================================================================== roads
road_lines_out = []
for r in roads:
    m, w, h = ms(r["group"]), r["w"], r["h"]
    c = list(r["line"].coords)
    road_lines_out.append({"w": w, "pts": [[round(x, 1), round(y, 1)] for x, y in c]})
    for i in range(len(c) - 1):
        (x0, y0), (x1, y1) = c[i], c[i + 1]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 0.05:
            continue
        ox, oy = -(y1 - y0) / L * w / 2, (x1 - x0) / L * w / 2
        m.quad(g(x0 + ox, y0 + oy, h), g(x0 - ox, y0 - oy, h), g(x1 - ox, y1 - oy, h), g(x1 + ox, y1 + oy, h), (0, 1, 0))
    for i, (x, y) in enumerate(c):
        is_end = i in (0, len(c) - 1)
        if is_end and area.exterior.distance(Point(x, y)) < 1.0:
            continue
        if not is_end:
            (xa, ya), (xb, yb) = c[i - 1], c[i + 1]
            turn = abs((math.atan2(yb - y, xb - x) - math.atan2(y - ya, x - xa) + math.pi) % (2 * math.pi) - math.pi)
            if turn < math.radians(8):
                continue
        m.disc(x, y, w / 2, h, seg=12)
    # centre dashes on two-way main streets near the centre
    if r["hw"] not in LANES and not r["oneway"] and r["tags"].get("junction") != "roundabout" \
            and r["line"].distance(CENTER) < DETAIL_RADIUS:
        line = r["line"]
        for d in np.arange(4, line.length - 4, 9.0):
            if line.interpolate(d).distance(Point(icx, icy)) < ring_r + 18:
                continue
            a, b = line.interpolate(d), line.interpolate(min(line.length, d + 3.0))
            L = math.hypot(b.x - a.x, b.y - a.y)
            if L < 0.5:
                continue
            nx, ny = -(b.y - a.y) / L * 0.075, (b.x - a.x) / L * 0.075
            ms("Road_Marking").flat_quad(ensure_ccw([(a.x + nx, a.y + ny), (b.x + nx, b.y + ny), (b.x - nx, b.y - ny),
                                                     (a.x - nx, a.y - ny)]), h + 0.012)

# ================================================================== medians: striped kerbs, fill, street lights
light_i = 0
for med in medians:
    P, Wd = med["pts"], med["widths"]
    stripe = 0
    for i in range(len(P) - 1):
        (x0, y0), (x1, y1) = P[i], P[i + 1]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 0.3 or L > 6:
            continue
        yaw = math.atan2(y1 - y0, x1 - x0)
        w = min(Wd[i], Wd[i + 1])
        stats["median_m"] += L
        kw = min(0.35, w / 2)
        nxl, nyl = -math.sin(yaw), math.cos(yaw)
        if w > 2 * kw + 0.1:
            ms("Median_Fill").box((x0 + x1) / 2, (y0 + y1) / 2, 0.1, L + 0.05, w - 2 * kw, 0.2, yaw=yaw)
        for half in (0, 1):
            t = (half + 0.5) / 2
            mx, my = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            mat = "Kerb_Black" if stripe % 2 else "Kerb_White"
            stripe += 1
            for s in (-1, 1):
                ms(mat).box(mx + s * nxl * (w / 2 - kw / 2), my + s * nyl * (w / 2 - kw / 2), 0.1, L / 2 + 0.02, kw, 0.28, yaw=yaw)
    # double-arm street lights every ~30 m
    acc = 0.0
    for i in range(len(P) - 1):
        (x0, y0), (x1, y1) = P[i], P[i + 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        acc += seg
        if acc >= 30 and min(Wd[i], Wd[i + 1]) >= 0.8 and Point(x0, y0).distance(Point(icx, icy)) > ring_r + 20:
            acc = 0.0
            yaw = math.atan2(y1 - y0, x1 - x0)
            nxl, nyl = -math.sin(yaw), math.cos(yaw)
            ms("Pole_Steel").prism((x0, y0, 0.38), (x0, y0, 9.2), 0.13, 0.08, sides=6)
            for s in (-1, 1):
                ex, ey = x0 + s * nxl * 2.0, y0 + s * nyl * 2.0
                ms("Pole_Steel").prism((x0, y0, 8.7), (ex, ey, 9.2), 0.05, 0.05, sides=4)
                ms("Lamp").box(ex, ey, 9.0, 0.7, 0.3, 0.15, yaw=yaw + math.pi / 2)
            keepouts.append(Point(x0, y0).buffer(0.8))
            stats["street_lights"] += 1

# ================================================================== buildings with facades, parapets, rooftop tanks
def facade_and_roof(b):
    pts = ensure_ccw([tuple(c) for c in list(b["poly"].exterior.coords)[:-1]])
    H, levels, mat, bid = b["height"], b["levels"], b["material"], b["id"]
    body = ms(mat)
    roof_h = H - PARAPET
    sign_mat = SIGN_PALETTE[int(h01(f"s{bid}") * len(SIGN_PALETTE))]
    for i in range(len(pts)):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-3:
            continue
        ex, ey = (x1 - x0) / L, (y1 - y0) / L
        nx, ny = ey, -ex                                   # outward
        body.wall_quad(x0, y0, x1, y1, -0.3, H)            # outer wall
        # parapet: inner face + cap
        ix0, iy0, ix1, iy1 = x0 - nx * 0.2, y0 - ny * 0.2, x1 - nx * 0.2, y1 - ny * 0.2
        body.quad(g(ix1, iy1, roof_h), g(ix0, iy0, roof_h), g(ix0, iy0, H), g(ix1, iy1, H), (-nx, 0.0, ny))
        body.flat_quad(ensure_ccw([(x0, y0), (x1, y1), (ix1, iy1), (ix0, iy0)]), H)
        if L < 2.4:
            continue

        def along(t, off):
            return (x0 + ex * t + nx * off, y0 + ey * t + ny * off)

        mx, my = along(L / 2, 0)
        shop = road_major_union.contains(Point(mx + nx * 5, my + ny * 5)) or road_major_union.contains(Point(mx + nx * 9, my + ny * 9))
        bays = max(1, int(L / 3.3))
        bw = L / bays
        for k in range(bays):
            tc = (k + 0.5) * bw
            if shop:
                a, c2 = along(tc - bw * 0.43, 0.04), along(tc + bw * 0.43, 0.04)
                ms("Shutter").wall_quad(a[0] - nx * 0.04, a[1] - ny * 0.04, c2[0] - nx * 0.04, c2[1] - ny * 0.04, 0.05, 2.6, 0.04)
            elif bw >= 1.8:
                ww = min(1.1, bw * 0.45)
                a, c2 = along(tc - ww / 2, 0), along(tc + ww / 2, 0)
                ms("Window").wall_quad(a[0], a[1], c2[0], c2[1], 1.0, 2.2, 0.04)
            for f in range(1, levels):
                z = f * FLOOR_H
                ww = min(1.5, bw * 0.5)
                a, c2 = along(tc - ww / 2, 0), along(tc + ww / 2, 0)
                ms("Window").wall_quad(a[0], a[1], c2[0], c2[1], z + 0.9, z + 2.2, 0.04)
                # chajja (sun-shade) over each window
                s0, s1 = along(tc - ww / 2 - 0.2, 0), along(tc + ww / 2 + 0.2, 0)
                o0, o1 = along(tc - ww / 2 - 0.2, 0.45), along(tc + ww / 2 + 0.2, 0.45)
                ms("Concrete").flat_quad(ensure_ccw([s0, s1, o1, o0]), z + 2.42)
                ms("Concrete").wall_quad(o0[0] - nx * 0.0, o0[1], o1[0], o1[1], z + 2.34, z + 2.42, 0.0)
        if shop:   # continuous shop signboard band
            a, c2 = along(0.1, 0), along(L - 0.1, 0)
            ms(sign_mat).wall_quad(a[0], a[1], c2[0], c2[1], 2.75, 3.55, 0.12)
            o0, o1 = along(0.1, 0.12), along(L - 0.1, 0.12)
            ms(sign_mat).flat_quad(ensure_ccw([a, c2, o1, o0]), 3.55)
        elif i == max(range(len(pts)), key=lambda j: math.dist(pts[j], pts[(j + 1) % len(pts)])):
            a, c2 = along(L / 2 - 0.5, 0), along(L / 2 + 0.5, 0)
            ms("Door").wall_quad(a[0], a[1], c2[0], c2[1], 0.0, 2.2, 0.04)
        for f in range(1, levels):   # floor bands
            ms("Concrete").wall_quad(x0, y0, x1, y1, f * FLOOR_H - 0.08, f * FLOOR_H + 0.08, 0.03)
    # roof slab (below the parapet top)
    tris_pts, tris = triangulate_polygon(Polygon(pts))
    body.flat_polygon(tris_pts, roof_h, tris)
    # rooftop: black water tank, stair room
    inner = b["poly"].buffer(-1.4)
    if not inner.is_empty and b["poly"].area > 35 and h01(f"t{bid}") < 0.55:
        if inner.geom_type == "MultiPolygon":
            inner = max(inner.geoms, key=lambda q: q.area)
        rp = inner.representative_point()
        ms("Concrete").box(rp.x, rp.y, roof_h, 1.5, 1.5, 0.5)
        ms("Water_Tank").prism((rp.x, rp.y, roof_h + 0.5), (rp.x, rp.y, roof_h + 1.7), 0.62, 0.62, sides=10)
    if levels >= 2 and b["poly"].area > 90 and h01(f"m{bid}") < 0.45:
        inner2 = b["poly"].buffer(-2.2)
        if not inner2.is_empty:
            if inner2.geom_type == "MultiPolygon":
                inner2 = max(inner2.geoms, key=lambda q: q.area)
            cpt = list(inner2.exterior.coords)[0]
            ms(mat).box(cpt[0], cpt[1], roof_h, 2.6, 3.0, 2.6)


footprints = []
for b in buildings:
    if not GAME:                               # the game draws its own lighter buildings
        facade_and_roof(b)
    footprints.append([round(b["height"], 1), [round(v, 2) for xy in ensure_ccw(list(b["poly"].exterior.coords)[:-1]) for v in xy]])
    stats["buildings"] += 1

# ---- open roofs on pillars (e.g. Beed bus stand)
for e in osm["elements"]:
    t = e.get("tags", {})
    if t.get("building") != "roof" or e["type"] != "way" or not e.get("geometry"):
        continue
    poly = Polygon([to_local(p["lat"], p["lon"]) for p in e["geometry"]]).buffer(0)
    if poly.is_empty or not area_p.contains(poly.centroid):
        continue
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda q: q.area)
    ms("Concrete").extrude(list(poly.exterior.coords)[:-1], 5.0, 5.5, roof=True, bottom=True)
    inner = poly.buffer(-1.5)
    if not inner.is_empty:
        if inner.geom_type == "MultiPolygon":
            inner = max(inner.geoms, key=lambda q: q.area)
        ring = inner.exterior
        for d in np.arange(0, ring.length, 8.0):
            q = ring.interpolate(d)
            ms("Concrete").prism((q.x, q.y, 0), (q.x, q.y, 5.0), 0.25, 0.25, sides=6)
    keepouts.append(poly)

# ================================================================== hand-placed chowk details (Street View reference)
chowk.build(ctx)

# Karanja tower (the game draws the real clock tower)
kx, ky = LM["karanja"]["local_m"]["x_east"], LM["karanja"]["local_m"]["z_north"]
if not GAME:
    ms("Landmark_Island").disc(kx, ky, 5.0, 0.25, seg=24)
    ms("Landmark_Island").ring_wall(kx, ky, 5.0, -0.1, 0.25, seg=24)
    kt = ms("Landmark_Karanja")
    kt.ring_wall(kx, ky, 4.0, 0.25, 0.9, seg=24)
    kt.box(kx, ky, 0.25, 2.6, 2.6, 10.0)
    kt.box(kx, ky, 10.25, 3.4, 3.4, 0.6)
    kt.box(kx, ky, 10.85, 1.6, 1.6, 1.4)
keepouts.append(Point(kx, ky).buffer(5.5))

# ================================================================== trees
blocked = prep(unary_union([road_union.buffer(1.2)] + [b["poly"].buffer(1.8) for b in buildings] + keepouts))
trees = []


def try_tree(x, y, key, min_gap=6.0):
    p = Point(x, y)
    if not area_p.contains(p) or blocked.contains(p):
        return False
    if any(math.hypot(x - tx, y - ty) < min_gap for tx, ty, _ in trees):
        return False
    trees.append((x, y, key))
    return True


if GAME:                                       # trees seen in the street photos come first
    trees += [(t["x"], t["y"], "seen") for t in STREET["trees"]]
for r in roads:                                # along main streets
    if r["hw"] in LANES:
        continue
    line = r["line"]
    for d in np.arange(5, line.length, 12.0):
        a, b = line.interpolate(d), line.interpolate(min(line.length, d + 1))
        L = math.hypot(b.x - a.x, b.y - a.y)
        if L < 0.1:
            continue
        nx, ny = -(b.y - a.y) / L, (b.x - a.x) / L
        for s in (-1, 1):
            key = f"r{r['id']}_{d:.0f}_{s}"
            if h01(key) < 0.45:
                continue
            off = r["w"] / 2 + 2.8 + h01(key + "o") * 1.5
            if GAME and STREET["corridor"].contains(Point(a.x + s * nx * off, a.y + s * ny * off)):
                continue
            try_tree(a.x + s * nx * off, a.y + s * ny * off, key)
for p in parks:                                 # parks: scattered; sports ground: only along its edge
    poly = p["poly"].intersection(area)
    if poly.is_empty:
        continue
    if "संभाजी" in p["name"]:
        edge = poly.buffer(-3.5)
        for part in polys_of(edge):
            ring = part.exterior
            for d in np.arange(0, ring.length, 9.0):
                q = ring.interpolate(d)
                try_tree(q.x, q.y, f"sg{d:.0f}", 5.0)
        continue
    x0, y0, x1, y1 = poly.bounds
    pp = prep(poly.buffer(-1.5)) if not poly.buffer(-1.5).is_empty else None
    if pp is None:
        continue
    for x in np.arange(x0, x1, 9.0):
        for y in np.arange(y0, y1, 9.0):
            key = f"p{x:.0f}_{y:.0f}"
            jx, jy = x + (h01(key + "x") - 0.5) * 5, y + (h01(key + "y") - 0.5) * 5
            if pp.contains(Point(jx, jy)) and h01(key) < 0.7:
                try_tree(jx, jy, key, 5.0)
for med in medians:                             # wide medians get trees (photo 1)
    for i in range(0, len(med["pts"]), 5):
        if med["widths"][i] >= 2.5:
            x, y = med["pts"][i]
            p = Point(x, y)
            if p.distance(Point(icx, icy)) > ring_r + 25 and not any(k.contains(p) for k in keepouts):
                trees.append((x, y, f"m{x:.0f}{y:.0f}"))

for x, y, key in trees:
    u = h01(key + "t")
    if u < 0.15:                                    # columnar cypress (photo 1)
        hgt = 7 + h01(key + "h") * 4
        ms("Tree_Trunk").prism((x, y, 0), (x, y, 1.2), 0.14, 0.12, sides=5)
        ms("Cypress").cone(x, y, 0.9, 1.1 + h01(key + "r") * 0.4, hgt, sides=7)
    else:
        trunk_h = 2.2 + h01(key + "h") * 1.4
        r = 2.0 + h01(key + "r") * 1.8
        ms("Tree_Trunk").prism((x, y, 0), (x, y, trunk_h + r * 0.5), 0.2, 0.13, sides=5)
        mat = ("Tree_A", "Tree_B", "Tree_C")[int(h01(key + "c") * 3)]
        ms(mat).blob(x, y, trunk_h + r * 0.8, r, r, r * 0.8)
        if r > 3.0:
            ms(mat).blob(x + r * 0.45, y - r * 0.3, trunk_h + r * 0.6, r * 0.6, r * 0.6, r * 0.5)
stats["trees"] = len(trees)

if GAME:
    road_major_union = unary_union([r["line"].buffer(r["w"] / 2) for r in roads if r["hw"] in ("trunk", "primary")])
    tower = (kx, ky, math.radians(80))              # clock side faces the road from the chowk
    build_game.pack(globals())
    sys.exit()

# ================================================================== write outputs
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
used = ms.used()
poi_nodes = [{"name": "POI_" + l["id"],
              "translation": [float(l["local_m"]["x_east"]), 0.0, float(-l["local_m"]["z_north"])],
              "extras": {"name": l["name"], "confidence": l["confidence"], "source": l["source"], "lat": l["lat"], "lon": l["lon"]}}
             for l in lmdata["landmarks"]]
glb = write_glb(OUT_DIR / "beed_greybox.glb", used, MATERIALS, poi_nodes, "BeedGreybox",
                {"origin_lat": LAT0, "origin_lon": LON0, "axes": "+X east, -Z north, +Y up, metres",
                 "attribution": "Map data (c) OpenStreetMap contributors, ODbL"},
                "Map data (c) OpenStreetMap contributors (ODbL)")
write_obj(OUT_DIR / "beed_greybox.obj", used, MATERIALS,
          "# Beed greybox - map data (c) OpenStreetMap contributors (ODbL)\n# +X east, -Z north, +Y up, metres\n")

stats["triangles"] = sum(m.tri_count for m in used)
stats["meshes"] = len(used)
stats["glb_bytes"] = len(glb)
(ROOT / "data/chowk_details.json").write_text(json.dumps({
    "note": "Hand-placed detail at Shivaji Chowk. Street View screenshots were used as visual reference only.",
    "items": chowk.LOG}, ensure_ascii=False, indent=2), encoding="utf-8")
preview = {
    "glb": base64.b64encode(glb).decode(),
    "footprints": footprints,
    "roads": road_lines_out,
    "area": [[round(x, 1), round(y, 1)] for x, y in list(area.exterior.coords)[:-1]],
    "landmarks": [{"id": l["id"], "name": l["name"], "confidence": l["confidence"], "source": l["source"],
                   "lat": l["lat"], "lon": l["lon"], "x": l["local_m"]["x_east"], "y": l["local_m"]["z_north"]}
                  for l in lmdata["landmarks"]],
    "island": {"x": round(icx, 2), "y": round(icy, 2), "r": round(island_r, 2)},
    "stats": stats,
}
(PREVIEW_DIR / "greybox_data.js").write_text(
    "// Generated by tools/build_greybox.py - do not edit.\nwindow.GREYBOX = " + json.dumps(preview, separators=(",", ":")) + ";\n",
    encoding="utf-8")

print(json.dumps(stats, indent=1))
for item in chowk.LOG:
    print(" -", item["what"], f"({item['x_east']}, {item['y_north']})", "|", item["position_accuracy"])
for p in (OUT_DIR / "beed_greybox.glb", OUT_DIR / "beed_greybox.obj", PREVIEW_DIR / "greybox_data.js"):
    print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.2f} MB")
