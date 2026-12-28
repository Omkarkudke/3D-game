"""
Packs the city for the playable game: game/city_data.js.

Called by build_greybox.py --game. It takes the same meshes the greybox uses and
 - adds building footprints that OpenStreetMap is missing (Google / Microsoft open data, already in blender/data/scene.json)
 - merges ~70 materials into two vertex-coloured layers, cut into 120 m tiles, so a phone only draws what is in view
 - bakes a mask of the play area: R = ambient occlusion next to walls and trees, G = distance to road, B = where water collects
 - shrinks the CC0 Poly Haven textures to phone size
"""
import base64
import gzip
import io
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "3D game"                      # map data and the greybox build live there
TEX = REPO / "blender/data/assets/textures"
CELL = 120.0
Q = 0.004                        # 4 mm position steps

TERRAIN = {"Road_Major": 1, "Road_Minor": 1, "Road_Lane": 1, "Road_Marking": 2, "Park": 3, "Lawn": 3, "Median_Fill": 3}
SKIP = ("Bronze", "Tree_", "Cypress", "Shrub", "Flag_", "Ground", "Sign_Nagar", "Sign_Jalna")
KIND = {"Window": 2, "Shutter": 4, "Lamp": 5, "Signal_Red": 5, "Fence_Gold": 3, "Bronze": 3, "Pole_Steel": 3, "Gantry_Steel": 3,
        "Lattice_Steel": 3, "Hoarding_Frame": 3, "Wall_Grille": 3, "Water_Tank": 1, "Door": 1, "Signal_Black": 3, "Dispenser": 3}


DATA = json.loads((Path(__file__).resolve().parents[1] / "data/open_data.json").read_text(encoding="utf-8"))
WALLS = ["#efe3c8", "#f2efe8", "#f0dc9c", "#eec9a8", "#e9c4c4", "#bfd5e2", "#cfe0bd", "#cfccc4", "#e8d5b0", "#dfe5e4", "#f3e6d2",
         "#d9b79a", "#c9d6c0", "#e6b98c", "#b9c9d8", "#d8d2c6", "#e2c3b0", "#c4bfb4", "#f0e9b8", "#d3a48c"]
SIGNS = ["#c0392b", "#2266aa", "#d9a90f", "#27864a", "#e9e6da", "#d2691e", "#6c3483", "#117a8b"]


def add_roads(roads, area, kinds):
    """Lanes that OpenStreetMap does not have yet."""
    w, h, group = kinds["service"]
    for i, pts in enumerate(DATA["roads"]):
        cut = LineString(pts).intersection(area)
        for ln in (cut.geoms if hasattr(cut, "geoms") else [cut]):
            if ln.geom_type == "LineString" and ln.length > 4:
                roads.append({"id": f"t{i}", "hw": "service", "w": w, "h": h, "group": group, "oneway": False, "line": ln, "tags": {}})


def largest(g):
    return max(g.geoms, key=lambda q: q.area) if hasattr(g, "geoms") and len(g.geoms) else g


def add_extra_buildings(buildings, area, roads, parks, center, h01, floor_h, parapet):
    """Real outlines OpenStreetMap lacks, and measured heights for all of them."""
    def levels_of(h):
        return max(1, min(12, round((h + 0.4) / floor_h)))
    osm = {}
    for b in DATA["buildings"]:
        m = re.match(r"w(\d+)@", str(b["id"]))
        if b["s"] == "o" and m:
            osm[int(m.group(1))] = b
    keep = []
    for b in buildings:
        o = osm.get(b["id"])
        if o:
            if o["p"] < 0.12 and b["poly"].area > 1500:      # a fenced ground tagged as a building, not a building
                continue
            if not ({"height", "building:levels"} & set(b["tags"])) and o["h"] > 1.5:
                b["levels"] = levels_of(o["h"])
                b["height"] = b["levels"] * floor_h + parapet
        keep.append(b)
    buildings[:] = keep
    have = [b["poly"] for b in buildings]
    green, wide = unary_union([p["poly"] for p in parks]), prep(roads)
    cut = roads.buffer(0.35)
    cells = {}

    def put(q):
        x0, y0, x1, y1 = q.bounds
        for i in range(int(x0 // 40), int(x1 // 40) + 1):
            for j in range(int(y0 // 40), int(y1 // 40) + 1):
                cells.setdefault((i, j), []).append(q)

    def near(q):
        x0, y0, x1, y1 = q.bounds
        return [o for i in range(int(x0 // 40), int(x1 // 40) + 1) for j in range(int(y0 // 40), int(y1 // 40) + 1) for o in cells.get((i, j), [])]
    for q in have:
        put(q)
    added = 0
    for b in sorted((b for b in DATA["buildings"] if b["s"] != "o"), key=lambda b: -b["c"]):
        poly = Polygon(b["xy"]).buffer(0)
        if poly.is_empty or poly.geom_type != "Polygon" or b["p"] < 0.2 or poly.area < 12 or not area.contains(poly.centroid):
            continue
        full = poly.area
        if poly.distance(center) < 50 or poly.intersects(green):
            continue
        poly = largest(poly.intersection(area.buffer(-0.5)))
        if wide.intersects(poly.buffer(0.35)):
            poly = largest(poly.difference(cut))             # map roads have standard widths, real lanes are often narrower
        hits = [o for o in near(poly) if o.distance(poly) < 0.12] if not poly.is_empty else []
        if hits:
            poly = largest(poly.difference(unary_union(hits).buffer(0.15, join_style=2)))
        if poly.is_empty or poly.geom_type != "Polygon" or poly.area < 12 or poly.area < 0.5 * full:
            continue
        poly = Polygon(poly.exterior).simplify(0.3)
        if not poly.is_valid or poly.geom_type != "Polygon" or poly.buffer(-0.9).is_empty:
            continue
        put(poly)
        lv = levels_of(b["h"])
        buildings.append({"id": f"x{b['id']}", "poly": poly, "height": lv * floor_h + parapet, "levels": lv, "tags": {}, "material": "Bld_1"})
        added += 1
    return added


class Soup:
    """Light building shells. Windows, shutters and doors are painted by the wall shader from four small numbers per corner."""
    def __init__(self):
        self.p, self.n, self.c, self.k, self.w = [], [], [], [], []

    def quad(self, a, b, c, d, n, col, kind, w=(0, 0, 0, 0), w2=None):
        """corners counter-clockwise from outside; a, d at the wall start and b, c at its end"""
        for v, e in ((a, 0), (b, 1), (c, 1), (a, 0), (c, 1), (d, 0)):
            self.p.append((v[0], v[2], -v[1])); self.n.append((n[0], n[2], -n[1])); self.c.append(col); self.k.append(kind)
            self.w.append((255 * e,) + tuple(w[1:]) if kind == 7 else (0, 0, 0, 0))

    def box(self, x, y, z, L, D, H, ex, ey, col, kind):
        """L along (ex,ey), D outward from the wall line, z bottom"""
        nx, ny = ey, -ex
        P = [(x + ex * a + nx * o, y + ey * a + ny * o) for a, o in ((-L / 2, 0), (L / 2, 0), (L / 2, D), (-L / 2, D))]
        t = z + H
        self.quad((*P[3], z), (*P[2], z), (*P[2], t), (*P[3], t), (nx, ny, 0), col, kind)
        self.quad((*P[0], z), (*P[3], z), (*P[3], t), (*P[0], t), (-ex, -ey, 0), col, kind)
        self.quad((*P[2], z), (*P[1], z), (*P[1], t), (*P[2], t), (ex, ey, 0), col, kind)
        self.quad((*P[3], t), (*P[2], t), (*P[1], t), (*P[0], t), (0, 0, 1), col, kind)
        self.quad((*P[0], z), (*P[1], z), (*P[2], z), (*P[3], z), (0, 0, -1), col, kind)


def rgb(h):
    return [int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]


def build_shells(G):
    S, h01, ccw, tri = Soup(), G["h01"], G["ensure_ccw"], G["triangulate_polygon"]
    FL, PAR, major = G["FLOOR_H"], G["PARAPET"], G["road_major_union"]
    lanes = prep(unary_union([r["line"].buffer(r["w"] / 2 + 1.5) for r in G["roads"]]))
    solid = prep(unary_union([b["poly"].buffer(-0.2) for b in G["buildings"]]))
    concrete, faces = rgb("#bdb7ab"), []
    for b in G["buildings"]:
        bid, H, lv = b["id"], b["height"], b["levels"]
        pts = ccw([tuple(c) for c in list(b["poly"].exterior.coords)[:-1]])
        base = np.array(rgb(WALLS[int(h01(f"c{bid}") * len(WALLS))]), float) * (0.90 + 0.16 * h01(f"v{bid}"))
        col = [int(min(255, v)) for v in base]
        trim = [int(v * 0.86) for v in col]
        style, seed = int(h01(f"y{bid}") * 8), int(h01(f"z{bid}") * 8)
        for i in range(len(pts)):
            (xa, ya), (xb, yb) = pts[i], pts[(i + 1) % len(pts)]
            full = math.hypot(xb - xa, yb - ya)
            if full < 0.02:
                continue
            ex, ey = (xb - xa) / full, (yb - ya) / full
            nx, ny = ey, -ex
            for k in range(math.ceil(full / 60)):
                n = math.ceil(full / 60)
                L = full / n
                x0, y0 = xa + ex * L * k, ya + ey * L * k
                x1, y1 = x0 + ex * L, y0 + ey * L
                mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                at = [Point(mx + nx * d, my + ny * d) for d in (2, 5, 9)]
                blind = solid.contains(Point(mx + nx * 0.8, my + ny * 0.8))       # touches a neighbour: no windows there
                shop = L > 2.4 and not blind and (major.contains(at[1]) or major.contains(at[2]))
                lane = L > 2.4 and not blind and (shop or lanes.contains(at[0]) or lanes.contains(at[1]))
                bays = 0 if blind or L < 2 else max(1, min(31, int(L / (2.9 + 0.16 * style))))
                w = (0, min(255, round(L * 4)), min(15, lv) + 16 * shop + 32 * style, bays + 32 * seed)
                S.quad((x0, y0, -0.3), (x1, y1, -0.3), (x1, y1, H), (x0, y0, H), (nx, ny, 0), col, 7, w)
                if lane:
                    faces.append({"b": bid, "x": x0, "y": y0, "ex": ex, "ey": ey, "L": L, "shop": shop, "lv": lv, "used": [], "score": L + 12 * shop})
                    bw = L / max(1, bays)
                    if shop:                                                        # slab over the shops
                        S.box(mx, my, 3.02 + 0.62, L - 0.1, 0.9, 0.10, ex, ey, concrete, 1)
                    for f in range(1, lv):                                          # balconies on street fronts
                        for q in range(bays):
                            if bw > 2.2 and h01(f"b{bid}{i}{k}{f if style % 2 else 0}{q}") < (0.42 if shop else 0.16):
                                cx, cy = x0 + ex * (q + 0.5) * bw, y0 + ey * (q + 0.5) * bw
                                S.box(cx, cy, f * FL - 0.12, bw * 0.86, 1.0, 0.12, ex, ey, concrete, 1)
                                o = 0.94
                                p0, p1 = (cx - ex * bw * 0.43 + nx * o, cy - ey * bw * 0.43 + ny * o), (cx + ex * bw * 0.43 + nx * o, cy + ey * bw * 0.43 + ny * o)
                                S.quad((*p0, f * FL), (*p1, f * FL), (*p1, f * FL + 0.95), (*p0, f * FL + 0.95), (nx, ny, 0), trim, 8)
        flat, t = tri(Polygon(pts))
        for a_, b_, c_ in t:
            for j in (a_, b_, c_):
                S.p.append((flat[j][0], H - 0.02, -flat[j][1])); S.n.append((0, 1, 0)); S.c.append(concrete); S.k.append(1); S.w.append((0, 0, 0, 0))
        if b["poly"].area > 35 and h01(f"t{bid}") < 0.5:                            # water tank; stair room
            inner = largest(b["poly"].buffer(-1.4))
            if not inner.is_empty:
                rp = inner.representative_point()
                S.box(rp.x, rp.y, H - 0.02, 1.3, 1.3, 1.5, 1, 0, rgb("#1f2124" if seed % 3 else "#e8e6df"), 1)
        if lv >= 2 and b["poly"].area > 80 and h01(f"m{bid}") < 0.45:
            inner = largest(b["poly"].buffer(-2.4))
            if not inner.is_empty:
                x, y = list(inner.exterior.coords)[0]
                S.box(x, y, H - 0.02, 2.6, 2.6, 2.4, 1, 0, col, 0)
    return S, faces


GOOD = {"shopping", "services_and_business", "health_care", "education", "food_and_drink", "lodging", "sports_and_recreation",
        "travel_and_transportation", "community_and_government", "arts_and_entertainment", "lifestyle_services"}


def hang_signs(G, S, faces, limit=192):
    """Real business names, each on the street front nearest to its map point. Points can be 10-30 m off, so the exact shop is a guess."""
    h01, out, seen, stack = G["h01"], [], set(), {}
    for p in sorted(DATA["places"], key=lambda p: -p["c"]):
        name = re.sub(r"\s+", " ", p["n"]).strip()
        top = (p["k"] or ["?"])[0]
        spot = (p["x"], p["y"])
        if p["c"] < 0.4 or top not in GOOD or name.lower() in seen or len(name) > 44 or "gas_station" in p["k"] or stack.get(spot, 0) >= 4 or len(out) >= limit:
            continue
        best = None
        for f in faces:
            t = (p["x"] - f["x"]) * f["ex"] + (p["y"] - f["y"]) * f["ey"]
            t = min(max(t, 1.4), f["L"] - 1.4)
            d = math.hypot(f["x"] + f["ex"] * t - p["x"], f["y"] + f["ey"] * t - p["y"])
            if d > 32:
                continue
            w = min(4.6, max(2.6, 1.6 + 0.17 * len(name)), f["L"] - 0.2)
            for z in ((2.86,) if f["shop"] else (2.5,)):
                for sh in (0, 1, -1, 2, -2, 3, -3, 4, -4):
                    c = t + sh * 2.4
                    if c - w / 2 < 0.05 or c + w / 2 > f["L"] - 0.05 or any(abs(c - u) < (w + v) / 2 + 0.1 for u, v in f["used"]):
                        continue
                    cost = d + abs(sh) * 2.4 - 9 * f["shop"]
                    if best is None or cost < best[0]:
                        best = (cost, f, c, w, z)
                    break
        if not best:
            continue
        _, f, c, w, z = best
        f["used"].append((c, w)); seen.add(name.lower()); stack[spot] = stack.get(spot, 0) + 1
        nx, ny = f["ey"], -f["ex"]
        out.append([name, top, round(f["x"] + f["ex"] * c + nx * 0.2, 2), round(f["y"] + f["ey"] * c + ny * 0.2, 2), round(f["ex"], 3), round(f["ey"], 3), round(w, 2), z])
    for f in faces:                                     # shops whose name is not on the map get a plain coloured board
        if not f["shop"]:
            continue
        free, edge = [], 0.1
        for c, w in sorted(f["used"]) + [(f["L"] + 0.0, 0.1)]:
            if c - w / 2 - 0.1 - edge > 1.5:
                free.append((edge, c - w / 2 - 0.1))
            edge = c + w / 2 + 0.1
        for a, b in free:
            n = max(1, round((b - a) / 4.2))
            for i in range(n):
                q = a + (b - a) * (i + 0.5) / n
                S.box(f["x"] + f["ex"] * q, f["y"] + f["ey"] * q, 2.84, (b - a) / n - 0.12, 0.16, 0.74, f["ex"], f["ey"], rgb(SIGNS[int(h01(f"s{f['b']}{i}{a:.0f}") * len(SIGNS))]), 6)
    return out


def b64(b):
    return base64.b64encode(b).decode()


def jpg(im, q=80):
    f = io.BytesIO()
    im.save(f, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + b64(f.getvalue())


def soup(meshes, kind_of, colour_of, extra=None):
    """All triangles of the given meshes, split into tiles, vertices de-duplicated and quantised."""
    P, N, C, K, Wd = [], [], [], [], []
    for m in meshes:
        pos, nrm, idx = np.asarray(m.pos, float), np.asarray(m.nrm, float), np.asarray(m.idx, int).reshape(-1)
        if m.pivot is not None:
            pos = pos + np.asarray(m.pivot, float)
        P.append(pos[idx]); N.append(nrm[idx])
        n = len(idx)
        C.append(np.tile(np.asarray(colour_of(m), np.uint8), (n, 1)))
        K.append(np.full(n, kind_of(m), np.uint8)); Wd.append(np.zeros((n, 4), np.uint8))
    if extra:
        P.append(np.array(extra.p, float)); N.append(np.array(extra.n, float)); C.append(np.array(extra.c, np.uint8)); K.append(np.array(extra.k, np.uint8)); Wd.append(np.array(extra.w, np.uint8))
    Wd = np.concatenate(Wd)
    P, N, C, K = np.concatenate(P), np.concatenate(N), np.concatenate(C), np.concatenate(K)
    mid = P.reshape(-1, 3, 3).mean(1)
    cx, cz = np.floor(mid[:, 0] / CELL).astype(int), np.floor(mid[:, 2] / CELL).astype(int)
    out, blob = [], []
    for key in sorted(set(zip(cx.tolist(), cz.tolist()))):
        sel = np.repeat((cx == key[0]) & (cz == key[1]), 3)
        p = P[sel]
        o = [(key[0] + 0.5) * CELL, 0.0, (key[1] + 0.5) * CELL]
        far = np.abs(p - o).max()
        q = max(Q, far / 32000)
        qp = np.round((p - o) / [q, Q, q]).astype("<i2")     # heights always keep 4 mm: road layers are 1 cm apart
        rec = np.concatenate([qp.view("u1").reshape(len(p), 6), np.round(N[sel] * 127).astype("i1").view("u1"), C[sel], K[sel][:, None], Wd[sel]], 1)
        uniq, inv = np.unique(rec, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        # keep triangles in order of first use: better for the GPU's vertex cache
        _, first = np.unique(inv, return_index=True)
        order = np.argsort(first); rank = np.empty_like(order); rank[order] = np.arange(len(order))
        uniq, inv = uniq[order], rank[inv]
        wide = len(uniq) > 65535
        ib = inv.astype("<u4" if wide else "<u2").tobytes()
        ib += b"\0" * (-len(ib) % 4)
        parts = [uniq[:, 0:6].tobytes(), uniq[:, 6:9].tobytes(), uniq[:, 9:12].tobytes(), uniq[:, 12:13].tobytes()] + ([uniq[:, 13:17].tobytes()] if extra else [])
        parts = [x + b"\0" * (-len(x) % 4) for x in parts]
        out.append({"o": o, "q": q, "v": len(uniq), "i": len(inv), "w": int(wide), "b": int(bool(extra))})
        blob += parts + [ib]
    return out, b"".join(blob)


def bake_mask(G):
    x0, y0, x1, y1 = G["area"].bounds
    W, H = 2048, 1024
    sx, sy = W / (x1 - x0), H / (y1 - y0)

    def px(c):
        return [((x - x0) * sx, (y1 - y) * sy) for x, y in c]

    def paint(polys, blur):
        im = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(im)
        for p in polys:
            for part in (p.geoms if hasattr(p, "geoms") else [p]):
                if not part.is_empty:
                    d.polygon(px(part.exterior.coords), fill=255)
                    for h in part.interiors:
                        d.polygon(px(h.coords), fill=0)
        return np.asarray(im.filter(ImageFilter.GaussianBlur(blur)), float) / 255 if blur else np.asarray(im, float) / 255

    walls = [b["poly"] for b in G["buildings"]]
    near, wide = paint(walls, 1.3), paint(walls, 5)
    trees = paint([Point(x, y).buffer(1.4) for x, y, _ in G["trees"]], 1.6)
    ao = 1 - np.clip(near * 0.75 + wide * 0.45 + trees * 0.55, 0, 0.82)
    road = paint([G["road_union"]], 1.2)
    rng = np.random.default_rng(7)

    def noise(cells):
        im = Image.fromarray((rng.random((cells // 2, cells)) * 255).astype("u1")).resize((W, H), Image.BICUBIC)
        return np.asarray(im, float) / 255
    n = noise(90) * 0.6 + noise(210) * 0.4
    edge = np.clip(1 - np.abs(road - 0.8) / 0.5, 0, 1)          # water sits near the road edge
    main = paint([r["line"].buffer(r["w"] / 2) for r in G["roads"] if r["hw"] not in G["LANES"]], 0.8)
    wet = np.clip((n - 0.56) * 6, 0, 1) * np.clip(main * 1.4 - 0.2, 0, 1) * (0.45 + 0.55 * edge)
    # a few guaranteed puddles around the chowk ring, where the player starts
    yy, xx = np.mgrid[0:H, 0:W]
    ex, ey = x0 + xx / sx, y1 - yy / sy
    for ang, r, a, b in ((8, 27, 5.5, 2.6), (75, 26, 6, 2.4), (150, 28, 5, 3), (215, 25, 6, 2.2), (300, 27, 6.5, 2.8)):
        t = math.radians(ang)
        dx, dy = ex - r * math.cos(t), ey - r * math.sin(t)
        u, v = -dx * math.sin(t) + dy * math.cos(t), dx * math.cos(t) + dy * math.sin(t)
        wet = np.maximum(wet, np.clip((1.25 - np.hypot(u / a, v / b)) * 1.6, 0, 1))
    wet *= paint([G["road_union"]], 0.8)
    rgb = np.stack([ao, road, wet], -1)
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype("u1"))


def pack(G):
    ms, MAT, stats = G["ms"], G["MATERIALS"], G["stats"]
    used = [m for m in ms.used() if not m.name.startswith(SKIP)]

    def colour(m):
        s = MAT[m.material]
        h = (s["color"] if isinstance(s, dict) else s).lstrip("#")
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    shells, faces = build_shells(G)
    shops = hang_signs(G, shells, faces)
    terrain, tb = soup([m for m in used if m.name in TERRAIN], lambda m: TERRAIN[m.name], colour)
    solid, sb = soup([m for m in used if m.name not in TERRAIN],
                     lambda m: 6 if m.name.startswith(("Shop_Sign", "Hoarding_")) and m.name != "Hoarding_Frame"
                     else KIND.get(m.name, 0 if m.name.startswith(("Bld_", "Wall_C", "Pedestal", "Dome")) else 1), colour, shells)
    h01 = G["h01"]
    trees = []
    for x, y, key in G["trees"]:                    # same sizes as the greybox trees
        if h01(key + "t") < 0.15:
            trees.append([round(x, 1), round(y, 1), 1, round(7 + h01(key + "h") * 4, 1), 1.2])
        else:
            trees.append([round(x, 1), round(y, 1), 0, round(2.2 + h01(key + "h") * 1.4, 2), round(2 + h01(key + "r") * 1.8, 2)])
    shrubs = []
    for m in ms.used():
        if m.name == "Shrub":
            p = np.asarray(m.pos, float)
            for a in range(0, len(p), 60):
                c = p[a:a + 60].mean(0)
                shrubs.append([round(float(c[0]), 2), round(float(-c[2]), 2)])
    flags = [{"name": m.name, "p": [round(float(v), 2) for v in m.pivot]} for m in ms.used() if m.name.startswith("Flag_")]
    signs = [{"img": k, "pos": np.round(np.asarray(m.pos, float), 3).tolist(), "uv": np.asarray(m.uv, float).tolist(), "idx": [int(i) for i in np.asarray(m.idx).reshape(-1)]}
             for k, m in (("nagar", next(m for m in ms.used() if m.name == "Sign_Nagar")), ("jalna", next(m for m in ms.used() if m.name == "Sign_Jalna")))]
    tex = {}
    for name, folder, size in (("asphalt", "worn_asphalt", 512), ("ground", "dry_ground_01", 512)):
        tex[name] = jpg(Image.open(TEX / folder / "diff.jpg").convert("RGB").resize((size, size), Image.LANCZOS))
        tex[name + "N"] = jpg(Image.open(TEX / folder / "nor.jpg").convert("RGB").resize((size, size), Image.LANCZOS), 86)
    tex["grass"] = jpg(Image.open(TEX / "withered_grass/diff.jpg").convert("RGB").resize((512, 512), Image.LANCZOS))
    tex["plasterN"] = jpg(Image.open(TEX / "white_plaster_rough_01/nor.jpg").convert("RGB").resize((256, 256), Image.LANCZOS), 86)
    for k, f in (("nagar", "sign_nagar_road.png"), ("jalna", "sign_jalna_road.png")):
        tex[k] = jpg(Image.open(ROOT / "build/greybox/textures" / f).convert("RGB").resize((512, 256), Image.LANCZOS), 85)
    tex["mask"] = jpg(bake_mask(G), 88)
    foot = [[round(b["height"], 1), [round(v, 2) for xy in G["ensure_ccw"](list(b["poly"].exterior.coords)[:-1]) for v in xy]]
            for b in G["buildings"]]
    data = {"terrain": terrain, "solid": solid, "geo": b64(gzip.compress(tb + sb, 9)), "trees": trees, "shrubs": shrubs, "flags": flags,
            "signs": signs, "shops": shops, "tex": tex, "footprints": foot, "roads": G["road_lines_out"],
            "parks": [[round(v, 1) for xy in q.exterior.coords for v in xy] for p in G["parks"] for q in G["polys_of"](p["poly"].intersection(G["area"]))],
            "bounds": list(G["area"].bounds), "area": [[round(x, 1), round(y, 1)] for x, y in list(G["area"].exterior.coords)[:-1]],
            "island": {"x": round(G["icx"], 2), "y": round(G["icy"], 2), "r": round(G["island_r"], 2)},
            "landmarks": [{"id": l["id"], "confidence": l["confidence"], "x": l["local_m"]["x_east"], "y": l["local_m"]["z_north"]}
                          for l in G["lmdata"]["landmarks"]]}
    out = Path(__file__).resolve().parents[1] / "city_data.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text("// Generated by tools/build_greybox.py --game - do not edit.\nwindow.CITY = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    tri = sum(c["i"] for c in terrain + solid) // 3
    print(f"buildings {len(foot)} ({stats.get('buildings_extra', 0)} added), shop signs {len(shops)}, floors {np.bincount([b['levels'] for b in G['buildings']]).tolist()}, triangles {tri}, tiles {len(terrain)}+{len(solid)}, trees {len(trees)}")
    print({k: f"{len(v) / 1024:.0f} KB" for k, v in tex.items()}, f"geometry {len(data['geo']) / 1e6:.2f} MB, file {out.stat().st_size / 1e6:.2f} MB")
