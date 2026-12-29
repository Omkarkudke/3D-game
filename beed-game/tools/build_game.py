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
import sys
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


sys.path.insert(0, str(Path(__file__).parent))
import street  # noqa: E402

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


def split_highways(roads):
    """Barshi Road is one line on the map but has a divider: make it two carriageways."""
    for r in list(roads):
        if r["hw"] == "trunk" and not r["oneway"] and r["w"] >= 14 and r["line"].length > 120:
            a, b = r["line"].parallel_offset(4.6, "left"), r["line"].parallel_offset(4.6, "right")
            r.update(line=a, w=8.6)
            roads.append({**r, "id": f"{r['id']}b", "line": b})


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
            self.w.append((255 * e,) + tuple(w[1:]) if kind in (7, 9, 10) else (0, 0, 0, 0))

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


    def spin(self, x, y, z, prof, n, col, kind=0):
        """a turned shape: (radius, height) from bottom to top"""
        for (r0, h0), (r1, h1) in zip(prof, prof[1:]):
            for i in range(n):
                a, b = i / n * 2 * math.pi, (i + 1) / n * 2 * math.pi
                m, s = (a + b) / 2, (r0 - r1) / max(1e-6, math.hypot(h1 - h0, r0 - r1))
                self.quad((x + r0 * math.cos(a), y + r0 * math.sin(a), z + h0), (x + r0 * math.cos(b), y + r0 * math.sin(b), z + h0), (x + r1 * math.cos(b), y + r1 * math.sin(b), z + h1), (x + r1 * math.cos(a), y + r1 * math.sin(a), z + h1),
                          (math.cos(m) * math.sqrt(1 - s * s), math.sin(m) * math.sqrt(1 - s * s), s), col, kind)

    def post(self, x, y, z0, z1, w, col, kind=3, ex=1.0, ey=0.0):
        S = w / 2
        for nx, ny in ((ex, ey), (-ex, -ey), (ey, -ex), (-ey, ex)):
            tx, ty = -ny, nx
            self.quad((x + nx * S - tx * S, y + ny * S - ty * S, z0), (x + nx * S + tx * S, y + ny * S + ty * S, z0), (x + nx * S + tx * S, y + ny * S + ty * S, z1), (x + nx * S - tx * S, y + ny * S - ty * S, z1), (nx, ny, 0), col, kind)


def rgb(h):
    h = str(h).lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return [200, 195, 185]


def furnish(G, S):
    """Everything on the street that is not a building. Returns boards with text, wires, thin obstacles and shrubs."""
    st, boards, wires, fences, shrubs = G["street"], [], [], [], []
    major, area = G["road_major_union"], G["area"]
    steel, grey = [120, 124, 130], [150, 146, 138]

    def fence(pts, half, h):
        q = LineString(pts).buffer(half, cap_style=2, join_style=2)
        for g in (q.geoms if hasattr(q, "geoms") else [q]):
            fences.append([h, [round(v, 2) for xy in G["ensure_ccw"](list(g.exterior.coords)[:-1]) for v in xy]])
    # dividers: striped concrete, a hedge, and street lights with blue flags
    cross = unary_union([r["line"].buffer(r["w"] / 2 + 5) for r in G["roads"] if r["hw"] not in ("trunk", "primary")])
    kerbed = unary_union([LineString(m["pts"]).buffer(max(m["widths"]) / 2 + 1.5) for m in G["medians"] if len(m["pts"]) > 1] + [st["lines"]["Jalna"].interpolate(780).buffer(30)])
    for road, off, col, first in (("Nagar", 5.6, "#e9e6dd", 95), ("Barshi", 0.0, "#c9c5ba", 75), ("Jalna", 4.4, "#e8b52a", 80)):
        base = st["lines"][road]
        s = first
        while s < base.length - 8:
            e = min(base.length - 6, s + 96)
            n = max(2, int((e - s) / 12))
            pts = []
            for i in range(n + 1):
                d = s + (e - s) * i / n
                a, b = base.interpolate(d), base.interpolate(min(base.length, d + 1))
                L = math.hypot(b.x - a.x, b.y - a.y) or 1
                pts.append((a.x + (b.y - a.y) / L * off, a.y - (b.x - a.x) / L * off))
            run = LineString(pts).difference(cross).difference(kerbed)
            for g in (run.geoms if hasattr(run, "geoms") else [run]):
                if g.is_empty or g.length < 5 or not area.contains(g):
                    continue
                q = list(g.coords)
                for a, b in zip(q, q[1:]):
                    L = math.dist(a, b)
                    if L < 0.3:
                        continue
                    ex, ey = (b[0] - a[0]) / L, (b[1] - a[1]) / L
                    nx, ny, w, h = ey, -ex, 0.24, 0.85
                    A0, B0, A1, B1 = (a[0] + nx * w, a[1] + ny * w), (b[0] + nx * w, b[1] + ny * w), (a[0] - nx * w, a[1] - ny * w), (b[0] - nx * w, b[1] - ny * w)
                    k, paint = (0, min(255, round(L * 4)), 0, 0), 0 if road == "Barshi" else 10     # Barshi Road has plain concrete
                    S.quad((*A0, 0), (*B0, 0), (*B0, h), (*A0, h), (nx, ny, 0), rgb(col), paint, k)
                    S.quad((*B1, 0), (*A1, 0), (*A1, h), (*B1, h), (-nx, -ny, 0), rgb(col), paint, k)
                    S.quad((*A0, h), (*B0, h), (*B1, h), (*A1, h), (0, 0, 1), rgb(col), 1)
                fence(q, 0.3, 0.9)
                if road != "Barshi":
                    for d in np.arange(2, g.length - 1, 3.4):
                        c = g.interpolate(d)
                        shrubs.append([round(c.x, 2), round(c.y, 2)])
                for d in np.arange(6, g.length - 3, 34):
                    c, c2 = g.interpolate(d), g.interpolate(d + 1)
                    ax, ay = -(c2.y - c.y), c2.x - c.x
                    S.post(c.x, c.y, 0.8, 8.6, 0.13, steel)
                    for q2 in (-1, 1):
                        S.box(c.x + ax * q2 * 0.8, c.y + ay * q2 * 0.8, 8.5, 1.6, 0.07, 0.07, ax, ay, steel, 3)
                        S.box(c.x + ax * q2 * 1.75, c.y + ay * q2 * 1.75, 8.45, 0.6, 0.18, 0.08, ax, ay, [255, 240, 214], 5)
                    if int(d) % 68 == 6 and road != "Barshi":
                        f = [(c.x + 0.08, c.y, 7.3), (c.x + 1.5, c.y + 0.4, 7.1), (c.x + 1.5, c.y + 0.4, 8.0), (c.x + 0.08, c.y, 8.2)]
                        S.quad(*f, (0, -1, 0), [36, 62, 170], 1)
                        S.quad(*f[::-1], (0, 1, 0), [36, 62, 170], 1)
            s = e + 13                                               # openings to cross the road
    rows = {}
    for p in st["poles"]:
        ex, ey = math.cos(p["yaw"]), math.sin(p["yaw"])
        S.post(p["x"], p["y"], 0, 8.8, 0.2, [96, 88, 80] if p["kind"] == "electric" else steel, 1, ex, ey)
        for z, w in ((8.35, 1.7), (7.6, 1.2)):
            S.box(p["x"], p["y"], z, w, 0.09, 0.09, ey, -ex, [70, 66, 62], 1)
        if p["kind"] == "transformer":
            S.post(p["x"] + ex * 2, p["y"] + ey * 2, 0, 7.6, 0.2, steel, 1, ex, ey)
            S.box(p["x"] + ex, p["y"] + ey, 3.0, 2.2, 0.9, 0.1, ex, ey, steel, 1)
            S.box(p["x"] + ex, p["y"] + ey, 3.1, 1.1, 0.8, 1.25, ex, ey, [116, 122, 118], 1)
        rows.setdefault(p["line"], []).append(p)
        fences.append([8, [round(v, 2) for q in ((-.15, -.15), (.15, -.15), (.15, .15), (-.15, .15)) for v in (p["x"] + q[0], p["y"] + q[1])]])
    for r in rows.values():
        r.sort(key=lambda p: p["s"])
        for a, b in zip(r, r[1:]):
            if 8 < math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < 75:
                for z, o in ((8.45, -0.75), (8.45, 0.0), (8.45, 0.75), (7.7, 0.5)):
                    wires.append([round(v, 2) for v in (a["x"] + math.sin(a["yaw"]) * o, a["y"] - math.cos(a["yaw"]) * o, z, b["x"] + math.sin(b["yaw"]) * o, b["y"] - math.cos(b["yaw"]) * o, z)])
    for k in st["boards"]:
        ex, ey = math.cos(k["yaw"]), math.sin(k["yaw"])
        for q in (-1, 1):
            S.post(k["x"] + ex * q * k["w"] * 0.4, k["y"] + ey * q * k["w"] * 0.4, 0, k["z"] + k["h"], 0.09, [92, 74, 62], 1, ex, ey)
        S.box(k["x"], k["y"], k["z"], k["w"], 0.08, k["h"], ex, ey, rgb(k["bg"]), 6)
        if k["text"]:
            h = min(k["h"], k["w"] * 0.42)
            boards.append([k["text"], "board", k["x"] + ey * 0.1, k["y"] - ex * 0.1, ex, ey, k["w"], k["z"] + (k["h"] - h) / 2, h, k["bg"], k["fg"]])
    for k in st["stalls"]:
        ex, ey = math.cos(k["yaw"]), math.sin(k["yaw"])
        nx, ny = ey, -ex
        x, y = k["x"] - nx * 0.8, k["y"] - ny * 0.8
        S.box(x, y, 0, 2.0, 1.3, 1.0, ex, ey, rgb(k["body"]), 1)
        for a in (-1, 1):
            for o in (0.05, 1.4):
                S.post(x + ex * a + nx * o, y + ey * a + ny * o, 0, 2.2, 0.06, steel, 3)
        S.box(x - nx * 0.3, y - ny * 0.3, 2.2, 2.7, 2.1, 0.1, ex, ey, rgb(k["roof"]), 1)
        if k["text"]:
            boards.append([k["text"], "board", x + nx * 1.85, y + ny * 1.85, ex, ey, 2.4, 1.92, 0.4, "#f4f0e2", "#a01822"])
        fences.append([2.2, [round(v, 2) for a, o in ((-1, 0), (1, 0), (1, 1.3), (-1, 1.3)) for v in (x + ex * a + nx * o, y + ey * a + ny * o)]])
    for k in st["walls"]:
        pts, col = k["line"], rgb(k["color"])
        for a, b in zip(pts, pts[1:]):
            L = math.dist(a, b)
            ex, ey = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            for q in range(math.ceil(L / 40)):
                n = math.ceil(L / 40)
                m = (q + 0.5) / n
                x, y = a[0] + (b[0] - a[0]) * m, a[1] + (b[1] - a[1]) * m
                if k["kind"] == "railing":
                    S.box(x, y, 0, L / n, 0.2, 0.4, ex, ey, grey, 0)
                    p0, p1 = (x - ex * L / n / 2, y - ey * L / n / 2), (x + ex * L / n / 2, y + ey * L / n / 2)
                    S.quad((*p0, 0.4), (*p1, 0.4), (*p1, k["h"]), (*p0, k["h"]), (ey, -ex, 0), col, 8)
                    S.quad((*p1, 0.4), (*p0, 0.4), (*p0, k["h"]), (*p1, k["h"]), (-ey, ex, 0), col, 8)
                else:
                    for o, z, h, c in ((0.2, 0, k["h"], col), (0.28, k["h"], 0.1, [min(255, int(v * 1.1)) for v in col])):
                        S.box(x, y, z, L / n, o, h, ex, ey, c, 0 if k["kind"] != "tin" else 1)
                        S.box(x + ey * 0.02, y - ex * 0.02, z, L / n, 0.04, h, -ex, -ey, c, 0 if k["kind"] != "tin" else 1)
        fence(pts, 0.2, k["h"])
    for k in st["gates"]:
        ex, ey, w, arch = math.cos(k["yaw"]), math.sin(k["yaw"]), k["w"], k["kind"] == "arch"
        h, t, col = (5.2 if arch else 2.3), (0.7 if arch else 0.4), rgb(k["color"])
        for q in (-1, 1):
            x, y = k["x"] + ex * q * (w / 2 + t / 2), k["y"] + ey * q * (w / 2 + t / 2)
            S.post(x, y, 0, h, t, col if arch else grey, 0, ex, ey)
            S.box(x, y - 0, h, t + 0.2, t / 2 + 0.1, 0.15, ex, ey, grey, 0)
            fences.append([h, [round(v, 2) for a, o in ((-t / 2, -t / 2), (t / 2, -t / 2), (t / 2, t / 2), (-t / 2, t / 2)) for v in (x + ex * a - ey * o, y + ey * a + ex * o)]])
        if arch:
            S.box(k["x"] - ey * 0.3, k["y"] + ex * 0.3, h - 0.1, w + 2 * t, 0.6, 1.15, ex, ey, col, 0)
            S.box(k["x"] + ey * 0.3, k["y"] - ex * 0.3, h - 0.1, w + 2 * t, 0.02, 1.15, -ex, -ey, col, 0)
            if k["text"]:
                boards.append([k["text"], "board", k["x"] + ey * 0.34, k["y"] - ex * 0.34, ex, ey, min(w, 9), h + 0.05, 0.85, "#f2efe4", "#1d3f86"])
        else:                                                        # leaves stand open
            for q in (-1, 1):
                x, y = k["x"] + ex * q * w / 2, k["y"] + ey * q * w / 2
                a = (x - ey * w * 0.45, y + ex * w * 0.45)
                S.quad((x, y, 0.1), (*a, 0.1), (*a, 2.0), (x, y, 2.0), (ex, ey, 0), col, 8)
                S.quad((*a, 0.1), (x, y, 0.1), (x, y, 2.0), (*a, 2.0), (-ex, -ey, 0), col, 8)
    for k in st["canopies"]:
        ex, ey, w, d = math.cos(k["yaw"]), math.sin(k["yaw"]), k["w"], k["d"]
        nx, ny, col = ey, -ex, rgb(k["color"])
        bx, by = k["x"] - nx * d / 2, k["y"] - ny * d / 2
        S.box(bx, by, 5.0, w, d, 0.75, ex, ey, col, 1)
        S.box(bx - nx * 0.02, by - ny * 0.02, 5.0, w, 0.03, 0.75, -ex, -ey, col, 1)
        S.box(bx - nx * -0.1, by - ny * -0.1, 4.97, w - 0.3, d - 0.3, 0.04, ex, ey, [238, 236, 230], 1)
        for q in (-1, 1):
            x, y = k["x"] + ex * q * w * 0.32, k["y"] + ey * q * w * 0.32
            S.post(x, y, 0, 5.0, 0.4, [232, 230, 224], 1, ex, ey)
            S.box(x + ex * 0.9, y + ey * 0.9, 0.15, 0.6, 0.5, 1.6, ex, ey, col, 1)
            fences.append([5, [round(v, 2) for a, o in ((-.4, -.4), (1.3, -.4), (1.3, .5), (-.4, .5)) for v in (x + ex * a + nx * o, y + ey * a + ny * o)]])
        if k["text"]:
            boards.append([k["text"], "board", bx + nx * (d + 0.05), by + ny * (d + 0.05), ex, ey, min(w * 0.6, 6), 5.05, 0.65, k["color"], "#ffffff"])
    return boards, wires, fences, shrubs


def karanja_tower(S, x, y, yaw):
    """The clock tower at Karanja, modelled by eye: square white shaft, louvred window, leaf panel, round clock, flat cornice and lattice parapet."""
    ex, ey = math.cos(yaw), math.sin(yaw)
    W, white, pale, dark, green = 4.6, [236, 234, 226], [206, 206, 200], [40, 42, 46], [150, 168, 152]
    S.post(x, y, 0, 13, W, white, 0, ex, ey)
    for z, w, h, c in ((0, W + 0.35, 0.5, pale), (3.7, W + 0.3, 0.12, pale), (4.15, W + 0.5, 0.16, pale), (4.6, W + 0.3, 0.12, pale), (8.5, W + 0.24, 0.1, pale), (13, W + 0.9, 0.26, pale)):
        S.post(x, y, z, z + h, w, c, 0, ex, ey)
        for e in (z + h,):
            q = [(x + ex * a * w / 2 - ey * b * w / 2, y + ey * a * w / 2 + ex * b * w / 2, e) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            S.quad(*q, (0, 0, 1), c, 0)
            S.quad(*[(p[0], p[1], z) for p in q[::-1]], (0, 0, -1), c, 0)
    for k in range(4):
        dx, dy = (ex, ey) if k == 0 else (-ey, ex) if k == 1 else (-ex, -ey) if k == 2 else (ey, -ex)
        nx, ny = dy, -dx
        cx, cy = x + nx * W / 2, y + ny * W / 2
        for q in (-1, 1):
            S.box(cx + dx * q * 2.05, cy + dy * q * 2.05, 0.4, 0.5, 0.12, 12.6, dx, dy, white, 0)
        S.box(cx, cy, 4.9, 1.35, 0.1, 2.3, dx, dy, pale, 0)
        for i in range(7):
            S.box(cx, cy, 5.1 + i * 0.26, 1.0, 0.16, 0.16, dx, dy, dark, 1)
        S.box(cx, cy, 8.85, 3.1, 0.07, 2.0, dx, dy, green, 0)
        for r, c, o in ((0.86, dark, 0.10), (0.78, [250, 249, 244], 0.12)):
            for i in range(20):
                a, b = i / 20 * 6.2832, (i + 1) / 20 * 6.2832
                P = lambda t, r=r, o=o: (cx + nx * o + dx * r * math.cos(t), cy + ny * o + dy * r * math.cos(t), 11.85 + r * math.sin(t))
                m = (cx + nx * o, cy + ny * o, 11.85)
                S.quad(m, P(a), P(b), m, (nx, ny, 0), c, 1)
        for i in range(12):
            t = i * math.pi / 6
            S.box(cx + dx * 0.66 * math.cos(t), cy + dy * 0.66 * math.cos(t), 11.82 + 0.66 * math.sin(t), 0.06, 0.14, 0.07, dx, dy, dark, 1)
        S.box(cx + dx * 0.16, cy + dy * 0.16, 11.82, 0.42, 0.15, 0.06, dx, dy, dark, 1)
        S.box(cx, cy, 11.82, 0.06, 0.15, 0.62, dx, dy, dark, 1)
        e = (W + 0.5) / 2
        a, b = (x + nx * e - dx * e, y + ny * e - dy * e), (x + nx * e + dx * e, y + ny * e + dy * e)
        for q in ((a, b, (nx, ny, 0)), (b, a, (-nx, -ny, 0))):
            S.quad((*q[0], 13.26), (*q[1], 13.26), (*q[1], 14.15), (*q[0], 14.15), q[2], [226, 220, 200], 8)
        S.box(x + nx * e, y + ny * e, 13.26, 1.5, 0.12, 1.25, dx, dy, pale, 0)
    S.post(x, y, 13.2, 14.6, 1.6, [226, 220, 200], 0, ex, ey)


def build_shells(G):
    S, h01, ccw, tri = Soup(), G["h01"], G["ensure_ccw"], G["triangulate_polygon"]
    FL, PAR, major = G["FLOOR_H"], G["PARAPET"], G["road_major_union"]
    lanes = prep(unary_union([r["line"].buffer(r["w"] / 2 + 1.5) for r in G["roads"]]))
    solid = prep(unary_union([b["poly"].buffer(-0.2) for b in G["buildings"]]))
    concrete, faces = rgb("#bdb7ab"), []
    for b in G["buildings"]:
        bid, H, lv = b["id"], b["height"], b["levels"]
        K = b.get("look")                                               # what the street photos show, if this one was seen
        face = K["face"] if K else None
        pts = ccw([tuple(c) for c in list(b["poly"].exterior.coords)[:-1]])
        base = np.array(rgb(WALLS[int(h01(f"c{bid}") * len(WALLS))]), float) * (0.90 + 0.16 * h01(f"v{bid}"))
        col = [int(min(255, v)) for v in base]
        if K and K["wall"]:
            col = rgb(K["wall"])
        trim = rgb(K["trim"]) if K and K["trim"] else [int(v * 0.86) for v in col]
        style, seed = int(h01(f"y{bid}") * 8), int(h01(f"z{bid}") * 8)
        if face in ("bands", "unfinished"):
            style, seed = 6 + style % 2, 4
        elif face == "old":
            style, seed = style % 3, 5 + seed % 2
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
                front = bool(K) and nx * -K["out"][0] + ny * -K["out"][1] > 0.7
                if K:
                    shop = L > 1.6 and not blind and front and K["shops"]
                    lane = lane or front and L > 1.6 and not blind
                bays = 0 if blind or L < 2 and not shop or face == "shed" and not shop else max(1, min(31, int(L / (2.9 + 0.16 * style))))
                if K and "mosque arches" in K["extras"]:
                    bays = 0
                w = (0, min(255, round(L * 4)), min(15, lv) + 16 * shop + 32 * style, bays + 32 * seed)
                if face == "glass" and front and lv > 1:
                    g0 = 3.2 if shop else 0.0
                    if shop:
                        S.quad((x0, y0, -0.3), (x1, y1, -0.3), (x1, y1, g0), (x0, y0, g0), (nx, ny, 0), col, 7, w)
                    S.quad((x0, y0, g0 or -0.3), (x1, y1, g0 or -0.3), (x1, y1, H), (x0, y0, H), (nx, ny, 0), col, 9, w)
                    S.box(mx, my, H - 0.55, L, 0.12, 0.55, ex, ey, trim, 1)
                else:
                    S.quad((x0, y0, -0.3), (x1, y1, -0.3), (x1, y1, H), (x0, y0, H), (nx, ny, 0), col, 7, w)
                if front and K["trim"] and face != "shed" and face != "glass" and L > 2:
                    for f in range(1, lv + 1) if face == "bands" else (lv,):
                        S.box(mx, my, f * FL - (0.18 if f < lv else 0.1), L, 0.10, 0.42, ex, ey, trim, 1)
                if front and "mosque arches" in K["extras"] and L > 6:
                    H2, na = H - 1.6, max(2, round(L / 5.5))
                    for q in range(na):
                        c, r = (q + 0.5) * L / na, min(1.9, L / na * 0.36)
                        pr = [(-r, 3.4), (-r, H2 - 2.6), (-r * 0.82, H2 - 2.0), (-r * 0.9, H2 - 1.7), (-r * 0.5, H2 - 1.0), (-r * 0.45, H2 - 0.75), (0, H2)]
                        for (a0, b0), (a1, b1) in zip(pr + [(-a, b) for a, b in pr[::-1]], (pr + [(-a, b) for a, b in pr[::-1]])[1:]):
                            ll = math.hypot(a1 - a0, b1 - b0)
                            if ll < 0.05:
                                continue
                            ta, tb = -(b1 - b0) / ll * 0.09, (a1 - a0) / ll * 0.09
                            P = lambda a, b: (x0 + ex * (c + a) + nx * 0.03, y0 + ey * (c + a) + ny * 0.03, b)
                            S.quad(P(a0 - ta, b0 - tb), P(a1 - ta, b1 - tb), P(a1 + ta, b1 + tb), P(a0 + ta, b0 + tb), (nx, ny, 0), [38, 92, 60], 1)
                if front and K["awning"] and L > 2:
                    a, dz = rgb(K["awning"]), 2.75
                    o0, o1 = (x0 + nx * 1.7, y0 + ny * 1.7), (x1 + nx * 1.7, y1 + ny * 1.7)
                    S.quad((*o0, dz - 0.35), (*o1, dz - 0.35), (x1, y1, dz), (x0, y0, dz), (nx * 0.3, ny * 0.3, 0.95), a, 1)
                    S.quad((x0, y0, dz - 0.02), (x1, y1, dz - 0.02), (*o1, dz - 0.37), (*o0, dz - 0.37), (0, 0, -1), [int(v * 0.6) for v in a], 1)
                if lane:
                    faces.append({"b": bid, "x": x0, "y": y0, "ex": ex, "ey": ey, "L": L, "shop": shop, "lv": lv, "used": [], "score": L + 12 * shop, "seen": bool(K), "front": front, "H": H, "awning": bool(K and K["awning"]), "balcony": face == "balconies"})
                    bw = L / max(1, bays)
                    if shop and face != "shed" and not (K and K["awning"]):         # slab over the shops
                        S.box(mx, my, 3.02 + 0.62, L - 0.1, 0.9, 0.10, ex, ey, concrete, 1)
                    for f in range(1, lv):                                          # balconies on street fronts
                        for q in range(bays):
                            if bw > 2.2 and h01(f"b{bid}{i}{k}{f if style % 2 else 0}{q}") < (((0.9 if face == "balconies" else 0.0) if front else 0.0) if K else 0.42 if shop else 0.16):
                                cx, cy = x0 + ex * (q + 0.5) * bw, y0 + ey * (q + 0.5) * bw
                                S.box(cx, cy, f * FL - 0.12, bw * 0.86, 1.0, 0.12, ex, ey, concrete, 1)
                                o = 0.94
                                p0, p1 = (cx - ex * bw * 0.43 + nx * o, cy - ey * bw * 0.43 + ny * o), (cx + ex * bw * 0.43 + nx * o, cy + ey * bw * 0.43 + ny * o)
                                S.quad((*p0, f * FL), (*p1, f * FL), (*p1, f * FL + 0.95), (*p0, f * FL + 0.95), (nx, ny, 0), trim, 8)
        flat, t = tri(Polygon(pts))
        for a_, b_, c_ in t:
            for j in (a_, b_, c_):
                S.p.append((flat[j][0], H - 0.02, -flat[j][1])); S.n.append((0, 1, 0)); S.c.append(concrete); S.k.append(1); S.w.append((0, 0, 0, 0))
        if b["poly"].area > 35 and face != "shed" and (h01(f"t{bid}") < 0.5 or K and "water tank" in K["extras"]):                            # water tank; stair room
            inner = largest(b["poly"].buffer(-1.4))
            if not inner.is_empty:
                rp = inner.representative_point()
                S.box(rp.x, rp.y, H - 0.02, 1.3, 1.3, 1.5, 1, 0, rgb("#1f2124" if seed % 3 else "#e8e6df"), 1)
        if K and b["poly"].area > 14:
            c0 = b["poly"].representative_point()
            if "solar panels" in K["extras"]:
                e = (-K["out"][1], K["out"][0])
                for q in (-1, 1):
                    S.quad((c0.x - e[0] * 2.6, c0.y - e[1] * 2.6 + q * 1.5 - 1, H + 1.0), (c0.x + e[0] * 2.6, c0.y + e[1] * 2.6 + q * 1.5 - 1, H + 1.0), (c0.x + e[0] * 2.6, c0.y + e[1] * 2.6 + q * 1.5 + 0.4, H + 1.9), (c0.x - e[0] * 2.6, c0.y - e[1] * 2.6 + q * 1.5 + 0.4, H + 1.9), (0, -0.5, 0.85), rgb("#16233f"), 2)
            if "dome" in K["extras"]:
                S.spin(c0.x, c0.y, H - 0.05, [(2.3, 0), (2.2, 0.9), (1.6, 1.9), (0.7, 2.5), (0.08, 2.9), (0.0, 3.6)], 12, trim if "gold" in str(K) else [236, 232, 222])
            if "spire" in K["extras"]:
                S.spin(c0.x, c0.y, H - 0.05, [(2.4, 0), (2.2, 2), (1.7, 5), (1.0, 8), (0.5, 9.4), (0.7, 9.8), (0.1, 10.6), (0.0, 11.6)], 12, col)
        if lv >= 2 and b["poly"].area > 80 and h01(f"m{bid}") < 0.45 and face != "unfinished":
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
    by = {}
    for f in faces:
        by.setdefault(f["b"], []).append(f)
    for g in sorted(G["street"]["signs"], key=lambda g: (-len(g["text"]) > -1, g["mid"])):     # signs read in the street photos
        best = None
        for f in by.get(g["b"], []):
            if not f["front"] or f["L"] < 1.3:
                continue
            t = (g["x"] - f["x"]) * f["ex"] + (g["y"] - f["y"]) * f["ey"]
            d = max(0, -t, t - f["L"])
            if best is None or d < best[0]:
                best = (d, f, t)
        if not best or best[0] > 12:
            continue
        _, f, t = best
        fl = g["floor"]
        roof = fl == "roof"
        lv = 0 if roof or not isinstance(fl, (int, float)) else int(min(fl, f["lv"] - 1))
        w = min(f["L"] - 0.1, max(1.2, min(g["w"], 11)))
        h = max(0.5, min(1.25, w * (0.2 if len(g["text"]) > 12 else 0.27)))
        z = f["H"] + 0.35 if roof else (min(2.72, f["H"] - h) if lv == 0 else lv * 3.2 + 0.75)
        if roof:
            h *= 1.3
        t = min(max(t, w / 2 + 0.05), f["L"] - w / 2 - 0.05)
        push = 0.0
        if f.get("awning") and lv == 0 and not roof:                  # above the awning, not inside it
            z = min(2.86, f["H"] + 0.05)
        elif f.get("balcony") and not roof:
            z, push = (min(z, 3.1 - h), 0) if lv == 0 else (lv * 3.2 + 0.08, 0.92)
        spot = None
        for k in (0, 1, -1, 2, -2, 3, -3, 5, -5):
            c = t + k * 0.8
            if c - w / 2 < 0 or c + w / 2 > f["L"]:
                continue
            if not any(abs(c - u) < (w + v) / 2 + 0.05 and abs(z - y0) < 0.9 for u, v, y0 in f.setdefault("seen_signs", [])):
                spot = c
                break
        if spot is None:
            continue
        f["seen_signs"].append((spot, w, z))
        if lv == 0 and not roof:
            f["used"].append((spot, w))
        nx, ny = f["ey"], -f["ex"]
        x, y = f["x"] + f["ex"] * spot + nx * push, f["y"] + f["ey"] * spot + ny * push
        S.box(x, y, z - 0.02, w + 0.06, 0.16, h + 0.04, f["ex"], f["ey"], rgb(g["bg"]), 6)
        if roof:
            S.box(x, y, f["H"], w * 0.8, 0.06, 0.4, f["ex"], f["ey"], [90, 90, 92], 1)
        if g["text"]:
            out.append([g["text"], "seen", round(x + nx * 0.19, 2), round(y + ny * 0.19, 2), round(f["ex"], 3), round(f["ey"], 3), round(w, 2), round(z, 2), round(h, 2), g["bg"], g["fg"]])
            seen.add(g["text"].lower())
    known, limit = G["street"]["corridor"], len(out) + limit
    for p in sorted(DATA["places"], key=lambda p: -p["c"]):
        name = re.sub(r"\s+", " ", p["n"]).strip()
        top = (p["k"] or ["?"])[0]
        spot = (p["x"], p["y"])
        if known.contains(Point(p["x"], p["y"])) or p["c"] < 0.4 or top not in GOOD or name.lower() in seen or len(name) > 44 or "gas_station" in p["k"] or stack.get(spot, 0) >= 4 or len(out) >= limit:
            continue
        best = None
        for f in faces:
            if f["seen"]:
                continue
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
        out.append([name, top, round(f["x"] + f["ex"] * c + nx * 0.2, 2), round(f["y"] + f["ey"] * c + ny * 0.2, 2), round(f["ex"], 3), round(f["ey"], 3), round(w, 2), z, 0.76, "", ""])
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
    W, H = 2048, 2048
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
    boards, wires, fences, hedge = furnish(G, shells)
    shops += [[k if not isinstance(k, float) else round(k, 3) for k in b] for b in boards]
    kx, ky, ka = G["tower"]
    karanja_tower(shells, kx, ky, ka)
    fences.append([14, [round(v, 2) for a, b in ((-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)) for v in (kx + math.cos(ka) * a - math.sin(ka) * b, ky + math.sin(ka) * a + math.cos(ka) * b)]])
    terrain, tb = soup([m for m in used if m.name in TERRAIN], lambda m: TERRAIN[m.name], colour)
    solid, sb = soup([m for m in used if m.name not in TERRAIN],
                     lambda m: 6 if m.name.startswith(("Shop_Sign", "Hoarding_")) and m.name != "Hoarding_Frame"
                     else KIND.get(m.name, 0 if m.name.startswith(("Bld_", "Wall_C", "Pedestal", "Dome")) else 1), colour, shells)
    h01 = G["h01"]
    trees = []
    seen_trees = {}
    for t in G["street"]["trees"]:
        seen_trees[(t["x"], t["y"])] = t
    for x, y, key in G["trees"]:                    # same sizes as the greybox trees
        if (x, y) in seen_trees:
            t = seen_trees[(x, y)]
            if t["kind"] == "broad":
                r = min(3.7, max(1.4, t["h"] * 0.33))
                trees.append([round(x, 1), round(y, 1), 0, round(max(1.6, t["h"] - 1.45 * r), 2), round(r, 2)])
            else:
                trees.append([round(x, 1), round(y, 1), 1 if t["kind"] == "conifer" else 2, round(t["h"], 1), 1.2 if t["kind"] == "conifer" else 2.4])
        elif h01(key + "t") < 0.15:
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
    shrubs += hedge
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
            "signs": signs, "shops": shops, "wires": wires, "fences": fences, "tex": tex, "footprints": foot, "roads": G["road_lines_out"],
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
