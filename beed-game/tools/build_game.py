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
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "3D game"                      # map data and the greybox build live there
SCENE = REPO / "blender/data/scene.json"
TEX = REPO / "blender/data/assets/textures"
CELL = 120.0
Q = 0.004                        # 4 mm position steps

TERRAIN = {"Road_Major": 1, "Road_Minor": 1, "Road_Lane": 1, "Road_Marking": 2, "Park": 3, "Lawn": 3, "Median_Fill": 3}
SKIP = ("Bronze", "Tree_", "Cypress", "Shrub", "Flag_", "Ground", "Sign_Nagar", "Sign_Jalna")
KIND = {"Window": 2, "Shutter": 4, "Lamp": 5, "Signal_Red": 5, "Fence_Gold": 3, "Bronze": 3, "Pole_Steel": 3, "Gantry_Steel": 3,
        "Lattice_Steel": 3, "Hoarding_Frame": 3, "Wall_Grille": 3, "Water_Tank": 1, "Door": 1, "Signal_Black": 3, "Dispenser": 3}


def add_extra_buildings(buildings, area, roads, parks, center, palette, h01, floor_h, parapet):
    if not SCENE.exists():
        return 0
    have = [b["poly"] for b in buildings]
    tree = STRtree(have)
    green = unary_union([p["poly"] for p in parks])
    added = 0
    for b in json.loads(SCENE.read_text(encoding="utf-8"))["buildings"]:
        if b["src"] == "OpenStreetMap":
            continue
        poly = Polygon(b["outer"]).buffer(0)
        if poly.geom_type != "Polygon" or poly.area < 14 or not area.contains(poly):
            continue
        poly = poly.simplify(0.25)
        if poly.distance(center) < 62 or poly.intersection(roads).area > 0.02 * poly.area or poly.intersects(green):
            continue
        if any(have[i].distance(poly) < 0.4 for i in tree.query(poly.buffer(0.5))):
            continue
        key = f"x{b['id']}"
        levels = max(1, min(6, round((b["h"] - parapet) / floor_h)))
        buildings.append({"id": key, "poly": poly, "height": levels * floor_h + parapet, "levels": levels, "tags": {},
                          "material": palette[int(h01("c" + key) * len(palette))]})
        added += 1
    return added


def b64(b):
    return base64.b64encode(b).decode()


def jpg(im, q=80):
    f = io.BytesIO()
    im.save(f, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + b64(f.getvalue())


def soup(meshes, kind_of, colour_of):
    """All triangles of the given meshes, split into tiles, vertices de-duplicated and quantised."""
    P, N, C, K = [], [], [], []
    for m in meshes:
        pos, nrm, idx = np.asarray(m.pos, float), np.asarray(m.nrm, float), np.asarray(m.idx, int).reshape(-1)
        if m.pivot is not None:
            pos = pos + np.asarray(m.pivot, float)
        P.append(pos[idx]); N.append(nrm[idx])
        n = len(idx)
        C.append(np.tile(np.asarray(colour_of(m), np.uint8), (n, 1)))
        K.append(np.full(n, kind_of(m), np.uint8))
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
        rec = np.concatenate([qp.view("u1").reshape(len(p), 6), np.round(N[sel] * 127).astype("i1").view("u1"), C[sel], K[sel][:, None]], 1)
        uniq, inv = np.unique(rec, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        # keep triangles in order of first use: better for the GPU's vertex cache
        _, first = np.unique(inv, return_index=True)
        order = np.argsort(first); rank = np.empty_like(order); rank[order] = np.arange(len(order))
        uniq, inv = uniq[order], rank[inv]
        wide = len(uniq) > 65535
        ib = inv.astype("<u4" if wide else "<u2").tobytes()
        ib += b"\0" * (-len(ib) % 4)
        parts = [uniq[:, 0:6].tobytes(), uniq[:, 6:9].tobytes(), uniq[:, 9:12].tobytes(), uniq[:, 12:13].tobytes()]
        parts = [x + b"\0" * (-len(x) % 4) for x in parts]
        out.append({"o": o, "q": q, "v": len(uniq), "i": len(inv), "w": int(wide)})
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
    terrain, tb = soup([m for m in used if m.name in TERRAIN], lambda m: TERRAIN[m.name], colour)
    solid, sb = soup([m for m in used if m.name not in TERRAIN],
                     lambda m: 6 if m.name.startswith(("Shop_Sign", "Hoarding_")) and m.name != "Hoarding_Frame"
                     else KIND.get(m.name, 0 if m.name.startswith(("Bld_", "Wall_C", "Pedestal", "Dome")) else 1), colour)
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
            "signs": signs, "tex": tex, "footprints": foot, "roads": G["road_lines_out"],
            "parks": [[round(v, 1) for xy in q.exterior.coords for v in xy] for p in G["parks"] for q in G["polys_of"](p["poly"].intersection(G["area"]))],
            "bounds": list(G["area"].bounds), "area": [[round(x, 1), round(y, 1)] for x, y in list(G["area"].exterior.coords)[:-1]],
            "island": {"x": round(G["icx"], 2), "y": round(G["icy"], 2), "r": round(G["island_r"], 2)},
            "landmarks": [{"id": l["id"], "confidence": l["confidence"], "x": l["local_m"]["x_east"], "y": l["local_m"]["z_north"]}
                          for l in G["lmdata"]["landmarks"]]}
    out = Path(__file__).resolve().parents[1] / "city_data.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text("// Generated by tools/build_greybox.py --game - do not edit.\nwindow.CITY = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    tri = sum(c["i"] for c in terrain + solid) // 3
    print(f"buildings {len(foot)} ({stats.get('buildings_extra', 0)} added), triangles {tri}, tiles {len(terrain)}+{len(solid)}, trees {len(trees)}")
    print({k: f"{len(v) / 1024:.0f} KB" for k, v in tex.items()}, f"geometry {len(data['geo']) / 1e6:.2f} MB, file {out.stat().st_size / 1e6:.2f} MB")
