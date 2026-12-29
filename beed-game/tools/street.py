"""Turns data/street_notes.json (what was seen from stops 50 m apart) into placed buildings, signs, trees, poles, walls and boards.

Each stop is a point on a road. An item's position across the view gives a direction, and the first footprint in that direction
is the building that was seen. A footprint that shows several fronts is cut into slices, so each front gets its own height and colour.
"""
import json
import math
import sys
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import substring, unary_union
from shapely.strtree import STRtree

NOTES = json.loads((Path(__file__).resolve().parents[1] / "data/street_notes.json").read_text(encoding="utf-8"))
SPREAD = 2.456            # width of a view at 1 m distance (about 102 degrees)
FLOOR = 3.2


def corridors(osm, to_local):
    ways = [[to_local(p["lat"], p["lon"]) for p in e["geometry"]] for e in osm["elements"]
            if e.get("tags", {}).get("highway") in ("trunk", "primary", "tertiary", "secondary", "residential", "unclassified") and e.get("geometry")]

    def way(a, b):
        for g in ways:
            if min(math.dist(a, q) for q in g) < 4 and min(math.dist(b, q) for q in g) < 4:
                return g if math.dist(a, g[0]) < math.dist(a, g[-1]) else g[::-1]
        raise ValueError((a, b))
    west = way((-25, -1), (-1435, 171)) + way((-1435, 171), (-1759, 215))[1:]
    south = way((-4, -25), (-25, -772))
    north = way((1, 25), (336, 2149))
    ne = sorted((g for g in ways if min(math.dist((74, -14), q) for q in g) < 4 and min(math.dist((539, -103), q) for q in g) < 6), key=len)[-1]
    ne = ne if math.dist(ne[0], (74, -14)) < math.dist(ne[-1], (74, -14)) else ne[::-1]
    # line, start, step, sideways shift of the camera (positive = right of travel), last stop
    return {"Nagar": (LineString(west), 0, 50, lambda n: 0 if n < 20 else 10, 32),
            "Barshi": (LineString(south), 0, 50.5, lambda n: 4 if n < 12 else -4, 27),
            "Karanja": (LineString([(-15, -20), (5, -24), (26, -13), (40, -14)] + [q for q in ne if q[0] > 60]), 0, 50, lambda n: -1.5, 13),
            "Jalna": (LineString(north), 0, 52, lambda n: 9, 20)}


def place(buildings, area, road_union, center, osm, to_local, h01, parapet, parks):
    cor = corridors(osm, to_local)
    tree = STRtree([b["poly"] for b in buildings])
    views, seen = [], []
    for v in NOTES["views"]:
        line, s0, step, shift, _ = cor[v["road"]]
        s = s0 + step * (v["stop"] - 1)
        if s > line.length - 2:
            continue
        p, a, b = line.interpolate(s), line.interpolate(max(0, s - 6)), line.interpolate(min(line.length, s + 6))
        L = math.dist((a.x, a.y), (b.x, b.y))
        f = ((b.x - a.x) / L, (b.y - a.y) / L)
        right = (f[1], -f[0])
        k = shift(v["stop"])
        cam = (p.x + right[0] * k, p.y + right[1] * k)
        out = right if v["side"] == "right" else (-right[0], -right[1])
        across = (-f[0], -f[1]) if v["side"] == "right" else f           # picture left to right
        if not area.contains(Point(cam)):
            continue
        # where the road ends on this side, crossing a median if there is one
        edge, gap = 4.0, 0
        for d in range(2, 44):
            if road_union.contains(Point(cam[0] + out[0] * d, cam[1] + out[1] * d)):
                edge, gap = d, 0
            else:
                gap += 1
                if gap > 9:
                    break
        views.append({**v, "cam": cam, "out": out, "across": across, "edge": min(edge, 32), "s": s})

    for v in views:                                    # a side road opposite the camera must not push everything back
        near = sorted(w["edge"] for w in views if w["road"] == v["road"] and w["side"] == v["side"] and abs(w["s"] - v["s"]) < 160)
        v["edge"] = min(v["edge"], near[len(near) // 2] + 3)

    def ray(v, u):
        k = (u - 0.5) * SPREAD
        return (v["out"][0] + v["across"][0] * k, v["out"][1] + v["across"][1] * k)

    def hit(v, u, reach=75):
        """distance straight out from the road to the first footprint, and which one"""
        d = ray(v, u)
        c = v["cam"]
        ln = LineString([(c[0] + d[0] * 5, c[1] + d[1] * 5), (c[0] + d[0] * reach, c[1] + d[1] * reach)])
        best = None
        for i in tree.query(ln):
            q = ln.intersection(buildings[i]["poly"])
            if not q.is_empty:
                t = Point(c).distance(q) / math.hypot(*d)
                if best is None or t < best[0]:
                    best = (t, int(i))
        return best

    def at(v, u, dist):
        d = ray(v, u)
        return v["cam"][0] + d[0] * dist, v["cam"][1] + d[1] * dist

    found, fresh = {}, []
    for v in views:
        for it in v["items"]:
            if it["t"] != "building" or it["u1"] - it["u0"] < 0.015:
                continue
            u0, u1 = max(0.0, it["u0"]), min(1.0, it["u1"])
            us = [u0 + (u1 - u0) * k for k in (0.08, 0.3, 0.5, 0.7, 0.92)]
            hits = [h for h in (hit(v, u) for u in us) if h]
            near, shed = it.get("near", 1), it.get("face") == "shed"
            count = {}
            for d, i in hits:
                count.setdefault(i, []).append(d)
            pick = max(count, key=lambda i: len(count[i])) if count else None
            dist = min(count[pick]) if count else None
            if "mosque arches" in it.get("extras", []):          # behind a row of stalls: the largest footprint there
                e = v["edge"]
                deep = Polygon([at(v, u0, e + 4), at(v, u1, e + 4), at(v, u1, e + 24), at(v, u0, e + 24)])
                pick = max(tree.query(deep), key=lambda i: buildings[i]["poly"].intersection(deep).area, default=None)
                if pick is not None:
                    pick, dist = int(pick), Point(v["cam"]).distance(buildings[pick]["poly"])
                    found.setdefault(pick, []).append({"v": v, "it": {**it, "floors": 4}, "a": at(v, u0, dist), "b": at(v, u1, dist), "d": dist, "mid": -1, "near": 0})
                    continue
            if near == 1 and (pick is None or len(hits) < 2 or dist > v["edge"] + (11 if shed else 18)):
                fresh.append((v, it, u0, u1, shed, (pick, dist) if near == 1 and pick is not None and len(hits) > 1 and dist < v["edge"] + 30 else None))
                continue
            behind = near == 2 and it.get("floors", 0) >= 1 and u1 - u0 > 0.08
            if behind and (pick is None or dist > v["edge"] + 45):
                fresh.append((v, it, u0, u1, shed, (pick, dist) if near == 1 and pick is not None and len(hits) > 1 and dist < v["edge"] + 30 else None))
                continue
            if "--trace" in sys.argv and near == 1 and u1 - u0 > 0.25:
                print("  match", v["road"], v["stop"], v["side"], round(u0, 2), round(u1, 2), "edge", v["edge"], "dist", round(dist), "size", round(buildings[pick]["poly"].area), "hits", len(count[pick]), "of", len(hits))
            if pick is None or dist > 68 or dist < v["edge"] + (0, 0, 5, 22)[near]:
                continue
            c0, c1 = at(v, u0, dist), at(v, u1, dist)
            found.setdefault(pick, []).append({"v": v, "it": it, "a": c0, "b": c1, "d": dist, "mid": abs((u0 + u1) / 2 - 0.5), "near": near})

    stats = {"views": len(views), "matched": 0, "slices": 0, "new": 0}
    signs, drop, add = [], set(), []

    def look(it, v):
        face, ground = it.get("face", "plain"), it.get("ground")
        return {"wall": it.get("wall"), "trim": it.get("trim"), "face": face, "awning": it.get("awning"), "extras": it.get("extras", []),
                "shops": ground in ("shops", "shutters", "open") or (face == "shed" and ground is None), "open": ground in ("shops", "open"), "out": v["out"]}

    def note_signs(it, v, bid, dist):
        for g in it.get("signs", []):
            if not g.get("text") and g.get("w", 0) < 0.02:
                continue
            x, y = at(v, min(max(g.get("u", (it["u0"] + it["u1"]) / 2), 0.01), 0.99), dist)
            signs.append({"text": (g.get("text") or "").strip(), "bg": g.get("bg", "#f4f4ef"), "fg": g.get("fg", "#222222"), "x": x, "y": y,
                          "floor": g.get("floor", 0), "w": max(1.0, g.get("w", 0.06) * SPREAD * dist), "b": bid, "out": v["out"], "mid": abs(g.get("u", 0.5) - 0.5)})

    # fronts that are not on any map: sheds, kiosks and new buildings, on the free strip beside the road
    grow = unary_union([b["poly"] for b in buildings]).buffer(0.25)
    ban = unary_union([road_union.buffer(1.2), center.buffer(40)])
    boxes, lost, newb = [], [], []
    canopies = []                                      # petrol pumps and big porches claim their ground first
    for v in views:
        for it in v["items"]:
            if it["t"] != "canopy" or it["u1"] - it["u0"] <= 0.12:
                continue
            for d in (v["edge"] + 8, v["edge"] + 11, v["edge"] + 15):
                q = at(v, (it["u0"] + it["u1"]) / 2, d)
                w = max(6, min(16, (it["u1"] - it["u0"]) * SPREAD * d))
                e, o = v["across"], v["out"]
                foot = Polygon([(q[0] + e[0] * a * w / 2 + o[0] * b * 3.5, q[1] + e[1] * a * w / 2 + o[1] * b * 3.5) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                if Point(q).distance(center) < 75 or any(math.hypot(q[0] - c["x"], q[1] - c["y"]) < 40 for c in canopies) or not area.contains(foot):
                    break
                if road_union.intersects(foot):
                    continue
                under = [int(i) for i in tree.query(foot) if buildings[i]["poly"].intersects(foot)]
                if under and not (it.get("text") and all(buildings[i]["poly"].area < 420 for i in under)):
                    continue
                drop.update(under)                     # the map drew the pump's own roof as a house
                canopies.append({"x": q[0], "y": q[1], "w": w, "d": 7, "color": it.get("color", "#3a62b0"), "text": it.get("text", ""), "yaw": math.atan2(e[1], e[0])})
                boxes.append(foot.buffer(0.5))
                break
    for v, it, u0, u1, shed, back in sorted(fresh, key=lambda f: (f[1].get("near", 1), abs((f[2] + f[3]) / 2 - 0.5))):
        fl = max(1, min(8, it.get("floors", 1)))
        front = v["edge"] + (4.5 if shed else 7.5) + (5 if it.get("near", 1) == 2 else 0)
        if (u1 - u0) * SPREAD * front > 32:
            u1 = u0 + 32 / SPREAD / front
        a, b = at(v, u0, front), at(v, u1, front)
        w = math.dist(a, b)
        if w < 1.8:
            continue
        dep = 3.2 if shed else min(11, 5 + 1.2 * fl)
        o = v["out"]
        q = Polygon([a, b, (b[0] + o[0] * dep, b[1] + o[1] * dep), (a[0] + o[0] * dep, a[1] + o[1] * dep)]).buffer(0)
        full = q.area
        q = q.difference(ban).difference(grow)
        for z in boxes:
            if z.intersects(q):
                q = q.difference(z.buffer(0.2, join_style=2))
        q = max(q.geoms, key=lambda g: g.area) if hasattr(q, "geoms") and len(q.geoms) else q
        if q.is_empty or q.geom_type != "Polygon" or q.area < max(5, 0.35 * full) or not area.contains(q) or q.buffer(-0.7).is_empty:
            if back:                                   # no room in front: it is the building further back after all
                found.setdefault(back[0], []).append({"v": v, "it": it, "a": at(v, u0, back[1]), "b": at(v, u1, back[1]), "d": back[1], "mid": abs((u0 + u1) / 2 - 0.5), "near": 1})
                continue
            lost.append((v["road"], v["stop"], v["side"], round(u0, 2), round(u1, 2), it.get("near", 1), fl, round(full), round(q.area), [s.get("text") for s in it.get("signs", [])][:2]))
            continue
        q = Polygon(q.exterior).simplify(0.2)
        boxes.append(q)
        bid = f"n{v['road']}{v['stop']}{v['side'][0]}{int(u0 * 100)}"
        newb.append({"id": bid, "poly": q, "levels": fl, "height": 2.9 if shed else fl * FLOOR + parapet, "tags": {}, "material": "Bld_1", "look": look(it, v)})
        note_signs(it, v, bid, front)
        stats["new"] += 1
        if "--trace" in sys.argv:
            print("  new", bid, fl, "floors", [round(c) for c in q.bounds], "camera", [round(c) for c in v["cam"]], "edge", v["edge"])

    for i, obs in found.items():
        b = buildings[i]
        if i in drop:
            continue
        out, across = obs[0]["v"]["out"], None
        best_side = max({tuple(o["v"]["out"]) for o in obs}, key=lambda w: sum(o["near"] == 1 for o in obs if tuple(o["v"]["out"]) == w))
        ref = next(o["v"] for o in obs if tuple(o["v"]["out"]) == best_side)
        ax = (-ref["out"][1], ref["out"][0])                                  # axis along the street
        prj = lambda q: q[0] * ax[0] + q[1] * ax[1]
        ext = [prj(q) for q in b["poly"].exterior.coords]
        lo, hi = min(ext), max(ext)
        rows = []
        for o in sorted((o for o in obs if o["v"]["road"] == ref["road"] and o["v"]["out"][0] * ref["out"][0] + o["v"]["out"][1] * ref["out"][1] > 0.6),
                        key=lambda o: (o["near"], o["mid"])):
            r0, r1 = sorted((prj(o["a"]), prj(o["b"])))
            r0, r1 = max(r0, lo), min(r1, hi)
            if r1 - r0 < 2:
                continue
            twin = next((r for r in rows if min(r1, r["r1"]) - max(r0, r["r0"]) > 0.45 * min(r1 - r0, r["r1"] - r["r0"])), None)
            if twin:
                twin["also"].append(o)                                        # the same front seen from the next stop
                continue
            rows.append({"r0": r0, "r1": r1, "o": o, "also": []})
        if not rows:
            continue
        rows.sort(key=lambda r: r["r0"] + r["r1"])
        cuts = [lo - 1] + [(p["r1"] + q["r0"]) / 2 for p, q in zip(rows, rows[1:])] + [hi + 1]
        depth = max(abs(q[0] * ref["out"][0] + q[1] * ref["out"][1]) for q in b["poly"].exterior.coords) + 50
        pieces = []
        for r, c0, c1 in zip(rows, cuts, cuts[1:]):
            strip = Polygon([(ax[0] * c + ref["out"][0] * w, ax[1] * c + ref["out"][1] * w) for c, w in ((c0, -depth), (c1, -depth), (c1, depth), (c0, depth))])
            g = b["poly"].intersection(strip) if len(rows) > 1 else b["poly"]
            for q in (g.geoms if hasattr(g, "geoms") else [g]):
                if q.geom_type == "Polygon" and q.area > 5:
                    pieces.append((q, r))
        for n, (q, r) in enumerate(pieces):
            it, v = r["o"]["it"], r["o"]["v"]
            fl = max([it.get("floors", 0)] + [o["it"].get("floors", 0) for o in r["also"]]) or b["levels"]
            fl = max(1, min(12, fl))
            nb = {**b, "id": f"{b['id']}p{n}" if len(pieces) > 1 else b["id"], "poly": Polygon(q.exterior), "levels": fl, "height": fl * FLOOR + parapet, "look": look(it, v)}
            if it.get("face") == "shed":
                nb["height"] = 3.1
            if it.get("near", 1) > 1:
                nb["look"]["shops"] = False
            add.append(nb)
            r.setdefault("ids", []).append(nb["id"])
        for r in rows:
            for o in [r["o"]] + r["also"]:
                note_signs(o["it"], o["v"], (r.get("ids") or [b["id"]])[0], o["d"])
        drop.add(i)
        stats["matched"] += 1
        stats["slices"] += len(pieces)
    buildings[:] = [b for i, b in enumerate(buildings) if i not in drop] + add + newb

    # ---- street furniture
    solid = STRtree([b["poly"] for b in buildings])
    polys = [b["poly"] for b in buildings]

    def free(x, y, r):
        p = Point(x, y).buffer(r)
        return area.contains(p) and not road_union.intersects(p) and p.distance(center) > 24 and not any(polys[i].intersects(p) for i in solid.query(p))

    def spot(v, u, d, r):
        for k in (0, 1.5, -1.2, 3, 5, 8):
            x, y = at(v, u, max(v["edge"] + 1.2, d + k) if d + k > 3 else d)
            if free(x, y, r):
                return x, y
        return None
    out = {"trees": [], "poles": [], "boards": [], "walls": [], "gates": [], "stalls": [], "canopies": canopies}

    def far_from(rows, x, y, gap):
        return all(math.hypot(x - q["x"], y - q["y"]) > gap for q in rows)
    for v in sorted(views, key=lambda v: (v["road"], v["stop"])):
        e = v["edge"]
        for it in v["items"]:
            t, u = it["t"], it.get("u", (it.get("u0", 0) + it.get("u1", 1)) / 2)
            yaw = math.atan2(v["across"][1], v["across"][0])
            if t == "tree" and it.get("kind") != "bush":
                q = spot(v, u, e + {1: 3.5, 2: 11, 3: 24}.get(it.get("near", 1), 11), 0.7)
                if q and far_from(out["trees"], *q, 4.2):
                    out["trees"].append({"x": q[0], "y": q[1], "kind": it.get("kind", "broad"), "h": max(3, min(17, it.get("h", 7)))})
            elif t == "pole" and it.get("kind") in ("electric", "transformer"):
                q = spot(v, u, e + 1.9, 0.25)
                if q and far_from(out["poles"], *q, 14):
                    out["poles"].append({"x": q[0], "y": q[1], "kind": it["kind"], "yaw": yaw, "line": v["road"] + v["side"], "s": v["s"] + (u - 0.5) * SPREAD * e * (1 if v["side"] == "left" else -1)})
            elif t == "board":
                w = (it["u1"] - it["u0"]) * SPREAD * (e + 5)
                q = spot(v, u, e + 3.2, 0.5)
                if q and w > 0.7 and far_from(out["boards"], *q, 4):
                    out["boards"].append({"x": q[0], "y": q[1], "w": min(w, 12), "h": max(0.6, min(7, it.get("h", 2))), "z": max(0.6, min(9, it.get("bottom", 1.5))), "bg": it.get("bg", "#e8e4da"), "fg": it.get("fg", "#333333"),
                                          "text": (it.get("text") or "")[:60], "yaw": yaw})
            elif t == "stall":
                q = spot(v, u, e + 3, 1.0)
                if q and far_from(out["stalls"], *q, 3):
                    out["stalls"].append({"x": q[0], "y": q[1], "roof": it.get("roof", "#c8643c"), "body": it.get("body", "#5a7a94"), "yaw": yaw, "text": it.get("text", "")})
            elif t == "wall":
                a, b = at(v, max(0, it["u0"]), e + 5.5), at(v, min(1, it["u1"]), e + 5.5)
                ln = LineString([a, b]).difference(unary_union([road_union.buffer(1)] + [polys[i].buffer(0.4) for i in solid.query(LineString([a, b]).buffer(1))] + [LineString(q["line"]).buffer(2.5) for q in out["walls"]]))
                for g in (ln.geoms if hasattr(ln, "geoms") else [ln]):
                    if g.geom_type == "LineString" and g.length > 1.5 and area.contains(g) and g.distance(center) > 30:
                        out["walls"].append({"line": list(g.coords), "h": max(0.6, min(5, it.get("h", 1.8))), "color": it.get("color", "#c8c0b0"), "kind": it.get("kind", "plaster")})
            elif t == "gate":
                big = it.get("kind") == "arch"
                q = at(v, u, e + 5.5)
                if big:                                            # may span a side road, but its legs must stand clear
                    for du, d in ((du, d) for du in (0, -0.06, 0.06, -0.12, 0.12, -0.18, 0.18) for d in range(2, 22, 3)):
                        c = at(v, u + du, e + d)
                        legs = LineString([(c[0] + v["across"][0] * k * it.get("w", 6) / 2, c[1] + v["across"][1] * k * it.get("w", 6) / 2) for k in (-1.15, 1.15)]).buffer(0.8)
                        if not any(polys[i].intersects(legs) for i in solid.query(legs)):
                            q = c
                            break
                if big and Point(q).distance(center) > 60 and area.contains(Point(q)) and far_from(out["gates"], *q, 16):     # arches may span a side road
                    out["gates"].append({"x": q[0], "y": q[1], "w": max(4, min(14, it.get("w", 6))), "color": it.get("color", "#808488"), "kind": "arch", "text": it.get("text", ""), "yaw": yaw})
                elif area.contains(Point(q)) and Point(q).distance(center) > 30 and far_from(out["gates"], *q, 16) and not any(polys[i].distance(Point(q)) < 1.2 for i in solid.query(Point(q).buffer(2))):
                    out["gates"].append({"x": q[0], "y": q[1], "w": max(2.5, min(14, it.get("w", 4))), "color": it.get("color", "#808488"), "kind": it.get("kind", "metal gate"), "text": it.get("text", ""), "yaw": yaw})
    # a sign seen from two stops is kept once, from the squarest view
    keep = []
    for g in sorted(signs, key=lambda g: g["mid"]):
        if not any(k["text"] == g["text"] and math.hypot(k["x"] - g["x"], k["y"] - g["y"]) < 28 for k in keep):
            keep.append(g)
    out["canopies"] = canopies
    out["lost"] = lost
    out["signs"] = keep
    out["corridor"] = unary_union([substring(l, 60, min(l.length, s0 + st * (n - 1) + 25)).buffer(34) for l, s0, st, _, n in cor.values()])
    out["lines"] = {k: substring(l, 0, min(l.length, s0 + st * (n - 1) + 25)) for k, (l, s0, st, _, n) in cor.items()}
    stats.update({k: len(v) for k, v in out.items() if isinstance(v, list)})
    print("street notes:", stats)
    for row in sorted(lost, key=lambda r: -r[7])[:40] if "--lost" in sys.argv else []:
        print("  not placed:", row)
    return out
