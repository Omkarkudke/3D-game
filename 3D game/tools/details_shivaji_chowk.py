"""
Hand-placed detail for Chhatrapati Shivaji Maharaj Chowk.

Modelled by eye from the user's Street View screenshots (used as visual reference only:
no pixels from them are used in the model). Positions come from OpenStreetMap where it
has the feature, otherwise they are approximate and logged as such in data/chowk_details.json.

Photo numbers refer to the 7 screenshots shared in the conversation (2026-12-17):
 1 Nagar road gantry + blue-flag mast   2 statue + petrol pump from the west
 3 HP pump + cream building, Jalna Rd   4 sports-ground wall, signal, blue-flag mast
 5 flags + high mast + BP canopy        6 statue close-up, fence, high mast
 7 blue-flag mast at a median nose
"""
import math

from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Point, Polygon, LineString
from shapely.ops import unary_union

from meshkit import g, earclip, ensure_ccw

MATERIALS = {
    "Lawn": "#6f9e4f",
    "Stone_Grey": "#9c9a94",
    "Fence_Gold": {"color": "#c9a245", "metal": 0.55, "rough": 0.45},
    "Pedestal_Cream": "#ece3cf",
    "Pedestal_Carve": "#d6c9ad",
    "Bronze": {"color": "#bf8a43", "metal": 0.7, "rough": 0.4},
    "Pole_Steel": {"color": "#c9ccd0", "metal": 0.5, "rough": 0.45},
    "Flag_Saffron": {"color": "#f26b1d", "double": True},
    "Flag_Blue": {"color": "#2a3d9c", "double": True},
    "Lamp": {"color": "#fff6d8", "emissive": "#6e6856"},
    "Canopy_White": "#f4f4f2",
    "Canopy_HP_Blue": "#1f4e9c",
    "Canopy_BP_Yellow": "#f2c230",
    "Canopy_BP_Blue": "#1d5aa8",
    "Dispenser": "#e9e9e9",
    "Sign_Green": "#0e7a43",
    "Gantry_Steel": {"color": "#b8bcc1", "metal": 0.4, "rough": 0.5},
    "Hoarding_Frame": "#5c6168",
    "Hoarding_A": "#e8562a", "Hoarding_B": "#2f62b8", "Hoarding_C": "#f5f1e6", "Hoarding_D": "#f2c84b",
    "Signal_Black": "#1e1f22",
    "Signal_Red": {"color": "#ff3b2f", "emissive": "#b0281f"},
    "Lattice_Steel": {"color": "#9aa0a6", "metal": 0.4, "rough": 0.5},
    "Wall_Compound": "#eee4cf",
    "Wall_Grille": "#3a3f44",
    "Bld_Cream": "#f1e2c0",
    "Dome": "#efe4cc",
    "Shrub": "#4f7f3a",
}

LOG = []


def log(what, xy, photos, accuracy):
    LOG.append({"what": what, "x_east": round(xy[0], 1), "y_north": round(xy[1], 1),
                "reference_photos": photos, "position_accuracy": accuracy})


# ------------------------------------------------------------------ small helpers
def rect(cx, cy, L, W, yaw):
    cs, sn = math.cos(yaw), math.sin(yaw)
    return Polygon([(cx + x * cs - y * sn, cy + x * sn + y * cs) for x, y in
                    [(-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2)]])


def local_to_world(x, y, yaw, f, s):
    """forward f / left s offsets from (x,y) facing yaw."""
    return (x + f * math.cos(yaw) - s * math.sin(yaw), y + f * math.sin(yaw) + s * math.cos(yaw))


def point_at_distance(line, center, dist):
    """First point along a line at a given distance from center, with travel direction."""
    ring = Point(center).buffer(dist, 64).exterior
    hit = line.intersection(ring)
    if hit.is_empty:
        return None
    pts = list(getattr(hit, "geoms", [hit]))
    p = min(pts, key=lambda q: line.project(q))
    d = line.project(p)
    a = line.interpolate(max(0, d - 1.0))
    b = line.interpolate(min(line.length, d + 1.0))
    yaw = math.atan2(b.y - a.y, b.x - a.x)
    return (p.x, p.y, yaw)


def make_sign_texture(path, entries, w=1536, h=384):
    """Green Indian road-sign board: up-arrow + place name + distance per column. Text auto-fits its column."""
    img = Image.new("RGB", (w, h), (14, 122, 67))
    d = ImageDraw.Draw(img)
    pad = int(h * 0.04)
    d.rectangle([pad, pad, w - pad - 1, h - pad - 1], outline=(255, 255, 255), width=max(4, int(h * 0.025)))
    col_w = (w - 2 * pad) / len(entries)
    sc = h / 256
    room = col_w - 80 * sc - 14 * sc
    size = int(66 * sc)                                   # one text size for every column
    while size > 10 and max(ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", size).getlength(n) for n, _ in entries) > room:
        size -= 2
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", size)
    for i, (name, dist) in enumerate(entries):
        x0 = pad + i * col_w
        ax, ay = x0 + 40 * sc, h / 2
        d.polygon([(ax, ay - 62 * sc), (ax - 26 * sc, ay - 22 * sc), (ax - 9 * sc, ay - 22 * sc), (ax - 9 * sc, ay + 52 * sc),
                   (ax + 9 * sc, ay + 52 * sc), (ax + 9 * sc, ay - 22 * sc), (ax + 26 * sc, ay - 22 * sc)], fill=(255, 255, 255))
        tx = x0 + 80 * sc
        dfont = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", int(min(size, 60 * sc)))
        if dist:
            d.text((tx, h / 2 - 30 * sc), name, font=font, fill=(255, 255, 255), anchor="lm")
            d.text((tx, h / 2 + 38 * sc), dist, font=dfont, fill=(255, 255, 255), anchor="lm")
        else:
            d.text((tx, h / 2), name, font=font, fill=(255, 255, 255), anchor="lm")
    img.save(path)
    return str(path)


# ------------------------------------------------------------------ building tweak (runs before buildings are built)
def modify_buildings(ctx):
    # Photo 3: 4-5 storey cream building with a small dome, just north of the HP pump on Jalna Road
    target = Point(-20, 78)
    cands = [b for b in ctx.buildings if b["poly"].area > 60 and b["poly"].centroid.distance(target) < 35]
    if cands:
        b = min(cands, key=lambda b: b["poly"].centroid.distance(target))
        b["levels"] = 5
        b["height"] = 5 * 3.2 + 0.6
        b["material"] = "Bld_Cream"
        b["cupola"] = True
        c = b["poly"].centroid
        log("Cream 5-storey building with dome (raised existing OSM building)", (c.x, c.y), [3, 2], "building from OSM; matched by eye")
    else:
        # Not in OSM: add it just north of the HP canopy, aligned with Jalna Road (photo 3)
        sub = ctx.landmarks["subhash_chowk"]["local_m"]
        heading = math.atan2(sub["z_north"] - ctx.statue[1], sub["x_east"] - ctx.statue[0])
        hp = ctx.pois.get("HP Petrol Station", (-16.5, 49.7))
        tx, ty = local_to_world(hp[0], hp[1], heading, 19.0, -2.0)
        spot = ctx.free_spot(tx, ty, 8.0)
        if spot:
            poly = rect(spot[0], spot[1], 15.0, 12.0, heading)
            ctx.buildings.append({"id": "photo3_cream_building", "poly": poly, "height": 5 * 3.2 + 0.6, "levels": 5,
                                  "material": "Bld_Cream", "tags": {"source": "street-view reference photo 3"}, "cupola": True})
            log("Cream 5-storey building with dome (ADDED - not in OSM; footprint estimated)", spot, [3, 2],
                "approximate - check on site")
        else:
            log("Cream building with dome - no free spot near HP pump", (tx, ty), [3], "not placed")


# ------------------------------------------------------------------ main detail pass
def build(ctx):
    ms = ctx.ms
    cx, cy = ctx.island_center
    R = ctx.island_r
    sx, sy = ctx.statue
    sub = ctx.landmarks["subhash_chowk"]["local_m"]
    heading = math.atan2(sub["z_north"] - sy, sub["x_east"] - sx)   # statue faces up Jalna Road (NNE)

    # --- 1. island: curb, lawn, golden fence, shrubs (photos 2, 5, 6)
    ms("Stone_Grey").ring_wall(cx, cy, R, -0.1, 0.45, seg=48)
    ms("Stone_Grey").disc(cx, cy, R, 0.45, seg=48)
    ms("Lawn").disc(cx, cy, R - 0.35, 0.47, seg=48)
    fence = ms("Fence_Gold")
    fr = R - 0.2
    n_posts = int(2 * math.pi * fr / 2.4)
    for k in range(n_posts):
        a0, a1 = 2 * math.pi * k / n_posts, 2 * math.pi * (k + 1) / n_posts
        p0 = (cx + fr * math.cos(a0), cy + fr * math.sin(a0))
        p1 = (cx + fr * math.cos(a1), cy + fr * math.sin(a1))
        fence.box(p0[0], p0[1], 0.45, 0.12, 0.12, 1.35, yaw=a0)
        for z in (0.62, 1.68):
            fence.prism((p0[0], p0[1], z), (p1[0], p1[1], z), 0.03, 0.03, sides=4, caps=False)
        nb = 7
        for j in range(1, nb + 1):
            t = j / (nb + 1)
            bx, by = p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t
            fence.prism((bx, by, 0.5), (bx, by, 1.72), 0.014, 0.014, sides=4, caps=False)
    for k in range(10):
        a = 2 * math.pi * k / 10 + 0.2
        ms("Shrub").blob(sx + 7.6 * math.cos(a), sy + 7.6 * math.sin(a), 1.0, 0.75, 0.75, 0.6)
    ctx.keepouts.append(Point(cx, cy).buffer(R + 0.5))
    log("Round island with lawn, stone curb and golden railing", (cx, cy), [2, 5, 6], "island size from OSM roundabout ring")

    # --- 2. pedestal + equestrian statue (photos 2, 5, 6)
    stone, cream, carve = ms("Stone_Grey"), ms("Pedestal_Cream"), ms("Pedestal_Carve")
    stone.box(sx, sy, 0.45, 6.4, 6.4, 0.5, yaw=heading)
    carve.box(sx, sy, 0.95, 4.9, 4.9, 0.4, yaw=heading)
    cream.box(sx, sy, 1.35, 4.2, 4.2, 3.6, yaw=heading)
    for k in range(4):                                   # carved panel on each face
        ang = heading + k * math.pi / 2
        px, py = local_to_world(sx, sy, ang, 2.13, 0)
        carve.box(px, py, 1.9, 0.08, 2.9, 2.5, yaw=ang)
        for s in (-1, 1):                                # corner pilasters
            qx, qy = local_to_world(sx, sy, ang, 2.05, s * 2.05)
            carve.box(qx, qy, 1.35, 0.34, 0.34, 3.6, yaw=ang)
    carve.box(sx, sy, 4.95, 4.75, 4.75, 0.35, yaw=heading)
    cream.box(sx, sy, 5.3, 4.4, 4.4, 0.22, yaw=heading)
    build_equestrian(ms("Bronze"), sx, sy, 5.52, heading, scale=1.3)
    log("Cream pedestal with carved panels + bronze equestrian statue facing NNE (up Jalna Rd)", (sx, sy), [2, 5, 6],
        "position from OSM; facing direction estimated from photos 2 and 5")

    # --- 3. flagpoles + high mast in the island (photos 2, 5, 6)
    fly = math.radians(20)                               # flags fly toward ENE
    big = (cx - 2.0, cy + 11.0)
    ms("Pole_Steel").prism((big[0], big[1], 0.45), (big[0], big[1], 36.0), 0.42, 0.16, sides=10)
    add_flag(ms, "Flag_Saffron_Main", "Flag_Saffron", big, 35.6, 6.8, 4.6, fly, pennant=True)
    small = (cx + 9.0, cy - 5.0)
    ms("Pole_Steel").prism((small[0], small[1], 0.45), (small[0], small[1], 10.0), 0.09, 0.05, sides=6)
    add_flag(ms, "Flag_Saffron_Small", "Flag_Saffron", small, 9.8, 2.0, 1.4, fly, pennant=True)
    mast = (cx - 9.0, cy - 6.0)
    add_high_mast(ms, mast, 24.0)
    log("~36 m flagpole with saffron flag (twin-pennant)", big, [2, 5, 6], "approximate spot inside island")
    log("~10 m small saffron flag", small, [2, 5], "approximate")
    log("~24 m high-mast light with lamp crown", mast, [5, 6], "approximate")

    # --- 4. blue-flag high masts at the median noses of Nagar Rd (W) and Jalna Rd (N) (photos 1, 4, 7)
    noses = median_noses(ctx)
    for arm, photos in (("west", [1]), ("north", [4, 7])):
        if arm in noses:
            nx, ny, myaw = noses[arm]
            px, py = local_to_world(nx, ny, myaw, 3.0, 0)
            add_high_mast(ms, (px, py), 21.0, ring=True)
            add_flag(ms, f"Flag_Blue_{arm}", "Flag_Blue", (px, py), 18.6, 4.0, 2.7, fly, pennant=False)
            ctx.keepouts.append(Point(px, py).buffer(1.5))
            log(f"Blue flag on high mast at {arm} median nose", (px, py), photos, "median from OSM carriageways")
            if arm == "north":                            # traffic signal beside it (photo 4)
                tx, ty = local_to_world(px, py, myaw, 2.5, 1.2)
                add_signal(ms, tx, ty, myaw + math.pi)
                log("Traffic signal", (tx, ty), [4], "approximate")
        else:
            log(f"Blue flag mast at {arm} median nose - median not found", (0, 0), photos, "not placed")

    # --- 5. petrol pumps from OSM (photos 2, 3, 5)
    hp = ctx.pois.get("HP Petrol Station")
    if hp:
        add_canopy(ctx, hp, 18, 10, heading, "Canopy_HP_Blue", None, pylon="Canopy_HP_Blue")
        log("HP petrol pump canopy, dispensers, price pylon", hp, [2, 3], "position from OSM; size estimated")
    bp = ctx.pois.get("Bharat Petroleum")
    if bp:
        add_canopy(ctx, bp, 16, 10, ctx.bashirganj_yaw, "Canopy_BP_Yellow", "Canopy_BP_Blue", pylon="Canopy_BP_Blue")
        log("Bharat Petroleum canopy (yellow / blue)", bp, [5], "position from OSM; size estimated")

    # --- 6. overhead direction-sign gantry on Nagar Rd, westbound (photo 1)
    tex_dir = ctx.out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    ctx.materials["Sign_Nagar"] = {"color": "#ffffff", "texture": make_sign_texture(
        tex_dir / "sign_nagar_road.png", [("Ahilya Nagar", "143"), ("Pune", "243"), ("Mumbai", "401")])}
    ctx.materials["Sign_Jalna"] = {"color": "#ffffff", "texture": make_sign_texture(
        tex_dir / "sign_jalna_road.png", [("Jalna", ""), ("Aurangabad", "")], w=1024, h=324)}
    west = carriageway(ctx, "west")
    if west:
        spot = point_at_distance(west["line"], (cx, cy), ctx.ring_r + 48)
        if spot:
            add_gantry(ctx, spot, west["w"], "Sign_Nagar", 8.6, 2.2)
            log("Green overhead sign: Ahilya Nagar 143 / Pune 243 / Mumbai 401", spot[:2], [1], "approximate distance from chowk")
    north = carriageway(ctx, "north")
    if north:
        spot = point_at_distance(north["line"], (cx, cy), ctx.ring_r + 70)
        if spot:
            add_gantry(ctx, spot, north["w"], "Sign_Jalna", 6.0, 1.9)
            log("Green overhead sign: Jalna / Aurangabad (no distances visible)", spot[:2], [3, 4], "approximate")

    # --- 7. zebra crossings on each arm (photos 1, 7)
    zebra = ms("Road_Marking")
    for r in ctx.roads:
        if r["hw"] in ("residential", "service", "footway", "path", "living_street") or r["tags"].get("junction") == "roundabout":
            continue
        if r["line"].distance(Point(cx, cy)) > ctx.ring_r + 20:
            continue
        spot = point_at_distance(r["line"], (cx, cy), ctx.ring_r + 13)
        if not spot:
            continue
        x, y, yaw = spot
        n = int(r["w"] / 1.0)
        for i in range(n):
            off = -r["w"] / 2 + 0.5 + i * 1.0
            px, py = local_to_world(x, y, yaw, 0, off)
            pts = [local_to_world(px, py, yaw, f, s) for f, s in ((-1.5, -0.25), (1.5, -0.25), (1.5, 0.25), (-1.5, 0.25))]
            zebra.flat_quad(ensure_ccw(pts), r["h"] + 0.015)
    log("Zebra crossings at each arm of the roundabout", (cx, cy), [1, 7], "standard placement")

    # --- 8. hoardings at the corners (generic blank boards, photos 3, 4, 5)
    for target, mat in (((-50, 34), "Hoarding_A"), ((56, 40), "Hoarding_B"), ((-50, -42), "Hoarding_C"), ((64, -30), "Hoarding_D")):
        spot = ctx.free_spot(target[0], target[1], 5.0)
        if spot:
            add_hoarding(ctx, spot, (cx, cy), mat)
            log("Hoarding (blank board - no political faces/ads)", spot, [3, 4, 5], "approximate corner")

    # --- 9. BSNL lattice tower at Bashirganj (photos 2, 4; local listings 'Bashirganj BSNL Tower')
    spot = ctx.free_spot(105, -48, 4.0)
    if spot:
        add_lattice_tower(ms, spot, 40.0)
        ctx.keepouts.append(Point(*spot).buffer(4.5))
        log("~40 m telecom lattice tower (BSNL, Bashirganj)", spot, [2, 4], "approximate - local listings place it near Bashirganj")

    # --- 10. sports-ground compound wall with decorative top on the Jalna Rd side (photo 4)
    ground = next((p for p in ctx.parks if "संभाजी" in p["name"]), None)
    if ground:
        add_compound_wall(ctx, ground["poly"])
        c = ground["poly"].centroid
        log("Compound wall of Chh. Sambhaji Maharaj sports ground, scalloped top + grilles facing Jalna Rd", (c.x, c.y), [4],
            "wall line from OSM park outline")

    # --- 11. dome on the cream building (photo 3)
    for b in ctx.buildings:
        if b.get("cupola"):
            add_cupola(ms, b, (sx, sy))


# ------------------------------------------------------------------ builders
def build_equestrian(m, x, y, z, yaw, scale=1.0):
    """Low-poly horse + rider. Local frame: f forward, s left, u up (metres before scale)."""
    def P(f, s, u):
        wx, wy = local_to_world(x, y, yaw, f * scale, s * scale)
        return (wx, wy, z + u * scale)

    def limb(a, b, r0, r1, sides=6):
        m.prism(P(*a), P(*b), r0 * scale, r1 * scale, sides)

    limb((-1.05, 0, 1.95), (1.0, 0, 2.05), 0.50, 0.46, 8)           # body
    limb((0.85, 0, 2.2), (1.45, 0, 3.05), 0.33, 0.22)                 # neck
    limb((1.40, 0, 3.10), (1.95, 0, 2.80), 0.21, 0.12)                # head
    limb((1.45, 0.08, 3.25), (1.42, 0.10, 3.45), 0.05, 0.01, 4)       # ears
    limb((1.45, -0.08, 3.25), (1.42, -0.10, 3.45), 0.05, 0.01, 4)
    limb((0.80, 0.24, 1.75), (1.20, 0.24, 1.25), 0.15, 0.11)          # front left - raised
    limb((1.20, 0.24, 1.25), (1.05, 0.24, 0.85), 0.11, 0.08)
    limb((0.80, -0.24, 1.75), (0.88, -0.24, 0.0), 0.15, 0.08)         # front right
    for s in (0.24, -0.24):                                           # hind legs
        limb((-0.85, s, 1.8), (-0.98, s, 0.8), 0.18, 0.11)
        limb((-0.98, s, 0.8), (-0.82, s, 0.0), 0.11, 0.08)
    limb((-1.10, 0, 2.25), (-1.55, 0, 1.15), 0.13, 0.05)              # tail
    # rider
    limb((0.05, 0, 2.50), (0.12, 0, 3.35), 0.27, 0.23)                # torso
    limb((0.13, 0, 3.38), (0.14, 0, 3.72), 0.14, 0.13)                # head
    limb((0.14, 0, 3.66), (0.14, 0, 3.92), 0.18, 0.12)                # turban
    for s in (0.30, -0.30):                                           # legs
        limb((0.0, s, 2.55), (0.40, s * 1.5, 2.25), 0.12, 0.10)
        limb((0.40, s * 1.5, 2.25), (0.32, s * 1.5, 1.75), 0.10, 0.08)
    limb((0.12, -0.28, 3.25), (0.38, -0.36, 3.02), 0.08, 0.07)       # right arm + raised sword
    limb((0.38, -0.36, 3.02), (0.62, -0.36, 3.20), 0.07, 0.06)
    limb((0.62, -0.36, 3.20), (1.05, -0.36, 3.95), 0.035, 0.015, 4)
    limb((0.12, 0.28, 3.25), (0.40, 0.30, 2.95), 0.08, 0.07)          # left arm, reins
    limb((0.40, 0.30, 2.95), (0.68, 0.18, 2.88), 0.07, 0.06)
    limb((-0.18, 0.0, 3.05), (-0.22, 0.0, 3.06), 0.34, 0.34, 10)      # shield on the back


def add_flag(ms, name, mat, pole_xy, top_h, L, H, fly_yaw, pennant):
    px, py = pole_xy
    m = ms(name, mat, pivot=(px, py, top_h))
    if pennant:   # twin-tongued saffron flag
        shape = [(0, 0), (L, 0.40 * H), (0.30 * L, 0.55 * H), (0.85 * L, 1.0 * H), (0, 1.0 * H)]
    else:
        shape = [(0, 0), (L, 0), (L, H), (0, H)]
    pts2 = ensure_ccw([(a, -b) for a, b in shape])
    tris = earclip(pts2)
    dx, dy = math.cos(fly_yaw), math.sin(fly_yaw)
    W = [g(px + a * dx, py + a * dy, top_h + b) for a, b in pts2]
    for t in tris:
        m.tri3(W[t[0]], W[t[1]], W[t[2]])


def add_high_mast(ms, xy, height, ring=True):
    x, y = xy
    ms("Pole_Steel").prism((x, y, 0.0), (x, y, height), 0.32, 0.12, sides=8)
    if ring:
        ms("Pole_Steel").prism((x, y, height - 0.2), (x, y, height + 0.1), 1.0, 1.0, sides=10)
        for k in range(6):
            a = 2 * math.pi * k / 6
            ms("Lamp").box(x + 0.95 * math.cos(a), y + 0.95 * math.sin(a), height - 0.55, 0.45, 0.3, 0.35, yaw=a)


def add_signal(ms, x, y, face_yaw):
    ms("Pole_Steel").prism((x, y, 0), (x, y, 4.6), 0.09, 0.07, sides=6)
    fx, fy = local_to_world(x, y, face_yaw, 0.25, 0)
    ms("Signal_Black").box(fx, fy, 3.2, 0.35, 0.4, 1.2, yaw=face_yaw)
    rx, ry = local_to_world(x, y, face_yaw, 0.44, 0)
    ms("Signal_Red").box(rx, ry, 4.0, 0.05, 0.22, 0.22, yaw=face_yaw)


def add_canopy(ctx, xy, L, W, yaw, fascia_mat, band_mat, pylon):
    ms = ctx.ms
    x, y = ctx.nudge_off_roads(xy[0], xy[1], L, W, yaw)
    ms(fascia_mat).box(x, y, 5.3, L, W, 0.75, yaw=yaw, bottom=False)
    top = 6.06
    if band_mat:
        ms(band_mat).box(x, y, 5.95, L + 0.1, W + 0.1, 0.25, yaw=yaw)
        top = 6.21
    corners = [local_to_world(x, y, yaw, f, s) for f, s in ((-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2))]
    ms("Canopy_White").flat_quad(ensure_ccw(corners), 5.29, up=False)
    inset = [local_to_world(x, y, yaw, f, s) for f, s in ((-L / 2 + 0.3, -W / 2 + 0.3), (L / 2 - 0.3, -W / 2 + 0.3),
                                                         (L / 2 - 0.3, W / 2 - 0.3), (-L / 2 + 0.3, W / 2 - 0.3))]
    ms("Canopy_White").flat_quad(ensure_ccw(inset), top)
    for f in (-L * 0.3, L * 0.3):
        for s in (-W * 0.22, W * 0.22):
            cxp, cyp = local_to_world(x, y, yaw, f, s)
            ms("Canopy_White").prism((cxp, cyp, 0), (cxp, cyp, 5.3), 0.24, 0.24, sides=8)
    for f in (-L * 0.3, 0, L * 0.3):
        ix, iy = local_to_world(x, y, yaw, f, 0)
        ms("Concrete").box(ix, iy, 0, 1.3, 4.2, 0.22, yaw=yaw + math.pi / 2)
        for s in (-1.1, 1.1):
            dx, dy = local_to_world(ix, iy, yaw, 0, s)
            ms("Dispenser").box(dx, dy, 0.22, 0.55, 0.9, 1.75, yaw=yaw)
    px, py = local_to_world(x, y, yaw, -L / 2 - 2.5, W / 2 + 2.0)
    ms("Canopy_White").box(px, py, 0, 0.5, 1.4, 6.0, yaw=yaw)
    ms(pylon).box(px, py, 6.0, 0.6, 1.9, 2.0, yaw=yaw)
    ctx.keepouts.append(rect(x, y, L + 2, W + 2, yaw))
    ctx.keepouts.append(Point(px, py).buffer(1.5))


def add_gantry(ctx, spot, road_w, sign_mat, board_w, board_h):
    ms = ctx.ms
    x, y, yaw = spot                         # yaw = direction of travel
    half = road_w / 2 + 1.4
    a = local_to_world(x, y, yaw, 0, half)
    b = local_to_world(x, y, yaw, 0, -half)
    for p in (a, b):
        ms("Gantry_Steel").prism((p[0], p[1], 0), (p[0], p[1], 8.3), 0.22, 0.2, sides=8)
        ctx.keepouts.append(Point(*p).buffer(1.0))
    # two chords + diagonals
    for z in (7.2, 8.1):
        ms("Gantry_Steel").prism((a[0], a[1], z), (b[0], b[1], z), 0.09, 0.09, sides=4)
    n = int(2 * half / 1.2)
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        p0 = (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0)
        p1 = (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)
        z0, z1 = (7.2, 8.1) if i % 2 == 0 else (8.1, 7.2)
        ms("Gantry_Steel").prism((p0[0], p0[1], z0), (p1[0], p1[1], z1), 0.04, 0.04, sides=4, caps=False)
    # board facing oncoming traffic, hung in front of the truss
    face = yaw + math.pi
    bx, by = local_to_world(x, y, face, 0.35, 0)
    c = [local_to_world(bx, by, face, 0, s) for s in (-board_w / 2, board_w / 2)]   # viewer's left first
    z0, z1 = 7.6 - board_h, 7.6
    nx, ny = math.cos(face), math.sin(face)
    m = ms(sign_mat)
    # c[0] is on the viewer's left when looking at the board
    m.quad(g(c[0][0], c[0][1], z0), g(c[1][0], c[1][1], z0), g(c[1][0], c[1][1], z1), g(c[0][0], c[0][1], z1),
           (nx, 0.0, -ny), uvs=[(0, 1), (1, 1), (1, 0), (0, 0)])
    ms("Sign_Green").box(bx - nx * 0.09, by - ny * 0.09, z0, 0.1, board_w, board_h, yaw=face)


def add_hoarding(ctx, xy, look_at, mat):
    ms = ctx.ms
    x, y = xy
    face = math.atan2(look_at[1] - y, look_at[0] - x)
    for s in (-3.4, 3.4):
        px, py = local_to_world(x, y, face, -0.2, s)
        ms("Hoarding_Frame").prism((px, py, 0), (px, py, 7.4), 0.14, 0.12, sides=6)
    ms(mat).box(x, y, 4.0, 0.18, 9.0, 3.4, yaw=face)
    ms("Hoarding_Frame").box(*local_to_world(x, y, face, -0.15, 0), 3.95, 0.1, 9.1, 3.5, yaw=face)
    ctx.keepouts.append(rect(x, y, 2.0, 10.0, face))


def add_lattice_tower(ms, xy, height):
    x, y = xy
    m = ms("Lattice_Steel")
    base, top = 3.2, 0.7
    def corner(k, z):
        r = base + (top - base) * (z / height)
        sx, sy = ((1, 1), (-1, 1), (-1, -1), (1, -1))[k]
        return (x + sx * r, y + sy * r, z)
    m_levels = [0, 5, 10, 15, 20, 25, 30, 35, height]
    for k in range(4):
        m.prism(corner(k, 0), corner(k, height), 0.12, 0.07, sides=4)
    for i in range(len(m_levels) - 1):
        z0, z1 = m_levels[i], m_levels[i + 1]
        for k in range(4):
            k2 = (k + 1) % 4
            m.prism(corner(k, z1), corner(k2, z1), 0.05, 0.05, sides=4, caps=False)
            m.prism(corner(k, z0), corner(k2, z1), 0.035, 0.035, sides=4, caps=False)
            m.prism(corner(k2, z0), corner(k, z1), 0.035, 0.035, sides=4, caps=False)
    for k in range(3):                                   # antenna panels
        a = 2 * math.pi * k / 3
        m.box(x + 1.0 * math.cos(a), y + 1.0 * math.sin(a), height - 3.0, 0.25, 0.5, 2.2, yaw=a)
    m.prism((x, y, height), (x, y, height + 4), 0.06, 0.03, sides=4)


def add_compound_wall(ctx, poly):
    ms = ctx.ms
    ring = list(poly.exterior.coords)
    jalna = [r["line"] for r in ctx.roads if r["hw"] == "primary"]
    for i in range(len(ring) - 1):
        (x0, y0), (x1, y1) = ring[i], ring[i + 1]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 0.5:
            continue
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        if not ctx.area.contains(Point(mx, my)):
            continue
        yaw = math.atan2(y1 - y0, x1 - x0)
        fancy = any(l.distance(Point(mx, my)) < 25 for l in jalna)
        h = 2.9 if fancy else 2.3
        ms("Wall_Compound").box(mx, my, 0, L + 0.3, 0.3, h, yaw=yaw)
        if fancy:
            # which side faces the road
            nxl, nyl = -math.sin(yaw), math.cos(yaw)
            side = 1 if min(l.distance(Point(mx + nxl * 5, my + nyl * 5)) for l in jalna) < \
                min(l.distance(Point(mx - nxl * 5, my - nyl * 5)) for l in jalna) else -1
            n_m = int(L / 1.2)
            for j in range(n_m):
                t = (j + 0.5) / n_m
                px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                ms("Wall_Compound").box(px, py, h, 0.6, 0.36, 0.42, yaw=yaw)   # scalloped coping
            n_g = int(L / 3.2)
            for j in range(n_g):
                t0, t1 = (j + 0.15) / n_g, (j + 0.85) / n_g
                a = (x0 + (x1 - x0) * t0 + side * nxl * 0.17, y0 + (y1 - y0) * t0 + side * nyl * 0.17)
                b = (x0 + (x1 - x0) * t1 + side * nxl * 0.17, y0 + (y1 - y0) * t1 + side * nyl * 0.17)
                n = (side * nxl, 0.0, -side * nyl)
                ms("Wall_Grille").quad(g(a[0], a[1], 0.9), g(b[0], b[1], 0.9), g(b[0], b[1], 2.3), g(a[0], a[1], 2.3), n)


def add_cupola(ms, b, toward):
    poly = b["poly"]
    inner = poly.buffer(-2.6)
    if inner.is_empty:
        return
    if inner.geom_type == "MultiPolygon":
        inner = max(inner.geoms, key=lambda q: q.area)
    tx, ty = toward
    pts = list(inner.exterior.coords)
    px, py = min(pts, key=lambda p: math.hypot(p[0] - tx, p[1] - ty))
    H = b["height"] - 0.6
    ms("Dome").prism((px, py, H), (px, py, H + 2.4), 1.6, 1.6, sides=8)
    ms("Dome").blob(px, py, H + 2.4, 1.75, 1.75, 1.7)
    ms("Dome").prism((px, py, H + 4.0), (px, py, H + 4.9), 0.12, 0.02, sides=6)
    c = poly.centroid
    for s in (-1.6, 1.6):
        ms("Hoarding_Frame").prism((c.x + s, c.y, H), (c.x + s, c.y, H + 3.6), 0.07, 0.07, sides=4)
    ms("Hoarding_C").box(c.x, c.y, H + 2.2, 4.0, 0.15, 1.5)


# ------------------------------------------------------------------ geometry lookups
def median_noses(ctx):
    """End of each median closest to the chowk, classified by arm."""
    cx, cy = ctx.island_center
    out = {}
    for med in ctx.medians:
        pts = med["pts"]
        a, b = pts[0], pts[-1]
        nose, nxt = (a, pts[1]) if math.hypot(a[0] - cx, a[1] - cy) < math.hypot(b[0] - cx, b[1] - cy) else (b, pts[-2])
        d = math.hypot(nose[0] - cx, nose[1] - cy)
        if d > 90:
            continue
        ang = math.degrees(math.atan2(nose[1] - cy, nose[0] - cx)) % 360
        arm = "west" if 135 <= ang < 225 else "north" if 45 <= ang < 135 else "south" if 225 <= ang < 315 else "east"
        yaw = math.atan2(nxt[1] - nose[1], nxt[0] - nose[0])     # pointing away from the chowk
        if arm not in out or d < out[arm][3]:
            out[arm] = (nose[0], nose[1], yaw, d)
    return {k: v[:3] for k, v in out.items()}


def carriageway(ctx, arm):
    """The one-way carriageway that carries traffic AWAY from the chowk on an arm (India drives on the left)."""
    cx, cy = ctx.island_center
    best = None
    for r in ctx.roads:
        if not r["oneway"] or r["hw"] not in ("trunk", "primary") or r["tags"].get("junction") == "roundabout":
            continue
        c = list(r["line"].coords)
        (x0, y0), (x1, y1) = c[0], c[-1]
        d0, d1 = math.hypot(x0 - cx, y0 - cy), math.hypot(x1 - cx, y1 - cy)
        if not d1 > d0 or d0 > ctx.ring_r + 40:
            continue
        ang = math.degrees(math.atan2(y1 - cy, x1 - cx)) % 360
        a = "west" if 135 <= ang < 225 else "north" if 45 <= ang < 135 else "south" if 225 <= ang < 315 else "east"
        if a == arm and (best is None or d0 < best[0]):
            best = (d0, r)
    return best[1] if best else None
