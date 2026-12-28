"""
STEP 2 of 2 - build the city in Blender from data/scene.json (made by fetch_data.py).

Run headless:  blender -b -P scripts/build_city.py
Options after "--":  --no-render  --no-glb

Outputs (in output/):
  beed_shivaji_chowk_500m.blend   editable Blender scene (textures packed inside)
  beed_shivaji_chowk_500m.glb     game-ready model (Unity / Unreal / Godot / three.js)
  renders/*.png                   preview images
"""
import bpy
import bmesh
import json
import math
import os
import random
import sys
import time
from mathutils import Matrix, Vector

T0 = time.perf_counter()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TEX = os.path.join(DATA, "textures")
OUT = os.path.join(ROOT, "output")
NAME = "beed_shivaji_chowk_500m"
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
RND = random.Random(5)


def log(m):
    print(f"[{time.perf_counter() - T0:6.1f}s] {m}", flush=True)


with open(os.path.join(DATA, "scene.json"), encoding="utf-8") as f:
    SC = json.load(f)
SIZE = SC["meta"]["size_m"]
HALF = SIZE / 2
TER = SC["terrain"]
TN, TSTEP = TER["n"], TER["step"]
TOX, TOY = TER["origin"]
TZ = TER["z"]


def ground(x, y):
    fx = min(max((x - TOX) / TSTEP, 0.0), TN - 1.0001)
    fy = min(max((y - TOY) / TSTEP, 0.0), TN - 1.0001)
    i, j = int(fx), int(fy)
    u, v = fx - i, fy - j
    return (TZ[j][i] * (1 - u) * (1 - v) + TZ[j][i + 1] * u * (1 - v)
            + TZ[j + 1][i] * (1 - u) * v + TZ[j + 1][i + 1] * u * v)


def ortho_uv(x, y):
    return ((x + HALF) / SIZE, (y + HALF) / SIZE)


# ============================================================================= scene / collections
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.name = "Beed"
scene.unit_settings.system = "METRIC"
for k, v in SC["meta"].items():
    if isinstance(v, (int, float, str)):
        scene[f"geo_{k}"] = v


def collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or scene.collection).children.link(c)
    return c


COL_CITY = collection("Beed_500m")
COL = {n: collection(n, COL_CITY) for n in
       ("Terrain", "Buildings", "RoofProps", "Roads", "StreetFurniture", "Vehicles", "Trees", "Chowk", "Event_Decor")}
COL_GUIDE = collection("Guides")
COL_PROTO = collection("_Prototypes")


# ============================================================================= materials
def srgb(c):
    def ch(v):
        v /= 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return tuple(ch(v) for v in c)


def mat(name, rgb255, rough=0.8, metal=0.0, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    col = (*srgb(rgb255), 1.0)
    b.inputs["Base Color"].default_value = col
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = col
        b.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = col
    return m


def mat_image(name, path_or_img, rough=0.85):
    img = path_or_img if isinstance(path_or_img, bpy.types.Image) else bpy.data.images.load(path_or_img)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img
    t.location = (-400, 200)
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    return m


ortho_img = bpy.data.images.load(os.path.join(DATA, "ortho.jpg"))
ortho_img.name = "Satellite_Beed"
M_GROUND = mat_image("Ground_Satellite", ortho_img, 0.95)
M_ROOF = mat_image("Roof_Satellite", ortho_img, 0.8)


def tex_series(prefix, matname):
    out, k = [], 0
    while os.path.exists(os.path.join(TEX, f"{prefix}_{k}.png")):
        out.append(mat_image(f"{matname}_{k}", os.path.join(TEX, f"{prefix}_{k}.png"), 0.8))
        k += 1
    return out


M_FACADE = tex_series("facade", "Facade")
M_SHOP = tex_series("shop", "ShopFront")
M_HOARD = tex_series("hoarding", "Hoarding")
M_ROADSIGN = mat_image("RoadSign", os.path.join(TEX, "roadsign.png"), 0.6)

M = {k: mat(k, *v) for k, v in {
    "road": ((58, 58, 60), 0.92), "water": ((40, 70, 80), 0.05), "trunk": ((92, 70, 52), 0.9),
    "leaf0": ((64, 102, 46), 0.85), "leaf1": ((82, 118, 52), 0.85), "leaf2": ((52, 88, 44), 0.85),
    "parapet": ((205, 200, 188), 0.9), "tank": ((22, 22, 24), 0.5), "room": ((222, 214, 196), 0.9),
    "stone": ((206, 204, 198), 0.7), "stone_dark": ((150, 146, 140), 0.8), "bronze": ((168, 96, 50), 0.38, 0.85),
    "gold": ((232, 182, 70), 0.3, 1.0), "saffron": ((255, 120, 10), 0.7), "blue_flag": ((25, 50, 175), 0.7),
    "black_metal": ((18, 18, 20), 0.45, 0.6), "lawn": ((168, 150, 78), 0.95), "paver": ((190, 120, 112), 0.85),
    "kerb": ((170, 168, 160), 0.8), "pole": ((170, 170, 166), 0.6), "steel": ((140, 142, 145), 0.4, 0.8),
    "wire": ((15, 15, 15), 0.6), "lamp": ((255, 244, 210), 0.3, 0.0, 2.0), "glass": ((28, 34, 40), 0.15),
    "tyre": ((20, 20, 20), 0.9), "skin": ((150, 98, 70), 0.6), "hair": ((15, 12, 10), 0.6),
    "pants": ((45, 45, 60), 0.8), "shirt0": ((235, 235, 230), 0.8), "shirt1": ((70, 110, 170), 0.8),
    "shirt2": ((170, 60, 50), 0.8), "auto_yellow": ((245, 196, 20), 0.5), "auto_black": ((25, 25, 25), 0.5),
    "auto_green": ((30, 110, 50), 0.5), "khaki": ((165, 145, 100), 0.8), "car0": ((236, 236, 236), 0.35),
    "car1": ((170, 172, 176), 0.35, 0.5), "car2": ((160, 20, 25), 0.35), "car3": ((30, 50, 110), 0.35),
    "car4": ((30, 30, 32), 0.35), "truck_cab0": ((40, 80, 170), 0.5), "truck_cab1": ((230, 120, 20), 0.5),
    "truck_cab2": ((230, 230, 225), 0.5), "truck_body0": ((235, 190, 40), 0.7), "truck_body1": ((120, 80, 50), 0.8),
    "bus_red": ((180, 25, 20), 0.45), "bus_cream": ((240, 225, 180), 0.5), "lights_r": ((200, 10, 10), 0.4, 0, 1.0),
    "moto0": ((20, 20, 22), 0.4, 0.5), "moto1": ((150, 15, 20), 0.4, 0.5), "moto2": ((20, 50, 140), 0.4, 0.5),
    "board_back": ((120, 122, 125), 0.6, 0.5),
}.items()}


def make_obj(name, verts, faces, col, mats, uvs=None, mat_idx=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    if uvs is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", [c for uv in uvs for c in uv])
    for m in mats:
        me.materials.append(m)
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", mat_idx)
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.validate(clean_customdata=False)
    me.update()
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob


class Kit:
    """Builds one mesh out of many primitives (boxes, cylinders, spheres, quads)."""

    def __init__(self, name, mats):
        self.name, self.mats = name, list(mats)
        self.bm = bmesh.new()
        self.uv_quads = []

    def mi(self, m):
        if m not in self.mats:
            self.mats.append(m)
        return self.mats.index(m)

    def _tag(self, verts, m):
        i = self.mi(m)
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = i

    def box(self, c, size, m, rz=0.0, rot=None):
        R = rot if rot is not None else Matrix.Rotation(rz, 4, "Z")
        mtx = Matrix.Translation(c) @ R @ Matrix.Diagonal((*size, 1.0))
        self._tag(bmesh.ops.create_cube(self.bm, size=1.0, matrix=mtx)["verts"], m)

    def box_between(self, p0, p1, th, m):
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        if d.length < 1e-6:
            return
        R = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
        mtx = Matrix.Translation((p0 + p1) / 2) @ R @ Matrix.Diagonal((th, th, d.length, 1.0))
        self._tag(bmesh.ops.create_cube(self.bm, size=1.0, matrix=mtx)["verts"], m)

    def cyl(self, c, r, depth, m, axis="Z", segs=12, r2=None, rz=0.0):
        A = {"Z": Matrix.Identity(4), "X": Matrix.Rotation(math.pi / 2, 4, "Y"),
             "Y": Matrix.Rotation(math.pi / 2, 4, "X")}[axis]
        mtx = Matrix.Translation(c) @ Matrix.Rotation(rz, 4, "Z") @ A
        res = bmesh.ops.create_cone(self.bm, cap_ends=True, segments=segs, radius1=r,
                                    radius2=r if r2 is None else r2, depth=depth, matrix=mtx)
        self._tag(res["verts"], m)

    def sphere(self, c, r, m, scale=(1, 1, 1), segs=(10, 6)):
        mtx = Matrix.Translation(c) @ Matrix.Diagonal((*scale, 1.0))
        res = bmesh.ops.create_uvsphere(self.bm, u_segments=segs[0], v_segments=segs[1], radius=r, matrix=mtx)
        self._tag(res["verts"], m)

    def poly(self, pts, m):
        vs = [self.bm.verts.new(p) for p in pts]
        f = self.bm.faces.new(vs)
        f.material_index = self.mi(m)

    def mesh(self, smooth=False):
        me = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(me)
        self.bm.free()
        for m in self.mats:
            me.materials.append(m)
        if smooth:
            me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        return me

    def obj(self, col, smooth=False):
        ob = bpy.data.objects.new(self.name, self.mesh(smooth))
        col.objects.link(ob)
        return ob


def instance(me, name, col, x, y, z, rot_deg=0.0, s=1.0):
    ob = bpy.data.objects.new(name, me)
    ob.location = (x, y, z)
    ob.rotation_euler = (0, 0, math.radians(rot_deg))
    ob.scale = (s, s, s)
    col.objects.link(ob)
    return ob


# ============================================================================= terrain
n = TN
verts = [(TOX + i * TSTEP, TOY + j * TSTEP, TZ[j][i]) for j in range(n) for i in range(n)]
faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
make_obj("Terrain", verts, faces, COL["Terrain"], [M_GROUND],
         [ortho_uv(verts[vi][0], verts[vi][1]) for fc in faces for vi in fc], smooth=True)
log(f"terrain {n}x{n}")

# ============================================================================= buildings
BAY_W, FLOOR_H, SHOP_W, SHOP_H, PARAPET = 3.0, 3.2, 6.0, 3.6, 0.9
ROOF_Z = {}
for b in SC["buildings"]:
    rings = [b["outer"]] + b["holes"]
    gz = [ground(x, y) for x, y in b["outer"]]
    gmin, gmean = min(gz), sum(gz) / len(gz)
    z0, z1 = gmin - 0.3, gmean + b["h"]
    ROOF_Z[b["id"]] = z1
    shop = bool(b.get("shop")) and M_SHOP
    split = shop and b["h"] >= 4.8
    zg = gmean + SHOP_H
    has_par = b["h"] >= 5.0
    verts, faces, uvs, mats = [], [], [], []

    def quad(ax, ay, bx, by, za, zb, u0, u1, va, vb, mi, flip=False):
        vi = len(verts)
        verts.extend([(ax, ay, za), (bx, by, za), (bx, by, zb), (ax, ay, zb)])
        if flip:
            faces.append((vi + 1, vi, vi + 3, vi + 2))
            uvs.extend([(u1, va), (u0, va), (u0, vb), (u1, vb)])
        else:
            faces.append((vi, vi + 1, vi + 2, vi + 3))
            uvs.extend([(u0, va), (u1, va), (u1, vb), (u0, vb)])
        mats.append(mi)

    for ri, ring in enumerate(rings):
        d, m = 0.0, len(ring)
        for i in range(m):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % m]
            seg = math.hypot(bx - ax, by - ay)
            if seg < 1e-4:
                continue
            if shop and ri == 0 and split:
                quad(ax, ay, bx, by, z0, zg, d / SHOP_W, (d + seg) / SHOP_W, (z0 - gmean) / SHOP_H, 1.0, 2)
                quad(ax, ay, bx, by, zg, z1, d / BAY_W, (d + seg) / BAY_W, 0.0, (z1 - zg) / FLOOR_H, 0)
            elif shop and ri == 0:
                quad(ax, ay, bx, by, z0, z1, d / SHOP_W, (d + seg) / SHOP_W, (z0 - gmean) / SHOP_H, (z1 - gmean) / SHOP_H, 2)
            else:
                quad(ax, ay, bx, by, z0, z1, d / BAY_W, (d + seg) / BAY_W, (z0 - gmean) / FLOOR_H, (z1 - gmean) / FLOOR_H, 0)
            if has_par:
                quad(ax, ay, bx, by, z1, z1 + PARAPET, d / BAY_W, (d + seg) / BAY_W, 0.02, 0.30, 0)
                quad(ax, ay, bx, by, z1, z1 + PARAPET, 0, seg / BAY_W, 0.0, 0.3, 3, flip=True)
            d += seg
    roof_idx = {}
    for tri in b["roof"]:
        ids = []
        for x, y in tri:
            if (x, y) not in roof_idx:
                roof_idx[(x, y)] = len(verts)
                verts.append((x, y, z1))
            ids.append(roof_idx[(x, y)])
        faces.append(tuple(ids))
        uvs += [ortho_uv(x, y) for x, y in tri]
        mats.append(1)
    if not faces:
        continue
    ob = make_obj(f"Building_{b['id']:04d}", verts, faces, COL["Buildings"],
                  [M_FACADE[b["facade"] % len(M_FACADE)], M_ROOF,
                   M_SHOP[b["id"] % len(M_SHOP)] if M_SHOP else M_FACADE[0], M["parapet"]], uvs, mats)
    ob["height_m"] = b["h"]
    ob["source"] = b["src"]
    ob["shop_front"] = bool(shop)
log(f"buildings {len(COL['Buildings'].objects)}")

# rooftop stair rooms (mumty) + black water tanks
kit = Kit("Roof_Props", [M["room"], M["tank"]])
for x, y, ang, bi in SC.get("roof_rooms", []):
    z = ROOF_Z[bi]
    kit.box((x, y, z + 1.3), (3.0, 2.6, 2.6), M["room"], math.radians(ang))
    kit.box((x, y, z + 2.66), (3.3, 2.9, 0.12), M["parapet"], math.radians(ang))
for x, y, r, h, bi, on_room in SC.get("roof_tanks", []):
    z = ROOF_Z[bi] + (2.72 if on_room else 0.0)
    kit.cyl((x, y, z + h / 2), r, h, M["tank"], segs=14)
    kit.cyl((x, y, z + h + 0.06), r * 0.35, 0.12, M["tank"], segs=10)
kit.obj(COL["RoofProps"])
log(f"roof props: {len(SC.get('roof_rooms', []))} stair rooms, {len(SC.get('roof_tanks', []))} tanks")

# ============================================================================= roads / water
R_ = SC["roads"]
if R_["faces"]:
    make_obj("Roads", [(x, y, ground(x, y) + 0.08) for x, y in R_["verts"]], R_["faces"], COL["Roads"], [M["road"]],
             [(R_["verts"][vi][0] / 4.0, R_["verts"][vi][1] / 4.0) for fc in R_["faces"] for vi in fc], smooth=True)
W_ = SC["water"]
if W_["faces"]:
    lvl = min(ground(x, y) for x, y in W_["verts"]) - 0.3
    make_obj("Water", [(x, y, lvl) for x, y in W_["verts"]], W_["faces"], COL["Roads"], [M["water"]])
cv, ce = [], []
for c in SC["road_centerlines"]:
    base = len(cv)
    cv += [(x, y, ground(x, y) + 0.2) for x, y in c["pts"]]
    ce += [(base + i, base + i + 1) for i in range(len(c["pts"]) - 1)]
if cv:
    me = bpy.data.meshes.new("Road_Centerlines")
    me.from_pydata(cv, ce, [])
    COL_GUIDE.objects.link(bpy.data.objects.new("Road_Centerlines", me))
log("roads")

# ============================================================================= street furniture
# electric poles + sagging overhead wires
kit = Kit("Electric_Poles", [M["pole"], M["steel"]])
wires = Kit("Overhead_Wires", [M["wire"]])
for line in SC.get("pole_lines", []):
    tops = []
    for i, (x, y) in enumerate(line):
        a, b2 = line[max(i - 1, 0)], line[min(i + 1, len(line) - 1)]
        hd = math.atan2(b2[1] - a[1], b2[0] - a[0])
        z = ground(x, y)
        kit.cyl((x, y, z + 4.25), 0.13, 8.5, M["pole"], segs=8, r2=0.09)
        nx, ny = -math.sin(hd), math.cos(hd)
        kit.box((x, y, z + 8.0), (0.1, 1.7, 0.1), M["steel"], hd)
        tops.append([(x + nx * o, y + ny * o, z + 8.08) for o in (-0.75, 0.0, 0.75)])
    for t0, t1 in zip(tops, tops[1:]):
        for p0, p1 in zip(t0, t1):
            pts = []
            for k in range(9):
                t = k / 8
                pts.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t,
                            p0[2] + (p1[2] - p0[2]) * t - 0.55 * (1 - (2 * t - 1) ** 2)))
            for q0, q1 in zip(pts, pts[1:]):
                wires.box_between(q0, q1, 0.03, M["wire"])
kit.obj(COL["StreetFurniture"])
wires.obj(COL["StreetFurniture"])

# street lights (arm points to the road)
kit = Kit("Street_Lights", [M["pole"], M["lamp"]])
for x, y, ang in SC.get("street_lights", []):
    z = ground(x, y)
    a = math.radians(ang)
    kit.cyl((x, y, z + 4.5), 0.1, 9.0, M["pole"], segs=8, r2=0.07)
    kit.box_between((x, y, z + 8.8), (x + math.cos(a) * 1.8, y + math.sin(a) * 1.8, z + 9.1), 0.07, M["pole"])
    kit.box((x + math.cos(a) * 1.9, y + math.sin(a) * 1.9, z + 9.0), (0.7, 0.3, 0.12), M["lamp"], a)
kit.obj(COL["StreetFurniture"])

# hoardings and the bus-stand road sign around the chowk
for k, (x, y, ang, var) in enumerate(SC.get("hoardings", [])):
    z = ground(x, y)
    a = math.radians(ang)
    kit = Kit(f"Hoarding_{k}", [M["steel"], M["board_back"]])
    px, py = -math.sin(a), math.cos(a)            # board runs perpendicular to its facing direction
    for s in (-3.0, 3.0):
        kit.box((x + px * s, y + py * s, z + 3.6), (0.18, 0.18, 7.2), M["steel"], a)
    kit.box((x - math.cos(a) * 0.08, y - math.sin(a) * 0.08, z + 5.4), (0.12, 8.2, 3.6), M["board_back"], a)
    kit.obj(COL["StreetFurniture"])
    w, h, zc = 8.0, 3.5, z + 5.4
    fx, fy = x + math.cos(a) * 0.01, y + math.sin(a) * 0.01
    pts = [(fx - px * w / 2, fy - py * w / 2, zc - h / 2), (fx + px * w / 2, fy + py * w / 2, zc - h / 2),
           (fx + px * w / 2, fy + py * w / 2, zc + h / 2), (fx - px * w / 2, fy - py * w / 2, zc + h / 2)]
    make_obj(f"Hoarding_{k}_Face", pts, [(0, 1, 2, 3)], COL["StreetFurniture"],
             [M_HOARD[var % len(M_HOARD)]], [(0, 0), (1, 0), (1, 1), (0, 1)])
rs = SC.get("road_sign")
if rs:
    x, y, ang = rs
    z = ground(x, y)
    a = math.radians(ang)
    px, py = -math.sin(a), math.cos(a)
    kit = Kit("Road_Sign", [M["steel"], M["board_back"]])
    for s in (-1.1, 1.1):
        kit.cyl((x + px * s, y + py * s, z + 1.9), 0.05, 3.8, M["steel"], segs=8)
    kit.obj(COL["StreetFurniture"])
    fx, fy = x + math.cos(a) * 0.06, y + math.sin(a) * 0.06
    pts = [(fx - px * 1.4, fy - py * 1.4, z + 2.3), (fx + px * 1.4, fy + py * 1.4, z + 2.3),
           (fx + px * 1.4, fy + py * 1.4, z + 3.7), (fx - px * 1.4, fy - py * 1.4, z + 3.7)]
    make_obj("Road_Sign_Face", pts, [(0, 1, 2, 3)], COL["StreetFurniture"], [M_ROADSIGN], [(0, 0), (1, 0), (1, 1), (0, 1)])
log("street furniture")


# ============================================================================= vehicles (forward = +X)
def wheel(k, x, y, r, w=0.2):
    k.cyl((x, y, r), r, w, M["tyre"], axis="Y", segs=12)


def rider(k, x, shirt, seated_z=0.95):
    k.box((x, 0, seated_z), (0.5, 0.36, 0.22), M["pants"])
    k.box((x - 0.08, 0, seated_z + 0.38), (0.26, 0.42, 0.56), shirt)
    k.sphere((x - 0.04, 0, seated_z + 0.78), 0.11, M["skin"])
    k.sphere((x - 0.05, 0, seated_z + 0.84), 0.105, M["hair"], scale=(1, 1, 0.6))
    for s in (-1, 1):
        k.box_between((x - 0.06, s * 0.2, seated_z + 0.55), (x + 0.55, s * 0.32, seated_z + 0.12), 0.08, shirt)


def proto_moto(i, riding):
    k = Kit(f"Moto_{i}_{'ride' if riding else 'park'}", [M["tyre"]])
    body = M[f"moto{i % 3}"]
    for x in (-0.68, 0.68):
        wheel(k, x, 0, 0.3, 0.09)
    k.box((0, 0, 0.6), (1.1, 0.26, 0.3), body)
    k.box((0.22, 0, 0.82), (0.5, 0.3, 0.2), body)
    k.box((-0.3, 0, 0.84), (0.7, 0.28, 0.08), M["auto_black"])
    k.box_between((0.62, 0, 0.45), (0.55, 0, 1.0), 0.05, M["steel"])
    k.box((0.56, 0, 1.02), (0.06, 0.72, 0.04), M["steel"])
    k.sphere((0.7, 0, 0.9), 0.08, M["lamp"])
    if riding:
        rider(k, -0.15, M[f"shirt{i % 3}"])
    return k.mesh()


def proto_auto(i):
    k = Kit(f"Auto_{i}", [M["tyre"]])
    lower = M["auto_black"] if i % 2 == 0 else M["auto_green"]
    wheel(k, 1.05, 0, 0.23, 0.14)
    for y in (-0.58, 0.58):
        wheel(k, -0.75, y, 0.23, 0.16)
    k.box((-0.1, 0, 0.62), (2.3, 1.3, 0.6), lower)
    k.box((1.0, 0, 0.95), (0.35, 0.95, 1.2), M["auto_yellow"])
    k.box((0.95, 0, 1.45), (0.06, 0.85, 0.45), M["glass"])
    k.box((-0.2, 0, 1.68), (2.45, 1.38, 0.14), M["auto_yellow"])
    k.box((-1.25, 0, 1.15), (0.12, 1.32, 1.0), M["auto_black"])
    for y in (-0.62, 0.62):
        k.box((0.45, y, 1.25), (0.05, 0.05, 0.8), M["auto_black"])
    k.box((0.45, 0, 1.08), (0.3, 0.42, 0.5), M["khaki"])
    k.sphere((0.45, 0, 1.45), 0.11, M["skin"])
    return k.mesh()


def proto_car(i):
    k = Kit(f"Car_{i}", [M["tyre"]])
    body = M[f"car{i % 5}"]
    for x in (-1.35, 1.35):
        for y in (-0.78, 0.78):
            wheel(k, x, y, 0.31, 0.22)
    k.box((0, 0, 0.66), (4.2, 1.74, 0.62), body)
    k.box((-0.25, 0, 1.18), (2.25, 1.58, 0.46), M["glass"])
    k.box((-0.3, 0, 1.43), (1.95, 1.5, 0.06), body)
    for y in (-0.6, 0.6):
        k.box((2.1, y, 0.75), (0.04, 0.3, 0.14), M["lamp"])
        k.box((-2.1, y, 0.8), (0.04, 0.3, 0.14), M["lights_r"])
    return k.mesh()


def proto_pickup(i):
    k = Kit(f"Pickup_{i}", [M["tyre"]])
    for x in (-1.6, 1.5):
        for y in (-0.8, 0.8):
            wheel(k, x, y, 0.35, 0.24)
    k.box((1.1, 0, 1.05), (1.9, 1.75, 1.3), M["car0"])
    k.box((1.75, 0, 1.4), (0.6, 1.6, 0.5), M["glass"])
    k.box((-1.2, 0, 0.8), (2.5, 1.75, 0.7), M["car0"])
    k.box((-1.2, 0, 1.14), (2.3, 1.55, 0.05), M["auto_black"])
    return k.mesh()


def proto_truck(i):
    k = Kit(f"Truck_{i}", [M["tyre"]])
    for x in (2.5, -1.6, -2.6):
        for y in (-1.0, 1.0):
            wheel(k, x, y, 0.46, 0.3)
    k.box((0, 0, 0.62), (6.8, 1.5, 0.3), M["auto_black"])
    k.box((2.65, 0, 1.6), (1.7, 2.25, 2.2), M[f"truck_cab{i % 3}"])
    k.box((3.51, 0, 2.0), (0.04, 2.0, 0.8), M["glass"])
    k.box((-0.95, 0, 1.55), (5.2, 2.35, 1.7), M[f"truck_body{i % 2}"])
    k.box((-0.95, 0, 2.41), (5.0, 2.2, 0.04), M["auto_black"])
    return k.mesh()


def proto_bus(i):
    k = Kit(f"Bus_MSRTC_{i}", [M["tyre"]])
    for x in (3.6, -3.2):
        for y in (-1.1, 1.1):
            wheel(k, x, y, 0.5, 0.32)
    k.box((0, 0, 1.15), (11.0, 2.5, 1.5), M["bus_red"])
    k.box((0, 0, 1.95), (11.02, 2.52, 0.14), M["bus_cream"])
    k.box((0, 0, 2.42), (10.8, 2.46, 0.8), M["glass"])
    k.box((0, 0, 2.98), (11.0, 2.5, 0.32), M["bus_red"])
    k.box((5.51, 0, 2.3), (0.02, 2.2, 1.0), M["glass"])
    return k.mesh()


PROTOS = {"moto": [proto_moto(i, True) for i in range(3)], "moto_parked": [proto_moto(i, False) for i in range(3)],
          "auto": [proto_auto(i) for i in range(2)], "car": [proto_car(i) for i in range(5)],
          "pickup": [proto_pickup(0)], "truck": [proto_truck(i) for i in range(3)], "bus": [proto_bus(0)]}
SV = (36.0, -12.0)   # viewpoint of the reference Street View photo (east road, looking west)
for i, (x, y, hd, kind, var) in enumerate(SC.get("vehicles", [])):
    if math.hypot(x - SV[0], y - SV[1]) < 6.0:
        continue
    lst = PROTOS[kind]
    instance(lst[var % len(lst)], f"{kind}_{i:03d}", COL["Vehicles"], x, y, ground(x, y) + 0.08, hd)
log(f"vehicles {len(SC.get('vehicles', []))}")


# ============================================================================= trees
def tree_proto(i):
    k = Kit(f"TreeMesh_{i}", [M["trunk"], M[f"leaf{i}"]])
    k.cyl((0, 0, 1.5), 0.22, 3.0, M["trunk"], segs=6, r2=0.14)
    shapes = [((0, 0, 4.6), 2.6, (1, 1, 0.8)), ((0, 0, 4.4), 2.2, (1.2, 1.0, 0.75)), ((0, 0, 5.0), 2.9, (1, 1, 0.7))]
    loc, rad, sc = shapes[i]
    res = bmesh.ops.create_icosphere(k.bm, subdivisions=1, radius=rad,
                                     matrix=Matrix.Translation(loc) @ Matrix.Diagonal((*sc, 1.0)))
    k._tag(res["verts"], M[f"leaf{i}"])
    if i == 1:
        res = bmesh.ops.create_icosphere(k.bm, subdivisions=1, radius=1.6,
                                         matrix=Matrix.Translation((1.0, 0.4, 3.9)) @ Matrix.Diagonal((1, 1, 0.8, 1.0)))
        k._tag(res["verts"], M[f"leaf{i}"])
    return k.mesh()


TREES = [tree_proto(i) for i in range(3)]
for k, (x, y, s, var, rot) in enumerate(SC["trees"]):
    instance(TREES[var], f"Tree_{k:04d}", COL["Trees"], x, y, ground(x, y) - 0.1, rot, s)
log(f"trees {len(SC['trees'])}")

# ============================================================================= the chowk (reference: Street View, Oct 2026)
LM = SC["landmark"]
IR = LM.get("island_r") or 12.0
IR = IR if 6 < IR < 40 else 12.0
gz0 = ground(0, 0)
chowk = bpy.data.objects.new("Shivaji_Maharaj_Chowk", None)
chowk.empty_display_type = "PLAIN_AXES"
chowk.location = (0, 0, gz0)
COL["Chowk"].objects.link(chowk)


def parent(ob):
    ob.parent = chowk
    return ob


# island: kerb ring, dry lawn, pink paver circle + path
k = Kit("Chowk_Island", [M["kerb"], M["lawn"], M["paver"]])
segs = 96
ring_o, ring_i = IR - 0.1, IR - 0.5
for i in range(segs):
    a0, a1 = 2 * math.pi * i / segs, 2 * math.pi * (i + 1) / segs
    p = [(ring_o * math.cos(a0), ring_o * math.sin(a0)), (ring_o * math.cos(a1), ring_o * math.sin(a1)),
         (ring_i * math.cos(a1), ring_i * math.sin(a1)), (ring_i * math.cos(a0), ring_i * math.sin(a0))]
    k.poly([(*p[0], 0.35), (*p[1], 0.35), (*p[2], 0.35), (*p[3], 0.35)], M["kerb"])
    k.poly([(*p[1], 0.0), (*p[0], 0.0), (*p[0], 0.35), (*p[1], 0.35)], M["kerb"])
k.cyl((0, 0, 0.12), ring_i, 0.24, M["lawn"], segs=segs)
k.cyl((0, 0, 0.18), 6.8, 0.36, M["paver"], segs=64)
k.box((-(6.5 + ring_i) / 2, 0, 0.17), (ring_i - 6.3, 1.6, 0.34), M["paver"])
parent(k.obj(COL["Chowk"]))

# black iron railing around the island
k = Kit("Chowk_Railing", [M["black_metal"], M["gold"]])
fr = IR - 0.8
nb = int(2 * math.pi * fr / 0.14)
posts = []
for i in range(nb):
    a = 2 * math.pi * i / nb
    x, y = fr * math.cos(a), fr * math.sin(a)
    if i % 18 == 0:
        k.box((x, y, 0.24 + 0.72), (0.07, 0.07, 1.45), M["black_metal"], a)
        k.sphere((x, y, 1.74), 0.06, M["gold"])
        posts.append((x, y))
    else:
        k.box((x, y, 0.24 + 0.62), (0.022, 0.022, 1.24), M["black_metal"], a)
        k.cyl((x, y, 1.52), 0.025, 0.1, M["black_metal"], segs=4, r2=0.0)
for (x0, y0), (x1, y1) in zip(posts, posts[1:] + posts[:1]):
    for zr in (0.34, 1.42):
        k.box_between((x0, y0, zr), (x1, y1, zr), 0.04, M["black_metal"])
parent(k.obj(COL["Chowk"]))

# pedestal
k = Kit("Statue_Pedestal", [M["stone"], M["stone_dark"]])
k.box((0, 0, 0.55), (3.6, 4.8, 0.4), M["stone_dark"])
k.box((0, 0, 2.35), (2.7, 3.9, 3.2), M["stone"])
k.box((0, 0, 4.05), (3.0, 4.2, 0.2), M["stone_dark"])
k.box((0, 0, 4.22), (2.8, 4.0, 0.14), M["stone"])
parent(k.obj(COL["Chowk"]))
TOP = 4.29


def skin_object(name, pts, edges, root, material, scale=1.0, offset=(0, 0, 0)):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(p[0] * scale + offset[0], p[1] * scale + offset[1], p[2] * scale + offset[2]) for p, _ in pts], edges, [])
    ob = bpy.data.objects.new(name, me)
    COL["Chowk"].objects.link(ob)
    ob.modifiers.new("Skin", "SKIN")
    sv = me.skin_vertices[0].data
    for i, (_, r) in enumerate(pts):
        sv[i].radius = (r * scale, r * scale)
        sv[i].use_root = (i == root)
    sub = ob.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = sub.render_levels = 2
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me2 = bpy.data.meshes.new_from_object(ev)
    ob.modifiers.clear()
    ob.data = me2
    bpy.data.meshes.remove(me)
    me2.materials.clear()
    me2.materials.append(material)
    me2.polygons.foreach_set("use_smooth", [True] * len(me2.polygons))
    return ob


# equestrian statue: rearing horse + rider with raised sword (stylised, bronze)
S = 1.3
HORSE = [((-0.22, -0.75, 0.06), .07), ((-0.24, -0.95, 0.55), .08), ((-0.26, -0.7, 1.05), .15),
         ((0.22, -0.45, 0.06), .07), ((0.24, -0.7, 0.55), .08), ((0.26, -0.55, 1.05), .15),
         ((0, -0.85, 1.5), .36), ((0, -0.3, 1.85), .40), ((0, 0.25, 2.3), .36), ((0, 0.38, 2.68), .26),
         ((0, 0.6, 2.98), .2), ((0, 0.78, 3.3), .16), ((0, 0.86, 3.55), .13), ((0, 1.22, 3.42), .09),
         ((-0.2, 0.45, 2.15), .13), ((-0.22, 0.92, 2.1), .09), ((-0.22, 0.86, 1.62), .06),
         ((0.2, 0.45, 2.15), .13), ((0.22, 0.97, 2.42), .09), ((0.22, 1.06, 1.96), .06),
         ((0, -1.2, 1.45), .08), ((0, -1.45, 0.95), .07), ((0, -1.42, 0.42), .06), ((0, -1.32, 0.05), .08),
         ((0, 0.82, 3.76), .045)]
HORSE_E = [(0, 1), (1, 2), (2, 6), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12),
           (12, 13), (8, 14), (14, 15), (15, 16), (8, 17), (17, 18), (18, 19), (6, 20), (20, 21), (21, 22),
           (22, 23), (12, 24)]
RIDER = [((0, -0.25, 2.38), .17), ((0, -0.15, 2.62), .15), ((0, -0.05, 2.88), .18), ((0, 0.0, 3.08), .07),
         ((0, 0.02, 3.22), .11), ((-0.46, 0.08, 2.2), .08), ((-0.42, -0.02, 1.8), .065), ((0.46, 0.08, 2.2), .08),
         ((0.42, -0.02, 1.8), .065), ((0.2, -0.05, 2.95), .07), ((0.38, 0.05, 3.2), .06), ((0.42, 0.12, 3.5), .05),
         ((-0.2, -0.05, 2.95), .07), ((-0.3, 0.2, 2.8), .06), ((-0.15, 0.42, 2.75), .05)]
RIDER_E = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (0, 7), (7, 8), (2, 9), (9, 10), (10, 11),
           (2, 12), (12, 13), (13, 14)]
statue_parts = [skin_object("Statue_Horse", HORSE, HORSE_E, 7, M["bronze"], S, (0, 0, TOP)),
                skin_object("Statue_Rider", RIDER, RIDER_E, 1, M["bronze"], S, (0, 0, TOP))]
k = Kit("Statue_Details", [M["bronze"], M["gold"]])
k.sphere((0, 0.02 * S, TOP + 3.33 * S), 0.14 * S, M["bronze"], scale=(1, 1, 0.75))
k.box_between((0.42 * S, 0.12 * S, TOP + 3.5 * S), (0.5 * S, 0.32 * S, TOP + 4.55 * S), 0.045 * S, M["gold"])
k.box_between((0.36 * S, 0.1 * S, TOP + 3.52 * S), (0.5 * S, 0.14 * S, TOP + 3.5 * S), 0.05 * S, M["gold"])
statue_parts.append(k.obj(COL["Chowk"], smooth=True))
for ob in statue_parts:
    parent(ob)


# flags
def bhagwa(kit, px, py, ztop, L, H):
    """Saffron double-pennant (swallow-tail) flag on a pole at (px, py)."""
    pts = [(0, H), (L, 0.72 * H), (0.4 * L, 0.5 * H), (L, 0.22 * H), (0, 0)]
    c = (0, 0.5 * H)
    for (a, b) in zip(pts, pts[1:]):
        kit.poly([(px + c[0], py, ztop - H + c[1]), (px + a[0], py, ztop - H + a[1]), (px + b[0], py, ztop - H + b[1])], M["saffron"])


k = Kit("Chowk_Flag_Poles", [M["pole"], M["saffron"], M["lamp"]])
k.cyl((-5.0, 3.5, 12.0), 0.2, 24.0, M["pole"], segs=12, r2=0.11)
bhagwa(k, -4.9, 3.5, 23.8, 3.2, 2.1)
k.cyl((3.5, 5.5, 11.0), 0.22, 22.0, M["pole"], segs=12, r2=0.13)            # high-mast light
k.cyl((3.5, 5.5, 22.0), 0.9, 0.35, M["pole"], segs=16)
for i in range(6):
    a = 2 * math.pi * i / 6
    k.box((3.5 + 0.8 * math.cos(a), 5.5 + 0.8 * math.sin(a), 21.7), (0.35, 0.25, 0.3), M["lamp"], a)
k.cyl((2.6, -2.2, 3.6), 0.05, 7.2, M["pole"], segs=8)                       # small bhagwa next to statue
bhagwa(k, 2.65, -2.2, 7.1, 1.5, 1.0)
k.cyl((-2.4, -3.0, 4.0), 0.09, 8.0, M["pole"], segs=8)                      # CCTV pole
for s in (-1, 1):
    k.box((-2.4 + s * 0.25, -3.0, 7.7), (0.35, 0.16, 0.16), M["board_back"])
parent(k.obj(COL["Chowk"]))

# event decoration seen in Oct 2026: small blue flags along the railing + tall blue flag poles
k = Kit("Blue_Flags_Railing", [M["steel"], M["blue_flag"]])
nf = int(2 * math.pi * (IR - 1.1) / 1.3)
for i in range(nf):
    a = 2 * math.pi * i / nf + RND.uniform(-0.01, 0.01)
    x, y = (IR - 1.1) * math.cos(a), (IR - 1.1) * math.sin(a)
    k.cyl((x, y, 0.24 + 1.0), 0.012, 2.0, M["steel"], segs=4)
    tx, ty = -math.sin(a), math.cos(a)
    f = RND.uniform(-0.3, 0.3)
    k.poly([(x, y, 2.2), (x + (tx + f) * 0.5, y + (ty - f) * 0.5, 2.15), (x + (tx + f) * 0.5, y + (ty - f) * 0.5, 1.82),
            (x, y, 1.86)], M["blue_flag"])
ob = k.obj(COL["Event_Decor"])
ob.parent = chowk
for i, (x, y) in enumerate(SC.get("decor_poles", [])):
    k = Kit(f"Blue_Flag_Pole_{i}", [M["pole"], M["blue_flag"]])
    z = ground(x, y)
    k.cyl((x, y, z + 6.0), 0.1, 12.0, M["pole"], segs=8, r2=0.06)
    k.poly([(x, y, z + 11.9), (x + 1.9, y + 0.3, z + 11.7), (x + 1.9, y + 0.3, z + 10.5), (x, y, z + 10.6)], M["blue_flag"])
    k.obj(COL["Event_Decor"])
log(f"chowk: island r={IR:.1f} m, equestrian statue, railing ({nb} bars), flags")

# ============================================================================= lighting / world / cameras
world = bpy.data.worlds.new("Sky")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.42, 0.6, 0.92, 1)
bg.inputs["Strength"].default_value = 1.1
sun_d = bpy.data.lights.new("Sun", "SUN")
sun_d.energy = 4.5
sun_d.color = (1.0, 0.95, 0.88)
sun_d.angle = math.radians(1.5)
sun = bpy.data.objects.new("Sun", sun_d)
sun.rotation_euler = (math.radians(38), math.radians(8), math.radians(150))
scene.collection.objects.link(sun)


def camera(name, loc, target, lens=35, ortho=None):
    cd = bpy.data.cameras.new(name)
    cd.lens, cd.clip_start, cd.clip_end = lens, 0.1, 5000
    if ortho:
        cd.type, cd.ortho_scale = "ORTHO", ortho
    ob = bpy.data.objects.new(name, cd)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)
    return ob


sv = SV
cams = {
    "overview": (camera("Cam_Overview", (-300, -380, 260), (10, 10, 0), 32), (1600, 900)),
    "chowk": (camera("Cam_Chowk", (-17, -92, 20), (0, 0, 5), 30), (1600, 900)),
    "streetview": (camera("Cam_StreetView", (sv[0], sv[1], ground(*sv) + 2.5), (0, 0, ground(0, 0) + 5.0), 16), (1555, 787)),
    "top": (camera("Cam_Top", (0, 0, 400), (0, 0, 0), ortho=SIZE * 1.02), (1400, 1400)),
}
scene.camera = cams["overview"][0]
for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        scene.render.engine = eng
        break
    except TypeError:
        pass
try:
    scene.eevee.taa_render_samples = 32
except AttributeError:
    pass
try:
    scene.view_settings.view_transform = "AgX"
except TypeError:
    pass
for c in (COL_GUIDE, COL_PROTO):
    c.hide_render = True
for vl in scene.view_layers:
    for lc in vl.layer_collection.children:
        if lc.collection is COL_PROTO:
            lc.exclude = True

# ============================================================================= save / export / render
os.makedirs(os.path.join(OUT, "renders"), exist_ok=True)
for im in bpy.data.images:
    if im.source == "FILE" and not im.packed_file:
        im.pack()
blend = os.path.join(OUT, NAME + ".blend")
bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
log(f"saved {blend}")

if "--no-glb" not in ARGV:
    bpy.ops.object.select_all(action="DESELECT")
    for c in COL.values():
        for ob in c.objects:
            ob.select_set(True)
    glb = os.path.join(OUT, NAME + ".glb")
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True)
    log(f"exported {glb} ({os.path.getsize(glb) / 1e6:.1f} MB)")

if "--no-render" not in ARGV:
    for key, (cam, res) in cams.items():
        scene.camera = cam
        scene.render.resolution_x, scene.render.resolution_y = res
        scene.render.filepath = os.path.join(OUT, "renders", f"{key}.png")
        bpy.ops.render.render(write_still=True)
        log(f"rendered {key}")
    scene.camera = cams["overview"][0]
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    bpy.ops.wm.save_mainfile()
log("done")
