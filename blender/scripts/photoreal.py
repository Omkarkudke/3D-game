"""
STEP 3 (optional) - photoreal upgrade of output/beed_shivaji_chowk_500m.blend (made by build_city.py).

* Cycles path tracing on the GPU (OptiX / CUDA), denoised
* physical sky (multiple scattering, dusty haze) + sun
* Poly Haven CC0 PBR materials: plaster walls with grime, worn asphalt, dry ground, withered grass,
  brick pavers, concrete  (download with scripts/fetch_assets.py)
* real 3D windows on every facade: frames, glass, chajja sunshades, sills, iron grills
* real tree model (Poly Haven jacaranda) instead of low-poly trees
* real rearing-horse sculpture (Poly Haven) in bronze for the Shivaji Maharaj statue
* bevelled vehicles, clear-coat car paint

Run:  blender -b -P scripts/photoreal.py                      (full quality)
      blender -b -P scripts/photoreal.py -- --test            (fast low-res check)
      options: --samples N   --cams streetview,chowk,statue,overview   --res 0.5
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
ASSETS = os.path.join(DATA, "assets")
OUT = os.path.join(ROOT, "output")
BASE = os.path.join(OUT, "beed_shivaji_chowk_500m.blend")
NAME = "beed_shivaji_chowk_500m_photoreal"
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default):
    return ARGV[ARGV.index(name) + 1] if name in ARGV else default


TEST = "--test" in ARGV
SAMPLES = int(arg("--samples", 16 if TEST else 128))
CAMS = arg("--cams", "streetview,statue" if TEST else "streetview,chowk,statue,overview").split(",")
RES = float(arg("--res", 0.4 if TEST else 1.0))
RND = random.Random(9)


def log(m):
    print(f"[{time.perf_counter() - T0:6.1f}s] {m}", flush=True)


bpy.ops.wm.open_mainfile(filepath=BASE)
scene = bpy.context.scene
with open(os.path.join(DATA, "scene.json"), encoding="utf-8") as f:
    SC = json.load(f)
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


def srgb(c):
    def ch(v):
        v /= 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return tuple(ch(v) for v in c)


# ============================================================================= render engine
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
dev_type = None
for t in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = t
        prefs.get_devices()
        if any(d.type == t for d in prefs.devices):
            dev_type = t
            break
    except TypeError:
        pass
for d in prefs.devices:
    d.use = (d.type == dev_type)
cy = scene.cycles
cy.device = "GPU" if dev_type else "CPU"
cy.samples = SAMPLES
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.03
cy.use_denoising = True
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 6, 3, 3
cy.transparent_max_bounces = 24
cy.caustics_reflective = cy.caustics_refractive = False
cy.blur_glossy = 1.0
for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = look
        break
    except TypeError:
        pass
log(f"Cycles on {cy.device} ({dev_type}), {SAMPLES} samples")

# ============================================================================= sky + sun
world = scene.world
nt = world.node_tree
nt.nodes.clear()
sky = nt.nodes.new("ShaderNodeTexSky")
sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_disc = False
sky.sun_elevation = math.radians(55)
sky.sun_rotation = math.radians(200)
sky.altitude = 500
sky.air_density, sky.aerosol_density, sky.ozone_density = 1.0, 3.5, 1.0
bg = nt.nodes.new("ShaderNodeBackground")
bg.inputs["Strength"].default_value = float(arg("--sky", 0.35))
wout = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(sky.outputs[0], bg.inputs[0])
nt.links.new(bg.outputs[0], wout.inputs["Surface"])
sun = bpy.data.objects.get("Sun")
sun.data.energy = float(arg("--sun", 4.0))
sun.data.color = (1.0, 0.95, 0.88)
sun.data.angle = math.radians(0.53)
sun.rotation_euler = (math.radians(35), 0, math.radians(20))   # sun high in the SSE, like the Oct photo

# ============================================================================= PBR materials
IMG_CACHE = {}


def img(path, noncolor=False):
    key = (path, noncolor)
    if key not in IMG_CACHE:
        im = bpy.data.images.load(path, check_existing=True)
        if noncolor:
            im.colorspace_settings.name = "Non-Color"
        IMG_CACHE[key] = im
    return IMG_CACHE[key]


def mix_rgb(nt, blend, a, b, fac=1.0):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type, n.blend_type = "RGBA", blend
    n.inputs[0].default_value = fac
    socks = [s for s in n.inputs if s.type == "RGBA"]
    for s, val in zip(socks, (a, b)):
        if isinstance(val, bpy.types.NodeSocket):
            nt.links.new(val, s)
        else:
            s.default_value = (*val, 1.0)
    return [s for s in n.outputs if s.type == "RGBA"][0]


def pbr(m, tid, scale=1.0, coords="OBJECT", tint=None, grime=False, nstr=1.0, rough_mul=1.0, base_img=None, base_gain=2.2,
        dust=0.0):
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    out = t.nodes.new("ShaderNodeOutputMaterial")
    bsdf = t.nodes.new("ShaderNodeBsdfPrincipled")
    t.links.new(bsdf.outputs[0], out.inputs[0])
    tc = t.nodes.new("ShaderNodeTexCoord")
    mp = t.nodes.new("ShaderNodeMapping")
    t.links.new(tc.outputs["UV" if coords == "UV" else "Object"], mp.inputs["Vector"])
    mp.inputs["Scale"].default_value = scale if isinstance(scale, tuple) else (scale, scale, scale)
    d = os.path.join(ASSETS, "textures", tid)
    td, tr, tn = (t.nodes.new("ShaderNodeTexImage") for _ in range(3))
    td.image, tr.image, tn.image = img(os.path.join(d, "diff.jpg")), img(os.path.join(d, "rough.jpg"), True), img(os.path.join(d, "nor.jpg"), True)
    for n_ in (td, tr, tn):
        t.links.new(mp.outputs[0], n_.inputs[0])
        if coords == "OBJECT":               # tri-planar: no streaks on vertical faces
            n_.projection, n_.projection_blend = "BOX", 0.25
    col = td.outputs["Color"]
    if base_img is not None:                      # satellite colour x texture detail
        ti = t.nodes.new("ShaderNodeTexImage")
        ti.image = base_img
        t.links.new(tc.outputs["UV"], ti.inputs[0])
        col = mix_rgb(t, "MULTIPLY", ti.outputs["Color"], col)
        hs = t.nodes.new("ShaderNodeHueSaturation")
        hs.inputs["Value"].default_value = base_gain
        t.links.new(col, hs.inputs["Color"])
        col = hs.outputs["Color"]
    if tint:
        col = mix_rgb(t, "MULTIPLY", col, tint)
    if dust:                                   # patchy dry-soil dust (Marathwada roads)
        nd = t.nodes.new("ShaderNodeTexNoise")
        nd.inputs["Scale"].default_value = 0.08
        nd.inputs["Detail"].default_value = 6.0
        t.links.new(tc.outputs["Object"], nd.inputs["Vector"])
        rd = t.nodes.new("ShaderNodeValToRGB")
        rd.color_ramp.elements[0].position, rd.color_ramp.elements[1].position = 0.45, 0.68
        rd.color_ramp.elements[1].color = (dust, dust, dust, 1)
        rd.color_ramp.elements[0].color = (0.08, 0.08, 0.08, 1)
        t.links.new(nd.outputs["Fac"], rd.inputs["Fac"])
        mx = t.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        t.links.new(rd.outputs["Color"], mx.inputs[0])
        rgba_in = [s for s in mx.inputs if s.type == "RGBA"]
        t.links.new(col, rgba_in[0])
        rgba_in[1].default_value = (*srgb((150, 128, 104)), 1)
        col = [s for s in mx.outputs if s.type == "RGBA"][0]
    if grime:
        nz = t.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 0.45
        nz.inputs["Detail"].default_value = 8.0
        t.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        ramp = t.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.42, (0.72, 0.7, 0.66, 1)
        ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.62, (1, 1, 1, 1)
        t.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        col = mix_rgb(t, "MULTIPLY", col, ramp.outputs["Color"])
        if coords == "UV":                         # dust / rain stains near the ground
            sep = t.nodes.new("ShaderNodeSeparateXYZ")
            t.links.new(tc.outputs["UV"], sep.inputs[0])
            mr = t.nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -0.15, 0.7
            mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.68, 1.0
            t.links.new(sep.outputs["Y"], mr.inputs["Value"])
            col = mix_rgb(t, "MULTIPLY", col, mr.outputs["Result"])
    t.links.new(col, bsdf.inputs["Base Color"])
    if rough_mul != 1.0:
        mm = t.nodes.new("ShaderNodeMath")
        mm.operation, mm.inputs[1].default_value = "MULTIPLY", rough_mul
        t.links.new(tr.outputs["Color"], mm.inputs[0])
        t.links.new(mm.outputs[0], bsdf.inputs["Roughness"])
    else:
        t.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
    nm = t.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = nstr
    t.links.new(tn.outputs["Color"], nm.inputs["Color"])
    t.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def principled(m, **vals):
    b = m.node_tree.nodes.get("Principled BSDF") or next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    for k, v in vals.items():
        b.inputs[k].default_value = v
    return m


MAT = bpy.data.materials
PALETTE = [(236, 232, 220), (240, 222, 178), (244, 236, 160), (236, 190, 176), (190, 220, 232),
           (200, 228, 196), (206, 206, 204), (222, 170, 130), (248, 248, 244), (176, 196, 222)]
ortho = bpy.data.images.get("Satellite_Beed")
for k, c in enumerate(PALETTE):
    if MAT.get(f"Facade_{k}"):
        pbr(MAT[f"Facade_{k}"], "white_plaster_rough_01", (1.5, 1.6, 1.0), "UV", srgb(c), grime=True, nstr=0.6)
pbr(MAT["Ground_Satellite"], "dry_ground_01", 0.3, "OBJECT", base_img=ortho, base_gain=2.0, nstr=0.8)
pbr(MAT["Roof_Satellite"], "concrete_pavement", 0.25, "OBJECT", base_img=ortho, base_gain=1.8, nstr=0.5)
pbr(MAT["road"], "worn_asphalt", 0.22, "OBJECT", tint=(0.85, 0.85, 0.85), nstr=0.8, dust=0.8)
pbr(MAT["lawn"], "withered_grass", 0.45, "OBJECT", nstr=1.0)
pbr(MAT["paver"], "red_brick_pavers", 0.7, "OBJECT", nstr=0.8)
pbr(MAT["kerb"], "concrete_pavement", 0.6, "OBJECT", tint=(0.9, 0.9, 0.88))
pbr(MAT["stone"], "white_plaster_rough_01", 0.6, "OBJECT", tint=(0.86, 0.85, 0.82), grime=True, nstr=0.5)
pbr(MAT["stone_dark"], "concrete_pavement", 0.6, "OBJECT", tint=(0.62, 0.6, 0.57))
pbr(MAT["parapet"], "white_plaster_rough_01", 0.6, "OBJECT", tint=(0.85, 0.82, 0.76), grime=True, nstr=0.5)
pbr(MAT["room"], "white_plaster_rough_01", 0.6, "OBJECT", tint=(0.9, 0.86, 0.76), grime=True, nstr=0.5)
pbr(MAT["pole"], "concrete_pavement", 0.8, "OBJECT", tint=(0.8, 0.8, 0.78))
principled(MAT["bronze"], **{"Base Color": (0.16, 0.095, 0.05, 1), "Metallic": 1.0, "Roughness": 0.42})   # dark patina
principled(MAT["glass"], **{"Base Color": (0.015, 0.018, 0.022, 1), "Roughness": 0.04, "Metallic": 0.0})
principled(MAT["tyre"], **{"Roughness": 0.85})
principled(MAT["black_metal"], **{"Roughness": 0.45, "Metallic": 0.7})
for k in range(5):
    principled(MAT[f"car{k}"], **{"Coat Weight": 1.0, "Coat Roughness": 0.05, "Roughness": 0.35})
for k in ("auto_yellow", "auto_black", "auto_green", "bus_red", "bus_cream", "truck_cab0", "truck_cab1", "truck_cab2"):
    principled(MAT[k], **{"Coat Weight": 0.6, "Roughness": 0.45})
log("materials: Poly Haven PBR")

# ============================================================================= 3D windows on facades
M_FRAME = bpy.data.materials.new("Window_Frame")
M_FRAME.use_nodes = True
principled(M_FRAME, **{"Base Color": (*srgb((214, 212, 204)), 1), "Roughness": 0.5})
M_CHAJJA = bpy.data.materials.new("Chajja_Concrete")
pbr(M_CHAJJA, "white_plaster_rough_01", 0.8, "OBJECT", tint=(0.8, 0.78, 0.72), grime=True, nstr=0.4)
M_GLASS, M_GRILL = MAT["glass"], MAT["black_metal"]

mats_w = [M_GLASS, M_FRAME, M_CHAJJA, M_GRILL]
WV, WF, WM = [], [], []                         # plain arrays: bmesh ops get slower as a mesh grows
CUBE = [(-.5, -.5, -.5), (.5, -.5, -.5), (.5, .5, -.5), (-.5, .5, -.5),
        (-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5)]
CUBE_F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def wbox(c, size, mi, rz):
    cr, sr = math.cos(rz), math.sin(rz)
    base = len(WV)
    for x, y, z in CUBE:
        x, y, z = x * size[0], y * size[1], z * size[2]
        WV.append((c[0] + x * cr - y * sr, c[1] + x * sr + y * cr, c[2] + z))
    for f in CUBE_F:
        WF.append((base + f[0], base + f[1], base + f[2], base + f[3]))
        WM.append(mi)


nwin = 0
for b in SC["buildings"]:
    ring = b["outer"]
    if b["h"] < 2.8:
        continue
    gz = [ground(x, y) for x, y in ring]
    gmean = sum(gz) / len(gz)
    z1 = gmean + b["h"]
    zstart = gmean + (3.6 if b.get("shop") else 0.0)
    grill_bldg = RND.random() < 0.45
    for i in range(len(ring)):
        ax, ay = ring[i]
        bx, by = ring[(i + 1) % len(ring)]
        dx, dy = bx - ax, by - ay
        seg = math.hypot(dx, dy)
        if seg < 2.2:
            continue
        ux, uy = dx / seg, dy / seg
        nx, ny = uy, -ux                                   # outward normal (ring is counter-clockwise)
        rz = math.atan2(uy, ux)
        nb = max(1, int(seg // 3.0))
        f = 0
        while zstart + f * 3.2 + 2.5 <= z1:
            zf = zstart + f * 3.2
            w, h = 1.2, 1.35
            zc = zf + 0.95 + h / 2
            for j in range(nb):
                t = (j + 0.5) * seg / nb
                cx, cy = ax + ux * t, ay + uy * t
                P = lambda off, along=0.0, z=zc: (cx + ux * along + nx * off, cy + uy * along + ny * off, z)
                wbox(P(0.012), (w, 0.02, h), 0, rz)
                for zz in (zc - h / 2, zc + h / 2):
                    wbox(P(0.03, 0, zz), (w + 0.12, 0.06, 0.07), 1, rz)
                for s in (-w / 2, w / 2, 0.0):
                    wbox(P(0.03, s), (0.06, 0.06, h), 1, rz)
                wbox(P(0.28, 0, zc + h / 2 + 0.2), (w + 0.6, 0.56, 0.08), 2, rz)
                wbox(P(0.07, 0, zc - h / 2 - 0.06), (w + 0.25, 0.14, 0.06), 2, rz)
                if grill_bldg:
                    for s in (-0.45, -0.27, -0.09, 0.09, 0.27, 0.45):
                        wbox(P(0.1, s), (0.018, 0.018, h - 0.05), 3, rz)
                    for zz in (zc - 0.25, zc + 0.25):
                        wbox(P(0.1, 0, zz), (w - 0.05, 0.018, 0.018), 3, rz)
                nwin += 1
            f += 1
me = bpy.data.meshes.new("Facade_Windows")
me.from_pydata(WV, [], WF)
for m in mats_w:
    me.materials.append(m)
me.polygons.foreach_set("material_index", WM)
me.update()
ob = bpy.data.objects.new("Facade_Windows", me)
bpy.data.collections["Buildings"].objects.link(ob)
log(f"3D windows: {nwin} ({len(me.polygons)} faces)")


# ============================================================================= real trees
def import_gltf(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    proto = bpy.data.collections.get("_Prototypes")
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        proto.objects.link(o)
    return [o for o in new if o.type == "MESH"]


jac = import_gltf(os.path.join(ASSETS, "models", "jacaranda_tree", "jacaranda_tree.gltf"))[0]
jac.data.name = "Jacaranda_Mesh"
trees = sorted(bpy.data.collections["Trees"].objects, key=lambda o: o.name)
kept, grid = [], {}
for o in trees:
    x, y = o.location.x, o.location.y
    k = (int(x // 9), int(y // 9))
    if any(math.hypot(px - x, py - y) < 8.5 for dx in (-1, 0, 1) for dy in (-1, 0, 1)
           for px, py in grid.get((k[0] + dx, k[1] + dy), [])):
        bpy.data.objects.remove(o)
        continue
    grid.setdefault(k, []).append((x, y))
    kept.append(o)
for o in kept:
    s = o.scale.x * 0.46
    o.data = jac.data
    o.scale = (s, s, s)
    o.location.z -= 0.05
    o.display_type = "BOUNDS"
for me_ in [m for m in bpy.data.meshes if m.name.startswith("TreeMesh_") and m.users == 0]:
    bpy.data.meshes.remove(me_)
log(f"trees: {len(kept)} jacaranda instances (thinned from {len(trees)})")

# ============================================================================= statue: real rearing horse in bronze
chowk = bpy.data.objects["Shivaji_Maharaj_Chowk"]
TOP = 4.29
horse = import_gltf(os.path.join(ASSETS, "models", "horse_statue_01", "horse_statue_01.gltf"))[0]
hm = horse.data
if hm.shape_keys:                      # the model ships shape keys; the render reads them, not .co
    horse.shape_key_clear()
hm.transform(horse.matrix_world)
horse.matrix_world = Matrix.Identity(4)
base_idx = [i for i, m in enumerate(hm.materials) if m and "base" in m.name.lower()]
bmh = bmesh.new()
bmh.from_mesh(hm)
bmesh.ops.delete(bmh, geom=[f for f in bmh.faces if f.material_index in base_idx], context="FACES")
bmesh.ops.delete(bmh, geom=[v for v in bmh.verts if not v.link_faces], context="VERTS")
bmh.to_mesh(hm)
bmh.free()
vs = [v.co.copy() for v in hm.vertices]
zmin, zmax = min(v.z for v in vs), max(v.z for v in vs)
xmid = (min(v.x for v in vs) + max(v.x for v in vs)) / 2
ymid = (min(v.y for v in vs) + max(v.y for v in vs)) / 2
top = sorted(vs, key=lambda v: v.z)[-max(10, len(vs) // 40):]
head_x = sum(v.x for v in top) / len(top)
rot = Matrix.Rotation(math.radians(90 if head_x > xmid else -90), 4, "Z")   # head -> +Y (pedestal long axis)
s = 3.6 / (zmax - zmin)
hm.transform(Matrix.Translation((0, 0, TOP)) @ Matrix.Scale(s, 4) @ rot @ Matrix.Translation((-xmid, -ymid, -zmin)))
hm.materials.clear()
hm.materials.append(MAT["bronze"])
hm.polygons.foreach_set("use_smooth", [True] * len(hm.polygons))
for c in list(horse.users_collection):
    c.objects.unlink(horse)
bpy.data.collections["Chowk"].objects.link(horse)
horse.name = "Statue_Horse_Bronze"
horse.parent = chowk
old = bpy.data.objects.get("Statue_Horse")
if old:
    bpy.data.objects.remove(old)
# saddle point: top of the back, in the middle of the horse's length
vs = [v.co for v in hm.vertices]
y0, y1 = min(v.y for v in vs), max(v.y for v in vs)
slab = [v for v in vs if y0 + 0.36 * (y1 - y0) <= v.y <= y0 + 0.52 * (y1 - y0) and abs(v.x) < 0.25]
saddle = Vector((0, sum(v.y for v in slab) / len(slab), max(v.z for v in slab) - 0.12)) if slab else Vector((0, 0, TOP + 1.8))
hip_old = Vector((0, -0.25 * 1.3, TOP + 2.38 * 1.3))
for n_ in ("Statue_Rider", "Statue_Details"):
    o = bpy.data.objects.get(n_)
    if o:
        o.location = saddle - hip_old
log(f"statue: Poly Haven rearing horse {s * (zmax - zmin):.1f} m, rider at saddle {tuple(round(v, 2) for v in saddle)}")

# ============================================================================= vehicles: rounded edges
nveh = 0
for me_ in bpy.data.meshes:
    if me_.name.startswith(("Car_", "Auto_", "Pickup_", "Truck_", "Bus_MSRTC_", "Moto_")):
        b_ = bmesh.new()
        b_.from_mesh(me_)
        bmesh.ops.bevel(b_, geom=list(b_.edges), offset=0.03, offset_type="OFFSET", segments=2,
                        profile=0.5, affect="EDGES", clamp_overlap=True)
        b_.to_mesh(me_)
        b_.free()
        nveh += 1
log(f"vehicles: {nveh} prototypes bevelled")
# keep the Street View foreground clear: simple vehicle shapes up close spoil the photo look
sv = bpy.data.objects["Cam_StreetView"].location
near = [o for o in bpy.data.collections["Vehicles"].all_objects
        if o.parent is None and math.hypot(o.location.x - sv.x, o.location.y - sv.y) < 15.0]
for o in near:
    for ch in o.children_recursive:
        bpy.data.objects.remove(ch)
    bpy.data.objects.remove(o)
log(f"vehicles: removed {len(near)} within 15 m of the Street View camera")

# ============================================================================= cameras / render
cams = {"streetview": ("Cam_StreetView", (1555, 787)), "chowk": ("Cam_Chowk", (1600, 900)),
        "overview": ("Cam_Overview", (1600, 900))}
cd = bpy.data.cameras.new("Cam_Statue")
cd.lens, cd.clip_end = 40, 3000
cs = bpy.data.objects.new("Cam_Statue", cd)
gz0 = chowk.location.z
cs.location = (13.0, -2.0, gz0 + 2.2)          # 3/4 profile; keeps the high-mast out of frame
cs.rotation_euler = (Vector((0, 0, gz0 + 6.2)) - cs.location).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(cs)
cams["statue"] = ("Cam_Statue", (1200, 1200))

bpy.ops.file.make_paths_relative()
blend = os.path.join(OUT, NAME + (".test" if TEST else "") + ".blend")
bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
log(f"saved {blend}")

os.makedirs(os.path.join(OUT, "renders"), exist_ok=True)
for key in CAMS:
    if key not in cams:
        continue
    cname, (rx, ry) = cams[key]
    scene.camera = bpy.data.objects[cname]
    scene.render.resolution_x, scene.render.resolution_y = int(rx * RES), int(ry * RES)
    scene.render.resolution_percentage = 100
    scene.render.filepath = os.path.join(OUT, "renders", f"photoreal_{key}{'_test' if TEST else ''}.png")
    t = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    log(f"rendered {key} {scene.render.resolution_x}x{scene.render.resolution_y} in {time.perf_counter() - t:.0f}s")
scene.camera = bpy.data.objects["Cam_StreetView"]
bpy.ops.wm.save_mainfile()
log("done")
