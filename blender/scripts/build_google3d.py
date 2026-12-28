"""
Build the Google Photorealistic 3D mesh (from fetch_google_3d.py) into a Blender scene:
import tiles -> rotate to local East/North/Up -> join -> crop to the square -> ground at z=0
-> save .blend, export .glb, render previews.

Run:  blender -b -P scripts/build_google3d.py      (options after "--":  --no-render  --no-glb)
"""
import bpy
import bmesh
import glob
import json
import math
import os
import sys
import time
from mathutils import Matrix, Vector

T0 = time.perf_counter()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "data", "google3d")
OUT = os.path.join(ROOT, "output")
NAME = "beed_google3d_500m"
ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if "--src" in ARGV:                       # e.g. -- --src C:/path/to/tiles --name paris_test
    G = ARGV[ARGV.index("--src") + 1]
if "--name" in ARGV:
    NAME = ARGV[ARGV.index("--name") + 1]


def log(m):
    print(f"[{time.perf_counter() - T0:6.1f}s] {m}", flush=True)


with open(os.path.join(G, "meta.json"), encoding="utf-8") as f:
    META = json.load(f)
HALF = META["size_m"] / 2

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.name = "Beed_Google3D"
scene["attribution"] = META["attribution"]

files = sorted(glob.glob(os.path.join(G, "tile_*.glb")))
for i, f in enumerate(files):
    bpy.ops.import_scene.gltf(filepath=f)
    if i % 50 == 0:
        log(f"imported {i + 1}/{len(files)}")
log(f"imported {len(files)} tiles")

enu = Matrix(META["enu_rows"]).to_4x4()
meshes = [o for o in scene.objects if o.type == "MESH"]
for o in meshes:
    o.data.transform(enu @ o.matrix_world)       # bake ECEF-centred -> local ENU into the vertices
for o in list(scene.objects):
    if o.type != "MESH":
        bpy.data.objects.remove(o)
for o in meshes:
    o.parent = None
    o.matrix_world = Matrix.Identity(4)

col = bpy.data.collections.new("Google3D_Beed")
scene.collection.children.link(col)
for o in meshes:
    for c in o.users_collection:
        c.objects.unlink(o)
    col.objects.link(o)

with bpy.context.temp_override(active_object=meshes[0], object=meshes[0],
                               selected_objects=meshes, selected_editable_objects=meshes):
    bpy.ops.object.join()
city = meshes[0]
city.name = "Google3D_Beed_500m"
log(f"joined: {len(city.data.vertices)} verts, {len(city.data.polygons)} faces, {len(city.data.materials)} materials")

# crop to the square
bm = bmesh.new()
bm.from_mesh(city.data)
for co, no in (((HALF, 0, 0), (1, 0, 0)), ((-HALF, 0, 0), (-1, 0, 0)),
               ((0, HALF, 0), (0, 1, 0)), ((0, -HALF, 0), (0, -1, 0))):
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                           plane_co=co, plane_no=no, clear_outer=True)
# ground level = low percentile of the ring road around the statue
ring = sorted(v.co.z for v in bm.verts if 12 < math.hypot(v.co.x, v.co.y) < 35)
z0 = ring[int(len(ring) * 0.2)] if ring else 0.0
bmesh.ops.translate(bm, verts=bm.verts[:], vec=(0, 0, -z0))
bm.to_mesh(city.data)
bm.free()
city.data.update()
log(f"cropped to {HALF * 2:.0f} m square, ground offset {z0:.1f} m, {len(city.data.polygons)} faces")

# photogrammetry already contains lighting -> show textures unlit (looks like Google Earth)
for m in city.data.materials:
    if not m or not m.use_nodes:
        continue
    nt = m.node_tree
    tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if tex and out:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

world = bpy.data.worlds.new("Sky")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.62, 0.74, 0.92, 1)

marker = bpy.data.objects.new("Shivaji_Maharaj_Statue_Location", None)
marker.empty_display_type = "SINGLE_ARROW"
marker.empty_display_size = 12
scene.collection.objects.link(marker)


def camera(name, loc, target, lens=35, ortho=None):
    cd = bpy.data.cameras.new(name)
    cd.lens, cd.clip_start, cd.clip_end = lens, 0.5, 5000
    if ortho:
        cd.type, cd.ortho_scale = "ORTHO", ortho
    ob = bpy.data.objects.new(name, cd)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)
    return ob


cams = {"overview": camera("Cam_Overview", (-300, -380, 260), (10, 10, 0), 32),
        "chowk": camera("Cam_Chowk", (-17, -92, 20), (0, 0, 5), 30),
        "street": camera("Cam_Street", (-12, -45, 2.0), (0, 0, 4), 24),
        "top": camera("Cam_Top", (0, 0, 600), (0, 0, 0), ortho=HALF * 2.04)}
scene.camera = cams["overview"]
for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        scene.render.engine = eng
        break
    except TypeError:
        pass
try:
    scene.view_settings.view_transform = "Standard"     # keep Google's original colours
except TypeError:
    pass

os.makedirs(os.path.join(OUT, "renders"), exist_ok=True)
for im in bpy.data.images:
    if not im.packed_file and im.source == "FILE":
        im.pack()
blend = os.path.join(OUT, NAME + ".blend")
bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
log(f"saved {blend}")

if "--no-glb" not in ARGV:
    glb = os.path.join(OUT, NAME + ".glb")
    bpy.ops.object.select_all(action="DESELECT")
    city.select_set(True)
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True)
    log(f"exported {glb} ({os.path.getsize(glb) / 1e6:.1f} MB)")

if "--no-render" not in ARGV:
    for key, cam in cams.items():
        scene.camera = cam
        scene.render.resolution_x, scene.render.resolution_y = (1400, 1400) if key == "top" else (1600, 900)
        scene.render.filepath = os.path.join(OUT, "renders", f"{NAME}_{key}.png")
        bpy.ops.render.render(write_still=True)
        log(f"rendered {key}")
    scene.camera = cams["overview"]
    bpy.ops.wm.save_mainfile()
log("done")
