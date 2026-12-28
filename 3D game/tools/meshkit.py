"""
Small mesh toolkit for the Beed greybox: primitives + GLB / OBJ writers.

Local map coordinates everywhere in the builders: x = east (m), y = north (m), h = up (m).
Output files use glTF axes: X = east, Y = up, Z = -north.
"""
import json
import math
import os
import struct
from pathlib import Path

import numpy as np


def g(x, y, h):
    """local (x east, y north, h up) -> glTF (X, Y, Z)."""
    return (float(x), float(h), float(-y))


def srgb_to_linear(hexcol):
    out = []
    for i in (1, 3, 5):
        c = int(hexcol[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out + [1.0]


# ------------------------------------------------------------------ 2D helpers
def signed_area(pts):
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))


def ensure_ccw(pts):
    return list(pts) if signed_area(pts) > 0 else list(pts)[::-1]


def earclip(pts):
    """Triangulate a simple CCW polygon. Returns index triples or None."""
    n = len(pts)
    if n < 3:
        return None
    idx = list(range(n))
    tris = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        found = False
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if cross(a, b, c) <= 1e-10:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = pts[j]
                if p == a or p == b or p == c:
                    continue
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0:
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                idx.pop(k)
                found = True
                break
        if not found:
            return None
    tris.append(tuple(idx))
    return tris


def triangulate_polygon(poly):
    """shapely Polygon (exterior only) -> (pts2d, tris). Falls back to filtered Delaunay."""
    from shapely import delaunay_triangles
    from shapely.geometry import Polygon
    from shapely.prepared import prep
    poly = poly.simplify(0.05, preserve_topology=True)
    pts = ensure_ccw([tuple(map(float, c)) for c in list(poly.exterior.coords)[:-1]])
    tris = earclip(pts)
    if tris is not None:
        return pts, tris
    pp = prep(poly)
    out, tris = [], []
    for t in delaunay_triangles(Polygon(pts)).geoms:
        if pp.contains(t.centroid):
            base = len(out)
            out += [tuple(c) for c in list(t.exterior.coords)[:3]]
            tris.append((base, base + 1, base + 2))
    return out, tris


# ------------------------------------------------------------------ mesh
class Mesh:
    """One mesh = one material = one draw call. Optional pivot (local x,y,h) becomes the node origin."""

    def __init__(self, name, material, pivot=None):
        self.name, self.material, self.pivot = name, material, pivot
        self.pos, self.nrm, self.idx = [], [], []
        self.uv = None

    # --- low level
    def _v(self, p, n, uv=None):
        self.pos.append(p)
        self.nrm.append(n)
        if uv is not None and self.uv is None:
            self.uv = [(0.0, 0.0)] * (len(self.pos) - 1)
        if self.uv is not None:
            self.uv.append(uv if uv is not None else (0.0, 0.0))
        return len(self.pos) - 1

    def _tri(self, i0, i1, i2, n):
        a, b, c = self.pos[i0], self.pos[i1], self.pos[i2]
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        if cx * n[0] + cy * n[1] + cz * n[2] < 0:
            i1, i2 = i2, i1
        self.idx += (i0, i1, i2)

    @property
    def tri_count(self):
        return len(self.idx) // 3

    # --- primitives (points already in glTF coords for quad/tri)
    def quad(self, a, b, c, d, n, uvs=None):
        ids = [self._v(p, n, None if uvs is None else uvs[k]) for k, p in enumerate((a, b, c, d))]
        self._tri(ids[0], ids[1], ids[2], n)
        self._tri(ids[0], ids[2], ids[3], n)

    def tri3(self, a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        n = np.cross(b - a, c - a)
        L = np.linalg.norm(n)
        if L < 1e-9:
            return
        n = tuple((n / L).tolist())
        ids = [self._v(tuple(p.tolist()), n) for p in (a, b, c)]
        self.idx += ids

    def flat_polygon(self, pts2d, h, tris, up=True):
        n = (0.0, 1.0, 0.0) if up else (0.0, -1.0, 0.0)
        ids = [self._v(g(x, y, h), n) for x, y in pts2d]
        for t in tris:
            self._tri(ids[t[0]], ids[t[1]], ids[t[2]], n)

    def disc(self, cx, cy, r, h, seg=16):
        pts = [(cx + r * math.cos(2 * math.pi * k / seg), cy + r * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
        self.flat_polygon(pts, h, [(0, k, k + 1) for k in range(1, seg - 1)])

    def ring_wall(self, cx, cy, r, h0, h1, seg=24, inward=False):
        for k in range(seg):
            a0, a1 = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
            p0 = (cx + r * math.cos(a0), cy + r * math.sin(a0))
            p1 = (cx + r * math.cos(a1), cy + r * math.sin(a1))
            am = (a0 + a1) / 2
            s = -1 if inward else 1
            self.quad(g(*p0, h0), g(*p1, h0), g(*p1, h1), g(*p0, h1), (s * math.cos(am), 0.0, -s * math.sin(am)))

    def extrude(self, pts, z0, z1, roof=True, bottom=False):
        pts = ensure_ccw(pts)
        for i in range(len(pts)):
            (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 1e-4:
                continue
            nx, ny = (y1 - y0) / L, -(x1 - x0) / L
            self.quad(g(x0, y0, z0), g(x1, y1, z0), g(x1, y1, z1), g(x0, y0, z1), (nx, 0.0, -ny))
        if roof or bottom:
            tris = earclip(pts)
            if tris is None:
                from shapely.geometry import Polygon
                pts, tris = triangulate_polygon(Polygon(pts))
            if roof:
                self.flat_polygon(pts, z1, tris, up=True)
            if bottom:
                self.flat_polygon(pts, z0, tris, up=False)

    def box(self, cx, cy, z0, w, d, h, yaw=0.0, bottom=False):
        """Box centred at (cx,cy), w along the yaw direction, d across it. yaw = radians CCW from east."""
        cs, sn = math.cos(yaw), math.sin(yaw)
        corners = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
        pts = [(cx + x * cs - y * sn, cy + x * sn + y * cs) for x, y in corners]
        self.extrude(pts, z0, z0 + h, roof=True, bottom=bottom)

    def prism(self, p0, p1, r0, r1, sides=6, caps=True):
        """Tapered prism between two local points (x,y,h). Used for poles, limbs, trunks."""
        P0 = np.array(g(*p0))
        P1 = np.array(g(*p1))
        axis = P1 - P0
        L = np.linalg.norm(axis)
        if L < 1e-6:
            return
        axis /= L
        ref = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(axis, ref)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        ring0, ring1 = [], []
        for k in range(sides):
            a = 2 * math.pi * k / sides
            d = math.cos(a) * u + math.sin(a) * v
            ring0.append(P0 + d * r0)
            ring1.append(P1 + d * r1)
        for k in range(sides):
            k2 = (k + 1) % sides
            am = 2 * math.pi * (k + 0.5) / sides
            n = tuple((math.cos(am) * u + math.sin(am) * v).tolist())
            self.quad(tuple(ring0[k]), tuple(ring0[k2]), tuple(ring1[k2]), tuple(ring1[k]), n)
        if caps:
            for ring, n in ((ring0, -axis), (ring1, axis)):
                if (r0 if ring is ring0 else r1) <= 1e-4:
                    continue
                ids = [self._v(tuple(p), tuple(n.tolist())) for p in ring]
                for k in range(1, sides - 1):
                    self._tri(ids[0], ids[k], ids[k + 1], tuple(n.tolist()))

    def cone(self, cx, cy, h0, r, height, sides=8):
        self.prism((cx, cy, h0), (cx, cy, h0 + height), r, 0.0, sides, caps=True)

    def blob(self, cx, cy, h, rx, ry, rz):
        """Low-poly icosahedron (20 faces) scaled per axis - canopies, bushes, domes."""
        t = (1 + 5 ** 0.5) / 2
        V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
        F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
             (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
             (8, 6, 7), (9, 8, 1)]
        s = 1 / math.sqrt(1 + t * t)
        P = [g(cx + a * s * rx, cy + c * s * ry, h + b * s * rz) for a, b, c in V]
        C = np.array(g(cx, cy, h))
        for f in F:
            a, b, c = (np.array(P[i]) for i in f)
            n = np.cross(b - a, c - a)
            if np.dot(n, (a + b + c) / 3 - C) < 0:   # keep faces pointing outward
                b, c = c, b
            self.tri3(a, b, c)

    def wall_quad(self, x0, y0, x1, y1, z0, z1, offset=0.0, uvs=None):
        """Vertical quad along an edge (CCW footprint edge -> faces outward), pushed out by offset."""
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-4:
            return
        nx, ny = (y1 - y0) / L, -(x1 - x0) / L
        ox, oy = nx * offset, ny * offset
        self.quad(g(x0 + ox, y0 + oy, z0), g(x1 + ox, y1 + oy, z0), g(x1 + ox, y1 + oy, z1), g(x0 + ox, y0 + oy, z1),
                  (nx, 0.0, -ny), uvs)

    def flat_quad(self, pts4, h, up=True):
        self.flat_polygon(pts4, h, [(0, 1, 2), (0, 2, 3)], up)


class MeshSet:
    """Registry of meshes by name; one material each."""

    def __init__(self, materials):
        self.materials = materials
        self.meshes = {}

    def __call__(self, name, material=None, pivot=None):
        if name not in self.meshes:
            mat = material or name
            if mat not in self.materials:
                raise KeyError(f"unknown material {mat}")
            self.meshes[name] = Mesh(name, mat, pivot)
        return self.meshes[name]

    def used(self):
        return [m for m in self.meshes.values() if m.idx]


# ------------------------------------------------------------------ writers
def _material_json(name, spec, tex_index):
    color = spec["color"] if isinstance(spec, dict) else spec
    m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": srgb_to_linear(color),
                                                "metallicFactor": spec.get("metal", 0.0) if isinstance(spec, dict) else 0.0,
                                                "roughnessFactor": spec.get("rough", 0.9) if isinstance(spec, dict) else 0.9}}
    if isinstance(spec, dict):
        if spec.get("double"):
            m["doubleSided"] = True
        if spec.get("emissive"):
            m["emissiveFactor"] = srgb_to_linear(spec["emissive"])[:3]
        if name in tex_index:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_index[name]}
            m["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, 1]
    return m


def write_glb(path, meshes, materials, extra_nodes, root_name, root_extras, copyright_text):
    binbuf = bytearray()
    views, accessors, gmeshes, nodes = [], [], [], []
    images, textures = [], []

    def add_view(data, target=None):
        while len(binbuf) % 4:
            binbuf.append(0)
        v = {"buffer": 0, "byteOffset": len(binbuf), "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        binbuf.extend(data)
        return len(views) - 1

    mat_names = list(materials)
    tex_index = {}
    for n in mat_names:
        spec = materials[n]
        if isinstance(spec, dict) and spec.get("texture"):
            images.append({"bufferView": add_view(Path(spec["texture"]).read_bytes()), "mimeType": "image/png", "name": n})
            textures.append({"sampler": 0, "source": len(images) - 1})
            tex_index[n] = len(textures) - 1

    for m in meshes:
        P = np.asarray(m.pos, np.float32)
        if m.pivot is not None:
            P = P - np.asarray(g(*m.pivot), np.float32)
        N = np.asarray(m.nrm, np.float32)
        I = np.asarray(m.idx, np.uint32)
        accessors.append({"bufferView": add_view(P.tobytes(), 34962), "componentType": 5126, "count": len(P),
                          "type": "VEC3", "min": P.min(0).tolist(), "max": P.max(0).tolist()})
        attrs = {"POSITION": len(accessors) - 1}
        accessors.append({"bufferView": add_view(N.tobytes(), 34962), "componentType": 5126, "count": len(N), "type": "VEC3"})
        attrs["NORMAL"] = len(accessors) - 1
        if m.uv is not None:
            U = np.asarray(m.uv, np.float32)
            accessors.append({"bufferView": add_view(U.tobytes(), 34962), "componentType": 5126, "count": len(U), "type": "VEC2"})
            attrs["TEXCOORD_0"] = len(accessors) - 1
        accessors.append({"bufferView": add_view(I.tobytes(), 34963), "componentType": 5125, "count": len(I), "type": "SCALAR"})
        gmeshes.append({"name": m.name, "primitives": [{"attributes": attrs, "indices": len(accessors) - 1,
                                                          "material": mat_names.index(m.material)}]})
        node = {"name": m.name, "mesh": len(gmeshes) - 1}
        if m.pivot is not None:
            node["translation"] = list(g(*m.pivot))
        nodes.append(node)
    nodes += extra_nodes
    nodes.append({"name": root_name, "children": list(range(len(nodes))), "extras": root_extras})
    gltf = {
        "asset": {"version": "2.0", "generator": "beed-greybox tools/meshkit.py", "copyright": copyright_text},
        "scene": 0, "scenes": [{"name": root_name, "nodes": [len(nodes) - 1]}],
        "nodes": nodes, "meshes": gmeshes,
        "materials": [_material_json(n, materials[n], tex_index) for n in mat_names],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binbuf)}],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    while len(binbuf) % 4:
        binbuf.append(0)
    total = 12 + 8 + len(js) + 8 + len(binbuf)
    data = (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binbuf), 0x004E4942) + bytes(binbuf))
    Path(path).write_bytes(data)
    return data


def write_obj(path, meshes, materials, header):
    path = Path(path)
    mtl = path.with_suffix(".mtl")
    with open(mtl, "w", encoding="utf-8") as f:
        for n, spec in materials.items():
            col = spec["color"] if isinstance(spec, dict) else spec
            r, gg, b = (int(col[i:i + 2], 16) / 255 for i in (1, 3, 5))
            f.write(f"newmtl {n}\nKd {r:.4f} {gg:.4f} {b:.4f}\nKa 0 0 0\nKs 0 0 0\nd 1\nillum 1\n")
            if isinstance(spec, dict) and spec.get("texture"):
                f.write(f"map_Kd {Path(os.path.relpath(spec['texture'], mtl.parent)).as_posix()}\n")
            f.write("\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(f"mtllib {mtl.name}\n")
        voff = 1
        toff = 1
        for m in meshes:
            f.write(f"o {m.name}\nusemtl {m.material}\n")
            f.write("".join(f"v {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}\n" for p in m.pos))
            f.write("".join(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n" for n in m.nrm))
            I = m.idx
            if m.uv is not None:
                f.write("".join(f"vt {u:.4f} {1 - v:.4f}\n" for u, v in m.uv))
                f.write("".join(
                    "f " + " ".join(f"{I[k + j] + voff}/{I[k + j] + toff}/{I[k + j] + voff}" for j in range(3)) + "\n"
                    for k in range(0, len(I), 3)))
                toff += len(m.uv)
            else:
                f.write("".join(
                    "f " + " ".join(f"{I[k + j] + voff}//{I[k + j] + voff}" for j in range(3)) + "\n"
                    for k in range(0, len(I), 3)))
            voff += len(m.pos)
