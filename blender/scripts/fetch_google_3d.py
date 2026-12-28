#!/usr/bin/env python
"""
Download Google Photorealistic 3D Tiles (the Google Earth 3D mesh) for a square area via the
official Map Tiles API, re-centre them on the given point and save them ready for Blender.

Needs a Google Maps Platform API key with "Map Tiles API" enabled, either in the environment
variable GOOGLE_MAPS_API_KEY or in  %LOCALAPPDATA%\\blender-city-tools\\google_api_key.txt

  python scripts/fetch_google_3d.py --probe     # only check how detailed Google's data is here
  python scripts/fetch_google_3d.py             # download -> data/google3d/*.glb
  blender -b -P scripts/build_google3d.py       # build / crop / export / render

Google Maps Platform terms apply to this content: keep the Google attribution visible and do not
redistribute the downloaded mesh (e.g. inside a published game).
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUTDIR = os.path.join(DATA, "google3d")
CACHE = os.path.join(DATA, "cache", "google3d")
KEYFILE = os.path.join(os.environ.get("LOCALAPPDATA", ROOT), "blender-city-tools", "google_api_key.txt")
ROOT_URL = "https://tile.googleapis.com/v1/3dtiles/root.json"

ap = argparse.ArgumentParser()
ap.add_argument("--lat", type=float, default=18.9900894)
ap.add_argument("--lon", type=float, default=75.7531415)
ap.add_argument("--size", type=float, default=500.0)
ap.add_argument("--height", type=float, default=440.0, help="approx. ellipsoidal height of the ground (m)")
ap.add_argument("--vrange", type=float, default=300.0, help="vertical half-range searched around --height")
ap.add_argument("--max-error", type=float, default=0.0, help="stop refining at this geometric error (0 = finest)")
ap.add_argument("--max-tiles", type=int, default=4000)
ap.add_argument("--probe", action="store_true")
ap.add_argument("--out", default=None, help="output folder (default data/google3d)")
args = ap.parse_args()
if args.out:
    OUTDIR = os.path.abspath(args.out)

T0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - T0:6.1f}s] {m}", flush=True)


def get_key():
    k = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
    if not k and os.path.exists(KEYFILE):
        with open(KEYFILE) as f:
            k = f.read().strip()
    if not k:
        sys.exit(f"No API key. Set GOOGLE_MAPS_API_KEY or write it to {KEYFILE}")
    return k


# --------------------------------------------------------------------------- geodesy
A_WGS, F_WGS = 6378137.0, 1 / 298.257223563
E2 = F_WGS * (2 - F_WGS)


def ecef(lat, lon, h):
    p, l = math.radians(lat), math.radians(lon)
    n = A_WGS / math.sqrt(1 - E2 * math.sin(p) ** 2)
    return np.array([(n + h) * math.cos(p) * math.cos(l), (n + h) * math.cos(p) * math.sin(l),
                     (n * (1 - E2) + h) * math.sin(p)])


def enu_rows(lat, lon):
    p, l = math.radians(lat), math.radians(lon)
    return np.array([[-math.sin(l), math.cos(l), 0.0],
                     [-math.sin(p) * math.cos(l), -math.sin(p) * math.sin(l), math.cos(p)],
                     [math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p)]])


def obb_intersect(c1, a1, c2, a2):
    """Separating-axis test for two oriented boxes (centre, 3 half-axis row vectors)."""
    axes = [a for a in a1] + [a for a in a2] + [np.cross(x, y) for x in a1 for y in a2]
    d = c2 - c1
    for L in axes:
        n = np.linalg.norm(L)
        if n < 1e-9:
            continue
        L = L / n
        r1 = sum(abs(np.dot(a, L)) for a in a1)
        r2 = sum(abs(np.dot(a, L)) for a in a2)
        if abs(np.dot(d, L)) > r1 + r2:
            return False
    return True


# --------------------------------------------------------------------------- API access
class Api:
    def __init__(self, key):
        self.key, self.session, self.requests = key, None, 0

    def url(self, uri, base):
        full = urllib.parse.urljoin(base, uri)
        p = urllib.parse.urlparse(full)
        q = dict(urllib.parse.parse_qsl(p.query))
        if "session" in q:
            self.session = q["session"]
        elif self.session:
            q["session"] = self.session
        q["key"] = self.key
        return urllib.parse.urlunparse(p._replace(query=urllib.parse.urlencode(q)))

    def get(self, url, tries=4):
        for i in range(tries):
            try:
                self.requests += 1
                with urllib.request.urlopen(urllib.request.Request(url), timeout=60) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "ignore")[:400]
                if e.code in (400, 401, 403):
                    sys.exit(f"Google API refused the request ({e.code}): {body}")
                if i == tries - 1:
                    raise
            except Exception:
                if i == tries - 1:
                    raise
            time.sleep(1.5 * (i + 1))


def strip_query(u):
    return urllib.parse.urlunparse(urllib.parse.urlparse(u)._replace(query=""))


def is_json(uri):
    return urllib.parse.urlparse(uri).path.endswith(".json")


def mat_cm(v):
    return np.array(v, dtype=np.float64).reshape(4, 4).T          # glTF / 3D Tiles are column-major


# --------------------------------------------------------------------------- traversal
def traverse(api, region_c, region_a):
    root = json.loads(api.get(api.url(ROOT_URL, ROOT_URL)))
    frontier = [(root["root"], ROOT_URL, np.eye(4), 0)]
    glbs, seen_err = [], Counter()
    level = 0
    while frontier:
        nxt, json_jobs = [], []
        for tile, base, xf, depth in frontier:
            if "transform" in tile:
                xf = xf @ mat_cm(tile["transform"])
            bv = tile.get("boundingVolume", {})
            if "box" in bv:
                b = np.array(bv["box"], dtype=np.float64)
                if not obb_intersect(b[:3], b[3:].reshape(3, 3), region_c, region_a):
                    continue
            ge = float(tile.get("geometricError", 0))
            content = tile.get("content") or {}
            uri = content.get("uri") or content.get("url")
            children = tile.get("children") or []
            if uri and is_json(uri):
                json_jobs.append((uri, base, xf, depth))
                nxt += [(c, base, xf, depth + 1) for c in children]
                continue
            if children and (ge > args.max_error):
                nxt += [(c, base, xf, depth + 1) for c in children]
                continue
            if uri:
                glbs.append((urllib.parse.urljoin(base, uri), ge, xf))
                seen_err[round(ge, 2)] += 1
            else:
                nxt += [(c, base, xf, depth + 1) for c in children]

        def fetch_json(job):
            uri, base, xf, depth = job
            u = api.url(uri, base)
            ts = json.loads(api.get(u))
            return ts["root"], strip_query(u), xf, depth + 1

        if json_jobs:
            with ThreadPoolExecutor(16) as ex:
                nxt += list(ex.map(fetch_json, json_jobs))
        frontier = nxt
        level += 1
        if len(glbs) > args.max_tiles:
            sys.exit(f"More than {args.max_tiles} tiles selected - use a bigger --max-error")
    return glbs, seen_err


# --------------------------------------------------------------------------- glb rewrite
def read_glb(b):
    magic, _, total = struct.unpack_from("<4sII", b, 0)
    if magic != b"glTF":
        raise ValueError("not a glb")
    off, chunks = 12, []
    while off < total:
        clen, ctype = struct.unpack_from("<I4s", b, off)
        off += 8
        chunks.append([ctype, b[off:off + clen]])
        off += clen
    return chunks


def write_glb(chunks):
    body = b""
    for ctype, data in chunks:
        pad = (4 - len(data) % 4) % 4
        data = data + (b" " if ctype == b"JSON" else b"\0") * pad
        body += struct.pack("<I4s", len(data), ctype) + data
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def node_matrix(n):
    if "matrix" in n:
        return mat_cm(n["matrix"])
    t = np.eye(4)
    if "translation" in n:
        t[:3, 3] = n["translation"]
    r = np.eye(4)
    if "rotation" in n:
        x, y, z, w = n["rotation"]
        r[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    s = np.eye(4)
    if "scale" in n:
        s[0, 0], s[1, 1], s[2, 2] = n["scale"]
    return t @ r @ s


Y2Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)  # glTF y-up -> z-up


def recentre(glb_bytes, centre_ecef, tile_xf):
    """Move the tile so ECEF centre_ecef becomes the origin (double precision), keep ECEF axes."""
    chunks = read_glb(glb_bytes)
    js = json.loads(chunks[0][1])
    shift = np.eye(4)
    shift[:3, 3] = -centre_ecef
    pre = np.linalg.inv(Y2Z) @ shift @ tile_xf @ Y2Z           # Blender re-applies Y2Z on import
    scene = js["scenes"][js.get("scene", 0)]
    for ni in scene["nodes"]:
        n = js["nodes"][ni]
        m = pre @ node_matrix(n)
        for k in ("translation", "rotation", "scale"):
            n.pop(k, None)
        n["matrix"] = [float(v) for v in m.T.reshape(-1)]
    copyright_ = js.get("asset", {}).get("copyright", "")
    chunks[0][1] = json.dumps(js, separators=(",", ":")).encode()
    return write_glb(chunks), copyright_


# --------------------------------------------------------------------------- main
def main():
    api = Api(get_key())
    half = args.size / 2
    c = ecef(args.lat, args.lon, args.height)
    r = enu_rows(args.lat, args.lon)
    region_a = np.array([r[0] * (half + 15), r[1] * (half + 15), r[2] * args.vrange])
    log(f"traversing Google 3D Tiles for {args.size:.0f} m square at {args.lat}, {args.lon}")
    glbs, errs = traverse(api, c, region_a)
    log(f"selected {len(glbs)} tiles; geometric error histogram: {dict(sorted(errs.items()))}")
    if args.probe or not glbs:
        log(f"probe done ({api.requests} requests)")
        return

    os.makedirs(CACHE, exist_ok=True)

    def dl(item):
        url, ge, xf = item
        key = hashlib.md5(strip_query(url).encode()).hexdigest()
        p = os.path.join(CACHE, key + ".glb")
        if not os.path.exists(p):
            b = api.get(api.url(url, url))
            with open(p, "wb") as f:
                f.write(b)
        return p, xf, ge

    with ThreadPoolExecutor(16) as ex:
        files = list(ex.map(dl, glbs))
    log(f"downloaded {len(files)} tiles ({sum(os.path.getsize(p) for p, _, _ in files) / 1e6:.1f} MB)")

    shutil.rmtree(OUTDIR, ignore_errors=True)
    os.makedirs(OUTDIR)
    credits = Counter()
    for i, (p, xf, ge) in enumerate(files):
        with open(p, "rb") as f:
            out, cr = recentre(f.read(), c, xf)
        for part in cr.split(";"):
            if part.strip():
                credits[part.strip()] += 1
        with open(os.path.join(OUTDIR, f"tile_{i:04d}.glb"), "wb") as f:
            f.write(out)
    meta = {"lat": args.lat, "lon": args.lon, "size_m": args.size, "ecef_origin": c.tolist(),
            "enu_rows": r.tolist(), "tiles": len(files),
            "attribution": "Google" + "".join(f", {k}" for k, _ in credits.most_common() if k != "Google"),
            "geometric_errors": {str(k): v for k, v in errs.items()}}
    with open(os.path.join(OUTDIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    log(f"done -> data/google3d/ ({len(files)} tiles, {api.requests} requests). Data: {meta['attribution']}")


if __name__ == "__main__":
    main()
