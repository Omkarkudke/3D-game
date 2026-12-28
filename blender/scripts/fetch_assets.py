#!/usr/bin/env python
"""
Download free CC0 assets from Poly Haven (https://polyhaven.com - public domain, OK for commercial games)
used by scripts/photoreal.py:  PBR textures (2k) + tree and horse-statue models (glTF, 1k textures).
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "data", "assets")
UA = {"User-Agent": "blender-city-builder/1.0"}

TEXTURES = {                      # Poly Haven id -> role
    "white_plaster_rough_01": "walls",
    "worn_asphalt": "road",
    "dry_ground_01": "ground",
    "withered_grass": "lawn",
    "red_brick_pavers": "plaza",
    "concrete_pavement": "concrete",
}
MAPS = {"Diffuse": "diff", "nor_gl": "nor", "Rough": "rough"}
MODELS = {"jacaranda_tree": "1k", "horse_statue_01": "1k"}


def get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def save(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    b = get(url)
    with open(path, "wb") as f:
        f.write(b)
    return len(b)


def jobs():
    out = []
    for tid in TEXTURES:
        files = json.loads(get(f"https://api.polyhaven.com/files/{tid}"))
        for key, short in MAPS.items():
            f = files[key]["2k"]["jpg"]
            out.append((f["url"], os.path.join(ASSETS, "textures", tid, f"{short}.jpg")))
    for mid, res in MODELS.items():
        files = json.loads(get(f"https://api.polyhaven.com/files/{mid}"))
        g = files["gltf"][res]["gltf"]
        base = os.path.join(ASSETS, "models", mid)
        out.append((g["url"], os.path.join(base, f"{mid}.gltf")))
        for rel, inc in g.get("include", {}).items():
            out.append((inc["url"], os.path.join(base, *rel.split("/"))))
    return out


def main():
    t = time.perf_counter()
    js = jobs()
    with ThreadPoolExecutor(8) as ex:
        total = sum(ex.map(lambda j: save(*j), js))
    print(f"assets: {len(js)} files, {total / 1e6:.1f} MB downloaded in {time.perf_counter() - t:.1f}s -> data/assets/")


if __name__ == "__main__":
    sys.exit(main())
