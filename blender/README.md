# Beed 3D: Chhatrapati Shivaji Maharaj Chowk (500 m × 500 m)

A real-world 3D model of Beed, Maharashtra. It is centered on the Shri Chhatrapati Shivaji Maharaj statue (18.9900894 N, 75.7531415 E) and generated automatically from open data.

## Files

| File | What it is |
|---|---|
| `output/beed_shivaji_chowk_500m.blend` | Blender scene you can edit. Textures are packed inside. |
| `output/beed_shivaji_chowk_500m.glb` | Game-ready model for Unity, Unreal, Godot or three.js (about 3 MB) |
| `output/renders/*.png` | Preview images: overview, chowk and top views |
| `scripts/fetch_data.py` | Step 1: downloads the data and converts it to local metres (`data/scene.json`) |
| `scripts/build_city.py` | Step 2: builds the scene in Blender, then exports and renders it |
| `run_all.ps1` | Runs both steps with one command |
| `scripts/fetch_assets.py` | Downloads the free (CC0) Poly Haven textures and models for the photoreal step into `data/assets/` (270 MB) |
| `scripts/photoreal.py` | Step 3 (optional): photoreal version, rendered with Cycles on the GPU |
| `output/beed_shivaji_chowk_500m_photoreal.blend` | Photoreal scene. Open it and press F12 to render. |
| `output/renders/photoreal_*.png` | Photoreal renders: streetview, chowk, statue and overview |

## Rebuild, or build another area

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1                 # this area (~20 s once data is cached)
powershell -ExecutionPolicy Bypass -File run_all.ps1 -Open           # ...and open the result in Blender
powershell -ExecutionPolicy Bypass -File run_all.ps1 -Lat 18.99 -Lon 75.76 -Size 1000   # another place or size
```

On the first run, the script creates a Python tools environment in `%LOCALAPPDATA%\blender-city-tools`, which takes 1–2 minutes.

### Photoreal version (step 3)

```powershell
& $env:LOCALAPPDATA\blender-city-tools\venv\Scripts\python.exe scripts\fetch_assets.py   # once
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b -P scripts\photoreal.py -- --test   # quick, low-res check (~35 s)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b -P scripts\photoreal.py             # full quality
```

The full-quality render adds the following to the scene from step 2:

- Cycles path tracing on the GPU, with denoising and the AgX colour view
- a physical sky with dusty haze, and the sun high in the south-south-east to match the October reference photo
- PBR materials: plaster walls with grime and rain stains, worn asphalt with dust, dry ground, withered grass, brick pavers and a concrete pedestal
- 9,400 3D windows, each with a frame, glass, a *chajja* sunshade and a sill, and iron grills on about half the buildings
- a real tree model, instanced about 790 times
- a sculpted rearing horse in dark bronze under the rider
- vehicles with rounded edges

Options: `--samples 128`, `--cams streetview,chowk,statue,overview`, `--res 0.5` (resolution scale), `--sky 0.35` (sky strength) and `--sun 4.0` (sun strength).

## Street-level detail (Street View, Oct 2026, used as visual reference)

This was modelled from scratch to match the reference photo, so it's our own geometry.

- **Chowk:** equestrian Shivaji Maharaj statue (bronze, stylised) on a stone pedestal. A round island 18 m in radius with a kerb, a black iron railing and a dry lawn. A saffron *bhagwa* flag on a 24 m pole, a high-mast light and a CCTV pole.
- **Event decoration:** blue flags along the railing and tall blue flag poles. They're in the `Event_Decor` collection, so you can hide them.
- **Streets:**
  - shop fronts with Marathi signboards on 35 buildings along the main roads
  - parapets, plus 289 black water tanks and 109 stair rooms on the rooftops
  - electric poles with sagging wires, street lights, three hoardings and a "बस स्थानक" (bus stand) sign
- **Traffic:** 191 vehicles: motorbikes with riders, autorickshaws, cars, Bolero-style pickups, Tata trucks and red MSRTC buses. Traffic drives on the left.
- **Camera:** `Cam_StreetView` matches the reference photo's viewpoint.

The signboards are drawn by Windows (`scripts/make_signs.ps1`), so the Marathi text is shaped correctly.

## Google 3D check (Dec 2026)

`scripts/fetch_google_3d.py` and `scripts/build_google3d.py` import Google Photorealistic 3D Tiles through the official Map Tiles API. Beed, Mumbai (Gateway of India) and Pune (Shaniwar Wada) only have flat satellite imagery there. Paris, by contrast, comes through as full 3D. So Google has no 3D buildings for this area. The Google files stay in `output/` for reference only, under Google's terms.

## Scene layout

- Units are metres. X points east, Y points north and Z points up. The origin (0, 0) is the statue base.
- Collections:
  - `Terrain`: ground with the satellite photo
  - `Buildings`: 325 buildings, each storing its `height_m` and data `source`
  - `Roads`
  - `Trees`: 1,500 trees
  - `Landmark`: the statue
  - `Guides`: road centre lines, which are not rendered
- The statue sits under the `Shivaji_Maharaj_Chowk` empty. In the photoreal file, the horse is the `Statue_Horse_Bronze` object. The rider is still a simple form, so swap in a sculpted rider there for a closer likeness.

## Data sources and credits (keep these in your game's credits)

- Building footprints: [Overture Maps Foundation](https://overturemaps.org) (ODbL). This combines OpenStreetMap, Google Open Buildings and Microsoft ML Buildings.
- Building heights: [Google Open Buildings 2.5D Temporal](https://sites.research.google/gr/open-buildings/temporal) (2023, CC BY 4.0)
- Roads: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL)
- Terrain: AWS Terrain Tiles (Mapzen, SRTM)
- Satellite photo: Esri World Imagery (Esri, Maxar, Earthstar Geographics). Personal and non-commercial use is fine. **For a commercial game, check Esri's terms or replace the ground texture.**
- Photoreal step: textures and models from [Poly Haven](https://polyhaven.com) (CC0, no credit required): white_plaster_rough_01, worn_asphalt, dry_ground_01, withered_grass, red_brick_pavers, concrete_pavement, jacaranda_tree and horse_statue_01.

## Known limits

- About 14% of the buildings (44 of 325) have estimated heights, because the AI height map had no reading for them.
- The market east of the chowk is made of temporary sheds, so it is not modelled as buildings.
- Zoom-19 satellite imagery isn't available here, so the ground uses zoom 18 (about 0.6 m per pixel from the source).
