# Beed 3D Map: greybox v2 (Shivaji Chowk detailed)

A real-scale 3D model of central Beed, about 1 km². It covers Shivaji Chowk, Bashirganj and Karanja Road, Subhash Road, and Nagar Naka / Bamb Circle.
Shivaji Chowk has hand-placed detail, modelled by eye from Street View screenshots.

## Play the game
Open **`game/index.html`** (needs internet for the 3D library). Drive the jeep or walk, on a phone or a computer.
The **Graphics** button has a switch for each of the 12 effects and three quality modes. *Auto 60 fps* lowers detail when frames are late.

`game/city_data.js` is generated: `python tools/build_greybox.py --game`. It also adds 181 building footprints and heights that
OpenStreetMap is missing (Google Open Buildings, CC BY 4.0, and Microsoft, via Overture Maps). Ground textures are Poly Haven (CC0).

## See the older greybox
Double-click **`preview/index.html`**. It opens in Chrome or Edge. The first time, it needs internet to load the 3D library.

- W A S D or the arrow keys move you. Hold Shift to run.
- Drag the mouse to look around. The scroll wheel zooms.
- **M** switches between walking and map view. Keys **1–5** jump to the landmarks.

## What's in v2
- **Shivaji Chowk:** a fenced lawn island with a golden railing, a cream carved pedestal and a bronze equestrian statue facing up Jalna Road. Also a ~36 m saffron twin-pennant flag, a small saffron flag and a 24 m light mast.
- **Around the chowk:**
  - Blue-flag light masts at the Nagar Road and Jalna Road median noses, plus a traffic signal.
  - The HP and Bharat Petroleum pumps, at their OpenStreetMap positions.
  - A cream 5-storey building with a dome, from photo 3.
  - The green **Ahilya Nagar 143 / Pune 243 / Mumbai 401** overhead sign, and a Jalna / Aurangabad sign.
  - Zebra crossings, blank hoardings, the BSNL lattice tower and the sports-ground wall with its scalloped top.
- **Across the whole area:**
  - Black-and-white striped median kerbs with street lights, centre-line dashes and about 490 trees.
  - Every building gets windows with sunshades, floor bands and a parapet. Buildings facing main roads get shop shutters and signboards. Rooftops get black water tanks and stair rooms.

`data/chowk_details.json` lists every hand-placed item: the reference photo it came from and whether its position comes from OpenStreetMap or is approximate.

## Folders
| Path | What |
|---|---|
| `data/beed_landmarks.json` | The 5 landmarks: lat/lon, how sure each location is, and position in metres from the statue |
| `data/play_area.geojson` | The L-shaped play area (1.02 km²) |
| `data/osm/` | Raw OpenStreetMap downloads: roads and buildings, plus the points of interest around the chowk |
| `data/chowk_details.json` | Log of the hand-placed chowk details (generated) |
| `tools/build_greybox.py` | Main build. Run: `python tools/build_greybox.py`. Needs numpy, shapely and pillow; takes about 4 s |
| `tools/details_shivaji_chowk.py` | Everything hand-placed at Shivaji Chowk. Edit positions here |
| `tools/meshkit.py` | Mesh primitives and the GLB/OBJ writers |
| `build/greybox/beed_greybox.glb` | The model, for Unity (glTFast package), Blender or a browser |
| `build/greybox/beed_greybox.obj` + `.mtl` + `textures/` | The same model as OBJ, which Unity imports with no extra package |
| `preview/` | The browser preview. It loads the same `.glb` |
| `docs/play_area_map.png` | 2D map of the area and landmarks |

## Coordinates
1 unit = 1 metre. The origin (0,0,0) is the Shivaji Maharaj statue (18.99009, 75.75314).
In the `.glb`/`.obj` files, +X is east, −Z is north and +Y is up (the glTF convention).
The `.glb` contains empty `POI_*` objects at each landmark. Each flag is its own object, so it can be animated.

## Known limits
- OpenStreetMap only has **~310 buildings** in this area, and many blocks are still empty. Next step: fill them from open building-footprint datasets or by drawing them in OpenStreetMap.
- Building heights are **estimated** (1–4 floors), except where OpenStreetMap records a height or a photo shows one.
- Hand-placed items marked "approximate" in `chowk_details.json` need a check on site. That covers flagpole spots, hoardings, the tower and the cream building's footprint.
- **Karanja** (best guess) and **Subhash Chowk** (likely) still need confirmed coordinates. Karanja is still a placeholder.
- Road signs are English only. Marathi text needs a text-shaping library that isn't installed yet.
- The Street View screenshots were used **only as visual reference**. No Google imagery is in the model. Hoardings are blank on purpose.
- Phone budget: about 133k triangles in total right now, which is fine. In Unity, the window and shop geometry becomes textures to cut that further.

Map data © OpenStreetMap contributors, licensed under ODbL. The app's credits screen must show this attribution.
