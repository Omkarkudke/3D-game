# Beed 3D (the main game)

Drive a jeep with nitro, fly a helicopter or walk around a real-scale 1 km² of central Beed. Runs in a browser on a phone or a computer.

**Play:** open `index.html`. It needs internet for the 3D library.

| File | What |
|---|---|
| `index.html` | The game: rendering, driving, flying, walking, controls, menus |
| `city_data.js` | The city: roads, 1,780 buildings, 192 named shops, trees, ground textures (generated) |
| `statue_data.js` | The Shivaji Maharaj statue, in a detailed and a light version (generated) |
| `data/open_data.json` | Downloaded open data: building outlines, heights, shop names, extra lanes |
| `tools/fetch_open_data.py` | Refreshes `open_data.json`, about 30 seconds. Then run `build_game.py` |
| `tools/build_game.py` | Makes `city_data.js`. Run `python "3D game/tools/build_greybox.py" --game` from the repository root |
| `tools/build_statue.py` | Makes `statue_data.js`. Run `python beed-game/tools/build_statue.py`, about 30 seconds |

The three files `index.html`, `city_data.js` and `statue_data.js` are all you need to play or host it.
The map data the city is built from stays in `../3D game/data`, and the horse model in `../blender/data/assets/models`.

**Graphics button:** a switch for each of the 12 effects, and three quality modes. *Auto 60 fps* lowers detail when frames are late.
The current frame rate is at the bottom of that sheet.

**Computer keys:** W A S D move, E gets in or out, F takes the helicopter, M opens the map, 1 to 5 jump to landmarks.
In the jeep: Shift is nitro, Space brakes. On foot: Shift runs. In the helicopter: Space goes up, C goes down.

**Helicopter:** `flight()` in `index.html` is a simplified physical model, not a scripted path. Engine torque turns the rotor, blade angle
and airflow through the disc give lift, tilting the disc tilts and moves the body, and the tail rotor holds the nose. It includes ground effect,
extra lift in forward flight, and an autopilot that holds a hover when you let go. It collides with buildings, trees, masts and canopies.

## What is real and what is guessed
- **From real data:** building outlines, most heights (2023 estimates, rounded to whole floors), roads, business names.
- **Guessed:** wall colours, windows, balconies, shutters, sign designs. A shop's map point can be 10 to 30 m off, so its sign may hang on a neighbour.

## Credits
Map © OpenStreetMap contributors (ODbL). Extra buildings, lanes and places: Overture Maps (Google Open Buildings CC BY 4.0, Microsoft, Meta, Foursquare, TomTom).
Heights: Google Open Buildings 2.5D Temporal (CC BY 4.0).
Ground textures and the horse sculpture (re-posed): Poly Haven (CC0).
