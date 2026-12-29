# Beed 3D (the main game)

Drive a jeep with nitro, fly a helicopter or walk around a real-scale 1.5 km² of central Beed: Shivaji Chowk and Nagar, Barshi, Karanja and Jalna roads. Runs in a browser on a phone or a computer.

**Play:** open `index.html`. It needs internet for the 3D library.

| File | What |
|---|---|
| `index.html` | The game: rendering, driving, flying, walking, controls, menus |
| `city_data.js` | The city: roads, 2,651 buildings, 657 signs, trees, poles, dividers, ground textures (generated) |
| `statue_data.js` | The Shivaji Maharaj statue, in a detailed and a light version (generated) |
| `data/open_data.json` | Downloaded open data: building outlines, heights, shop names, extra lanes |
| `data/street_notes.json` | What stands along the four roads, read by eye from street photos: names, floors, colours, trees, poles, walls. No images are stored |
| `tools/street.py` | Places those notes on the map: which building is which, and what the map is missing |
| `tools/fetch_open_data.py` | Refreshes `open_data.json`, about 30 seconds. Then run `build_game.py` |
| `tools/build_game.py` | Makes `city_data.js`. Run `python "3D game/tools/build_greybox.py" --game` from the repository root |
| `tools/build_statue.py` | Makes `statue_data.js`. Run `python beed-game/tools/build_statue.py`, about 30 seconds |

The three files `index.html`, `city_data.js` and `statue_data.js` are all you need to play or host it.
The map data the city is built from stays in `../3D game/data`, and the horse model in `../blender/data/assets/models`.

**Weather button (or T key):** steps through *Sunset*, *Sunny day*, *Monsoon rain* and *Moonlit night*. The four are also listed in the Graphics panel, and the game remembers your choice. Only Sunset has puddles.

**Graphics button:** a switch for each of the 12 effects, and three quality modes. *Auto 60 fps* lowers detail when frames are late.
The current frame rate is at the bottom of that sheet.

**Two cars:** the jeep and a 1980 Rolls-Royce saloon. Tap the car's name (or press R) to change.

**Drifting (Rolls-Royce only):** steer and hold Drift (Space on a computer) to start a slide. Keep the power on to hold it, steer in for more angle, steer the other way to flick into the opposite slide, and ease off to straighten. Longer slides raise the multiplier, up to ×8. Hitting something loses the score.

**On foot:** walk, run, sprint and jump. Hold Run or Sprint on a phone; hold Shift or Q on a computer, and press Space to jump. The body builds up speed, leans into turns, and plants each foot where it lands.

**Computer keys:** W A S D move, R changes car, E gets in or out, F takes the helicopter, M opens the map, 1 to 8 jump to landmarks.
In the jeep: Shift is nitro (a full tank lasts 13.5 seconds and refills in 9), Space brakes. On foot: Shift runs. In the helicopter: Space goes up, C goes down.

**Helicopter:** `flight()` in `index.html` is a simplified physical model, not a scripted path. Engine torque turns the rotor, blade angle
and airflow through the disc give lift, tilting the disc tilts and moves the body, and the tail rotor holds the nose. It includes ground effect,
extra lift in forward flight, and an autopilot that holds a hover when you let go. It collides with buildings, trees, masts and canopies.

## What is real and what is guessed
- **From open map data:** building outlines, roads, and heights away from the four main roads (2023 estimates).
- **From street photos, along the four roads:** floors, wall colours, shop and hotel names, sign colours, trees, poles, walls, gates, stalls, petrol pumps, the Karanja clock tower.
- **Approximate:** photo positions are accurate to a few metres, sizes are estimates, and window and door patterns are generated. Vehicles, people and posters were left out.
- **Guessed:** colours and details of buildings behind the main roads.

## Credits
Map © OpenStreetMap contributors (ODbL). Extra buildings, lanes and places: Overture Maps (Google Open Buildings CC BY 4.0, Microsoft, Meta, Foursquare, TomTom).
Heights: Google Open Buildings 2.5D Temporal (CC BY 4.0).
Ground textures and the horse sculpture (re-posed): Poly Haven (CC0).
