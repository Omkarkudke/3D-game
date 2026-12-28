# Beed 3D (the main game)

Drive a jeep or walk around a real-scale 1 km² of central Beed. Runs in a browser on a phone or a computer.

**Play:** open `index.html`. It needs internet for the 3D library.

| File | What |
|---|---|
| `index.html` | The game: rendering, driving, walking, controls, menus |
| `city_data.js` | The city: roads, 490 buildings, trees, ground textures (generated) |
| `statue_data.js` | The Shivaji Maharaj statue, in a detailed and a light version (generated) |
| `tools/build_game.py` | Makes `city_data.js`. Run `python "3D game/tools/build_greybox.py" --game` from the repository root |
| `tools/build_statue.py` | Makes `statue_data.js`. Run `python beed-game/tools/build_statue.py`, about 30 seconds |

The three files `index.html`, `city_data.js` and `statue_data.js` are all you need to play or host it.
The map data the city is built from stays in `../3D game/data`, and the horse model in `../blender/data/assets/models`.

**Graphics button:** a switch for each of the 12 effects, and three quality modes. *Auto 60 fps* lowers detail when frames are late.
The current frame rate is at the bottom of that sheet.

**Computer keys:** W A S D move, Space brakes, Shift runs, E gets in or out, M opens the map, 1 to 5 jump to landmarks.

## Credits
Map © OpenStreetMap contributors (ODbL). Extra buildings: Google Open Buildings (CC BY 4.0) and Microsoft, via Overture Maps.
Ground textures and the horse sculpture (re-posed): Poly Haven (CC0).
