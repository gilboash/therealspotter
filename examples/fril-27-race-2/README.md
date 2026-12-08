# A real track map: FRIL Race 2, Macabim (fril-27-race-2)

Copy both files into the track folder (`<data>/fril-27-race-2/`). Race 3D (Race and Live mode) then shows the
track in 3D with the pilots flying the real course instead of the estimated layout.

- `track_map.sog`: the track as a Gaussian splat, made from the sim (Velocidrone) map of the track (PlayCanvas SOG, drawn with Spark), in the same frame as the json.
- `track_map.json`: metres, y up, ground at y = 0.
  - `route`: the course line, one lap from G1, `[[x, y, z], …]`; `length`: the lap in metres.
  - `gates`: in order, `{id, type, centre, normal, width, s}`; `s` is where the gate is along `route` (metres).
  - `scene`: the splat's file name, beside the json.

How a pilot is placed: the race's lap fraction (the learned leg times, as the race map) is mapped leg by leg onto the
course line between the two gates' `s`, so G*n* is drawn at gate *n* and the pilot follows the real line between.
The map is used only when it has as many gates as the learned track.

Made with ghostline's tools (`tools/velo/export_track_map.py <landmarks.json> <scene.sog> <out>`) from the
course and gates of that map.
