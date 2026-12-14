# Track #1: the white board (videos 5, 6, 7, 8)

Simulator track: `tracks/white_1/` (`track.yaml`, `mat.png`), car: `vehicle/real_car.yaml`.
Values marked `[estimated]` come from a photo or video, not from a ruler or the spec.

## Sources
- Board size **100 x 70 cm**: measured by the owner (2026-12-14).
- Shape and every line: the overhead photo `1000145263.jpg` (board alone, phone at 0.6x zoom),
  rectified with a perspective transform from the board's four corners to 1 mm per pixel.
  The 0.6x lens distortion and the perspective are both inside that check:
  a second overhead photo (`1000145265.jpg`, with the car) rectified the same way puts the
  same lines within 2-3 mm (90th percentile) of the first. `[estimated]` accuracy: +-3 mm.
- Direction and start: the photos with the car on the start line (`1000145265`, `1000145267`,
  `1000145268`): the car stands on the blue start line on the right straight, facing down
  the board.
- Surface, background and light: videos 5-8 (the car's own camera, 848 x 478, about 25 fps,
  frames at 1 per second in `tmp/frames/<video>/`). The videos come from the car's low
  camera (lens about 3 cm up), so they show the lines but not the whole shape; the shape
  comes from the photos, as the owner confirmed it is the same board.

## Shape
Race direction: **clockwise** seen from above (the start in the photos). Lap along the dashes:
**3.20 m**. From the start line, measured along the centerline (`[estimated]` +-1 cm, curve
limits where the curvature passes 2.5 /m):

| # | Piece | Length | Notes |
|---|---|---|---|
| 1 | straight (right side, going down) | 29 cm | starts at the blue start line |
| 2 | right turn 86 deg | 21 cm | tightest radius 10 cm, bottom-right corner |
| 3 | straight (bottom, going left) | 33 cm | |
| 4 | right turn 170 deg | 43 cm | radius 11 cm, U-turn at the bottom-left |
| 5 | straight | 5 cm | |
| 6 | left turn 173 deg | 42 cm | radius 10 cm, the middle of the S, around the inner bulge |
| 7 | straight | 9 cm | |
| 8 | right turn 168 deg | 52 cm | radius 11 cm, U-turn at the top-left |
| 9 | straight (top, going right) | 28 cm | |
| 10 | right turn 85 deg | 23 cm | radius 11 cm, top-right corner |
| 11 | straight (right side, going down) | 31 cm | back to the start line (with #1: one 60 cm straight) |

Total turning: -360 deg (one clockwise loop). The bends are hand-drawn, so their radius
changes inside a bend; the simulator uses the drawn lines themselves, not these numbers.

## Lane and markings
- Lane (solid line to solid line, measured left and right of every centerline point):
  **8.4 - 14.5 cm, median 10.5 cm** (centerline to each side: median 5.1 cm).
  `[estimated]` from the photo, +-3 mm.
- Center line: black dashed marker line, **dash 14-20 mm long (median 17 mm), 4-6 mm wide**, dash to dash about 38 mm center to center (29-59 mm; hand-drawn).
  81 dashes per lap. `[estimated]`
- Edges: two solid black marker lines, about 5-6 mm wide. `[estimated]` The outer line has
  a straight extra line along the top edge and the right edge, and a small notch where it
  meets the start line, as on the board.
- Start line: hand-drawn blue pen hatching across the right straight, about 1 cm wide.
- Other marks on the board, drawn as they are: "#1" on the left, a piece of clear tape on
  the inner line of the right straight, a short mark in the bottom-right corner.
- Colors in the videos (BGR, median over 176 frames) `[estimated]`: paper [176, 177, 177]
  (white paper reads light gray in the car's stream), lines [4, 3, 4] (black), blue line
  [170, 60, 40] (from the photo; it is too thin to measure in the stream).

## Surface, background, light (videos 5-8)
- Board: white foam board with paper face, matte, no texture; slightly wavy at the edges.
- Floor around it: wood-look floor, BGR about [78, 92, 96] `[estimated]`.
- Background: a lecture hall: rows of wooden desks with metal legs, white walls, a wooden
  cabinet, a projector screen, chairs, people standing beside the board. A second (dark)
  mat lies next to the board in video 8.
- Light: indoor ceiling lights, even, no hard shadows on the board; the car camera's auto
  exposure keeps the paper at about 175 / 255.
- The simulator room is the profile's generic room (`sim.wall_bgr`), not this hall.

## What the simulator draws
`mat.png` is the rectified photo split into three layers (1 px = 1 mm, 700 x 1000):
B = the solid edge lines, G = the dashes and other marks, R = the blue start line. The
simulator paints them in the colors above on the paper color, so the board is drawn
exactly as photographed. The lane edges for "off track" are the solid lines themselves,
measured left and right of every centerline point. The centerline (`points`) runs through
the measured centers of the 81 dashes, in race direction, from the start line.
