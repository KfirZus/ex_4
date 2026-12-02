"""3D simulator for the FPV car (SRS section 8).

The world is a flat track floor inside a room. A pinhole camera with the real
camera's height, tilt and field of view is ray-cast against that floor for
every pixel, so perspective, line widths and how lines bend in turns follow
real 3D geometry. Only NumPy and OpenCV are used (SRS 2.5), so it runs on any
student laptop with no 3D engine or graphics driver setup.
"""
