"""Single source of truth for the v3 Plug workcell layout.

World frame: +Z up, origin on the floor under the table, meters here.
Viam frames and Motion poses use millimeters; convert with ``mm()``.

The Franka stands on the table facing +X. A double-door cabinet sits in front of
it with two shelves and two bottles per shelf. The doors swing out to the sides,
leaving a clear corridor for the arm. The supplied wrist hopper is bolted to
``panda_hand``. A bottle held in the fingers pours sideways into its mouth, and
the roller drops one 6 mm tablet per quarter turn into a well on the -Y side.
"""

from __future__ import annotations

from math import radians

TABLE_TOP = 0.75

# Franka base, on the table, facing +X.
ARM_BASE = (-0.05, 0.12, TABLE_TOP)

# Cabinet: outer box, front opening at CABINET_FRONT_X, centered on CABINET_Y.
CABINET_FRONT_X = 0.42
CABINET_DEPTH = 0.36
CABINET_WIDTH = 0.66
CABINET_HEIGHT = 0.95
CABINET_Y = 0.12
PANEL = 0.018
# Shelf top surfaces, above the table top.
# Allow the full hopper shell to sweep past the middle shelf during pickup.
SHELF_TOPS = (0.100, 0.550)
DOOR_WIDTH = CABINET_WIDTH / 2 - 0.004
DOOR_OPEN_DEG = 100.0
OPEN_ANGLE = radians(80)  # door must be at least this far open to plan inside

# Bottle seats: (letter, shelf index, y). Two per shelf, 0.30 m apart.
BOTTLE_X = CABINET_FRONT_X + 0.14
BOTTLE_SEATS = {
    "A": (0, CABINET_Y - 0.15),
    "B": (0, CABINET_Y + 0.15),
    "C": (1, CABINET_Y - 0.15),
    "D": (1, CABINET_Y + 0.15),
}

# Supplied vial: outer radius and height, meters.
TABLET_RADIUS = 0.003
VIAL_RADIUS = 0.028
VIAL_HEIGHT = 0.108
# Grasp this far above the vial base. The approach is horizontal, so link 7 and the
# hand capsule are centered at this height. At 0.053 they reached the shelf
# (scripts/check_reach.py). At 0.072 they clear it by about 17 mm, and the vial mouth
# sits about 22 mm short of the hopper mouth plane, within its 50 mm radius.
GRASP_HEIGHT = 0.072

# Pill tray: seven wells in a row on the -Y side of the table, one per day.
# Kept clear of the left door's swing (it reaches y = -0.30 m at 100 deg).
DAY_TAGS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
WELL_Y = -0.415
WELL_PITCH = 0.06
WELLS = tuple((0.00 + WELL_PITCH * day, WELL_Y, TABLE_TOP) for day in range(7))
WELL_INNER = (0.050, 0.050)
TRAY_WALL = 0.004
TRAY_WALL_H = 0.025
TRAY_FLOOR = 0.006
DAY_TAG_Y = WELL_Y - WELL_INNER[1] / 2 - 0.030  # printed day card in front of each well
DAY_TAG_SIZE = (0.050, 0.022)
# ArUco markers at both ends of the tray (DICT_4X4_50 ids 10 and 11) locate it for the cameras.
TRAY_TAGS = {10: (WELLS[0][0] - 0.075, WELL_Y, TABLE_TOP + 0.001),
             11: (WELLS[-1][0] + 0.075, WELL_Y, TABLE_TOP + 0.001)}
TRAY_TAG_M = 0.035

# Wrist hopper in the panda_hand frame (from pill_hopper/model.py).
TCP_Z = 0.1034
HOPPER_MOUTH = (0.058, 0.0, 0.127)
HOPPER_CHUTE_EXIT = (0.200, 0.0, 0.190)
HOPPER_ROLLER = (0.200, 0.0, 0.127)  # roller axle center; axle along hand +Y
ROLLER_STEP_RAD = radians(90)

# Calibration target: ArUco 4x4 board (ids 0-5) lying on the table beside the
# arm base, outside both door sweeps and the tray.
CALIBRATION_BOARD = (-0.15, -0.22, TABLE_TOP + 0.001)
CALIBRATION_MARKER_M = 0.05


WOOD = (0.48, 0.32, 0.21)
CREAM = (0.90, 0.88, 0.82)
TRAY_BLUE = (0.31, 0.43, 0.49)


def static_obstacles():
    """Static scene as (name, center_m, size_m, color).

    These become viam-isaac-sim ``obstacle`` components: each is a fixed collider
    in Isaac and a box in Viam's frame system, so the Motion planner avoids the
    same shapes the simulator collides with.
    """
    d, w, h, t = CABINET_DEPTH, CABINET_WIDTH, CABINET_HEIGHT, PANEL
    cx, cy, z0 = CABINET_FRONT_X + d / 2, CABINET_Y, TABLE_TOP
    items = [
        ("table-top", (0.42, 0.0, z0 - 0.025), (1.40, 1.00, 0.05), WOOD),
        ("cabinet-side-low-y", (cx, cy - w / 2 + t / 2, z0 + h / 2), (d, t, h), CREAM),
        ("cabinet-side-high-y", (cx, cy + w / 2 - t / 2, z0 + h / 2), (d, t, h), CREAM),
        ("cabinet-back", (cx + d / 2 - t / 2, cy, z0 + h / 2), (t, w - 2 * t, h), CREAM),
        ("cabinet-roof", (cx, cy, z0 + h - t / 2), (d, w - 2 * t, t), CREAM),
        ("cabinet-floor", (cx, cy, z0 + SHELF_TOPS[0] / 2 + 0.001), (d - t, w - 2 * t, SHELF_TOPS[0] - 0.002), CREAM),
        ("cabinet-shelf", (cx, cy, z0 + SHELF_TOPS[1] - t / 2), (d - t, w - 2 * t, t), CREAM),
    ]
    for i, x in enumerate((-0.25, 1.09)):
        for j, y in enumerate((-0.47, 0.47)):
            items.append((f"table-leg-{i}{j}", (x, y, (z0 - 0.05) / 2), (0.07, 0.07, z0 - 0.05), (0.24, 0.20, 0.17)))
    x0 = WELLS[0][0] - WELL_PITCH / 2 - TRAY_WALL / 2
    x1 = WELLS[-1][0] + WELL_PITCH / 2 + TRAY_WALL / 2
    length, depth = x1 - x0 + TRAY_WALL, WELL_INNER[1] + 2 * TRAY_WALL
    mid = (x0 + x1) / 2
    items += [
        ("tray-floor", (mid, WELL_Y, z0 + TRAY_FLOOR / 2), (length, depth, TRAY_FLOOR), TRAY_BLUE),
        ("tray-wall-front", (mid, WELL_Y - depth / 2 + TRAY_WALL / 2, z0 + TRAY_WALL_H / 2), (length, TRAY_WALL, TRAY_WALL_H), TRAY_BLUE),
        ("tray-wall-back", (mid, WELL_Y + depth / 2 - TRAY_WALL / 2, z0 + TRAY_WALL_H / 2), (length, TRAY_WALL, TRAY_WALL_H), TRAY_BLUE),
    ]
    for k in range(8):
        x = WELLS[0][0] - WELL_PITCH / 2 + k * WELL_PITCH
        items.append((f"tray-divider-{k}", (x, WELL_Y, z0 + TRAY_WALL_H / 2), (TRAY_WALL, depth, TRAY_WALL_H), TRAY_BLUE))
    return items


def bottle_position(letter: str) -> tuple[float, float, float]:
    shelf, y = BOTTLE_SEATS[letter]
    return (BOTTLE_X, y, TABLE_TOP + SHELF_TOPS[shelf])


def mm(xyz):
    return tuple(round(1000 * value, 1) for value in xyz)
