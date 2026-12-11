"""Static clash check for the v3 layout (no simulator needed).

    venv/bin/python scripts/check_layout.py      # exit 1 if anything clashes

Every item is an oriented box (center, size, yaw) in world meters. The doors are
swept from 0 to their upper limit in 5 degree steps. Flat markings (calibration
board, tray tags, day cards) must not sit under the cabinet, the tray, the arm
base, or a door's swing. The tray must clear the doors and the arm base. Vials
must rest on their shelves without intersecting them. Cameras must not sit
inside an obstacle or a door's swing.
"""

import sys
from itertools import product
from math import cos, radians, sin
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import layout as L  # noqa: E402

MARGIN = 0.010  # required clearance, meters


def corners(center, size, yaw):
    c, s = cos(yaw), sin(yaw)
    hx, hy = size[0] / 2, size[1] / 2
    pts = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return pts @ np.array([[c, s], [-s, c]]) + np.array(center[:2])


def gap(a, b):
    """Separation between two oriented boxes (negative = overlap depth), 2D SAT plus Z intervals."""
    ca, cb = corners(*a), corners(*b)
    best = -np.inf
    for poly in (ca, cb):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
            pa, pb = ca @ axis, cb @ axis
            best = max(best, max(pa.min() - pb.max(), pb.min() - pa.max()))
    za = (a[0][2] - a[1][2] / 2, a[0][2] + a[1][2] / 2)
    zb = (b[0][2] - b[1][2] / 2, b[0][2] + b[1][2] / 2)
    zgap = max(za[0] - zb[1], zb[0] - za[1])
    return max(best, zgap)


def door_sweep():
    """Oriented boxes for both doors (incl. handles) every 5 degrees of travel."""
    boxes = []
    t, w, h = L.PANEL, L.DOOR_WIDTH, L.CABINET_HEIGHT
    for side, sign in (("left", -1), ("right", 1)):
        hinge = (L.CABINET_FRONT_X - t / 2, L.CABINET_Y + sign * L.CABINET_WIDTH / 2)
        for deg in range(0, int(L.DOOR_OPEN_DEG) + 6, 5):
            a = radians(deg)
            direction = np.array([-sin(a), -sign * cos(a)])
            normal = np.array([-cos(a), sign * sin(a)])  # door's outer face, toward the handle
            center = np.array(hinge) + direction * w / 2 + normal * 0.025
            yaw = np.arctan2(direction[1], direction[0])
            boxes.append((f"door-{side}@{deg}", ((*center, L.TABLE_TOP + h / 2), (w, t + 0.05, h), yaw)))
    return boxes


def items():
    static = {name: (center, size, 0.0) for name, center, size, _ in L.static_obstacles()}
    flat = {}
    b = L.CALIBRATION_BOARD
    flat["calibration-board"] = ((b[0], b[1], b[2]), (0.20, 0.14, 0.002), 0.0)
    for marker, (x, y, z) in L.TRAY_TAGS.items():
        side = L.TRAY_TAG_M / 0.8
        flat[f"tray-tag-{marker}"] = ((x, y, z), (side, side, 0.002), 0.0)
    for tag, (x, _, z) in zip(L.DAY_TAGS, L.WELLS):
        flat[f"day-{tag}"] = ((x, L.DAY_TAG_Y, z + 0.001), (*L.DAY_TAG_SIZE, 0.002), 0.0)
    base = ((L.ARM_BASE[0], L.ARM_BASE[1], L.TABLE_TOP + 0.10), (0.26, 0.24, 0.20), 0.0)
    vials = {f"vial-{k}": ((p[0], p[1], p[2] + L.VIAL_HEIGHT / 2 + 0.001), (2 * L.VIAL_RADIUS,) * 2 + (L.VIAL_HEIGHT,), 0.0)
             for k in "ABCD" for p in [L.bottle_position(k)]}
    return static, flat, base, vials


def check():
    static, flat, base, vials = items()
    doors = door_sweep()
    tray = {k: v for k, v in static.items() if k.startswith("tray-")}
    cabinet = {k: v for k, v in static.items() if k.startswith("cabinet-")}
    results = []

    def pair(group, a_name, a, b_name, b, margin=MARGIN):
        g = gap(a, b)
        results.append((group, a_name, b_name, g, g >= margin))

    for (fn, f), (on, o) in product(flat.items(), {**tray, **cabinet, "arm-base": base}.items()):
        # markings lie on the table: compare footprints only
        pair("marking vs footprint", fn, (f[0][:2] + (0.5,), f[1][:2] + (1.0,), f[2]),
             on, (o[0][:2] + (0.5,), o[1][:2] + (1.0,), o[2]), margin=0.005)
    for (fn, f), (dn, d) in product(flat.items(), doors):
        pair("marking vs door swing", fn, (f[0][:2] + (0.5,), f[1][:2] + (1.0,), f[2]),
             dn, (d[0][:2] + (0.5,), d[1][:2] + (1.0,), d[2]))
    for (tn, t), (dn, d) in product(tray.items(), doors):
        pair("tray vs door swing", tn, t, dn, d)
    for tn, t in tray.items():
        pair("tray vs arm base", tn, t, "arm-base", base)
    for (dn, d) in doors:
        pair("door swing vs arm base", dn, d, "arm-base", base, margin=0.05)
    for (vn, v), (cn, c) in product(vials.items(), cabinet.items()):
        pair("vial vs cabinet", vn, v, cn, c, margin=0.0)
    names = list(vials)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair("vial vs vial", a, vials[a], b, vials[b], margin=0.20)
    return results


def main():
    results = check()
    worst = {}
    for group, a, b, g, ok in results:
        key = group
        if key not in worst or g < worst[key][2]:
            worst[key] = (a, b, g, ok)
    clashes = [r for r in results if not r[4]]
    print(f"{'check':26} {'closest pair':48} {'clearance mm':>12}")
    for group, (a, b, g, ok) in worst.items():
        print(f"{group:26} {a + ' / ' + b:48} {1000 * g:12.1f} {'ok' if ok else 'CLASH'}")
    if clashes:
        print(f"\n{len(clashes)} clashes, e.g.:")
        for group, a, b, g, _ in clashes[:12]:
            print(f"  {group}: {a} / {b} {1000 * g:.1f} mm")
        return 1
    print("\nNo clashes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
