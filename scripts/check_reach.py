"""Kinematic reach and coarse clearance study for the v3 Plug workcell.

Solves Franka IK for every task pose derived from ``src/models/layout.py``
(pre-grasp, grasp, extract per bottle; pour; dispense over each well; door
handle arcs) and scores alternative ``ARM_BASE`` placements.

Approximations, so read the numbers as a screen, not a plan:
- Kinematics are the standard Panda modified-DH (Craig) parameters, flange
  d=0.107, panda_hand yawed -45 deg about the flange. No dynamics, no paths:
  each pose is solved independently (door arcs are continued from the previous
  angle), so a reachable pose is not proof of a collision-free transition.
- Robot geometry: capsules on the joint-origin polyline (upper arm, elbow,
  forearm, wrist, link 7), a hand body box, a finger box, the wrist hopper as
  one oriented box, and, when carried, the vial as a cylinder. Boxes and the
  vial are sampled on a ~1 cm surface grid, so a penetration shallower than
  about 5 mm can be missed. Self-collision and links 0-2 are not checked.
- Obstacles: ``layout.static_obstacles()`` (table top, cabinet panels, pill tray),
  doors at ``DOOR_OPEN_DEG`` (or along their arc), and the non-target vials.

Usage: python scripts/check_reach.py [--no-sweep] [--seeds N]
Writes dist/reach-report.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("layout", ROOT / "src/models/layout.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

# ---------------------------------------------------------------- kinematics
DH_A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
DH_D = [0.333, 0, 0.316, 0, 0.384, 0, 0]
DH_ALPHA = [0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2]
FLANGE_D = 0.107
LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
MARGIN = 0.05
GRASP_TCP = 0.1134  # fingertips, a little deeper than the 0.1034 panda_hand_tcp
CLEAR_OK = 0.015
# Study knobs not in layout.py (overridable from the command line).
HANDLE_PROUD = 0.045  # handle grip line in front of the door face
DISPENSE_GAP = 0.08  # chute exit above the well center; 0.04 puts the hopper box into the 25 mm tray walls


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _tr(x=0.0, y=0.0, z=0.0):
    t = np.eye(4)
    t[:3, 3] = (x, y, z)
    return t


HAND_FROM_FLANGE = _tr(z=FLANGE_D) @ _rz(-math.pi / 4)


PRE = [_rx(DH_ALPHA[i]) @ _tr(x=DH_A[i]) for i in range(7)]


def fk(q, base):
    """Return joint frames 1..7 (world), key points and the panda_hand frame.

    points: [base, f1, f2, f3, f4, forearm offset, f5, f6, f7]."""
    t = _tr(*base)
    frames, pts = [], [t[:3, 3].copy()]
    for i in range(7):
        pre = t @ PRE[i]
        if i == 4:  # forearm elbow offset point
            pts.append(pre[:3, 3].copy())
        c, s = math.cos(q[i]), math.sin(q[i])
        t = pre @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, DH_D[i]], [0, 0, 0, 1.0]])
        frames.append(t)
        pts.append(t[:3, 3].copy())
    return frames, pts, t @ HAND_FROM_FLANGE


def pose_error(q, base, target, tcp):
    _, _, hand = fk(q, base)
    p = hand[:3, :3] @ [0, 0, tcp] + hand[:3, 3]
    rot = Rotation.from_matrix(target[:3, :3].T @ hand[:3, :3]).as_rotvec()
    return np.concatenate([p - target[:3, 3], 0.3 * rot])


def jacobian(q, base, tcp):
    frames, _, hand = fk(q, base)
    pe = hand[:3, :3] @ [0, 0, tcp] + hand[:3, 3]
    z = np.array([f[:3, 2] for f in frames])
    r = pe - np.array([f[:3, 3] for f in frames])
    lin = np.stack([z[:, 1] * r[:, 2] - z[:, 2] * r[:, 1], z[:, 2] * r[:, 0] - z[:, 0] * r[:, 2],
                    z[:, 0] * r[:, 1] - z[:, 1] * r[:, 0]], 1)
    return np.hstack([lin, z]).T


def error_jac(q, base, target, tcp):
    """Analytic residual Jacobian (rotation part linearised about zero error)."""
    j = jacobian(q, base, tcp)
    return np.vstack([j[:3], 0.3 * target[:3, :3].T @ j[3:]])


def manipulability(q, base, tcp):
    j = jacobian(q, base, tcp)
    return float(math.sqrt(max(np.linalg.det(j @ j.T), 0.0)))


# ------------------------------------------------------------------ geometry
def box(name, center, half, rot=np.eye(3)):
    return {"kind": "box", "name": name, "c": np.asarray(center, float), "h": np.asarray(half, float), "R": rot}


def cyl(name, base_center, radius, height):
    return {"kind": "cyl", "name": name, "b": np.asarray(base_center, float), "r": radius, "H": height}


def signed_dist(points, ob):
    """Signed distance from points (N,3) to an obstacle; negative inside."""
    if ob["kind"] == "box":
        local = (points - ob["c"]) @ ob["R"]
        q = np.abs(local) - ob["h"]
    else:
        rad = np.linalg.norm(points[:, :2] - ob["b"][:2], axis=1) - ob["r"]
        ax = np.abs(points[:, 2] - (ob["b"][2] + ob["H"] / 2)) - ob["H"] / 2
        q = np.stack([rad, ax], axis=1)
    out = np.linalg.norm(np.maximum(q, 0), axis=1)
    return out + np.minimum(q.max(axis=1), 0)


def _box_surface(lo, hi, step=0.01):
    lo, hi = np.asarray(lo), np.asarray(hi)
    axes = [np.linspace(lo[k], hi[k], max(2, int(math.ceil((hi[k] - lo[k]) / step)) + 1)) for k in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    on = np.any(np.isclose(g, lo) | np.isclose(g, hi), axis=1)
    return g[on]


def _cyl_surface(axis_origin, axis_dir, radius, length, step=0.01):
    """Cylinder surface samples in hand coordinates along hand axis axis_dir."""
    d = np.asarray(axis_dir, float)
    u = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.9 else np.cross(d, [1.0, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.linspace(0, 2 * math.pi, 18, endpoint=False)
    pts = []
    for s in np.linspace(0, length, max(2, int(length / step) + 1)):
        for rr in ([radius] if 0 < s < length else [0, radius / 2, radius]):
            for a in ang:
                pts.append(np.asarray(axis_origin) + s * d + rr * (math.cos(a) * u + math.sin(a) * v))
    return np.unique(np.round(pts, 6), axis=0)


HAND_PARTS = {
    "hand": _box_surface((-0.04, -0.10, -0.01), (0.04, 0.10, 0.07)),  # Isaac hand_capsule bounds
    "fingers": _box_surface((-0.012, -0.045, 0.075), (0.012, 0.045, 0.125)),
    "hopper": _box_surface((0.04, -0.055, -0.006), (0.23, 0.07, 0.19)),
}
# Capsules: (name, point index a, point index b, radius) over fk() points
# pts = [base, j1, j2, j3, j4, forearm-offset, j5, j6, j7(flange)]
CAPSULES = [("upper_arm", 2, 3, 0.06), ("elbow", 3, 4, 0.07), ("forearm_a", 4, 5, 0.065),
            ("forearm_b", 5, 6, 0.06), ("wrist", 7, 8, 0.065), ("link7", 8, 9, 0.055)]


def robot_points(q, base, carry_vial):
    _, pts, hand = fk(q, base)
    pts.append(hand[:3, 3])
    pts = np.array(pts)
    out = []
    for name, a, b, r in CAPSULES:
        n = max(2, int(np.linalg.norm(pts[b] - pts[a]) / 0.01) + 1)
        seg = pts[a] + np.linspace(0, 1, n)[:, None] * (pts[b] - pts[a])
        out.append((name, seg, r))
    parts = dict(HAND_PARTS)
    if carry_vial:
        # Carried vial: axis along hand +X (mouth toward the hopper), gripped GRASP_HEIGHT above its base.
        parts["vial"] = _cyl_surface((-L.GRASP_HEIGHT, 0, GRASP_TCP), (1, 0, 0), L.VIAL_RADIUS, L.VIAL_HEIGHT)
    for name, local in parts.items():
        out.append((name, local @ hand[:3, :3].T + hand[:3, 3], 0.0))
    return out


def clearance(q, base, obstacles, carry_vial=False):
    best = (math.inf, None)
    for name, p, r in robot_points(q, base, carry_vial):
        for ob in obstacles:
            d = float(signed_dist(p, ob).min()) - r
            if d < best[0]:
                best = (d, f"{name}/{ob['name']}")
    return best


def door_box(side, angle_deg):
    """Door slab as an oriented box. side 'left' hinges at the -Y front corner."""
    th = math.radians(angle_deg)
    sgn = 1 if side == "left" else -1
    hinge = np.array([L.CABINET_FRONT_X, L.CABINET_Y - sgn * L.CABINET_WIDTH / 2, L.TABLE_TOP])
    along = np.array([-math.sin(th), sgn * math.cos(th), 0.0])  # hinge -> free edge
    out = np.array([-math.cos(th), -sgn * math.sin(th), 0.0])  # outward face normal
    rot = np.column_stack([along, out, [0, 0, 1.0]])
    c = hinge + along * L.DOOR_WIDTH / 2 + out * L.PANEL / 2 + [0, 0, L.CABINET_HEIGHT / 2]
    return box(f"door_{side}", c, (L.DOOR_WIDTH / 2, L.PANEL / 2, L.CABINET_HEIGHT / 2), rot), hinge, along, out


def scene(door_angles=(None, None), skip_vial=None):
    """Static boxes from layout.static_obstacles() (table, cabinet, tray), doors, and the other vials."""
    obs = [box(name, c, np.asarray(size) / 2) for name, c, size, _ in L.static_obstacles()
           if not name.startswith("table-leg")]
    for side, ang in zip(("left", "right"), door_angles):
        obs.append(door_box(side, L.DOOR_OPEN_DEG if ang is None else ang)[0])
    for letter in L.BOTTLE_SEATS:
        if letter != skip_vial:
            obs.append(cyl(f"vial_{letter}", L.bottle_position(letter), L.VIAL_RADIUS, L.VIAL_HEIGHT))
    return obs


# ------------------------------------------------------------------------ IK
def frame(pos, hand_x, hand_z):
    x, z = np.asarray(hand_x, float), np.asarray(hand_z, float)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    t[:3, 3] = pos
    return t


SEEDS0 = [np.array(s) for s in (
    [0, 0, 0, -1.57, 0, 1.57, 0.785], [0, 0.4, 0, -2.0, 0, 2.4, 0.785], [0, -0.3, 0, -2.2, 0, 1.9, 0.785],
    [-0.8, 0.3, 0, -2.0, 0, 2.3, 0.0], [0.8, 0.3, 0, -2.0, 0, 2.3, 1.5], [0, 0.5, 0, -1.2, 1.57, 1.57, 0],
    [0, 0.5, 0, -1.2, -1.57, 1.57, 0], [0, 0.2, 0, -2.4, 0, 3.0, -0.785],
    # Horizontal-approach, hopper-up grasps found by random restarts (wrist q5 near -2.8).
    [0.94, 1.32, -1.02, -2.31, -2.84, 1.75, -1.37], [0.2, 0.57, 0.17, -2.43, -2.8, 1.68, -2.49],
    [-0.99, 0.74, 0.58, -2.27, 2.6, 1.95, -2.57], [1.08, 0.79, -0.66, -2.26, -2.56, 1.99, -2.09],
    [1.74, 0.39, -2.1, -2.28, 2.57, 2.41, -1.55], [-0.59, -0.25, 0.82, -2.2, -2.66, 2.67, -2.61])]


def solve(target, base, tcp, obstacles, carry=False, n_random=8, rng=None, near=None, max_jump=0.5):
    """Best IK solution: converged, then clearance up to CLEAR_OK, then joint margin.

    With ``near`` (path continuation) seeds are perturbations of it and solutions further than
    ``max_jump`` rad in any joint are rejected."""
    lo, hi = LO + MARGIN, HI - MARGIN
    rng = rng or np.random.default_rng(0)
    if near is None:
        seeds = SEEDS0 + [rng.uniform(lo, hi) for _ in range(n_random)]
    else:
        near = np.asarray(near)
        seeds = [near] + [near + rng.normal(0, 0.3, 7) for _ in range(n_random)]
    best = None
    for s in seeds:
        r = least_squares(pose_error, np.clip(s, lo, hi), jac=error_jac, bounds=(lo, hi),
                          args=(base, target, tcp), xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=100)
        e = pose_error(r.x, base, target, tcp)
        pos_mm, ori_deg = 1000 * np.linalg.norm(e[:3]), math.degrees(np.linalg.norm(e[3:]) / 0.3)
        ok = pos_mm < 1.0 and ori_deg < 0.5 and (near is None or np.abs(r.x - near).max() <= max_jump)
        clr, pair = clearance(r.x, base, obstacles, carry) if ok else (-math.inf, None)
        margin = float(min((r.x - LO).min(), (HI - r.x).min()))
        cand = {"solved": ok, "q": r.x.round(4).tolist(), "pos_err_mm": round(pos_mm, 2),
                "ori_err_deg": round(ori_deg, 2), "margin_rad": round(margin, 3),
                "clear_mm": round(1000 * clr, 1) if ok else None, "closest": pair}
        key = (ok, min(clr, CLEAR_OK) if ok else -pos_mm, margin)
        if best is None or key > best[0]:
            best = (key, cand)
        if ok and clr >= 0.03 and margin >= 0.2:
            break
    out = best[1]
    out["manip"] = round(manipulability(np.array(out["q"]), base, tcp), 4)
    out["good"] = bool(out["solved"] and out["clear_mm"] >= 1000 * CLEAR_OK)
    return out


# ---------------------------------------------------------------- task poses
X, Y, Z = np.eye(3)


def task_poses():
    """Yield (group, name, [(variant, target, tcp, obstacles, carry)])."""
    for letter in L.BOTTLE_SEATS:
        b = np.array(L.bottle_position(letter))
        g = b + [0, 0, L.GRASP_HEIGHT]
        yield "pick", f"{letter} pre-grasp", [("", frame(g - [0.15, 0, 0], Z, X), GRASP_TCP, scene(), False)]
        yield "pick", f"{letter} grasp", [("", frame(g, Z, X), GRASP_TCP, scene(skip_vial=letter), False)]
        yield "pick", f"{letter} extract", [("", frame(g + [-0.22, 0, 0.01], Z, X), GRASP_TCP,
                                             scene(skip_vial=letter), True)]
    pour = np.array([0.25, -0.05, 1.10])
    obs = scene(skip_vial="A")  # carried vial removed from its seat
    yield "pour", "pour roll 90 (hand Z=+X)", [("X=+Y", frame(pour, Y, X), GRASP_TCP, obs, True),
                                                ("X=-Y", frame(pour, -Y, X), GRASP_TCP, obs, True)]
    yield "pour", "pour (hand X=-Z)", [(f"Z={n}", frame(pour, -Z, d), GRASP_TCP, obs, True)
                                       for n, d in (("+X", X), ("-X", -X), ("+Y", Y), ("-Y", -Y))]
    exit_ = np.array(L.HOPPER_CHUTE_EXIT)
    for k, w in enumerate(L.WELLS):
        variants = []
        for n, d in (("+X", X), ("-X", -X), ("+Y", Y), ("-Y", -Y)):
            rot = frame((0, 0, 0), -Z, d)[:3, :3]
            origin = np.array(w) + [0, 0, DISPENSE_GAP] - rot @ exit_
            variants.append((f"Z={n}", frame(origin, -Z, d), 0.0, scene(), False))
        yield "dispense", f"well {k}", variants


def _yawed(v, deg):
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]])


# Grasps of a horizontal bar handle, as functions of the door's outward normal.
# "face": the caller's spec, approach into the door face with the fingers opening vertically.
# The bar can sit at any yaw between vertical-closing pads, so the approach may be yawed
# about world Z; that swings the hopper (on hand +X) away from the door face.
DOOR_GRASPS = {f"face Y={'+' if sy > 0 else '-'}Z yaw {yaw:+d}": (lambda out, sy=sy, yaw=yaw: (sy * Z, _yawed(-out, yaw)))
               for sy in (1, -1) for yaw in (0, -45, -60, 45, 60)}
# Alternative: top-down onto the bar, fingers closing across it (along the door normal).
DOOR_GRASPS["top-down Y=+n"] = lambda out: (out, -Z)
DOOR_GRASPS["top-down Y=-n"] = lambda out: (-out, -Z)


def door_handle_target(side, angle, grasp):
    """Horizontal bar handle 0.03 m in from the free edge, HANDLE_PROUD off the face, at the bay seam."""
    _, hinge, along, out = door_box(side, angle)
    p = hinge + along * (L.DOOR_WIDTH - 0.03) + out * (L.PANEL + HANDLE_PROUD) + [0, 0, 0.40]
    hy, hz = DOOR_GRASPS[grasp](out)
    return frame(p - L.TCP_Z * hz, np.cross(hy, hz), hz)  # panda_hand origin, TCP on the bar


def push_target(side, angle, down):
    """Push the door's inner face near its free edge with the -Y end of the hand body.

    The hand body (+-0.10 m in Y) is wider than link 7 and the hopper (y >= -0.055), so its end
    face is the part that touches the door."""
    _, hinge, along, out = door_box(side, angle)
    bay_mid = (L.SHELF_TOPS[1] + L.CABINET_HEIGHT - L.PANEL) / 2  # middle of the upper bay, clear of shelves
    contact = hinge + along * (L.DOOR_WIDTH - 0.05) + [0, 0, bay_mid]
    hy = -out
    hz = -Z if down else -along
    # Checked 20 mm before contact, so the clearance threshold still applies to every other part.
    origin = contact - out * (0.10 + 0.02) - hz * 0.03
    return frame(origin, np.cross(hy, hz), hz)


def _arc(side, base, angles, make, rng):
    """Follow make(angle) through angles; return (last angle reached, limiting result, start result)."""
    doors = (lambda a: (a, 0.0)) if side == "left" else (lambda a: (L.DOOR_OPEN_DEG, a))
    best = None
    for start in range(3):  # several IK branches at the first angle; greedy continuation is seed-sensitive
        srng = np.random.default_rng(start)
        first = solve(make(angles[0]), base, 0.0, scene(doors(angles[0])), rng=srng)
        res = (None, {**first, "angle": float(angles[0])}, first)
        if first["good"]:
            reached, q, limit = float(angles[0]), first["q"], None
            for a in angles[1:]:
                r = solve(make(a), base, 0.0, scene(doors(a)), n_random=4, rng=srng, near=q)
                if not r["good"]:
                    limit = {**r, "angle": float(a)}
                    break
                reached, q = float(a), r["q"]
            res = (reached, limit, first)
        progress = lambda t: -1 if t[0] is None else abs(t[0] - angles[0])
        if best is None or progress(res) > progress(best):
            best = res
        if best[1] is None:
            break
    return best


def door_arc(side, base, step=5.0, rng=None):
    """Pull: max angle reached continuously from 0 deg along the handle arc (IK, clearance >= CLEAR_OK,
    no joint jump > 0.5 rad). Push: min angle from which the hand can push the inner face on to
    DOOR_OPEN_DEG. The left door opens first (right closed); the right door opens with the left open."""
    up = np.arange(0, L.DOOR_OPEN_DEG + 1e-6, step)
    best, tried = None, {}
    for grasp in DOOR_GRASPS:
        reached, limit, first = _arc(side, base, up, lambda a: door_handle_target(side, a, grasp), rng)
        tried[grasp] = reached
        if best is None or (reached is not None and (best["max_deg"] is None or reached > best["max_deg"])):
            best = {"variant": grasp, "max_deg": reached, "start": first, "limiting": limit}
    best["all_variants"] = tried
    push = {}
    for down in (True, False):
        lowest, limit, _ = _arc(side, base, up[::-1], lambda a: push_target(side, a, down), rng)
        push["hand Z down" if down else "hand Z toward hinge"] = {"from_deg": lowest, "limiting": limit}
    best["push"] = push
    return best


ONLY = [None]


def evaluate(base, rng, door_step=5.0):
    rows = []
    for group, name, variants in ([] if ONLY[0] == "doors" else task_poses()):
        results = []
        for vname, target, tcp, obs, carry in variants:
            r = solve(target, base, tcp, obs, carry, rng=rng)
            r["variant"] = vname
            results.append(r)
        results.sort(key=lambda r: (r["good"], r["solved"], r["clear_mm"] or -1e9, r["margin_rad"]), reverse=True)
        rows.append({"group": group, "pose": name, **results[0],
                     "alternatives": {r["variant"]: r["clear_mm"] if r["solved"] else "no IK" for r in results}})
    doors = {} if ONLY[0] == "poses" else {side: door_arc(side, base, door_step, rng) for side in ("left", "right")}
    return rows, doors


def door_ok(d):
    """Door opens fully: by pulling alone, or by pulling far enough to hand over to a push."""
    pulled = d["max_deg"] if d["max_deg"] is not None else -1.0
    pushes = [v["from_deg"] for v in d["push"].values() if v["from_deg"] is not None]
    return pulled >= L.DOOR_OPEN_DEG - 1e-6 or any(pulled >= f for f in pushes)


def score(rows, doors):
    good = sum(r["good"] for r in rows) + sum(door_ok(d) for d in doors.values())
    margins = [r["margin_rad"] for r in rows if r["solved"]]
    return good / (len(rows) + len(doors)), (min(margins) if margins else 0.0)


def print_table(rows, doors):
    print(f"{'pose':26s} {'var':5s} {'IK':3s} {'pos mm':>7s} {'ori deg':>7s} {'margin':>6s} "
          f"{'manip':>6s} {'clear mm':>8s}  closest pair")
    for r in rows:
        print(f"{r['pose']:26s} {r['variant']:5s} {'yes' if r['solved'] else 'NO':3s} {r['pos_err_mm']:7.2f} "
              f"{r['ori_err_deg']:7.2f} {r['margin_rad']:6.3f} {r['manip']:6.3f} "
              f"{r['clear_mm'] if r['clear_mm'] is not None else float('nan'):8.1f}  {r['closest']}"
              + ("" if len(r["alternatives"]) < 2 else f"   alts {r['alternatives']}"))
    for side, d in doors.items():
        lim = d["limiting"]
        why = "none (full arc)" if lim is None else (
            f"at {lim.get('angle', 0.0)} deg: IK {lim['solved']}, pos err {lim['pos_err_mm']} mm, "
            f"clear {lim['clear_mm']} mm at {lim['closest']}")
        print(f"door {side:5s}: best grasp '{d['variant']}' reaches {d['max_deg']} of {L.DOOR_OPEN_DEG} deg; "
              f"limit {why}")
        print(f"            pull reach per grasp {d['all_variants']}")
        print("            push inner face to open: " + "; ".join(
            f"{k}: from {v['from_deg']} deg" for k, v in d["push"].items()))


def _sweep_one(b):
    r2, d2 = evaluate(b, np.random.default_rng(7), door_step=10.0)
    f, m = score(r2, d2)
    bad = [r["pose"] for r in r2 if not r["good"]] + [f"door_{s}" for s, d in d2.items() if not door_ok(d)]
    return {"base": b, "fraction_good": round(f, 3), "min_margin": round(m, 3), "failing": bad}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--base", type=float, nargs=3, default=None, help="override ARM_BASE (m)")
    ap.add_argument("--only", choices=["doors", "poses"], default=None)
    for knob in ("GRASP_HEIGHT", "WELL_Y", "DOOR_OPEN_DEG", "HANDLE_PROUD", "DISPENSE_GAP", "WELL_X0"):
        ap.add_argument("--" + knob.lower().replace("_", "-"), type=float, default=None)
    args = ap.parse_args()
    global HANDLE_PROUD, DISPENSE_GAP
    for knob in ("GRASP_HEIGHT", "WELL_Y", "DOOR_OPEN_DEG"):
        if getattr(args, knob.lower()) is not None:
            setattr(L, knob, getattr(args, knob.lower()))
    x0 = args.well_x0 if args.well_x0 is not None else L.WELLS[0][0]
    L.WELLS = tuple((x0 + L.WELL_PITCH * d, L.WELL_Y, L.TABLE_TOP) for d in range(7))
    HANDLE_PROUD = args.handle_proud if args.handle_proud is not None else HANDLE_PROUD
    DISPENSE_GAP = args.dispense_gap if args.dispense_gap is not None else DISPENSE_GAP
    ONLY[0] = args.only
    rng = np.random.default_rng(7)

    _, pts, hand = fk(np.array([0, 0, 0, -math.pi / 2, 0, math.pi / 2, math.pi / 4]), (0, 0, 0))
    print(f"FK check q=[0,0,0,-pi/2,0,pi/2,pi/4]: flange {np.round(hand[:3, 3], 4)}, hand x-axis "
          f"{np.round(hand[:3, 0], 3)}, hand z-axis {np.round(hand[:3, 2], 3)}")

    base = tuple(args.base) if args.base else L.ARM_BASE
    rows, doors = evaluate(base, rng)
    print(f"\nARM_BASE = {base}")
    print_table(rows, doors)
    frac, marg = score(rows, doors)
    print(f"score: {frac:.2f} of poses good (IK + clearance >= {1000 * CLEAR_OK:.0f} mm), min margin {marg:.3f} rad")

    sweep = []
    if not args.no_sweep:
        print("\nbase sweep (fraction good, min joint margin; door arcs at 10 deg steps):")
        bases = [(round(float(bx), 3), round(float(by), 3), L.TABLE_TOP)
                 for bx in np.arange(-0.15, 0.0501, 0.05) for by in np.arange(0.0, 0.2001, 0.05)]
        with multiprocessing.get_context("fork").Pool() as pool:
            sweep = pool.map(_sweep_one, bases)
        for e in sweep:
            print(f"  base {e['base']}: {e['fraction_good']:.2f}  margin {e['min_margin']:.3f}  "
                  f"failing: {', '.join(e['failing']) or '-'}")
        best = max(sweep, key=lambda s: (s["fraction_good"], s["min_margin"]))
        print(f"best base: {best['base']}  fraction {best['fraction_good']}  margin {best['min_margin']}")

    out = ROOT / "dist/reach-report.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"base": base, "clearance_threshold_mm": 1000 * CLEAR_OK, "poses": rows,
                               "doors": doors, "sweep": sweep}, indent=1, default=float))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    sys.exit(main())
