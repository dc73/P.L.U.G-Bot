"""Joint waypoints for the physical pick, pour and dispense cycle of every bottle.

Bottle A's pickup path is the hand-calibrated one in ``src/models/bench_motion.py``.
B, C and D reuse its hand orientations: each A waypoint's hand pose is shifted by the
seat offset in small steps, solving IK from the previous solution so the arm stays on
the same branch. After the pour (joint 7 rolled 180 deg, hand +X pointing down) the
hopper sits upright under the inverted vial, so every dispense pose keeps hand +X down
and puts the chute exit DISPENSE_GAP above the well centre.

    $ISAAC_PY scripts/plan_pour_path.py            # writes dist/pour-path.json

Uses scripts/check_reach.py kinematics (standard Panda DH, panda_hand at -45 deg).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import check_reach as R  # noqa: E402
from models import layout as L  # noqa: E402

_src = (ROOT / "src/models/bench_motion.py").read_text()
BM = {}
exec(_src[_src.index("HOME = "):_src.index("class BenchMotion")], BM)  # constants only, no viam import

DISPENSE_GAP = 0.07  # chute exit above the well centre; 0.045 put the hopper box on the tray dividers
PICK_NAMES = ("OUT", "PRE", "GRASP", "LIFT", "BACK", "CLEAR")


def obstacles(skip_vial=None):
    """Open-front v3: static boxes and the vials still on their seats, no doors."""
    obs = [R.box(n, c, np.asarray(s) / 2) for n, c, s, _ in L.static_obstacles() if not n.startswith("table-leg")]
    for k in L.BOTTLE_SEATS:
        if k != skip_vial:
            obs.append(R.cyl(f"vial_{k}", L.bottle_position(k), L.VIAL_RADIUS, L.VIAL_HEIGHT))
    return obs


def hand(q_deg):
    return R.fk(np.radians(q_deg), L.ARM_BASE)[2]


def follow(start_q, start_T, end_T, obs, carry, steps=12):
    """Track a straight Cartesian line (position and rotation) with IK continuation."""
    from scipy.spatial.transform import Rotation, Slerp
    rots = Slerp([0, 1], Rotation.from_matrix([start_T[:3, :3], end_T[:3, :3]]))
    q = np.radians(start_q)
    path = []
    for f in np.linspace(0, 1, steps + 1)[1:]:
        T = np.eye(4)
        T[:3, :3] = rots(f).as_matrix()
        T[:3, 3] = (1 - f) * start_T[:3, 3] + f * end_T[:3, 3]
        sol = R.solve(T, L.ARM_BASE, 0.0, obs, carry=carry, near=q, n_random=6, max_jump=0.35)
        if not sol["solved"]:
            raise RuntimeError(f"IK lost the branch at fraction {f:.2f}: {sol}")
        q = np.array(sol["q"])
        path.append(q)
    return path, sol


def mirrored(q_deg, T, obs, carry):
    """Solve T from mirrors of q (odd joints negated), trying the wrist roll offsets the
    -45 deg hand mount can need; keep the converged solution with the most clearance."""
    q = np.radians(q_deg)
    best = None
    for roll in (0, 90, -90, 180, -180):
        seed = np.array([-q[0], q[1], -q[2], q[3], -q[4], q[5], -q[6] + math.radians(roll)])
        seed = np.clip(seed, R.LO + R.MARGIN, R.HI - R.MARGIN)
        sol = R.solve(T, L.ARM_BASE, 0.0, obs, carry=carry, near=seed, n_random=10, max_jump=0.6)
        if sol["solved"] and (best is None or (sol["clear_mm"], sol["margin_rad"]) > (best["clear_mm"], best["margin_rad"])):
            best = sol
    if best is None:
        raise RuntimeError("no mirrored IK solution")
    return best


def deg(q):
    return [round(math.degrees(v), 3) for v in q]


def best_grasp(T, obs):
    """Global IK for a grasp, preferring clearance, from fixed and random seeds."""
    best = None
    for seed in range(4):
        sol = R.solve(T, L.ARM_BASE, 0.0, obs, n_random=30, rng=np.random.default_rng(seed))
        if sol["solved"] and (best is None or (sol["clear_mm"], sol["margin_rad"]) > (best["clear_mm"], best["margin_rad"])):
            best = sol
    if best is None:
        raise RuntimeError("no grasp IK solution")
    return np.array(best["q"])


def plan_bottle(letter):
    """Try approach yaws until one gives a continuous pick, pour and dispense plan."""
    errors = []
    for yaw in (0, 10, -10, 20, -20, 30, -30, 35, -35):
        try:
            plan = plan_bottle_yaw(letter, yaw)
            plan["approach_yaw_deg"] = yaw
            return plan
        except RuntimeError as error:
            errors.append(f"yaw {yaw}: {str(error)[:60]}")
    raise RuntimeError("; ".join(errors))


def plan_bottle_yaw(letter, yaw_deg):
    """Pickup, pour and dispense joint paths for one bottle, all on one IK branch.

    The approach is A's, moved to this seat and turned by yaw_deg about the bottle axis."""
    if letter == "A" and yaw_deg:
        raise RuntimeError("A keeps its calibrated path")
    a_seat = np.array(L.bottle_position("A"))
    seat = np.array(L.bottle_position(letter))
    c, s_ = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    seat_obs, carry_obs = obstacles(skip_vial=letter), obstacles(skip_vial=letter)
    target = {}
    for name in PICK_NAMES:
        T = hand(BM[name]).copy()
        T[:3, :3] = Rz @ T[:3, :3]
        T[:3, 3] = seat + Rz @ (T[:3, 3] - a_seat)
        target[name] = T
    if letter == "A":
        pick = {name: list(BM[name]) for name in PICK_NAMES}
        final = BM["TRANSFER"][-1]
        carry = [list(t) for t in BM["TRANSFER"]]
    else:
        grasp = best_grasp(target["GRASP"], seat_obs)
        pick = {"GRASP": deg(grasp)}
        for frm, to, obs, carried in (("GRASP", "PRE", seat_obs, False), ("PRE", "OUT", seat_obs, False),
                                      ("GRASP", "LIFT", carry_obs, True), ("LIFT", "BACK", carry_obs, True),
                                      ("BACK", "CLEAR", carry_obs, True)):
            q0 = pick[frm]
            path, _ = follow(q0, hand(q0), target[to], obs, carried, steps=8)
            pick[to] = deg(path[-1])
        # Carry out to the pour station along a straight line, keeping the vial upright.
        q0 = pick["CLEAR"]
        path, _ = follow(q0, hand(q0), hand(BM["TRANSFER"][-1]), carry_obs, True, steps=10)
        carry = [deg(p) for p in path[::3]] + [deg(path[-1])]
        final = carry[-1]
    sign = 1 if final[6] + 180 <= 166 else -1
    if not -166 <= final[6] + sign * 180 <= 166:
        raise RuntimeError(f"joint 7 at {final[6]:.0f} deg cannot roll 180 deg")
    pour = carry + [[*final[:-1], final[6] + sign * a] for a in (45, 90, 135, 180)]
    poured = pour[-1]
    rot = hand(poured)[:3, :3]
    chute = np.array(L.HOPPER_CHUTE_EXIT)
    q, wells = poured, []
    for i, w in enumerate(L.WELLS):
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = np.array(w) + [0, 0, DISPENSE_GAP] - rot @ chute
        path, sol = follow(q, hand(q), T, obstacles(skip_vial=letter), True, steps=10 if i == 0 else 4)
        wells.append({"approach": [deg(p) for p in path[:-1]], "q": deg(path[-1]),
                      "clear_mm": sol["clear_mm"], "closest": sol["closest"]})
        q = deg(path[-1])
    return {"pick": pick, "pour": pour, "wells": wells,
            "poured_hand_x": np.round(rot[:, 0], 3).tolist(), "poured_hand_z": np.round(rot[:, 2], 3).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/pour-path.json")
    args = parser.parse_args()
    report = {"home": list(BM["HOME"]), "side": list(BM["SIDE"]), "bottles": {}, "notes": []}

    for letter in "ABCD":
        try:
            report["bottles"][letter] = plan_bottle(letter)
        except RuntimeError as error:
            report["bottles"][letter] = {"error": str(error)}
            report["notes"].append(f"{letter}: {error}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for letter, b in report["bottles"].items():
        if "error" in b:
            print(letter, "FAILED", b["error"])
            continue
        print(letter, "GRASP", b["pick"]["GRASP"], "poured", b["pour"][-1])
        for i, w in enumerate(b["wells"]):
            print("  ", L.DAY_TAGS[i], w["q"], "clear", w["clear_mm"], w["closest"])
    print("\n".join(report["notes"]))


if __name__ == "__main__":
    main()
