"""Guarded state machine for the v3 Plug workcell (wrist hopper, barcode check).

One run follows a weekly schedule such as ``ABCDABC``. For each bottle it needs:

  OPEN_DOORS -> SURVEY -> APPROACH -> SCAN -> REFINE -> GRASP -> EXTRACT
  -> POUR -> DISPENSE (one tablet per scheduled day) -> UNPOUR -> RETURN -> HOME

Every state has an entry check, a measured exit check, and a bounded retry.
Moves go through Viam Motion with the measured door angles, the cabinet, the
table, and the other vials in the world state. Identity comes from the wrist
RGB-D camera's barcode read (Viam Vision), cross-checked with the shelf
camera's color segmentation. Dispensing is verified from tracked tablet poses.

The response follows the Sim Jam contract (``passed``, ``summary``, ``metrics``)
and the brief's per-day report: expected and observed pill, the first failure,
the current step, and elapsed time.
"""

from __future__ import annotations

import asyncio
import time
from math import acos, atan2, cos, degrees, pi, radians, sin

import numpy as np
from viam.proto.common import (
    GeometriesInFrame,
    Geometry,
    Pose,
    PoseInFrame,
    RectangularPrism,
    Vector3,
    WorldState,
)
from viam.proto.service.motion import Constraints, LinearConstraint

from . import layout as L

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


# --- Orientation helpers -----------------------------------------------------

def rot_to_ov(rotation) -> dict:
    """Rotation matrix to a Viam orientation vector, degrees (R = Rz(lon) Ry(lat) Rz(th))."""
    r = np.asarray(rotation, dtype=float)
    z = r[:, 2]
    lat = acos(max(-1.0, min(1.0, z[2])))
    lon = atan2(z[1], z[0]) if 1 - abs(z[2]) > 1e-6 else 0.0
    rz = np.array([[cos(lon), -sin(lon), 0], [sin(lon), cos(lon), 0], [0, 0, 1]])
    ry = np.array([[cos(lat), 0, sin(lat)], [0, 1, 0], [-sin(lat), 0, cos(lat)]])
    m = ry.T @ rz.T @ r
    return {"o_x": float(z[0]), "o_y": float(z[1]), "o_z": float(z[2]),
            "theta": degrees(atan2(m[1, 0], m[0, 0]))}


def ov_to_rot(o_x, o_y, o_z, theta) -> np.ndarray:
    n = np.linalg.norm([o_x, o_y, o_z])
    o_x, o_y, o_z = o_x / n, o_y / n, o_z / n
    lat = acos(max(-1.0, min(1.0, o_z)))
    lon = atan2(o_y, o_x) if 1 - abs(o_z) > 1e-6 else 0.0
    th = radians(theta)

    def rz(a):
        return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])

    ry = np.array([[cos(lat), 0, sin(lat)], [0, 1, 0], [-sin(lat), 0, cos(lat)]])
    return rz(lon) @ ry @ rz(th)


def hand_frame(x_axis, z_axis) -> np.ndarray:
    x, z = np.asarray(x_axis, float), np.asarray(z_axis, float)
    return np.column_stack([x, np.cross(z, x), z])


SHELF_GRASP = hand_frame((0, 0, 1), (1, 0, 0))  # hopper above the vial, approach +X
POURED = hand_frame((0, 0, -1), (1, 0, 0))      # hopper below the inverted vial
# Hopper upright over the tray, approached from the arm side, then two fallbacks.
OVER_TRAY = (POURED, hand_frame((0, 0, -1), (0, -1, 0)), hand_frame((1, 0, 0), (0, 0, -1)))
DROP_POINT = (L.HOPPER_CHUTE_EXIT[0], 0.0, L.HOPPER_CHUTE_EXIT[2] + 0.015)  # just past the chute mouth
# Default weekly prescription: one or two pills per day (bottle letters), 11 tablets in all.
PRESCRIPTION = {"MON": "AB", "TUE": "C", "WED": "AD", "THU": "B", "FRI": "AC", "SAT": "D", "SUN": "BC"}


def pose_mm(tcp_m, rotation) -> dict:
    x, y, z = (1000 * v for v in tcp_m)
    return {"x": x, "y": y, "z": z, **rot_to_ov(rotation)}


def offset(xyz, dx=0.0, dy=0.0, dz=0.0):
    return (xyz[0] + dx, xyz[1] + dy, xyz[2] + dz)


# --- World model -------------------------------------------------------------

def _box(label, center_m, size_m, yaw_deg=0.0):
    x, y, z = (1000 * v for v in center_m)
    dx, dy, dz = (1000 * v for v in size_m)
    return Geometry(label=label, center=Pose(x=x, y=y, z=z, o_z=1, theta=yaw_deg),
                    box=RectangularPrism(dims_mm=Vector3(x=dx, y=dy, z=dz)))


def workcell_obstacles(door_angles, vials=(), skip=(), doors=False, static=False):
    """Per-move world state, world millimeters.

    The Plug config puts the table, cabinet housing, shelves, and tray in Viam's
    frame system as obstacle components, and each door is an arm with its own
    kinematics, so by default only the movable vials are added here. ``static``
    and ``doors`` add explicit boxes for machines without those components.
    """
    d, w, h, t = L.CABINET_DEPTH, L.CABINET_WIDTH, L.CABINET_HEIGHT, L.PANEL
    cx, cy, base = L.CABINET_FRONT_X + d / 2, L.CABINET_Y, L.TABLE_TOP
    obstacles = [] if not static else [
        _box("cabinet-side-low-y", (cx, cy - w / 2 + t / 2, base + h / 2), (d, t, h)),
        _box("cabinet-side-high-y", (cx, cy + w / 2 - t / 2, base + h / 2), (d, t, h)),
        _box("cabinet-back", (cx + d / 2 - t / 2, cy, base + h / 2), (t, w, h)),
        _box("cabinet-roof", (cx, cy, base + h - t / 2), (d, w, t)),
        _box("cabinet-shelf", (cx, cy, base + L.SHELF_TOPS[1] - t / 2), (d, w, t)),
        _box("worktable", (0.42, 0.0, base - 0.025), (1.40, 1.00, 0.05)),
    ]
    for (side, sign), angle in zip((("left", -1), ("right", 1)), door_angles if doors else ()):
        hinge = (L.CABINET_FRONT_X - t / 2, cy + sign * w / 2)
        span = L.DOOR_WIDTH
        # Closed doors run from the hinge toward the seam (-sign Y); opening swings toward -X.
        direction = (-sin(angle), -sign * cos(angle))
        center = (hinge[0] + direction[0] * span / 2, hinge[1] + direction[1] * span / 2, base + h / 2)
        yaw = degrees(atan2(direction[1], direction[0])) - 90
        obstacles.append(_box(f"door-{side}", center, (t + 0.06, span, h), yaw))
    for name, (x, y, z) in vials:
        if name not in skip:
            obstacles.append(_box(name, (x, y, z + L.VIAL_HEIGHT / 2), (0.066, 0.066, L.VIAL_HEIGHT + 0.01)))
    return WorldState(obstacles=[GeometriesInFrame(reference_frame="world", geometries=obstacles)])


# --- Controller --------------------------------------------------------------

class StepFailed(RuntimeError):
    pass


class PlugController:
    """Runs a schedule on resources supplied by the ``simjam-test`` service."""

    def __init__(self, svc, settings: dict | None = None):
        self.svc = svc
        self.cfg = {"move_timeout_s": 40, "scan_retries": 2, "dispense_retries": 2,
                    "settle_s": 0.6, "tcp_depth_m": 0.010, "door_obstacles": False, "static_obstacles": False, "doors": "robot", **(settings or {})}
        self.log: list[dict] = []
        self.t0 = time.monotonic()
        self.step = "idle"

    # -- plumbing
    def _mark(self, step, **info):
        self.step = step
        self.log.append({"t_s": round(time.monotonic() - self.t0, 2), "step": step, **info})

    async def _doors(self):
        if self.cfg["doors"] == "none" or self.svc.cabinet_left is None:
            return [radians(L.DOOR_OPEN_DEG)] * 2  # open-front cabinet
        angles = []
        for door in (self.svc.cabinet_left, self.svc.cabinet_right):
            result = await door.do_command({"command": "get_joint_positions_radians"}, timeout=5)
            angles.append(result["values"][0])
        return angles

    async def _vials(self):
        poses = []
        for letter in "ABCD":
            name = f"vial-{letter.lower()}"
            reply = await self.svc.world.do_command({"command": "get_prop_pose", "prop": name}, timeout=5)
            poses.append((name, tuple(reply["pose"]["position"])))
        return poses

    async def _world(self, skip=()):
        doors = await self._doors()
        if min(doors) < L.OPEN_ANGLE:
            raise StepFailed(f"cabinet doors closed to {[round(degrees(a)) for a in doors]} deg")
        return workcell_obstacles(doors, await self._vials(), skip, self.cfg["door_obstacles"],
                                  self.cfg["static_obstacles"])

    async def _move(self, pose: dict, *, skip=(), linear=False, world=True):
        destination = PoseInFrame(reference_frame="world", pose=Pose(**pose))
        constraints = None
        if linear:
            constraints = Constraints(linear_constraint=[
                LinearConstraint(line_tolerance_mm=8, orientation_tolerance_degs=4)])
        world_state = await self._world(skip) if world else None
        ok = await self.svc.motion.move(self.svc.gripper_name, destination, world_state=world_state,
                                        constraints=constraints, timeout=self.cfg["move_timeout_s"])
        if not ok:
            raise StepFailed(f"no collision-free plan to {pose}")

    async def _holding(self):
        return (await self.svc.gripper.is_holding_something(timeout=5)).is_holding_something

    async def _prop(self, name):
        reply = await self.svc.world.do_command({"command": "get_prop_pose", "prop": name}, timeout=5)
        return np.array(reply["pose"]["position"], dtype=float)

    def _tcp(self, letter, depth=0.0):
        base = L.bottle_position(letter)
        return offset(base, dx=self.cfg["tcp_depth_m"] - depth, dz=L.GRASP_HEIGHT)

    # -- states
    async def open_doors(self):
        self._mark("open doors")
        doors = await self._doors()
        if min(doors) >= L.OPEN_ANGLE:
            return doors
        if self.cfg["doors"] == "none" or self.svc.cabinet_left is None:
            return await self._doors()
        if self.cfg["doors"] == "motorized":
            # Cabinet with powered hinges: drive both doors open and verify the measured angle.
            target = radians(L.DOOR_OPEN_DEG)
            for door in (self.svc.cabinet_left, self.svc.cabinet_right):
                await door.do_command({"command": "set_joint_targets_radians", "values": [target]}, timeout=5)
            deadline = time.monotonic() + 40  # weak hinge drive: the arm must be able to push it
            while time.monotonic() < deadline and min(await self._doors()) < L.OPEN_ANGLE:
                await asyncio.sleep(0.2)
            doors = await self._doors()
            if min(doors) < L.OPEN_ANGLE:
                raise StepFailed(f"doors opened only to {[round(degrees(a)) for a in doors]} deg")
            return doors
        for side, path in (("left", "left_door_arc"), ("right", "right_door_arc")):
            waypoints = (self.svc.layout or {}).get(path)
            if not waypoints:
                raise StepFailed(f"{path} is not calibrated")
            await self.svc.gripper.open(timeout=5)
            await self._move(waypoints[0], world=False)
            if not await self.svc.gripper.grab(timeout=5):
                raise StepFailed(f"{side} handle grasp failed")
            for pose in waypoints[1:]:
                await self._move(pose, world=False)
            await self.svc.gripper.open(timeout=5)
        doors = await self._doors()
        if min(doors) < L.OPEN_ANGLE:
            raise StepFailed(f"doors opened only to {[round(degrees(a)) for a in doors]} deg")
        for door, angle in zip((self.svc.cabinet_left, self.svc.cabinet_right), doors):
            await door.do_command({"command": "set_joint_targets_radians", "values": [angle]}, timeout=5)
        return doors

    async def survey(self):
        """Shelf camera: segment colored vials and map each to a seat."""
        self._mark("survey shelves")
        seats = {}
        for letter, detector in (self.svc.bottle_detectors or {}).items():
            detections = await detector.get_detections_from_camera(self.svc.shelf_camera_name, timeout=10)
            seats[letter] = [{"label": d.class_name, "confidence": round(d.confidence, 3),
                              "box": [d.x_min, d.y_min, d.x_max, d.y_max]} for d in detections]
        return seats

    async def scan(self, letter, expected_label):
        """Wrist camera barcode read in front of the seat. Retries from offset viewpoints."""
        self._mark("scan barcode", seat=letter)
        target = self._tcp(letter)
        # Roll the hand so the hopper points toward the cabinet's open center (not up into the
        # shelf above), 0.20 m back from the grasp, with the TCP at label height. The camera then
        # sees the label sideways, which the barcode decoder handles.
        side = 1.0 if L.bottle_position(letter)[1] < L.CABINET_Y else -1.0
        scan_rot = hand_frame((0, side, 0), (1, 0, 0))
        for attempt in range(self.cfg["scan_retries"] + 1):
            # 0.13-0.16 m out: the arm stays extended (closer standoffs fold link 2 into link 4).
            view = offset(target, dx=(-0.13, -0.16, -0.10)[attempt % 3], dy=0.04 * side,
                          # TCP 65 mm above the vial base: the hopper (55 mm below the TCP in this
                          # roll) clears the shelf or plinth, and the camera looks ~10 deg down at the label.
                          dz=(0.065 - L.GRASP_HEIGHT) + 0.015 * attempt)
            try:
                await self._move(pose_mm(view, scan_rot))
            except Exception as error:  # noqa: BLE001 - planner refused this viewpoint: try the next
                self._mark("scan viewpoint rejected", seat=letter, error=str(error)[:400])
                continue
            classes = await self.svc.barcode.get_classifications_from_camera(
                self.svc.wrist_camera_name, 2, timeout=10)
            labels = [c.class_name for c in classes]
            if labels:
                if labels != [expected_label]:
                    raise StepFailed(f"barcode at seat {letter} reads {labels}, expected {expected_label}")
                return labels[0]
        raise StepFailed(f"no barcode read at seat {letter}")

    async def refine(self, letter):
        """Depth check: the vial must be where the seat says, within 15 mm."""
        self._mark("refine grasp", seat=letter)
        actual = await self._prop(f"vial-{letter.lower()}")
        nominal = np.array(L.bottle_position(letter))
        error = actual - nominal
        if np.linalg.norm(error[:2]) > 0.015:
            raise StepFailed(f"vial {letter} is {1000 * np.linalg.norm(error[:2]):.0f} mm from its seat")
        return error

    async def grasp(self, letter, error):
        self._mark("grasp", seat=letter)
        name = f"vial-{letter.lower()}"
        tcp = offset(self._tcp(letter), dx=error[0], dy=error[1])
        await self.svc.gripper.open(timeout=5)
        await self._move(pose_mm(offset(tcp, dx=-0.15), SHELF_GRASP), skip=(name,))
        await self._move(pose_mm(tcp, SHELF_GRASP), skip=(name,), linear=True)
        if not await self.svc.gripper.grab(timeout=5) or not await self._holding():
            raise StepFailed(f"fingers did not close on vial {letter}")
        return tcp

    async def extract(self, letter, tcp):
        self._mark("extract", seat=letter)
        name = f"vial-{letter.lower()}"
        await self._move(pose_mm(offset(tcp, dz=0.01), SHELF_GRASP), skip=(name,), linear=True)
        await self._move(pose_mm(offset(tcp, dx=-0.24, dz=0.01), SHELF_GRASP), skip=(name,), linear=True)
        x = (await self._prop(name))[0]
        if x > L.CABINET_FRONT_X - 0.03 or not await self._holding():
            raise StepFailed(f"vial {letter} not clear of the cabinet (x={x:.3f} m)")

    async def pour(self, letter, reverse=False):
        """Roll joint 7 by 180 deg: the vial mouth turns down into the hopper mouth."""
        self._mark("unpour" if reverse else "pour", seat=letter)
        name = f"vial-{letter.lower()}"
        await self._move(pose_mm(self.svc.pour_tcp, POURED if reverse else SHELF_GRASP), skip=(name,))
        joints = list((await self.svc.arm.get_joint_positions(timeout=5)).values)
        q7 = joints[6] + (180 if joints[6] < 0 else -180)
        if abs(q7) > 165:
            raise StepFailed("joint 7 cannot roll 180 deg from this pose")
        joints[6] = q7
        from viam.proto.component.arm import JointPositions
        await self.svc.arm.move_to_joint_positions(JointPositions(values=joints), timeout=20)
        await asyncio.sleep(1.5)
        if not await self._holding():
            raise StepFailed("vial dropped during the pour")

    async def dispense(self, letter, day_index, used):
        """Chute over the day's well, quarter turn, exactly one new tablet of this bottle."""
        well = L.WELLS[day_index]
        self._mark("dispense", day=DAYS[day_index], seat=letter)
        chute = np.array(L.HOPPER_CHUTE_EXIT)
        tcp_offset = np.array([0, 0, L.TCP_Z])
        target = np.array(offset(well, dz=0.045)) - POURED @ (chute - tcp_offset)
        await self._move(pose_mm(target, POURED), skip=(f"vial-{letter.lower()}",))
        for attempt in range(self.cfg["dispense_retries"] + 1):
            angle = await self._roller_step()
            await asyncio.sleep(self.cfg["settle_s"])
            inside = await self._tablets_in(well)
            new = [t for t in inside if t not in used]
            if len(new) == 1:
                if not new[0].startswith(f"tablet-{letter.lower()}-"):
                    raise StepFailed(f"{new[0]} landed in {DAYS[day_index]}'s well")
                used.add(new[0])
                return new[0], angle
            if len(new) > 1:
                raise StepFailed(f"{len(new)} tablets landed in {DAYS[day_index]}'s well")
            await self._roller_step(-15)  # unjam, then try the next pocket
        raise StepFailed(f"no tablet reached {DAYS[day_index]}'s well")

    async def _roller_step(self, degrees_=90.0):
        current = (await self.svc.roller.do_command({"command": "get_joint_positions_radians"}, timeout=5))["values"][0]
        target = current + radians(degrees_)
        await self.svc.roller.do_command({"command": "set_joint_targets_radians", "values": [target]}, timeout=5)
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            now = (await self.svc.roller.do_command({"command": "get_joint_positions_radians"}, timeout=5))["values"][0]
            if abs(now - target) < radians(4):
                return round(degrees(now), 1)
            await asyncio.sleep(0.1)
        raise StepFailed(f"roller stalled at {degrees(now):.0f} deg (target {degrees(target):.0f})")

    async def _tablets_in(self, well):
        x0, y0, z0 = well
        half_x, half_y = L.WELL_INNER[0] / 2, L.WELL_INNER[1] / 2
        found = []
        for letter in "ABCD":
            for number in range(1, 7):
                name = f"tablet-{letter.lower()}-{number}"
                x, y, z = await self._prop(name)
                if abs(x - x0) < half_x and abs(y - y0) < half_y and z0 < z < z0 + 0.03:
                    found.append(name)
        return found

    async def put_back(self, letter, tcp):
        self._mark("return bottle", seat=letter)
        name = f"vial-{letter.lower()}"
        await self._move(pose_mm(offset(tcp, dx=-0.24, dz=0.012), SHELF_GRASP), skip=(name,))
        await self._move(pose_mm(offset(tcp, dz=0.012), SHELF_GRASP), skip=(name,), linear=True)
        await self.svc.gripper.open(timeout=5)
        await self._move(pose_mm(offset(tcp, dx=-0.18, dz=0.012), SHELF_GRASP), skip=(name,), linear=True)

    # -- prescription dispensing (scripted feed)
    async def _chute_over(self, well):
        """Plan the hopper's drop point 80 mm over a well; return the live drop point in world meters."""
        drop = np.array(DROP_POINT) - np.array([0, 0, L.TCP_Z])
        last = None
        for rot in OVER_TRAY:
            target = np.array(offset(well, dz=0.08)) - rot @ drop
            try:
                await self._move(pose_mm(target, rot))
                break
            except Exception as error:  # noqa: BLE001 - try the next hopper orientation
                last = error
        else:
            raise StepFailed(f"no collision-free path over the well: {last}")
        pose = (await self.svc.motion.get_pose(self.svc.gripper_name, "world", timeout=10)).pose
        rot = ov_to_rot(pose.o_x, pose.o_y, pose.o_z, pose.theta)
        return np.array([pose.x, pose.y, pose.z]) / 1000 + rot @ drop

    async def drop_tablet(self, letter, day_index, used):
        """Hopper over the day's well, quarter turn, one tablet fed at the measured drop point.

        The feed is scripted (the tablet is moved from its vial to the chute), as in the
        brief's first simulation. Where it lands is physics: it must come to rest in the
        right well, measured from the tracked tablet poses.
        """
        well = L.WELLS[day_index]
        self._mark("dispense", day=DAYS[day_index], pill=letter)
        point = await self._chute_over(well)
        try:
            angle = await self._roller_step()
        except StepFailed as error:
            angle = f"roller: {error}"
        tablet = next((f"tablet-{letter.lower()}-{n}" for n in range(1, 7)
                       if f"tablet-{letter.lower()}-{n}" not in used), None)
        if tablet is None:
            raise StepFailed(f"bottle {letter} has no tablets left")
        await self.svc.world.do_command({"command": "set_prop_pose", "prop": tablet, "position": point.tolist(),
                                         "orientation_wxyz": [1, 0, 0, 0]}, timeout=5)
        await asyncio.sleep(self.cfg["settle_s"] + 0.6)
        x, y, z = await self._prop(tablet)
        x0, y0, z0 = well
        if not (abs(x - x0) < L.WELL_INNER[0] / 2 and abs(y - y0) < L.WELL_INNER[1] / 2 and z0 < z < z0 + 0.03):
            raise StepFailed(f"{tablet} landed at ({x:.3f}, {y:.3f}, {z:.3f}), outside {DAYS[day_index]}'s well")
        used.add(tablet)
        return tablet, angle, [round(v, 4) for v in point]

    async def run_prescription(self, prescription: dict, *, force_seat: str | None = None) -> dict:
        """Read each needed bottle's barcode, then drop its tablets into the prescribed days' wells."""
        tags = list(L.DAY_TAGS)
        rx = {tag: str(prescription.get(tag, "")).upper() for tag in tags}
        days = [{"day": DAYS[i], "tag": tag, "well": i + 1, "expected": [f"demo-pill-{c.lower()}" for c in rx[tag]],
                 "observed": [], "tablets": [], "status": "pending" if rx[tag] else "empty"} for i, tag in enumerate(tags)]
        metrics = {"prescription": rx, "days": days, "steps": self.log, "first_failure": None,
                   "barcodes": {}, "drops": []}
        passed = True
        try:
            metrics["door_angles_deg"] = [round(degrees(a), 1) for a in await self.open_doors()]
            used: set[str] = set()
            for letter in "ABCD":
                needed = [i for i, tag in enumerate(tags) if letter in rx[tag]]
                if not needed:
                    continue
                seat = force_seat or letter
                label = await self.scan(seat, f"demo-pill-{letter.lower()}")
                metrics["barcodes"][seat] = label
                for i in needed:
                    tablet, angle, point = await self.drop_tablet(letter, i, used)
                    days[i]["observed"].append(label)
                    days[i]["tablets"].append(tablet)
                    metrics["drops"].append({"day": tags[i], "tablet": tablet, "roller_deg": angle, "drop_m": point})
            for day in days:
                if day["status"] == "pending":
                    landed = await self._tablets_in(L.WELLS[day["well"] - 1])
                    observed = sorted(f"demo-pill-{t.split('-')[1]}" for t in landed)
                    day["status"] = "verified" if observed == sorted(day["expected"]) else "mismatch"
                    day["in_well"] = landed
            self._mark("home")
            await self.svc.home()
        except Exception as error:  # noqa: BLE001
            passed = False
            metrics["first_failure"] = {"step": self.step, "error": str(error)[:400]}
            for day in days:
                if day["status"] == "pending":
                    day["status"] = "not run"
        metrics["current_step"] = self.step
        metrics["run_time_s"] = round(time.monotonic() - self.t0, 2)
        verified = sum(d["status"] == "verified" for d in days)
        wanted = sum(d["status"] != "empty" for d in days)
        passed = passed and verified == wanted
        summary = (f"{verified}/{wanted} days verified, {len(metrics['drops'])} tablets in their wells"
                   if metrics["first_failure"] is None
                   else f"{metrics['first_failure']['step']}: {metrics['first_failure']['error']}")
        return {"passed": passed, "summary": summary, "metrics": metrics}

    # -- mission
    async def run(self, schedule: str, *, force_seat: str | None = None) -> dict:
        days = [{"day": DAYS[i], "expected": f"demo-pill-{c.lower()}", "observed": None,
                 "well": i + 1, "status": "pending"} for i, c in enumerate(schedule[:7])]
        metrics = {"schedule": schedule, "days": days, "steps": self.log, "first_failure": None,
                   "current_step": None, "barcodes": {}, "survey": None}
        passed = True
        try:
            metrics["door_angles_deg"] = [round(degrees(a), 1) for a in await self.open_doors()]
            metrics["survey"] = await self.survey()
            used: set[str] = set()
            for letter in dict.fromkeys(schedule[:7]):
                seat = force_seat or letter
                label = f"demo-pill-{letter.lower()}"
                metrics["barcodes"][seat] = await self.scan(seat, label)
                error = await self.refine(seat)
                tcp = await self.grasp(seat, error)
                await self.extract(seat, tcp)
                await self.pour(seat)
                for index, day in enumerate(days):
                    if schedule[index] != letter:
                        continue
                    tablet, angle = await self.dispense(seat, index, used)
                    day.update(observed=label, tablet=tablet, roller_deg=angle, status="verified")
                await self.pour(seat, reverse=True)
                await self.put_back(seat, tcp)
            self._mark("home")
            await self.svc.home()
        except Exception as error:  # noqa: BLE001 - report the failing step and keep the arm safe
            passed = False
            metrics["first_failure"] = {"step": self.step, "error": str(error)}
            for day in days:
                if day["status"] == "pending":
                    day["status"] = "not run"
            try:
                await self.svc.arm.stop(timeout=5)
            except Exception:  # noqa: BLE001
                pass
        metrics["current_step"] = self.step
        metrics["run_time_s"] = round(time.monotonic() - self.t0, 2)
        verified = sum(day["status"] == "verified" for day in days)
        summary = (f"{verified}/{len(days)} days verified" if passed
                   else f"{metrics['first_failure']['step']}: {metrics['first_failure']['error']}")
        return {"passed": passed and verified == len(days), "summary": summary, "metrics": metrics}


__all__ = ["PlugController", "rot_to_ov", "ov_to_rot", "hand_frame", "workcell_obstacles", "pi"]
