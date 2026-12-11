"""Repeatable open-shelf Isaac trials for the supplied Franka wrist hopper.

The tray trial isolates roller actuation and free fall from the contact grasp.
These joint paths are specific to the v3 base, shelves, tray and home pose.
"""
import asyncio
import time

import numpy as np

from . import layout as L
from .plug_controller import DROP_POINT, PlugController, StepFailed, ov_to_rot

# Panda joints 1..7 in degrees, solved with scripts/check_reach.py's hand frame.
HOME = (0, -40, 0, -135, 0, 95, 135)
SIDE = (-90, -40, 0, -135, 0, 95, 135)
OUT = (-18.82, 2.251, -14.122, -165.769, 146.522, 99.796, -127.927)
PRE = (-15.995, 14.515, -9.807, -154.082, 154.155, 99.415, -127.759)
GRASP = (-12.631, 24.961, -6.04, -133.483, 160.731, 109.769, -125.579)
LIFT = (-12.459, 21.638, -6.116, -134.189, 160.343, 112.312, -124.908)
BACK = (-15.183, 11.874, -8.968, -151.726, 155.231, 104.342, -126.469)
CLEAR = (-20.153, 2.898, -14.203, -166.92, 145.274, 98.069, -128.583)
# The chute points down. Yaw the wrist on Fri–Sun to clear the cabinet side.
# Sunday needs an extra 50 mm of height to keep joint 2 away from zero.
RELEASE_HEIGHT = (.09,) * 6 + (.14,)
TRAY = (
    (-33.562, -35.661, -54.852, -163.152, -40.572, 132.856, 82.582),
    (-25.231, -30.389, -52.311, -161.382, -35.152, 135.95, 88.461),
    (-16.5, -23.836, -50.703, -158.03, -28.353, 138.809, 92.421),
    (-8.109, -16.184, -49.778, -153.255, -19.748, 140.954, 93.838),
    (-3.534, -13.929, -52.598, -151.072, -17.753, 141.149, 80.699),
    (1.509, -9.67, -57.099, -147.427, -13.076, 141.41, 62.077),
    (4.258, -10.626, -57.579, -138.856, -12.184, 132.465, 50.424),
)


# Waypoints between the shelf and a clear space to rotate the wrist above the table.
TRANSFER = (
    (-29.852, -14.297, -19.907, -166.747, 126.36, 110.532, -116.879),
    (-38.04, -22.965, -24.294, -159.831, 107.83, 115.398, -100.194),
    (-42.066, -23.806, -27.496, -150.057, 96.568, 113.954, -87.222),
)


class BenchMotion(PlugController):
    async def open_fingers(self, step):
        self._mark(step)
        await self.svc.gripper.open(timeout=30)
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            status = await self.svc.gripper.is_holding_something(timeout=10)
            jaw = (getattr(status, "meta", None) or {}).get("jaw_m")
            if jaw is not None and jaw >= .038:
                self.log[-1]["jaw_m"] = jaw
                return
            await asyncio.sleep(.25)
        raise StepFailed("fingers did not reach an open gap of 76 mm")

    async def read_labels(self, letters, metrics):
        reader = getattr(self.svc, "label_reader", None)
        if reader is None:
            raise StepFailed("configure the bottle-letter-detector first")
        metrics["barcodes"] = {}
        for bay, seats in (("lower", "AB"), ("upper", "CD")):
            wanted = set(letters).intersection(seats)
            if not wanted:
                continue
            self._mark(f"scan {bay}")
            seen = []
            for _ in range(4):
                result = await reader.do_command({"command": "scan", "camera": f"labels-{bay}"}, timeout=20)
                observed, conflict = {}, None
                for item in result["codes"]:
                    if item.get("letter") is None:
                        continue  # a checksum-valid misread of no known pill: noise, not a bottle
                    # Facing +X, the negative-Y seat is on the right of the image.
                    seat = seats[0] if sum(item["box"][::2]) > result["width"] else seats[1]
                    if item["letter"] != seat or seat in observed:
                        conflict = f"{item['letter']} at seat {seat}"
                    observed[seat] = item
                seen.append(conflict or sorted(observed))
                if conflict is None and wanted.issubset(observed):
                    metrics["barcodes"].update(observed)
                    break
                await asyncio.sleep(.5)  # a freshly woken camera can return one soft frame
            else:
                metrics.setdefault("label_frames", {})[bay] = seen
                raise StepFailed(f"wrong or unreadable label on {bay} shelf: {seen}")

    async def joints(self):
        result = await self.svc.arm.do_command({"command": "get_joint_positions_radians"}, timeout=10)
        return np.degrees(result["values"])

    async def goto(self, step, target, tolerance=.4):
        self._mark(step)
        await self.svc.arm.do_command({"command": "set_joint_targets_radians",
                                       "values": np.radians(target).tolist()}, timeout=10)
        deadline = time.monotonic() + 130
        while time.monotonic() < deadline:
            q = await self.joints()
            if np.max(np.abs(q - target)) < tolerance:
                self.log[-1]["measured_deg"] = q.round(3).tolist()
                return
            await asyncio.sleep(0.3)
        await self.svc.arm.stop(timeout=10)
        raise StepFailed(f"arm stalled at {q.round(2).tolist()}")

    async def tray(self, schedule, metrics):
        metrics["feed"] = "scripted vial to chute, gravity to well"
        metrics["drops"] = []
        # Move the wrist out of the upper label camera's field of view.
        if metrics["mode"] == "tray" and set(schedule).intersection("CD"):
            await self.goto("clear label cameras", (-35, *HOME[1:]), tolerance=1.)
        await self.read_labels(schedule, metrics)
        used = set()
        for i, letter in enumerate(schedule):
            day = L.DAY_TAGS[i]
            well = np.array(L.WELLS[i])
            tablet = f"tablet-{letter.lower()}-{schedule[:i].count(letter)+1}"
            source = await self._prop(tablet) - L.bottle_position(letter)
            if np.linalg.norm(source[:2]) > L.VIAL_RADIUS or not 0 < source[2] < L.VIAL_HEIGHT:
                raise StepFailed(f"{tablet} is outside its starting vial")
            await self.goto(f"align {day}", TRAY[i])
            p = await self.svc.arm.get_end_position(timeout=10)
            rot = ov_to_rot(p.o_x, p.o_y, p.o_z, p.theta)
            point = L.ARM_BASE + np.array([p.x, p.y, p.z]) / 1000 + rot @ DROP_POINT
            if np.linalg.norm(point - well - [0, 0, RELEASE_HEIGHT[i]]) > .012:
                raise StepFailed(f"chute misaligned at {point.round(4).tolist()}")
            self._mark(f"rotate {day}")
            angle = await self._roller_step()
            self._mark(f"release {day}")
            await self.svc.world.do_command({"command": "set_prop_pose", "prop": tablet,
                                             "position": point.tolist(), "orientation_wxyz": [1, 0, 0, 0]}, timeout=10)
            floor = well[2] + L.TRAY_FLOOR + L.TABLET_RADIUS
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                actual = await self._prop(tablet)
                if abs(actual[2] - floor) < .0015:
                    break
                await asyncio.sleep(.3)
            if not (abs(actual[2] - floor) < .0015 and
                    np.all(abs(actual[:2] - well[:2]) < np.array(L.WELL_INNER)/2 - L.TABLET_RADIUS)):
                raise StepFailed(f"{tablet} missed {day} at {actual.round(4).tolist()}")
            metrics["drops"].append(dict(day=day, tablet=tablet, roller_deg=angle,
                                         drop_m=point.tolist(), landed_m=actual.tolist()))
            used.add(tablet)
        self._mark("verify wells")
        names = [f"tablet-{k}-{i}" for k in "abcd" for i in range(1, 7)]
        positions = {name: await self._prop(name) for name in names}
        for i, drop in enumerate(metrics["drops"]):
            well = np.array(L.WELLS[i])
            landed = [name for name, pt in positions.items()
                      if np.all(abs(pt[:2] - well[:2]) < np.array(L.WELL_INNER)/2)
                      and abs(pt[2] - well[2] - L.TRAY_FLOOR - L.TABLET_RADIUS) < .002]
            if landed != [drop["tablet"]]:
                raise StepFailed(f"incorrect contents in {drop['day']}")
        for target in reversed(TRAY[:len(schedule)-1]):
            await self.goto("clear tray", target, tolerance=1.)
        await self.goto("home", HOME, tolerance=1.)
        return f"{len(used)} scripted drops verified in {len(schedule)} wells"

    async def pick(self, metrics, pour=False):
        await self.read_labels("A", metrics)
        await self.refine("A")
        await self.goto("clear shelves", SIDE, tolerance=1.0)
        await self.goto("orient fingers", (-90, *OUT[1:]), tolerance=1.0)
        await self.open_fingers("open for pickup")
        await self.goto("approach shelf", OUT, tolerance=1.0)
        await self.goto("approach A", PRE)
        await self.goto("straddle A", GRASP)
        self._mark("grip A")
        if not await self.svc.gripper.grab(timeout=40) or not await self._holding():
            raise StepFailed("no grip on vial A")
        grip = await self.svc.gripper.is_holding_something(timeout=10)
        jaw = grip.meta.get("jaw_m")
        self.log[-1]["jaw_m"] = jaw
        if jaw is None or not .026 < jaw < .035:
            raise StepFailed("grip width does not match vial pads")
        for name, target in (("lift", LIFT), ("withdraw", BACK), ("clear", CLEAR)):
            await self.goto(name, target, tolerance=.85)
            pos = await self._prop("vial-a")
            metrics[name] = pos.tolist()
            if not await self._holding() or pos[2] < L.bottle_position("A")[2] + .008:
                raise StepFailed("vial A slipped or failed to lift")
        if pos[0] + L.VIAL_RADIUS >= L.CABINET_FRONT_X:
            raise StepFailed("vial A is still in the cabinet")
        if pour:
            await self.pour_into_hopper(metrics)
        await self.goto("return", BACK, tolerance=.85)
        await self.goto("above seat", LIFT, tolerance=.85)
        await self.goto("lower", GRASP, tolerance=.85)
        await self.open_fingers("release vial")
        await self.goto("release", PRE)
        await self.goto("retreat", OUT, tolerance=.85)
        placed = await self._prop("vial-a")
        metrics["placed_m"] = placed.tolist()
        if np.linalg.norm(placed - L.bottle_position("A")) > .015 or await self._holding():
            raise StepFailed("vial A was not returned to its seat")
        if pour:
            if not metrics["in_hopper"]:
                raise StepFailed("no tablet measured inside the inverted hopper")
            return f"Vial A returned, {len(metrics['in_hopper'])} tablets observed in hopper during pour"
        return "Vial A lifted, extracted and returned"

    async def pour_into_hopper(self, metrics):
        """Contact-only pour test. Store the measured contents before reversing the wrist."""
        final = TRANSFER[-1]
        path = [*TRANSFER, *((*final[:-1], final[-1] + angle) for angle in (45, 90, 135, 180))]
        for target in path:
            await self.goto("tip vial", target, tolerance=.95)
            if not await self._holding():
                raise StepFailed("lost grip during pour")
        self._mark("measure hopper")
        p = await self.svc.arm.get_end_position(timeout=10)
        rot = ov_to_rot(p.o_x, p.o_y, p.o_z, p.theta)
        palm = L.ARM_BASE + np.array([p.x, p.y, p.z]) / 1000
        metrics["in_hopper"] = []
        metrics["hand_frame_m"] = {}
        for i in range(1, 7):
            name = f"tablet-a-{i}"
            xyz = rot.T @ (await self._prop(name) - palm)
            metrics["hand_frame_m"][name] = xyz.tolist()
            if .058 < xyz[0] < .183 and np.hypot(xyz[1], xyz[2] - .127) < .032:
                metrics["in_hopper"].append(name)
        for target in reversed([CLEAR, *path[:-1]]):
            await self.goto("right vial", target, tolerance=.95)
            if not await self._holding():
                raise StepFailed("lost grip during return")

    async def trial(self, mode, schedule):
        metrics = {"steps": self.log, "mode": mode}
        try:
            if self.cfg["doors"] != "none" or np.max(abs(await self.joints() - HOME)) > 1:
                raise StepFailed("reset the open-front v3 workcell first")
            if mode in ("tray", "week"):
                if not 1 <= len(schedule) <= 7 or set(schedule) - set("ABCD") or any(
                        schedule.count(k) > 6 for k in "ABCD"):
                    raise StepFailed("use 1–7 letters A–D, with at most six of each")
                if mode == "week":
                    if len(schedule) != 7 or schedule[0] != "A":
                        raise StepFailed("week requires seven days starting with the calibrated A seat")
                    metrics["pickup"] = await self.pick(metrics)
                    await self.goto("withdraw from shelves", (-90, *OUT[1:]), tolerance=1.)
                    await self.goto("face tray", SIDE, tolerance=1.)
                summary = await self.tray(schedule, metrics)
                if mode == "week":
                    summary = "Vial A returned. " + summary
            elif mode in ("pick", "pour"):
                summary = await self.pick(metrics, pour=mode == "pour")
            else:
                raise StepFailed("expected pick, pour, tray or week")
            return {"passed": True, "summary": summary, "metrics": metrics}
        except Exception as error:
            return {"passed": False, "summary": f"{self.step}: {error}", "metrics": metrics}
