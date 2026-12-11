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
# Hand +X faces -Y and the chute points down over each well.
TRAY = (
    (-33.562, -35.661, -54.852, -163.152, -40.572, 132.856, 82.582),
    (-25.231, -30.389, -52.311, -161.382, -35.152, 135.95, 88.461),
    (-16.5, -23.836, -50.703, -158.03, -28.353, 138.809, 92.421),
    (-8.109, -16.184, -49.778, -153.255, -19.748, 140.954, 93.838),
    (-1.66, -7.405, -48.233, -147.099, -8.95, 141.812, 92.403),
    (0.862, 1.795, -44.522, -139.447, 1.982, 140.712, 89.821),
    (0.744, 10.323, -40.098, -130.421, 9.915, 137.926, 88.715),
)


class BenchMotion(PlugController):
    async def joints(self):
        result = await self.svc.arm.do_command({"command": "get_joint_positions_radians"}, timeout=10)
        return np.degrees(result["values"])

    async def goto(self, step, target, tolerance=.4):
        self._mark(step)
        await self.svc.arm.do_command({"command": "set_joint_targets_radians",
                                       "values": np.radians(target).tolist()}, timeout=10)
        deadline = time.monotonic() + 75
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
            if np.linalg.norm(point - well - [0, 0, .09]) > .012:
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
        for i, drop in enumerate(metrics["drops"]):
            if await self._tablets_in(L.WELLS[i]) != [drop["tablet"]]:
                raise StepFailed(f"incorrect contents in {drop['day']}")
        return f"{len(used)} scripted drops verified in {len(schedule)} wells"

    async def pick(self, metrics):
        await self.refine("A")
        await self.goto("clear shelves", SIDE, tolerance=1.0)
        await self.goto("orient fingers", (-90, *OUT[1:]), tolerance=1.0)
        await self.svc.gripper.open(timeout=25)
        await self.goto("approach shelf", OUT, tolerance=1.0)
        await self.goto("approach A", PRE)
        await self.goto("straddle A", GRASP)
        self._mark("grip A")
        if not await self.svc.gripper.grab(timeout=25) or not await self._holding():
            raise StepFailed("no grip on vial A")
        for name, target in (("lift", LIFT), ("withdraw", BACK), ("clear", CLEAR)):
            await self.goto(name, target)
            pos = await self._prop("vial-a")
            metrics[name] = pos.tolist()
            if not await self._holding() or pos[2] < L.bottle_position("A")[2] + .008:
                raise StepFailed("vial A slipped or failed to lift")
        if pos[0] + L.VIAL_RADIUS >= L.CABINET_FRONT_X:
            raise StepFailed("vial A is still in the cabinet")
        await self.goto("return", BACK)
        await self.goto("above seat", LIFT)
        await self.goto("lower", GRASP)
        await self.svc.gripper.open(timeout=25)
        await self.goto("release", PRE)
        await self.goto("retreat", OUT)
        placed = await self._prop("vial-a")
        metrics["placed_m"] = placed.tolist()
        if np.linalg.norm(placed - L.bottle_position("A")) > .015 or await self._holding():
            raise StepFailed("vial A was not returned to its seat")
        return "Vial A lifted, extracted and returned"

    async def trial(self, mode, schedule):
        metrics = {"steps": self.log, "mode": mode}
        try:
            if self.cfg["doors"] != "none" or np.max(abs(await self.joints() - HOME)) > 1:
                raise StepFailed("reset the open-front v3 workcell first")
            if mode == "tray":
                if not 1 <= len(schedule) <= 7 or set(schedule) - set("ABCD") or any(
                        schedule.count(k) > 6 for k in "ABCD"):
                    raise StepFailed("use 1–7 letters A–D, with at most six of each")
                summary = await self.tray(schedule, metrics)
            else:
                summary = await self.pick(metrics)
            return {"passed": True, "summary": summary, "metrics": metrics}
        except Exception as error:
            return {"passed": False, "summary": f"{self.step}: {error}", "metrics": metrics}
