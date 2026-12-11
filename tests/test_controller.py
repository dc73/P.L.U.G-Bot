"""Controller state machine against simulated Viam resources (no simulator needed).

    venv/bin/python -m unittest discover -s tests
"""

import asyncio
import sys
import unittest
from math import radians
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import layout as L  # noqa: E402
from models.plug_controller import POURED, PlugController, ov_to_rot  # noqa: E402


class FakeWorld:
    def __init__(self):
        self.poses = {f"vial-{k.lower()}": list(L.bottle_position(k)) for k in "ABCD"}
        for k in "ABCD":
            for n in range(1, 7):
                self.poses[f"tablet-{k.lower()}-{n}"] = list(L.bottle_position(k))
        self.loaded = None
        self.held = None
        self.chute = None

    async def do_command(self, cmd, timeout=None):
        if cmd["command"] == "get_prop_pose":
            return {"pose": {"position": self.poses[cmd["prop"]]}}
        if cmd["command"] == "set_prop_pose":  # scripted feed: the tablet falls straight down
            x, y, _ = cmd["position"]
            self.poses[cmd["prop"]] = [x, y, L.TABLE_TOP + 0.010]
        return {}

    def drop_one(self):
        if self.chute is None or self.loaded is None:
            return
        for n in range(1, 7):
            name = f"tablet-{self.loaded}-{n}"
            if self.poses[name] == list(L.bottle_position(self.loaded.upper())):
                self.poses[name] = [self.chute[0], self.chute[1], L.TABLE_TOP + 0.01]
                return


class FakeJointArm:
    def __init__(self, values, world=None):
        self.values = list(values)
        self.world = world

    async def do_command(self, cmd, timeout=None):
        if cmd["command"] == "set_joint_targets_radians":
            if self.world and cmd["values"][0] > self.values[0] + radians(45):
                self.world.drop_one()
            self.values = list(cmd["values"])
            return {}
        return {"values": self.values}


class FakeMotion:
    def __init__(self, world):
        self.world = world

    async def get_pose(self, component, frame, timeout=None):
        return SimpleNamespace(pose=self.last)

    async def move(self, component, destination, world_state=None, constraints=None, timeout=None):
        p = destination.pose
        self.last = p
        tcp = np.array([p.x, p.y, p.z]) / 1000
        rot = ov_to_rot(p.o_x, p.o_y, p.o_z, p.theta)
        if self.world.held:
            self.world.poses[f"vial-{self.world.held}"] = [tcp[0], tcp[1], tcp[2] - L.GRASP_HEIGHT]
        if np.allclose(rot, POURED, atol=1e-6):
            self.world.chute = tcp + rot @ (np.array(L.HOPPER_CHUTE_EXIT) - [0, 0, L.TCP_Z])
        return True


class FakeVision:
    def __init__(self, svc):
        self.svc = svc

    async def get_classifications_from_camera(self, camera, count, timeout=None):
        seat = self.svc.log_seat()
        return [SimpleNamespace(class_name=f"demo-pill-{seat.lower()}", confidence=1.0)]

    async def get_detections_from_camera(self, camera, timeout=None):
        return []


def service():
    world = FakeWorld()
    svc = SimpleNamespace(world=world, gripper_name="gripper", layout={},
                          wrist_camera_name="wrist-cam", shelf_camera_name="shelf-cam",
                          pour_tcp=(0.30, -0.10, 1.12), bottle_detectors={})
    svc.cabinet_left = FakeJointArm([radians(95)])
    svc.cabinet_right = FakeJointArm([radians(95)])
    svc.roller = FakeJointArm([0.0], world)
    svc.motion = FakeMotion(world)
    holding = SimpleNamespace(is_holding_something=True)

    async def ok(*a, **k):
        return True

    async def is_holding(*a, **k):
        return holding

    async def grab(*a, **k):
        world.held = world.loaded
        return True

    async def release(*a, **k):
        world.held = None
        return True

    svc.gripper = SimpleNamespace(open=release, grab=grab, is_holding_something=is_holding)
    joints = SimpleNamespace(values=[0, -30, 0, -120, 0, 90, -80])

    async def get_joints(*a, **k):
        return joints

    async def move_joints(positions, timeout=None):
        joints.values = list(positions.values)

    svc.arm = SimpleNamespace(get_joint_positions=get_joints, move_to_joint_positions=move_joints, stop=ok)
    svc.home = ok
    svc.barcode = FakeVision(svc)
    svc.controller = None

    def log_seat():
        seat = svc.controller.log[-1].get("seat")
        if seat:
            world.loaded = seat.lower()
        return seat

    svc.log_seat = log_seat
    return svc


class ControllerTest(unittest.TestCase):
    def run_schedule(self, schedule, **kwargs):
        svc = service()
        svc.controller = PlugController(svc, {"settle_s": 0})
        return asyncio.run(svc.controller.run(schedule, **kwargs))

    def test_full_week_passes(self):
        result = self.run_schedule("ABCDABC")
        self.assertTrue(result["passed"], result["summary"])
        days = result["metrics"]["days"]
        self.assertEqual([d["observed"] for d in days], [d["expected"] for d in days])
        self.assertEqual(len({d["tablet"] for d in days}), 7)
        self.assertIsNone(result["metrics"]["first_failure"])

    def test_wrong_bottle_fails_at_scan(self):
        result = self.run_schedule("A", force_seat="B")
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["first_failure"]["step"], "scan barcode")
        self.assertIn("expected demo-pill-a", result["summary"])
        self.assertEqual(result["metrics"]["days"][0]["status"], "not run")

    def test_closed_door_fails(self):
        svc = service()
        svc.cabinet_left.values = [0.0]
        svc.controller = PlugController(svc, {"settle_s": 0})
        result = asyncio.run(svc.controller.run("A"))
        self.assertFalse(result["passed"])
        self.assertIn("left_door_arc is not calibrated", result["summary"])


class PrescriptionTest(unittest.TestCase):
    def test_prescription_week_passes(self):
        svc = service()
        svc.controller = PlugController(svc, {"settle_s": 0})
        result = asyncio.run(svc.controller.run_prescription(
            {"MON": "AB", "TUE": "C", "WED": "AD", "THU": "B", "FRI": "AC", "SAT": "D", "SUN": "BC"}))
        self.assertTrue(result["passed"], result["summary"])
        days = result["metrics"]["days"]
        self.assertEqual([len(d["tablets"]) for d in days], [2, 1, 2, 1, 2, 1, 2])
        self.assertEqual(days[0]["observed"], ["demo-pill-a", "demo-pill-b"])
        self.assertTrue(all(d["status"] == "verified" for d in days))

    def test_prescription_wrong_bottle_fails(self):
        svc = service()
        svc.controller = PlugController(svc, {"settle_s": 0})
        result = asyncio.run(svc.controller.run_prescription({"MON": "A"}, force_seat="B"))
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["first_failure"]["step"], "scan barcode")


class MotorizedDoorTest(unittest.TestCase):
    def test_motorized_doors_open_then_run(self):
        svc = service()
        svc.cabinet_left.values = [0.0]
        svc.cabinet_right.values = [0.0]
        svc.controller = PlugController(svc, {"settle_s": 0, "doors": "motorized"})
        result = asyncio.run(svc.controller.run("B"))
        self.assertTrue(result["passed"], result["summary"])
        self.assertGreaterEqual(min(result["metrics"]["door_angles_deg"]), 80)


class LayoutTest(unittest.TestCase):
    def test_no_clashes(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import check_layout
        clashes = [r for r in check_layout.check() if not r[4]]
        self.assertEqual(clashes, [])


if __name__ == "__main__":
    unittest.main()
