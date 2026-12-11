import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np

from test_controller import FakeJointArm, service
from models import layout as L
from models.bench_motion import BenchMotion, HOME, RELEASE_HEIGHT
from models.plug_controller import StepFailed


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.svc = service()
        self.svc.arm = FakeJointArm(np.radians(HOME))
        self.svc.arm.get_end_position = AsyncMock(return_value=SimpleNamespace(
            x=50, y=-335, z=295, o_x=0, o_y=.003, o_z=-.9999955, theta=-90))
        self.svc.label_reader = SimpleNamespace(do_command=AsyncMock(return_value={
            "width": 100, "codes": [{"letter": "A", "box": [60, 0, 90, 30]}]}))
        self.svc.gripper.is_holding_something = AsyncMock(side_effect=[
            SimpleNamespace(is_holding_something=False, meta={"jaw_m": .04}),
            *[SimpleNamespace(is_holding_something=True, meta={"jaw_m": .03}) for _ in range(3)]])
        self.trial = BenchMotion(self.svc, {"doors": "none"})
        self.svc.world.poses["tablet-a-1"][2] += .007

    def test_wrong_seat_blocks_motion(self):
        self.svc.label_reader.do_command.return_value["codes"][0]["letter"] = "B"
        result = asyncio.run(self.trial.trial("tray", "A"))
        self.assertFalse(result["passed"])
        self.assertIn("seat A", result["summary"])
        np.testing.assert_allclose(self.svc.arm.values, np.radians(HOME))

    def test_soft_frame_and_unknown_code_are_rescanned(self):
        frames = iter([
            {"width": 100, "codes": [{"letter": None, "box": [10, 0, 40, 30]}]},  # misread, no pill
            {"width": 100, "codes": [{"letter": "B", "box": [60, 0, 90, 30]}]},   # wrong seat, one frame
            {"width": 100, "codes": [{"letter": "A", "box": [60, 0, 90, 30]}]},
        ])
        self.svc.label_reader.do_command.side_effect = lambda request, timeout: next(frames)
        result = asyncio.run(self.trial.trial("tray", "A"))
        self.assertTrue(result["passed"], result["summary"])
        self.assertEqual(self.svc.label_reader.do_command.await_count, 3)

    def test_bin(self):
        result = asyncio.run(self.trial.trial("tray", "A"))
        self.assertTrue(result["passed"], result["summary"])
        drop = result["metrics"]["drops"][0]
        self.assertEqual(drop["roller_deg"], 90)
        np.testing.assert_allclose(drop["drop_m"], [0, -.415, .84], atol=.001)

    def test_stall_blocks_release(self):
        self.trial._roller_step = AsyncMock(side_effect=StepFailed("stalled"))
        result = asyncio.run(self.trial.trial("tray", "A"))
        self.assertFalse(result["passed"])
        self.assertIn("stalled", result["summary"])
        self.assertGreater(self.svc.world.poses["tablet-a-1"][2], .85)

    def test_week_verifies_all_seven_drops_after_grip_and_release(self):
        def scan(request, timeout):
            pair = "AB" if request["camera"] == "labels-lower" else "CD"
            return {"width": 100, "codes": [{"letter": pair[0], "box": [60, 0, 90, 30]},
                                             {"letter": pair[1], "box": [10, 0, 40, 30]}]}

        self.svc.label_reader.do_command.side_effect = scan
        for name, pos in self.svc.world.poses.items():
            if name.startswith("tablet-"):
                pos[2] += .007
        self.svc.arm.get_end_position.side_effect = [
            SimpleNamespace(x=50 + 1000*x, y=-335, z=205 + 1000*h, o_x=0, o_y=0, o_z=-1, theta=-90)
            for (x, _, _), h in zip(L.WELLS, RELEASE_HEIGHT)]
        opened = SimpleNamespace(is_holding_something=False, meta={"jaw_m": .04})
        holding = SimpleNamespace(is_holding_something=True, meta={"jaw_m": .03})
        self.svc.gripper.is_holding_something.side_effect = [opened] + [holding]*5 + [opened]*2
        self.svc.gripper.open = AsyncMock()
        self.svc.gripper.grab = AsyncMock(return_value=True)
        original = self.trial.goto

        async def simulate_grip(step, target, tolerance=.4):
            await original(step, target, tolerance)
            if step in ("lift", "withdraw", "clear", "lower"):
                self.svc.world.poses["vial-a"] = list(L.bottle_position("A"))
                if step != "lower":
                    self.svc.world.poses["vial-a"][2] += .02
                if step == "clear":
                    self.svc.world.poses["vial-a"][0] = .36

        self.trial.goto = simulate_grip
        result = asyncio.run(self.trial.trial("week", "ABCDABC"))
        self.assertTrue(result["passed"], result["summary"])
        self.assertEqual(self.svc.gripper.open.await_count, 2)
        self.svc.gripper.grab.assert_awaited_once()
        drops = result["metrics"]["drops"]
        self.assertEqual([d["day"] for d in drops], list(L.DAY_TAGS))
        self.assertEqual([d["tablet"] for d in drops], [
            "tablet-a-1", "tablet-b-1", "tablet-c-1", "tablet-d-1",
            "tablet-a-2", "tablet-b-2", "tablet-c-2"])
        self.assertEqual(drops[-1]["roller_deg"], 630)
        np.testing.assert_allclose(self.svc.arm.values, np.radians(HOME))

    def test_failed_pick_blocks_week(self):
        result = asyncio.run(self.trial.trial("week", "ABCDABC"))
        self.assertFalse(result["passed"])
        self.assertIn("failed to lift", result["summary"])
        self.assertEqual(self.svc.roller.values, [0])

    def test_misalignment_blocks_roller(self):
        self.svc.arm.get_end_position.return_value.x = 130
        result = asyncio.run(self.trial.trial("tray", "A"))
        self.assertFalse(result["passed"])
        self.assertEqual(self.svc.roller.values, [0])

    def test_gripper_signal_alone_is_insufficient(self):
        result = asyncio.run(self.trial.trial("pick", "A"))
        self.assertFalse(result["passed"])
        self.assertIn("failed to lift", result["summary"])
