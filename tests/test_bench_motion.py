import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np

from test_controller import FakeJointArm, service
from models.bench_motion import BenchMotion, HOME
from models.plug_controller import StepFailed


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.svc = service()
        self.svc.arm = FakeJointArm(np.radians(HOME))
        self.svc.arm.get_end_position = AsyncMock(return_value=SimpleNamespace(
            x=50, y=-335, z=295, o_x=0, o_y=.003, o_z=-.9999955, theta=-90))
        self.trial = BenchMotion(self.svc, {"doors": "none"})
        self.svc.world.poses["tablet-a-1"][2] += .007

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

    def test_misalignment_blocks_roller(self):
        self.svc.arm.get_end_position.return_value.x = 130
        result = asyncio.run(self.trial.trial("tray", "A"))
        self.assertFalse(result["passed"])
        self.assertEqual(self.svc.roller.values, [0])

    def test_gripper_signal_alone_is_insufficient(self):
        result = asyncio.run(self.trial.trial("pick", "A"))
        self.assertFalse(result["passed"])
        self.assertIn("failed to lift", result["summary"])
