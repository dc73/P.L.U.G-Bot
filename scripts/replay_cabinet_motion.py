"""Replay the calibrated cabinet pull on the Viam Isaac Sim workcell."""

import argparse
import asyncio
import json
import os
from math import degrees, radians
from pathlib import Path

from viam.components.arm import Arm, JointPositions
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.robot.client import RobotClient
from viam.services.generic import Generic as GenericService


async def replay(machine, path):
    world = GenericComponent.from_robot(machine, "world")
    status = await world.do_command({"command": "status"}, timeout=8)
    if status.get("booted") is not True or status.get("mock") is not False:
        raise RuntimeError("The Isaac Sim world must be running")
    if len(path["approach"]) != 3 or not path["pull"]:
        raise ValueError("Export a full cabinet path from run_cabinet_motion.py")

    arm = Arm.from_robot(machine, "arm-1")
    cabinet = Arm.from_robot(machine, "cabinet")
    gripper = Gripper.from_robot(machine, "gripper")
    control = GenericService.from_robot(machine, "simjam-test")
    try:
        if (await control.do_command({"command": "reset"}, timeout=30)).get("reset") is not True:
            raise RuntimeError("The cabinet workcell did not confirm reset")
        await gripper.open(timeout=8)
        approach = [JointPositions(values=point) for point in [path["home"], *path["approach"]]]
        await arm.move_through_joint_positions(approach, timeout=35)
        pose = await arm.get_end_position(timeout=8)
        hand = [pose.x, pose.y, pose.z]
        if max(abs(actual - target) for actual, target in zip(hand, path["hand_target_mm"])) > 20:
            raise RuntimeError("Franka missed the calibrated handle approach")
        if not await gripper.grab(timeout=12):
            raise RuntimeError("Gripper did not confirm the handle grasp")

        for waypoint in path["pull"]:
            await arm.do_command(
                {"command": "set_joint_targets_radians", "values": list(map(radians, waypoint))},
                timeout=5,
            )
            await asyncio.sleep(0.14)
        await asyncio.sleep(0.35)
        result = await cabinet.do_command({"command": "get_joint_positions_radians"}, timeout=5)
        angle = degrees(result["values"][0])
        return {"hand_xyz_in_base_mm": hand, "grasp_reported": True,
                "door_angle_deg": round(angle, 2), "passed": angle >= 70}
    finally:
        await control.do_command({"command": "reset"}, timeout=30)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", help="Plug machine address from the Viam Connect tab")
    parser.add_argument("path", type=Path, help="JSON exported with --joint-path")
    args = parser.parse_args()
    key = os.environ.get("VIAM_API_KEY")
    key_id = os.environ.get("VIAM_API_KEY_ID")
    if not key or not key_id:
        parser.error("Set VIAM_API_KEY and VIAM_API_KEY_ID")
    path = json.loads(args.path.read_text())
    options = RobotClient.Options.with_api_key(key, key_id)
    async with await RobotClient.at_address(args.address, options) as machine:
        result = await replay(machine, path)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
