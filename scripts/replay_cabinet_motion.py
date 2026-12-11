"""Replay the calibrated cabinet pull on the Viam Isaac Sim workcell."""

import argparse
import asyncio
import json
import os
from math import cos, degrees, radians, sin
from pathlib import Path
import sys

from grpclib.exceptions import GRPCError
from viam.components.arm import Arm, JointPositions
from viam.components.camera import Camera
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.robot.client import RobotClient
from viam.proto.common import Pose, PoseInFrame
from viam.services.generic import Generic as GenericService
from viam.services.motion import Motion
from viam.services.vision import Vision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.cabinet_scene import OPEN_ANGLE, cabinet_world_state, hinge_angle


async def identify(machine, image_path=None):
    camera = Camera.from_robot(machine, "cabinet-camera")
    frames, _ = await camera.get_images(timeout=12)
    if not frames:
        raise RuntimeError("Cabinet camera returned no shelf image")
    frame = frames[0]
    if image_path:
        image_path.write_bytes(frame.data)
    results = {}
    for letter in "abcd":
        detector = Vision.from_robot(machine, f"bottle-{letter}-detector")
        detections = await detector.get_detections(frame, timeout=8)
        results[letter.upper()] = [
            {"label": item.class_name, "confidence": item.confidence,
             "box": [item.x_min, item.y_min, item.x_max, item.y_max]}
            for item in detections
        ]
    return results


async def replay(machine, path, bottle_path=None, *, inspect=False, image_path=None,
                 from_open=False):
    world = GenericComponent.from_robot(machine, "world")
    status = await world.do_command({"command": "status"}, timeout=8)
    if status.get("booted") is not True or status.get("mock") is not False:
        raise RuntimeError("The Isaac Sim world must be running")
    if len(path["approach"]) != 3 or not path["pull"]:
        raise ValueError("Export a full cabinet path from run_cabinet_motion.py")

    arm = Arm.from_robot(machine, "arm-1")
    cabinet = Arm.from_robot(machine, "cabinet")
    gripper = Gripper.from_robot(machine, "gripper")
    if from_open:
        angle = await hinge_angle(cabinet)
        if angle < OPEN_ANGLE:
            raise RuntimeError("The cabinet must already be held open")
        start = next(index for index, op in enumerate(bottle_path["operations"])
                     if op.get("movement") == "align with bottle")
        operations = [{"gripper": "open"}, *bottle_path["operations"][start:]]
        result = await replay_bottle(machine, world, arm, gripper, cabinet,
                                     {**bottle_path, "operations": operations})
        result["door_after_pick_deg"] = round(degrees(await hinge_angle(cabinet)), 2)
        return result
    control = GenericService.from_robot(machine, "simjam-test")
    tracked = []
    if bottle_path:
        for letter in "abcd":
            tracked.append(f"vial-{letter}")
            tracked.extend(f"tablet-{letter}-{number}" for number in range(1, 7))
    parked = False
    keep_open = False
    try:
        if (await control.do_command({"command": "reset"}, timeout=30)).get("reset") is not True:
            raise RuntimeError("The cabinet workcell did not confirm reset")
        if inspect or bottle_path:
            await cabinet.do_command({"command": "set_joint_targets_radians", "values": [0]}, timeout=5)
        if tracked:
            await world.do_command({"command": "park_props", "props": tracked}, timeout=15)
            parked = True
        await gripper.open(timeout=8)
        approach = [JointPositions(values=point) for point in [path["home"], *path["approach"]]]
        await arm.move_through_joint_positions(approach, timeout=35)
        pose = await arm.get_end_position(timeout=8)
        hand = [pose.x, pose.y, pose.z]
        if max(abs(actual - target) for actual, target in zip(hand, path["hand_target_mm"])) > 20:
            raise RuntimeError("Franka missed the calibrated handle approach")
        if not await gripper.grab(timeout=12):
            raise RuntimeError("Gripper did not confirm the handle grasp")

        for index, waypoint in enumerate(path["pull"], 1):
            await arm.do_command(
                {"command": "set_joint_targets_radians", "values": list(map(radians, waypoint))},
                timeout=5,
            )
            if inspect or bottle_path:
                # Match the hold drive to the arm's three-degree pull steps.
                await cabinet.do_command(
                    {"command": "set_joint_targets_radians", "values": [radians(3 * index)]},
                    timeout=5,
                )
            await asyncio.sleep(0.14)
        await asyncio.sleep(0.70 if inspect or bottle_path else 0.35)
        angle_rad = await hinge_angle(cabinet)
        angle = degrees(angle_rad)
        result = {"hand_xyz_in_base_mm": hand, "grasp_reported": True,
                  "door_angle_deg": round(angle, 2), "passed": angle >= 70}
        if result["passed"] and (bottle_path or inspect):
            await cabinet.do_command(
                {"command": "set_joint_targets_radians", "values": [angle_rad]}, timeout=5
            )
            await gripper.open(timeout=8)
            keep_open = True
            if inspect:
                current = await arm.get_end_position(timeout=6)
                target = Pose(x=current.x - 235, y=current.y - 200,
                              z=current.z + 765, o_x=current.o_x, o_y=current.o_y,
                              o_z=current.o_z, theta=current.theta)
                motion = Motion.from_robot(machine, "builtin")
                try:
                    result["planned_retreat"] = await motion.move(
                        "arm-1", PoseInFrame(reference_frame="world", pose=target),
                        world_state=cabinet_world_state(angle_rad), timeout=35
                    )
                except GRPCError as error:
                    result["planned_retreat"] = False
                    result["retreat_error"] = error.message
                except TimeoutError:
                    await arm.stop(timeout=5)
                    result["planned_retreat"] = False
                    result["retreat_error"] = "Viam Motion timed out during the retreat"
                result["door_after_retreat_deg"] = round(degrees(await hinge_angle(cabinet)), 2)
                result["detections"] = await identify(machine, image_path)
                result["passed"] = result["planned_retreat"] and result["door_after_retreat_deg"] >= 70
            elif bottle_path:
                result.update(await replay_bottle(machine, world, arm, gripper, cabinet, bottle_path))
        return result
    finally:
        if not keep_open:
            await control.do_command({"command": "reset"}, timeout=30)
            if parked:
                await world.do_command({"command": "park_props", "props": tracked}, timeout=15)


async def replay_bottle(machine, world, arm, gripper, cabinet, plan):
    letter = plan["bottle"].lower()
    operations = plan["operations"]
    names = [f"tablet-{letter}-{number}" for number in range(1, 7)]
    roller = Arm.from_robot(machine, "hopper-roller")
    motion = Motion.from_robot(machine, "builtin")

    async def pose(name):
        result = await world.do_command({"command": "get_prop_pose", "prop": name}, timeout=5)
        return result["pose"]["position"]

    # Require the tracked workcell before any bottle moves are sent.
    original = await pose(f"vial-{letter}")
    metrics = {"bottle": plan["bottle"], "bottle_extracted": False, "passed": False}
    approach_yaw = None
    for item in operations:
        if "joints_deg" in item:
            print(f"Executing {item['movement']}", flush=True)
            angle = await hinge_angle(cabinet)
            if angle < OPEN_ANGLE:
                raise RuntimeError("Cabinet door is no longer open")
            if item["movement"] == "align with bottle":
                detected = await identify(machine)
                metrics["bottle_detections"] = detected[plan["bottle"]]
                if not metrics["bottle_detections"]:
                    raise RuntimeError("Viam did not see the selected bottle in the shelf view")
            if "palm" not in item:
                raise ValueError("Regenerate the bottle path with collision-planning poses")
            neighbors = [f"vial-{other}" for other in "abcd" if other != letter]
            points = await asyncio.gather(*(pose(name) for name in neighbors))
            obstacles = cabinet_world_state(angle, zip(neighbors, points))
            name = item["movement"]
            headings = (None, 15, 0, -12) if name == "approach bottle" else [None]
            if name in {"lift bottle off shelf", "extract bottle from cabinet"}:
                headings = [approach_yaw]
            for heading in headings:
                palm = dict(item["palm"])
                if heading is not None:
                    forward_x, forward_y = cos(radians(heading)), sin(radians(heading))
                    palm["x"] += 77 * (palm["o_x"] - forward_x)
                    palm["y"] += 77 * (palm["o_y"] - forward_y)
                    palm["o_x"], palm["o_y"], palm["o_z"] = forward_x, forward_y, 0.0
                if name in {"approach bottle", "lift bottle off shelf", "extract bottle from cabinet"}:
                    # Use the measured 104 mm finger-pad position instead of
                    # bringing the 200 mm-wide palm into the bottle row.
                    for axis in ("x", "y", "z"):
                        palm[axis] -= 26 * palm[f"o_{axis}"]
                target = PoseInFrame(reference_frame="world", pose=Pose(**palm))
                try:
                    if await motion.move("arm-1", target, world_state=obstacles, timeout=35):
                        if name == "approach bottle":
                            approach_yaw = heading
                        break
                except GRPCError as error:
                    print(error.message, flush=True)
                except TimeoutError:
                    await arm.stop(timeout=5)
                    raise RuntimeError(f"Viam Motion timed out during {name}") from None
            else:
                raise RuntimeError(f"Viam found no safe route for {name}")
        elif item.get("gripper") == "open":
            await gripper.open(timeout=8)
        elif item.get("gripper") == "grab":
            for percent_closed in range(10, 101, 10):
                await gripper.do_command(
                    {"command": "set_input", "value": percent_closed / 100}, timeout=5
                )
                await asyncio.sleep(0.08)
            await asyncio.sleep(0.45)
            holding = await gripper.is_holding_something(timeout=8)
            metrics["gripper_reports_hold"] = holding.is_holding_something
            metrics["vial_after_grasp_m"] = await pose(f"vial-{letter}")
        elif item.get("check") == "extracted":
            position = await pose(f"vial-{letter}")
            metrics["vial_after_lift_m"] = position
            x, _, z = position
            if x >= 0.52 or z <= original[2] + 0.012:
                metrics["summary"] = "Bottle did not clear the cabinet while held"
                return metrics
            metrics["bottle_extracted"] = True
        elif item.get("check") == "loaded":
            await asyncio.sleep(1.35)
            points = await asyncio.gather(*(pose(name) for name in names))
            count = sum((x - .25) ** 2 + (y + .24) ** 2 < .034 ** 2 and .833 < z < .928
                        for x, y, z in points)
            if not count:
                raise RuntimeError("No tracked tablet reached the supplied dispenser")
            metrics["tablets_in_dispenser"] = count
        elif item.get("check") == "dispense":
            for angle in range(6, 181, 6):
                await roller.do_command({"command": "set_joint_targets_radians",
                                         "values": [radians(angle)]}, timeout=5)
                await asyncio.sleep(0.10)
            await asyncio.sleep(0.60)
            points = await asyncio.gather(*(pose(name) for name in names))
            count = sum(abs(x - .25) < .016 and abs(y + .24) < .012 and .752 < z < .762
                        for x, y, z in points)
            metrics["tablets_in_monday_well"] = count
            metrics["passed"] = count == 1 and metrics["bottle_extracted"]
        else:
            raise ValueError(f"Unknown bottle operation {item}")
    hand = await arm.get_end_position(timeout=8)
    metrics["last_checkpoint"] = plan["completed"]
    metrics["final_hand_xyz_in_base_mm"] = [hand.x, hand.y, hand.z]
    if plan["completed"] == "extracted":
        metrics["passed"] = metrics["bottle_extracted"]
    return metrics


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", help="Plug machine address from the Viam Connect tab")
    parser.add_argument("path", type=Path, help="JSON exported with --joint-path")
    parser.add_argument("--bottle-path", type=Path, help="JSON exported with --bottle-path-out")
    parser.add_argument("--inspect", action="store_true", help="Open, plan a retreat, and detect bottles")
    parser.add_argument("--image", type=Path, help="Save the shelf camera frame with --inspect")
    parser.add_argument("--from-open", action="store_true",
                        help="Start the bottle path after a completed inspection retreat")
    args = parser.parse_args()
    key = os.environ.get("VIAM_API_KEY")
    key_id = os.environ.get("VIAM_API_KEY_ID")
    if not key or not key_id:
        parser.error("Set VIAM_API_KEY and VIAM_API_KEY_ID")
    path = json.loads(args.path.read_text())
    bottle_path = json.loads(args.bottle_path.read_text()) if args.bottle_path else None
    if args.from_open and (not bottle_path or args.inspect):
        parser.error("--from-open requires --bottle-path and a completed inspection")
    options = RobotClient.Options.with_api_key(key, key_id)
    async with await RobotClient.at_address(args.address, options) as machine:
        result = await replay(machine, path, bottle_path, inspect=args.inspect,
                              image_path=args.image, from_open=args.from_open)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
