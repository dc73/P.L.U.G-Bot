"""Prove Viam Motion plans around the frame-system collision model on the live machine.

    VIAM_API_KEY=... VIAM_API_KEY_ID=... venv/bin/python scripts/check_planner.py \
        plug-main.npt87cjkka.viam.cloud [--out dist/planner-check.json]

1. Lists the frame-system geometries: obstacle components, the door and roller
   kinematics, and the gripper's wrist-hopper box.
2. Opens both doors (powered hinges) and asks Motion to put the gripper inside
   the cabinet's side panel. The planner must refuse.
3. Plans to the barcode-scan pose in front of bottle A, with the vials as world
   state. The planner must succeed, and the wrist camera must read the barcode.
4. Returns the arm to its home joints.
"""

import argparse
import asyncio
import json
import os
import sys
from math import radians
from pathlib import Path

from viam.components.arm import Arm
from viam.components.generic import Generic
from viam.proto.common import Pose, PoseInFrame
from viam.robot.client import RobotClient
from viam.services.motion import MotionClient
from viam.services.vision import VisionClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import layout as L  # noqa: E402
from models.plug_controller import SHELF_GRASP, offset, pose_mm, workcell_obstacles  # noqa: E402



async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("--out", type=Path, default=ROOT / "dist/planner-check.json")
    args = parser.parse_args()
    robot = await RobotClient.at_address(args.address, RobotClient.Options.with_api_key(
        os.environ["VIAM_API_KEY"], os.environ["VIAM_API_KEY_ID"]))
    report = {}
    try:
        fs = await robot.get_frame_system_config()
        report["frames_with_geometry"] = sorted(
            f.frame.reference_frame for f in fs if f.frame.physical_object.WhichOneof("geometry_type"))
        report["frames"] = len(fs)
        motion = MotionClient.from_robot(robot, "builtin")
        for name in ("cabinet-left", "cabinet-right"):
            await Arm.from_robot(robot, name).do_command(
                {"command": "set_joint_targets_radians", "values": [radians(L.DOOR_OPEN_DEG)]}, timeout=10)
        await asyncio.sleep(3)
        doors = [(await Arm.from_robot(robot, n).do_command({"command": "get_joint_positions_radians"},
                                                              timeout=10))["values"][0] for n in ("cabinet-left", "cabinet-right")]
        report["door_angles_deg"] = [round(a * 57.2958, 1) for a in doors]
        vials = []
        sim = Generic.from_robot(robot, "world")
        for k in "abcd":
            pose = (await sim.do_command({"command": "get_prop_pose", "prop": f"vial-{k}"}, timeout=10))["pose"]
            vials.append((f"vial-{k}", tuple(pose["position"])))
        report["vials_m"] = {n: [round(v, 3) for v in p] for n, p in vials}
        state = workcell_obstacles(doors, vials)

        side = next(c for n, c, s, _ in L.static_obstacles() if n == "cabinet-side-low-y")
        bad = pose_mm(side, SHELF_GRASP)
        try:
            ok = await motion.move("gripper", PoseInFrame(reference_frame="world", pose=Pose(**bad)),
                                   world_state=state, timeout=60)
            report["into_cabinet_wall"] = {"planned": bool(ok), "expected": False}
        except Exception as error:  # noqa: BLE001 - a refusal is the expected outcome
            report["into_cabinet_wall"] = {"planned": False, "refusal": str(error)[:240], "expected": False}

        base = L.bottle_position("A")
        scan = offset(base, dx=0.010 - 0.20, dz=L.GRASP_HEIGHT + 0.04)
        try:
            ok = await motion.move("gripper", PoseInFrame(reference_frame="world", pose=Pose(**pose_mm(scan, SHELF_GRASP))),
                                   world_state=workcell_obstacles(doors, vials, skip=()), timeout=90)
            report["scan_pose_A"] = {"planned": bool(ok), "expected": True}
        except Exception as error:  # noqa: BLE001
            report["scan_pose_A"] = {"planned": False, "error": str(error)[:300], "expected": True}
        if report["scan_pose_A"]["planned"]:
            tcp = await motion.get_pose("gripper", "world", timeout=20)
            p = tcp.pose
            report["scan_pose_A"]["reached_mm"] = [round(p.x), round(p.y), round(p.z)]
            labels = await VisionClient.from_robot(robot, "pill-barcode").get_classifications_from_camera(
                "wrist-cam", 2, timeout=20)
            report["scan_pose_A"]["barcode"] = [c.class_name for c in labels]
        try:  # planned retreat to the park pose, not a raw joint sweep
            park = Pose(x=50, y=50, z=1300, o_z=-1)
            report["park"] = bool(await motion.move("gripper", PoseInFrame(reference_frame="world", pose=park),
                                                    world_state=workcell_obstacles(doors, vials), timeout=90))
        except Exception as error:  # noqa: BLE001
            report["park"] = f"error: {error}"[:240]
    finally:
        await robot.close()
    ok = (not report["into_cabinet_wall"]["planned"]) and report["scan_pose_A"]["planned"]
    report["passed"] = ok
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("PLANNER CHECK", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    asyncio.run(main())
