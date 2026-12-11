"""Calibrate and audit every Plug robot and camera through the Viam API.

    export VIAM_API_KEY=... VIAM_API_KEY_ID=...
    venv/bin/python scripts/calibrate.py plug-main.npt87cjkka.viam.cloud \
        --config machine-configs/plug-v3.json --out dist/calibration.json [--write]

Checks, in order:
1. Kinematics: every arm (Franka, both cabinet doors, hopper roller) returns a
   kinematics model, so Viam can place it in the frame system and plan.
2. Frame system: each configured frame is present with the expected parent.
3. Intrinsics: each camera's GetProperties pinhole model (fx, fy, ppx, ppy).
4. Extrinsics: fixed cameras that see the ArUco board on the table are located
   with solvePnP; the pose error against the configured frame is reported, and
   ``--write`` stores the measured frame in the config file.
5. TCP: Motion's gripper pose against the arm's reported end pose plus 103 mm.
6. Joints: hopper roller quarter turn and door hinge readback.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.media.video import CameraMimeType
from viam.robot.client import RobotClient
from viam.services.motion import MotionClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import layout as L  # noqa: E402
from models.plug_controller import ov_to_rot, rot_to_ov  # noqa: E402

TARGETS = ROOT / "assets/pill-station/build/v3/plug-v3-calibration-targets.json"


async def connect(address):
    key, key_id = os.environ.get("VIAM_API_KEY"), os.environ.get("VIAM_API_KEY_ID")
    if not key or not key_id:
        raise SystemExit("Set VIAM_API_KEY and VIAM_API_KEY_ID for the machine")
    return await RobotClient.at_address(address, RobotClient.Options.with_api_key(key, key_id))


def board_points():
    """3D marker corners (meters, world): the ArUco grid (ids 0-5) and the tray tags (ids 10, 11)."""
    t_all = json.loads(TARGETS.read_text())
    t = t_all["aruco_board"]
    m, g, cols, rows = t["marker_m"], t["gap_m"], t["cols"], t["rows"]
    cx, cy, cz = t["center_m"]
    width, height = cols * m + (cols - 1) * g, rows * m + (rows - 1) * g
    corners = {}
    for r in range(rows):
        for c in range(cols):
            marker_id = r * cols + c
            # Image rows run toward -Y on the table (the quad's v axis is +Y upward in the texture).
            x0 = cx - width / 2 + c * (m + g)
            y0 = cy + height / 2 - r * (m + g)
            corners[marker_id] = np.array([[x0, y0, cz], [x0 + m, y0, cz],
                                           [x0 + m, y0 - m, cz], [x0, y0 - m, cz]])
    for marker, tag in t_all.get("tray_tags", {}).items():
        x, y, z = tag["center_m"]
        h = tag["marker_m"] / 2
        corners[int(marker)] = np.array([[x - h, y + h, z], [x + h, y + h, z], [x + h, y - h, z], [x - h, y - h, z]])
    return corners


async def color_frame(camera):
    frames, _ = await camera.get_images(timeout=15)
    for f in frames:
        if f.mime_type in (CameraMimeType.JPEG, CameraMimeType.PNG) and getattr(f, "name", "") != "depth":
            return cv2.imdecode(np.frombuffer(f.data, np.uint8), cv2.IMREAD_COLOR)
    return None


def locate_camera(image, intrinsics):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    if ids is None:
        return None
    world = board_points()
    obj, img = [], []
    for marker, c in zip(ids.flatten(), corners):
        if int(marker) in world:
            obj.extend(world[int(marker)])
            img.extend(c.reshape(4, 2))
    if len(obj) < 4:
        return None
    k = np.array([[intrinsics.focal_x_px, 0, intrinsics.center_x_px],
                  [0, intrinsics.focal_y_px, intrinsics.center_y_px], [0, 0, 1]])
    ok, rvec, tvec = cv2.solvePnP(np.array(obj, float), np.array(img, float), k, None)
    if not ok:
        return None
    r, _ = cv2.Rodrigues(rvec)
    position = (-r.T @ tvec).ravel()  # camera center in world
    projected, _ = cv2.projectPoints(np.array(obj, float), rvec, tvec, k, None)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - np.array(img)) ** 2, axis=1))))
    return {"position_m": position.tolist(), "rotation": r.T.tolist(), "markers": int(len(obj) / 4),
            "reprojection_px": round(rms, 3)}


def configured_frame(config, name):
    for c in config["components"]:
        if c["name"] == name:
            return c.get("frame")
    return None


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("--config", type=Path, default=ROOT / "machine-configs/plug-v3.json")
    parser.add_argument("--out", type=Path, default=ROOT / "dist/calibration.json")
    parser.add_argument("--write", action="store_true", help="store measured camera frames in --config")
    parser.add_argument("--skip-motion", action="store_true", help="do not move the roller")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    report = {"kinematics": {}, "frames": {}, "intrinsics": {}, "extrinsics": {}, "tcp": None, "joints": {}}
    robot = await connect(args.address)
    try:
        names = {r.name: r for r in robot.resource_names}
        for c in config["components"]:
            name, model = c["name"], c["model"]
            if name not in names:
                report["frames"][name] = "missing on machine"
                continue
            if model == "viam-labs:isaac-sim:arm":
                arm = Arm.from_robot(robot, name)
                try:
                    kind, data = await arm.get_kinematics(timeout=20)
                    report["kinematics"][name] = {"ok": True, "bytes": len(data)}
                except Exception as error:  # noqa: BLE001
                    report["kinematics"][name] = {"ok": False, "error": str(error)[:200]}
            if c["api"] == "rdk:component:camera":
                cam = Camera.from_robot(robot, name)
                try:
                    props = await cam.get_properties(timeout=20)
                    i = props.intrinsic_parameters
                    report["intrinsics"][name] = {"width_px": i.width_px, "height_px": i.height_px,
                                                  "fx": i.focal_x_px, "fy": i.focal_y_px,
                                                  "ppx": i.center_x_px, "ppy": i.center_y_px,
                                                  "supports_pcd": props.supports_pcd}
                    if c.get("frame", {}).get("parent") == "world" and i.focal_x_px:
                        image = await color_frame(cam)
                        found = locate_camera(image, i) if image is not None else None
                        if found:
                            cfg = configured_frame(config, name)
                            expected = np.array([cfg["translation"][a] for a in "xyz"]) / 1000
                            found["position_error_mm"] = round(1000 * float(np.linalg.norm(
                                np.array(found["position_m"]) - expected)), 1)
                            ov = cfg.get("orientation", {}).get("value")
                            if ov:
                                r_cfg = ov_to_rot(ov["x"], ov["y"], ov["z"], ov["th"])
                                delta = np.array(found["rotation"]) @ r_cfg.T
                                angle = np.degrees(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1)))
                                found["rotation_error_deg"] = round(float(angle), 2)
                            report["extrinsics"][name] = found
                            if args.write:
                                o = rot_to_ov(np.array(found["rotation"]))
                                c["frame"]["translation"] = dict(zip("xyz", L.mm(found["position_m"])))
                                c["frame"]["orientation"] = {"type": "ov_degrees", "value": {
                                    "x": round(o["o_x"], 5), "y": round(o["o_y"], 5),
                                    "z": round(o["o_z"], 5), "th": round(o["theta"], 3)}}
                        else:
                            report["extrinsics"][name] = "board not visible"
                except Exception as error:  # noqa: BLE001
                    report["intrinsics"][name] = {"error": str(error)[:200]}

        fs = await robot.get_frame_system_config()
        live = {f.frame.reference_frame: f.frame.pose_in_observer_frame.reference_frame for f in fs}
        for c in config["components"]:
            if c.get("frame"):
                want = c["frame"]["parent"]
                got = live.get(c["name"])
                report["frames"].setdefault(c["name"], {"parent": got, "ok": got == want})

        motion = MotionClient.from_robot(robot, "builtin")
        tcp = await motion.get_pose("gripper", "world", timeout=20)
        hand = await motion.get_pose("arm-1", "world", timeout=20)
        p = tcp.pose
        h = hand.pose
        offset = np.array([p.x - h.x, p.y - h.y, p.z - h.z])
        report["tcp"] = {"gripper_world_mm": [p.x, p.y, p.z, p.o_x, p.o_y, p.o_z, p.theta],
                         "tcp_offset_mm": round(float(np.linalg.norm(offset)), 1),
                         "expected_mm": 103, "ok": abs(np.linalg.norm(offset) - 103) < 3}

        for name in ("cabinet-left", "cabinet-right", "hopper-roller"):
            if name not in names:
                continue
            arm = Arm.from_robot(robot, name)
            before = (await arm.do_command({"command": "get_joint_positions_radians"}, timeout=10))["values"]
            entry = {"start_deg": [round(np.degrees(v), 2) for v in before]}
            if name == "hopper-roller" and not args.skip_motion:
                target = before[0] + L.ROLLER_STEP_RAD
                await arm.do_command({"command": "set_joint_targets_radians", "values": [target]}, timeout=10)
                await asyncio.sleep(2.0)
                after = (await arm.do_command({"command": "get_joint_positions_radians"}, timeout=10))["values"]
                entry["quarter_turn_error_deg"] = round(float(np.degrees(after[0] - target)), 2)
            report["joints"][name] = entry
    finally:
        await robot.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    if args.write:
        args.config.write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(report, indent=1))
    bad = [k for k, v in report["kinematics"].items() if not v.get("ok")]
    print("CALIBRATION", "OK" if not bad else f"missing kinematics: {bad}")


if __name__ == "__main__":
    asyncio.run(main())
