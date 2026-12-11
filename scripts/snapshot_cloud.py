"""Save a frame from every camera and query the vision services (read-only).

    VIAM_API_KEY=... VIAM_API_KEY_ID=... venv/bin/python scripts/snapshot_cloud.py \
        plug-main.npt87cjkka.viam.cloud --out dist/v3-cloud
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.media.video import CameraMimeType
from viam.robot.client import RobotClient
from viam.services.vision import VisionClient

CAMERAS = ("camera-1", "shelf-cam", "shelf-fisheye", "wrist-cam", "overhead-cam", "wrist-cam-labels")
VISION = ("pill-barcode", "pill-tflite-classifier", "bottle-a-detector", "bottle-b-detector",
          "bottle-c-detector", "bottle-d-detector")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("--out", type=Path, default=Path("dist/v3-cloud"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    options = RobotClient.Options.with_api_key(os.environ["VIAM_API_KEY"], os.environ["VIAM_API_KEY_ID"])
    robot = await RobotClient.at_address(args.address, options)
    report = {"resources": sorted(r.name for r in robot.resource_names)}
    try:
        for name in CAMERAS:
            try:
                frames, _ = await Camera.from_robot(robot, name).get_images(timeout=30)
                saved = []
                for i, f in enumerate(frames):
                    ext = {CameraMimeType.JPEG: "jpg", CameraMimeType.PNG: "png"}.get(f.mime_type, "bin")
                    path = args.out / f"{name}-{getattr(f, 'name', '') or i}.{ext}"
                    path.write_bytes(f.data)
                    saved.append(f"{path.name} ({f.mime_type}, {len(f.data)} B)")
                report[name] = saved
            except Exception as error:  # noqa: BLE001
                report[name] = f"error: {error}"[:300]
        for name in ("cabinet-left", "cabinet-right", "hopper-roller"):
            try:
                reply = await Arm.from_robot(robot, name).do_command(
                    {"command": "get_joint_positions_radians"}, timeout=15)
                report[name] = reply
            except Exception as error:  # noqa: BLE001
                report[name] = f"error: {error}"[:300]
        for name in VISION:
            try:
                svc = VisionClient.from_robot(robot, name)
                props = await svc.get_properties(timeout=15)
                if props.classifications_supported:
                    out = await svc.get_classifications_from_camera("", 3, timeout=30)
                    report[name] = [(c.class_name, round(c.confidence, 3)) for c in out]
                else:
                    out = await svc.get_detections_from_camera("", timeout=30)
                    report[name] = [(d.class_name, d.x_min, d.y_min, d.x_max, d.y_max) for d in out]
            except Exception as error:  # noqa: BLE001
                report[name] = f"error: {error}"[:300]
    finally:
        await robot.close()
    (args.out / "snapshot.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    asyncio.run(main())
