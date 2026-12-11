"""Run the Plug acceptance tests on the live machine and save evidence for the report.

    VIAM_API_KEY=... VIAM_API_KEY_ID=... venv/bin/python scripts/run_cloud_tests.py \
        plug-main.npt87cjkka.viam.cloud --out dist/report

Sequence (each result is saved to <out>/tests.json, frames to <out>/*.jpg):
  1. reset + describe
  2. frames from every camera at the start state
  3. run mode=identify          (expected PASS: doors open, all four barcodes read)
  4. reset, run                 (prescription week: 1-2 pills per day dropped into the wells)
  5. reset, run prescription={"MON": "A"} force_seat=B   (expected FAIL at "scan barcode")
  6. reset (--with-full adds the physical pick-and-pour mode)
"""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from viam.components.camera import Camera
from viam.media.video import CameraMimeType
from viam.robot.client import RobotClient
from viam.services.generic import Generic

CAMERAS = ("camera-1", "shelf-cam", "shelf-fisheye", "wrist-cam", "overhead-cam", "wrist-cam-labels")


async def connect(address):
    return await RobotClient.at_address(address, RobotClient.Options.with_api_key(
        os.environ["VIAM_API_KEY"], os.environ["VIAM_API_KEY_ID"]))


async def frames(robot, out, tag):
    saved = {}
    for name in CAMERAS:
        try:
            images, _ = await Camera.from_robot(robot, name).get_images(timeout=30)
            for f in images:
                if f.mime_type in (CameraMimeType.JPEG, CameraMimeType.PNG):
                    path = out / f"{tag}-{name}.jpg"
                    path.write_bytes(f.data)
                    saved[name] = path.name
                    break
        except Exception as error:  # noqa: BLE001
            saved[name] = f"error: {error}"[:200]
    return saved


async def step(robot, label, request, timeout=900):
    service = Generic.from_robot(robot, "simjam-test")
    start = time.monotonic()
    try:
        result = await service.do_command(request, timeout=timeout)
    except Exception as error:  # noqa: BLE001
        result = {"error": str(error)[:400]}
    return {"label": label, "request": request, "wall_s": round(time.monotonic() - start, 1), "result": result}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("--out", type=Path, default=Path("dist/report"))
    parser.add_argument("--with-full", action="store_true", help="also run the physical pick-and-pour mode")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "steps": []}

    def save():
        (args.out / "tests.json").write_text(json.dumps(log, indent=1, default=str))

    plan = [("reset", {"command": "reset"}), ("describe", {"command": "describe"}), ("frames", "start"),
            ("identify", {"command": "run", "mode": "identify"}), ("frames", "after-identify"),
            ("reset", {"command": "reset"}),
            ("dispense week", {"command": "run"}), ("frames", "after-dispense"),
            ("reset", {"command": "reset"}),
            ("wrong pill", {"command": "run", "prescription": {"MON": "A"}, "force_seat": "B"}),
            ("frames", "after-wrong-pill"), ("reset", {"command": "reset"})]
    if args.with_full:
        plan += [("full run, Monday only", {"command": "run", "mode": "full", "schedule": "A"}), ("frames", "after-full"),
                 ("reset", {"command": "reset"})]
    for label, request in plan:
        for attempt in range(2):  # one reconnect if the WebRTC session drops
            try:
                robot = await connect(args.address)
                try:
                    if label == "frames":
                        log.setdefault("frames", {})[request] = await frames(robot, args.out, request)
                    else:
                        entry = await step(robot, label, request)
                        log["steps"].append(entry)
                        print(json.dumps(entry, default=str)[:600], flush=True)
                finally:
                    await robot.close()
                break
            except Exception as error:  # noqa: BLE001
                log.setdefault("connection_errors", []).append(f"{label}: {error}"[:200])
                await asyncio.sleep(5)
        save()
    log["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    save()
    print("saved", args.out / "tests.json")


if __name__ == "__main__":
    asyncio.run(main())
