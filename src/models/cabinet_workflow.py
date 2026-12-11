"""Cabinet-to-tray sequence using physical Viam moves and measured state."""

import asyncio
from math import pi

import cv2
from viam.media.video import CameraMimeType
from viam.proto.common import Pose, PoseInFrame

from .pill_qr import HUES, _crop


def bottle_color(image, roi):
    crop = _crop(image, roi, cv2.IMREAD_COLOR)
    if crop is None:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    counts = []
    for letter, ranges in HUES.items():
        count = sum(
            cv2.countNonZero(cv2.inRange(hsv, (lo, 55, 40), (hi, 255, 255)))
            for lo, hi in ranges
        )
        counts.append((count, letter))
    counts.sort(reverse=True)
    best, letter = counts[0]
    return (
        letter
        if best >= hsv.shape[0] * hsv.shape[1] * 0.05 and best > 2 * counts[1][0]
        else None
    )


async def _move(service, poses, held=False):
    for pose in poses:
        target = PoseInFrame(reference_frame="world", pose=Pose(**pose))
        if not await service.motion.move(service.gripper_name, target, timeout=30):
            raise RuntimeError("arm could not reach a calibrated waypoint")
        if (
            held
            and not (
                await service.gripper.is_holding_something(timeout=5)
            ).is_holding_something
        ):
            raise RuntimeError("gripper lost its object")


async def _pick(service, approach):
    await service.gripper.open(timeout=5)
    await _move(service, approach)
    if not await service.gripper.grab(timeout=5):
        raise RuntimeError("grasp failed")


async def cabinet_to_tray(service, requested):
    metrics = {"bottle": requested, "slot_colors": [], "dispensed": []}
    layout = service.cabinet_layout
    if requested not in ("A", "B", "C", "D"):
        return {
            "passed": False,
            "summary": "Choose bottle A, B, C, or D",
            "metrics": metrics,
        }
    if not layout:
        return {
            "passed": False,
            "summary": "Cabinet motion poses and camera crops must be calibrated",
            "metrics": metrics,
        }
    try:
        metrics["stage"] = "open cabinet"
        await _pick(service, layout["handle_approach"])
        await _move(service, layout["door_arc"], held=True)
        angle = (
            await service.cabinet.do_command(
                {"command": "get_joint_positions_radians"}, timeout=5
            )
        )["values"][0]
        metrics["door_angle_rad"] = angle
        if angle < 1.22:
            raise RuntimeError("cabinet opened less than 70 degrees")
        await service.gripper.open(timeout=5)
        await _move(service, layout["inspection_approach"])

        metrics["stage"] = "identify bottle"
        frames, _ = await service.cabinet_camera.get_images(timeout=10)
        image = next(
            (
                f.data
                for f in frames
                if f.mime_type in (CameraMimeType.JPEG, CameraMimeType.PNG)
            ),
            None,
        )
        if image is None:
            raise RuntimeError("cabinet camera returned no usable image")
        slots = layout["bottle_slots"]
        for slot in slots:
            metrics["slot_colors"].append(bottle_color(image, slot["roi"]))
        matches = [
            i for i, color in enumerate(metrics["slot_colors"]) if color == requested
        ]
        if len(matches) != 1:
            raise RuntimeError("requested bottle is missing or ambiguous")
        slot = slots[matches[0]]

        metrics["stage"] = "extract and load bottle"
        await _pick(service, slot["approach"])
        await _move(service, slot["extract"], held=True)
        await _move(service, layout["pour_into_hopper"], held=True)
        await asyncio.sleep(0.75)
        await _move(service, layout["set_bottle_down"], held=True)
        await service.gripper.open(timeout=5)
        await _move(service, layout["bottle_retreat"])

        metrics["stage"] = "pick up hopper tool"
        await _pick(service, layout["hopper_grasp"])
        await _move(service, layout["hopper_lift"], held=True)

        all_tablets = [prop for candidate in slots for prop in candidate["tablets"]]
        selected_tablets = set(slot["tablets"])
        for well in layout["wells"]:
            metrics["stage"] = f"dispense to {well['name']}"
            await _move(service, well["waypoints"], held=True)
            await service._joint(service.roller, pi, 0.05)
            await asyncio.sleep(0.5)
            inside = []
            for prop in all_tablets:
                x, y, z = await service._prop(prop)
                tx, ty, tz = well["center_m"]
                if abs(x - tx) < 0.019 and abs(y - ty) < 0.021 and tz < z < tz + 0.028:
                    inside.append(prop)
            used = {item["tablet"] for item in metrics["dispensed"]}
            if (
                len(inside) != 1
                or inside[0] in used
                or inside[0] not in selected_tablets
            ):
                raise RuntimeError(
                    "expected exactly one new tablet from the selected bottle"
                )
            metrics["dispensed"].append({"well": well["name"], "tablet": inside[0]})
            await service._joint(service.roller, 0, 0.05)
        metrics["stage"] = "dock hopper"
        await _move(service, layout["dock_hopper"], held=True)
        await service.gripper.open(timeout=5)
        metrics["stage"] = "complete"
        return {
            "passed": True,
            "summary": "Bottle retrieved and pills verified in individual wells",
            "metrics": metrics,
        }
    except Exception as error:  # noqa: BLE001 - report hardware and RPC failures with the stage
        return {
            "passed": False,
            "summary": f"{metrics['stage']}: {error}",
            "metrics": metrics,
        }
