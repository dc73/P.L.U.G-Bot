"""Cabinet-to-tray sequence using physical Viam moves and measured state."""

import asyncio
from math import pi

import cv2
from viam.media.video import CameraMimeType
from viam.proto.common import Pose, PoseInFrame

from .cabinet_scene import OPEN_ANGLE, cabinet_world_state, hinge_angle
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


async def _move(service, poses, held=False, *, avoid_cabinet=False):
    for pose in poses:
        target = PoseInFrame(reference_frame="world", pose=Pose(**pose))
        world_state = None
        if avoid_cabinet:
            opening = await hinge_angle(service.cabinet)
            if opening < OPEN_ANGLE:
                raise RuntimeError("Cabinet door moved into the working area")
            world_state = cabinet_world_state(opening)
        if not await service.motion.move(service.gripper_name, target, world_state=world_state, timeout=30):
            raise RuntimeError("arm could not reach a calibrated waypoint")
        if (
            held
            and not (
                await service.gripper.is_holding_something(timeout=5)
            ).is_holding_something
        ):
            raise RuntimeError("gripper lost its object")


async def _pick(service, approach, *, avoid_cabinet=False):
    await service.gripper.open(timeout=5)
    await _move(service, approach, avoid_cabinet=avoid_cabinet)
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
        angle = await hinge_angle(service.cabinet)
        metrics["door_angle_rad"] = angle
        if angle < OPEN_ANGLE:
            raise RuntimeError("cabinet opened less than 70 degrees")
        await service.cabinet.do_command(
            {"command": "set_joint_targets_radians", "values": [angle]}, timeout=5
        )
        await service.gripper.open(timeout=5)
        await _move(service, layout["inspection_approach"], avoid_cabinet=True)

        metrics["stage"] = "identify bottle"
        frames, _ = await service.cabinet_camera.get_images(timeout=10)
        current_frame = next(
            (
                f
                for f in frames
                if f.mime_type in (CameraMimeType.JPEG, CameraMimeType.PNG)
            ),
            None,
        )
        if current_frame is None:
            raise RuntimeError("cabinet camera returned no usable image")
        image = current_frame.data
        slots = layout["bottle_slots"]
        if service.bottle_detectors:
            decoded = _crop(image, (0, 0, 1, 1), cv2.IMREAD_COLOR)
            if decoded is None:
                raise RuntimeError("cabinet camera returned an unreadable shelf image")
            height, width = decoded.shape[:2]
            proposals = []
            for letter, detector in service.bottle_detectors.items():
                detections = await detector.get_detections(current_frame, timeout=8)
                proposals.extend(
                    (letter, (d.x_min + d.x_max) / (2 * width),
                     (d.y_min + d.y_max) / (2 * height))
                    for d in detections if d.confidence >= .5
                )
            for slot in slots:
                left, top, right, bottom = slot["roi"]
                detected = {let for let, x, y in proposals if left < x < right and top < y < bottom}
                metrics["slot_colors"].append(next(iter(detected)) if len(detected) == 1 else None)
        else:
            metrics["slot_colors"] = [bottle_color(image, slot["roi"]) for slot in slots]
        matches = [
            i for i, color in enumerate(metrics["slot_colors"]) if color == requested
        ]
        if len(matches) != 1:
            raise RuntimeError("requested bottle is missing or ambiguous")
        slot = slots[matches[0]]

        metrics["stage"] = "extract and load bottle"
        await _pick(service, slot["approach"], avoid_cabinet=True)
        await _move(service, slot["extract"], held=True, avoid_cabinet=True)
        await _move(service, layout["pour_into_hopper"], held=True, avoid_cabinet=True)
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
