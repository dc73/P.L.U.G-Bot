"""Control service for the Plug weekly organizer in Isaac Sim."""

import asyncio
import time
from math import pi

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.logging import getLogger
from viam.proto.common import Pose, PoseInFrame
from viam.resource.easy_resource import EasyResource
from viam.services.generic import Generic
from viam.services.motion import Motion
from viam.services.vision import Vision
from viam.utils import struct_to_dict

from . import layout
from .bench_motion import BenchMotion
from .cabinet_workflow import cabinet_to_tray
from .plug_controller import PlugController

LOGGER = getLogger(__name__)
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
SCHEDULE = "ABCDABC"
RESOURCES = {
    "world": (GenericComponent, "sim-world"),
    "rail": (Arm, "rail"),
    "roller": (Arm, "hopper-roller"),
    "gripper": (Gripper, "gripper"),
    "motion": (Motion, "builtin"),
    "classifier": (Vision, "pill-classifier"),
}
IDENTITY = [1, 0, 0, 0]
CABINET_RESOURCES = {
    **{name: spec for name, spec in RESOURCES.items() if name not in {"rail", "classifier"}},
    "cabinet": (Arm, "cabinet"),
    "cabinet_camera": (Camera, "cabinet-camera"),
}


V3_RESOURCES = {
    "world": (GenericComponent, "world"),
    "arm": (Arm, "arm-1"),
    "gripper": (Gripper, "gripper"),
    "motion": (Motion, "builtin"),
    "roller": (Arm, "hopper-roller"),
    "barcode": (Vision, "pill-barcode"),
}
REQUEST_FORMAT = {
    "reset": {"command": "reset"},
    "run": {"command": "run", "mode": "week (default) | dispense | identify | full | pick | pour | tray",
            "prescription": {"MON": "AB", "TUE": "C", "WED": "AD", "THU": "B", "FRI": "AC", "SAT": "D", "SUN": "BC"},
            "schedule": "week, full or tray, e.g. ABCDABC",
            "force_seat": "optional A-D: pick this seat whatever the schedule says (wrong-pill test)"},
    "status": {"command": "status"},
    "describe": {"command": "describe"},
}


class SimJamTest(Generic, EasyResource):
    MODEL = "hackathons:plug-bot:simjam-test"

    @classmethod
    def new(cls, config, dependencies):
        resource = super().new(config, dependencies)
        resource._lock = asyncio.Lock()
        resource.last_result = None
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config):
        attrs = struct_to_dict(config.attributes)
        if attrs.get("workflow") == "plug-v3":
            names = [str(attrs.get(key, name)) for key, (_, name) in V3_RESOURCES.items()]
            names += [str(attrs[k]) for k in ("cabinet_left", "cabinet_right") if attrs.get(k)]
            if attrs.get("label_reader"):
                names.append(attrs["label_reader"])
            return names + list(attrs.get("bottle_detectors", {}).values()), []
        if attrs.get("workflow") == "cabinet-to-tray":
            resources = CABINET_RESOURCES
        elif attrs.get("workflow") == "single-franka":
            resources = RESOURCES
        else:
            return [str(attrs.get("world", "sim-world"))], []
        names = [str(attrs.get(key, name)) for key, (_, name) in resources.items()]
        if resources is CABINET_RESOURCES:
            names += list(attrs.get("bottle_detectors", {}).values())
        return names, []

    def reconfigure(self, config, dependencies):
        attrs = struct_to_dict(config.attributes)
        self.workflow = attrs.get("workflow")
        self.enabled = attrs.get("workflow") == "single-franka"
        self.world = dependencies[GenericComponent.get_resource_name(str(attrs.get("world", "sim-world")))]
        if self.enabled:
            for key, (api, name) in RESOURCES.items():
                setattr(self, key, dependencies[api.get_resource_name(str(attrs.get(key, name)))])
            self.camera = str(attrs.get("camera", "pill-inspection-cam"))
            self.gripper_name = str(attrs.get("gripper", "gripper"))
        elif self.workflow == "plug-v3":
            for key, (api, name) in V3_RESOURCES.items():
                setattr(self, key, dependencies[api.get_resource_name(str(attrs.get(key, name)))])
            self.label_reader = (dependencies[Vision.get_resource_name(attrs["label_reader"])]
                                 if attrs.get("label_reader") else None)
            for key in ("cabinet_left", "cabinet_right"):  # optional: open-front cabinet has none
                setattr(self, key, dependencies[Arm.get_resource_name(attrs[key])] if attrs.get(key) else None)
            self.gripper_name = str(attrs.get("gripper", "gripper"))
            self.wrist_camera_name = str(attrs.get("wrist_camera", "wrist-cam"))
            self.shelf_camera_name = str(attrs.get("shelf_camera", "shelf-cam"))
            self.layout = attrs.get("cabinet_layout") or {}
            self.schedule = str(attrs.get("schedule", "ABCDABC")).upper()
            self.prescription = attrs.get("prescription")
            self.pour_tcp = tuple(attrs.get("pour_tcp_m", (0.30, -0.10, 1.12)))
            self.park_tcp = tuple(attrs.get("park_tcp_m", (0.05, 0.05, 1.30)))
            self.controller_settings = attrs.get("controller", {})
            self.bottle_detectors = {
                letter: dependencies[Vision.get_resource_name(name)]
                for letter, name in attrs.get("bottle_detectors", {}).items()
            }
        elif self.workflow == "cabinet-to-tray":
            for key, (api, name) in CABINET_RESOURCES.items():
                setattr(self, key, dependencies[api.get_resource_name(str(attrs.get(key, name)))])
            self.gripper_name = str(attrs.get("gripper", "gripper"))
            self.cabinet_layout = attrs.get("cabinet_layout")
            self.bottle_detectors = {
                letter: dependencies[Vision.get_resource_name(name)]
                for letter, name in attrs.get("bottle_detectors", {}).items()
            }

    async def home(self):
        """Planned retreat to the park pose above the base (never a raw joint sweep)."""
        x, y, z = self.park_tcp
        destination = PoseInFrame(reference_frame="world", pose=Pose(x=1000 * x, y=1000 * y, z=1000 * z, o_z=-1))
        if not await self.motion.move(self.gripper_name, destination, timeout=60):
            raise RuntimeError("no collision-free path to the park pose")

    async def identify(self):
        """Fast real test: open doors, survey, and barcode-check every seat."""
        controller = PlugController(self, self.controller_settings)
        metrics = {"seats": {}, "steps": controller.log, "first_failure": None}
        try:
            metrics["door_angles_deg"] = [round(a * 57.2958, 1) for a in await controller.open_doors()]
            metrics["survey"] = await controller.survey()
            for letter in "ABCD":
                metrics["seats"][letter] = await controller.scan(letter, f"demo-pill-{letter.lower()}")
            await self.home()
        except Exception as error:  # noqa: BLE001
            metrics["first_failure"] = {"step": controller.step, "error": str(error)}
        metrics["current_step"] = controller.step
        ok = metrics["first_failure"] is None
        return {"passed": ok, "metrics": metrics,
                "summary": "All four seats hold the labeled pill" if ok
                else f"{metrics['first_failure']['step']}: {metrics['first_failure']['error']}"}

    async def _joint(self, arm, target, tolerance):
        await arm.do_command({"command": "set_joint_targets_radians", "values": [target]}, timeout=5)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            positions = await arm.do_command({"command": "get_joint_positions_radians"}, timeout=3)
            if abs(positions["values"][0] - target) <= tolerance:
                return
            await asyncio.sleep(0.1)
        raise TimeoutError(f"joint did not settle at {target}")

    async def _move(self, xyz):
        x, y, z = xyz
        destination = PoseInFrame(reference_frame="world", pose=Pose(x=x, y=y, z=z, o_z=-1))
        if not await self.motion.move(self.gripper_name, destination, timeout=30):
            raise RuntimeError(f"could not reach {xyz}")

    async def _transfer(self, source, destination):
        sx, sy, sz = source
        dx, dy, dz = destination
        await self.gripper.open(timeout=5)
        await self._move((sx, sy, sz + 95))
        await self._move(source)
        if not await self.gripper.grab(timeout=5):
            raise RuntimeError("gripper did not confirm a grasp")
        await self._move((sx, sy, sz + 95))
        await self._move((dx, dy, dz + 95))
        await self._move(destination)
        await self.gripper.open(timeout=5)
        await self._move((dx, dy, dz + 95))

    async def _prop(self, name):
        return (await self.world.do_command({"command": "get_prop_pose", "prop": name}, timeout=5))["pose"]["position"]

    async def run_task(self):
        if not self.enabled:
            return {"passed": False, "summary": "The single-Franka workcell is not configured", "metrics": {}}

        metrics = {"cycles": [], "feed": "scripted cartridge handoff; physical roller"}
        for index, (day, letter) in enumerate(zip(DAYS, SCHEDULE)):
            cycle = {"day": day, "expected": f"demo-pill-{letter.lower()}"}
            metrics["cycles"].append(cycle)
            bottle = f"bottle-{letter}"
            token = f"pill-{index + 1}"
            bottle_x = 145 + 145 * "ABCD".index(letter)
            bottle_pose = (bottle_x, 285, 72)
            destination = (145 + index * 105, 590, 24)
            try:
                cycle["stage"] = "load bottle"
                await self._joint(self.rail, bottle_x / 1000, 0.006)
                await self._transfer(bottle_pose, (620, 240, 326))
                dock = await self._prop(bottle)
                if abs(dock[0] - .620) > .06 or abs(dock[1] - .240) > .06:
                    raise RuntimeError("bottle did not reach the hopper dock")
                cycle["stage"] = "index roller"
                await self.world.do_command({
                    "command": "set_prop_pose", "prop": token,
                    "position": [.620, .340, .235], "orientation_wxyz": IDENTITY,
                }, timeout=5)
                await asyncio.sleep(.8)
                await self._joint(self.roller, pi, .05)
                await asyncio.sleep(.5)
                x, y, z = await self._prop(token)
                if abs(x - .620) > .05 or abs(y - .340) > .035 or not .025 < z < .08:
                    raise RuntimeError("no pill landed in the pickup pocket")
                cycle["stage"] = "classify"
                classes = await self.classifier.get_classifications_from_camera(self.camera, 1, timeout=8)
                cycle["observed"] = [item.class_name for item in classes]
                if cycle["observed"] != [cycle["expected"]]:
                    raise RuntimeError("missing or mismatched QR classification")
                cycle["stage"] = "place"
                await self._transfer((x * 1000, y * 1000, z * 1000 + 4), destination)
                await asyncio.sleep(.4)
                actual = await self._prop(token)
                if any(abs(actual[i] * 1000 - destination[i]) > 22 for i in range(3)):
                    raise RuntimeError("pill missed the organizer well")
                cycle["stage"] = "return bottle"
                await self._joint(self.roller, 0, .05)
                await self._transfer((620, 240, 326), bottle_pose)
                cycle["stage"] = "verified"
            except Exception as error:
                LOGGER.warning("%s at %s: %s", day, cycle["stage"], error)
                return {"passed": False, "summary": f"{day}, {cycle['stage']}: {error}", "metrics": metrics}
        for index, day in enumerate(DAYS):
            x, y, z = await self._prop(f"pill-{index + 1}")
            if abs(x * 1000 - (145 + index * 105)) > 22 or abs(y - .590) > .022 or not .008 < z < .045:
                return {"passed": False, "summary": f"{day}: pill moved out of its well", "metrics": metrics}
        return {"passed": True, "summary": "Seven pills classified and verified in their wells", "metrics": metrics}

    async def do_command(self, command, *, timeout=None, **kwargs):
        cmd = command.get("command")
        if cmd == "status":
            return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}
        if cmd == "describe":
            return {"workflow": self.workflow, "requests": REQUEST_FORMAT,
                    "bottles": {k: layout.mm(layout.bottle_position(k)) for k in "ABCD"},
                    "wells_mm": [layout.mm(w) for w in layout.WELLS]}
        if cmd not in {"reset", "run"}:
            raise ValueError(f"Unknown command {cmd!r}. Use reset, run, status or describe.")
        async with self._lock:
            if cmd == "reset":
                await self.world.do_command({"command": "reset"}, timeout=20)
                self.last_result = None
                return {"reset": True}
            start = time.monotonic()
            try:
                if self.workflow == "plug-v3":
                    default_mode = "dispense" if (command.get("prescription") or self.prescription
                                                  or not self.label_reader or command.get("force_seat")) else "week"
                    mode = command.get("mode", default_mode)
                    seat = command.get("force_seat")
                    if mode in ("pick", "pour", "tray", "week"):
                        self.last_result = await BenchMotion(self, self.controller_settings).trial(
                            mode, str(command.get("schedule", self.schedule)).upper())
                    elif mode == "identify":
                        self.last_result = await self.identify()
                    elif mode == "dispense":
                        from .plug_controller import PRESCRIPTION
                        rx = command.get("prescription") or self.prescription or PRESCRIPTION
                        self.last_result = await PlugController(self, self.controller_settings).run_prescription(
                            rx, force_seat=str(seat).upper() if seat else None)
                    else:
                        schedule = str(command.get("schedule", self.schedule)).upper()
                        seat = command.get("force_seat")
                        if not schedule or set(schedule) - set("ABCD") or len(schedule) > 7:
                            raise ValueError("schedule is up to 7 letters from A-D")
                        self.last_result = await PlugController(self, self.controller_settings).run(
                            schedule, force_seat=str(seat).upper() if seat else None)
                elif self.workflow == "cabinet-to-tray":
                    self.last_result = await cabinet_to_tray(self, str(command.get("bottle", "A")).upper())
                else:
                    self.last_result = await self.run_task()
            except Exception as error:
                self.last_result = {"passed": False, "summary": str(error), "metrics": {}}
            self.last_result["metrics"]["run_time_s"] = round(time.monotonic() - start, 2)
            return self.last_result
