"""Viam Vision service that reads EAN-13 bottle labels and names the pill."""

import asyncio
from collections.abc import Mapping, Sequence

import cv2
import numpy as np
from viam.components.camera import Camera
from viam.errors import MethodNotImplementedError
from viam.media.video import CameraMimeType, ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.proto.service.vision import Classification, Detection
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource, stub_model
from viam.services.vision import CaptureAllResult, Vision
from viam.utils import struct_to_dict

from models.barcode import PILLS, decode


def scan(image: bytes, roi: tuple[float, ...] = (0, 0, 1, 1)) -> list[dict]:
    """Decode an encoded camera frame into barcode results."""
    if not image:
        return []
    frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    return decode(frame, roi) if frame is not None else []


def overlay(result: dict) -> str:
    """Format a one-line detection label for the camera overlay."""
    pill = PILLS[result["letter"]]
    return " ".join(
        (result["letter"], pill["label"], pill["name"], pill["dose"], result["code"])
    )


@stub_model
class PillBarcode(Vision, EasyResource):
    MODEL = "hackathons:plug-bot:pill-barcode"

    @staticmethod
    def _settings(config: ComponentConfig) -> tuple[str, tuple[float, ...], str | None]:
        attrs = struct_to_dict(config.attributes)
        camera = attrs.get("camera")
        roi = attrs.get("roi", [0, 0, 1, 1])
        expected = attrs.get("expected")
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError("camera must name the label camera")
        if (
            not isinstance(roi, list)
            or len(roi) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in roi)
            or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)
        ):
            raise ValueError("roi must be normalized [left, top, right, bottom]")
        if expected is not None and expected not in PILLS:
            raise ValueError(f"expected must be one of {', '.join(PILLS)}")
        return camera, tuple(roi), expected

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> tuple[Sequence[str], Sequence[str]]:
        camera, _, _ = cls._settings(config)
        return [camera], []

    @classmethod
    def new(cls, config, dependencies):
        service = super().new(config, dependencies)
        service.reconfigure(config, dependencies)
        return service

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        name, roi, expected = self._settings(config)
        self._camera = (name, dependencies[Camera.get_resource_name(name)])
        self._roi = roi
        self._expected = expected

    async def get_properties(self, **kwargs):
        return self.Properties(
            classifications_supported=True,
            detections_supported=True,
            default_camera=self._camera[0],
        )

    async def _frame(self, camera_name: str, timeout: float | None) -> ViamImage:
        name, camera = self._camera
        if camera_name and camera_name != name:
            raise ValueError(f"Use configured label camera {name!r}")
        frames, _ = await camera.get_images(timeout=timeout)
        encoded = (CameraMimeType.JPEG, CameraMimeType.PNG)
        frames = [f for f in frames if f.mime_type in encoded]
        if not frames:
            raise RuntimeError("Label camera returned no JPEG or PNG frame")
        return next((f for f in frames if getattr(f, "name", "") == "color"), frames[0])

    async def _known(self, image: ViamImage) -> list[dict]:
        results = await asyncio.to_thread(scan, image.data, self._roi)
        return [r for r in results if r["letter"]]

    async def get_classifications(self, image, count, **kwargs):
        results = await self._known(image) if count > 0 else []
        return [
            Classification(class_name=r["label"], confidence=1.0)
            for r in results[:count]
        ]

    async def get_classifications_from_camera(
        self, camera_name, count, *, timeout=None, **kwargs
    ):
        frame = await self._frame(camera_name, timeout)
        return await self.get_classifications(frame, count)

    async def get_detections(self, image, **kwargs):
        return [
            Detection(
                x_min=r["box"][0],
                y_min=r["box"][1],
                x_max=r["box"][2],
                y_max=r["box"][3],
                class_name=overlay(r),
                confidence=1.0,
            )
            for r in await self._known(image)
        ]

    async def get_detections_from_camera(self, camera_name, *, timeout=None, **kwargs):
        frame = await self._frame(camera_name, timeout)
        return await self.get_detections(frame)

    async def capture_all_from_camera(
        self,
        camera_name,
        return_image=False,
        return_classifications=False,
        return_detections=False,
        return_object_point_clouds=False,
        return_detections_3d=False,
        *,
        timeout=None,
        **kwargs,
    ):
        if return_object_point_clouds or return_detections_3d:
            raise MethodNotImplementedError("This service only reads bottle labels")
        if not (return_image or return_classifications or return_detections):
            return CaptureAllResult()
        frame = await self._frame(camera_name, timeout)
        return CaptureAllResult(
            image=frame if return_image else None,
            classifications=(
                await self.get_classifications(frame, len(PILLS))
                if return_classifications
                else None
            ),
            detections=await self.get_detections(frame) if return_detections else None,
        )

    async def do_command(self, command, *, timeout=None, **kwargs):
        if command.get("command") != "scan":
            raise ValueError('Supported command: {"command": "scan"}')
        name, _ = self._camera
        frame = await self._frame(name, timeout)
        results = await asyncio.to_thread(scan, frame.data, self._roi)
        codes = [
            {k: r[k] for k in ("code", "letter", "label", "name")}
            | {"box": list(r["box"])}
            for r in results
        ]
        reply = {"codes": codes, "camera": name}
        if self._expected:
            reply["expected"] = self._expected
            reply["matched"] = any(r["letter"] == self._expected for r in results)
        return reply

