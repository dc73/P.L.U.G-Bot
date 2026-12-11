"""Viam Vision classifier for QR-labeled or colored simulation tablets."""

import asyncio
from collections.abc import Mapping, Sequence

import cv2
import numpy as np
from viam.components.camera import Camera
from viam.errors import MethodNotImplementedError
from viam.media.video import CameraMimeType, ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.proto.service.vision import Classification
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource, stub_model
from viam.services.vision import CaptureAllResult, Vision
from viam.utils import struct_to_dict

PILL_TYPES = {f"PLUG:{letter}": f"demo-pill-{letter.lower()}" for letter in "ABCD"}
HUES = {
    "A": ((0, 12), (170, 179)),
    "B": ((95, 123),),
    "C": ((128, 159),),
    "D": ((35, 85),),
}


def _crop(image: bytes, roi: tuple[float, ...], mode: int):
    if not image:
        return None
    frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), mode)
    if frame is None:
        return None

    height, width = frame.shape[:2]
    left, top, right, bottom = roi
    crop = frame[
        int(top * height) : int(bottom * height), int(left * width) : int(right * width)
    ]
    return crop if crop.size else None


def decode_pill_type(image: bytes, roi: tuple[float, ...] = (0, 0, 1, 1)) -> str | None:
    """Read one recognized QR code from the inspection region."""
    crop = _crop(image, roi, cv2.IMREAD_GRAYSCALE)
    if crop is None:
        return None

    decoded, payloads, corners, _ = cv2.QRCodeDetector().detectAndDecodeMulti(crop)
    if not decoded or len(payloads) != 1 or corners is None or len(corners) != 1:
        return None
    return PILL_TYPES.get(payloads[0])


def classify_pill_color(
    image: bytes, roi: tuple[float, ...] = (0, 0, 1, 1)
) -> str | None:
    """Identify a single saturated tablet in an isolated, neutral pickup region."""
    crop = _crop(image, roi, cv2.IMREAD_COLOR)
    if crop is None:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    found = []
    for letter, ranges in HUES.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv, (low, 90, 45), (high, 255, 255))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, width, height, area in stats[1:]:
            if area < max(24, mask.size * 0.001):
                continue
            if (
                x == 0
                or y == 0
                or x + width == mask.shape[1]
                or y + height == mask.shape[0]
                or area > mask.size * 0.45
                or not 0.55 <= width / height <= 1.8
            ):
                return None
            found.append(PILL_TYPES[f"PLUG:{letter}"])
    return found[0] if len(found) == 1 else None


@stub_model
class PillQRClassifier(Vision, EasyResource):
    MODEL = "hackathons:plug-bot:pill-qr-classifier"

    @staticmethod
    def _settings(config: ComponentConfig) -> tuple[str, tuple[float, ...], str]:
        attrs = struct_to_dict(config.attributes)
        camera = attrs.get("camera")
        roi = attrs.get("roi", [0, 0, 1, 1])
        method = attrs.get("method", "qr")
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError("camera must name the inspection camera")
        if (
            not isinstance(roi, list)
            or len(roi) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in roi)
            or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)
        ):
            raise ValueError("roi must be normalized [left, top, right, bottom]")
        if method not in ("qr", "color"):
            raise ValueError("method must be qr or color")
        return camera, tuple(roi), method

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
        name, roi, method = self._settings(config)
        self._inspection = (
            name,
            dependencies[Camera.get_resource_name(name)],
            roi,
            method,
        )

    async def get_properties(self, **kwargs):
        camera, _, _, _ = self._inspection
        return self.Properties(classifications_supported=True, default_camera=camera)

    @staticmethod
    async def _frame(
        camera_name: str, timeout: float | None, name: str, camera: Camera
    ) -> ViamImage:
        if camera_name and camera_name != name:
            raise ValueError(f"Use configured inspection camera {name!r}")
        frames, _ = await camera.get_images(timeout=timeout)
        for frame in frames:
            if frame.mime_type in (CameraMimeType.JPEG, CameraMimeType.PNG):
                return frame
        raise RuntimeError("Inspection camera returned no JPEG or PNG frame")

    async def _classifications(
        self, image: ViamImage, count: int, roi: tuple[float, ...], method: str
    ):
        decoder = classify_pill_color if method == "color" else decode_pill_type
        label = await asyncio.to_thread(decoder, image.data, roi) if count > 0 else None
        return [Classification(class_name=label, confidence=1.0)] if label else []

    async def get_classifications(self, image, count, **kwargs):
        _, _, roi, method = self._inspection
        return await self._classifications(image, count, roi, method)

    async def get_classifications_from_camera(
        self, camera_name, count, *, timeout=None, **kwargs
    ):
        name, camera, roi, method = self._inspection
        frame = await self._frame(camera_name, timeout, name, camera)
        return await self._classifications(frame, count, roi, method)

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
        if return_detections or return_object_point_clouds or return_detections_3d:
            raise MethodNotImplementedError("This service only classifies demo pills")
        if not (return_image or return_classifications):
            return CaptureAllResult()
        name, camera, roi, method = self._inspection
        frame = await self._frame(camera_name, timeout, name, camera)
        classifications = (
            await self._classifications(frame, 1, roi, method)
            if return_classifications
            else None
        )
        return CaptureAllResult(
            image=frame if return_image else None, classifications=classifications
        )
