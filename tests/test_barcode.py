"""Tests for the EAN-13 bottle labels and the pill-barcode Vision service."""

import asyncio
import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models.barcode import (  # noqa: E402
    PILLS,
    check_digit,
    decode,
    ean13_modules,
    render_label,
)


def _warp(image: np.ndarray, degrees: float = 15) -> np.ndarray:
    """Turn a label away from the camera about its vertical axis."""
    height, width = image.shape[:2]
    gray = (90, 90, 90)
    canvas = cv2.copyMakeBorder(
        image, 120, 120, 160, 160, cv2.BORDER_CONSTANT, value=gray
    )
    h, w = canvas.shape[:2]
    shrink = width * (1 - math.cos(math.radians(degrees)))
    tilt = height * math.sin(math.radians(degrees)) * 0.25
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0, 0], [w - shrink, tilt], [w - shrink, h - tilt], [0, h]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(canvas, matrix, (w, h), borderValue=gray)


class BarcodeTest(unittest.TestCase):
    def test_codes_are_valid_ean13(self):
        for pill in PILLS.values():
            code = pill["ean13"]
            self.assertEqual(int(code[-1]), check_digit(code))
            self.assertEqual(len(ean13_modules(code)), 95)
        code = PILLS["A"]["ean13"]
        with self.assertRaises(ValueError):
            ean13_modules(code[:-1] + str((int(code[-1]) + 1) % 10))

    def test_known_pattern(self):
        bits = "".join(map(str, ean13_modules("4006381333931")))
        self.assertEqual(bits[:17], "101" + "0001101" + "0100111")
        self.assertEqual(bits[45:50], "01010")
        self.assertEqual(bits[-10:], "1100110" + "101")

    def test_render_and_decode_each_label(self):
        for letter, pill in PILLS.items():
            results = decode(render_label(letter))
            self.assertEqual([r["letter"] for r in results], [letter])
            self.assertEqual(results[0]["code"], pill["ean13"])
            self.assertEqual(results[0]["label"], pill["label"])

    def test_decode_wrist_camera_view(self):
        for letter in PILLS:
            view = _warp(render_label(letter))
            view = cv2.GaussianBlur(view, (0, 0), 1.2)
            view = cv2.resize(
                view, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA
            )
            self.assertEqual([r["letter"] for r in decode(view)], [letter])

    def test_two_labels_side_by_side(self):
        gap = np.full((720, 200, 3), 255, dtype=np.uint8)
        pair = np.hstack([render_label("B"), gap, render_label("D")])
        results = decode(pair)
        self.assertEqual([r["letter"] for r in results], ["B", "D"])
        left, right = (r["box"] for r in results)
        self.assertLess(left[2], 1200)
        self.assertGreater(right[0], 1400)
        for x_min, y_min, x_max, y_max in (left, right):
            self.assertGreater(x_max - x_min, 900)
            self.assertTrue(300 <= y_min < y_max <= 720)

    def test_roi_offsets_box(self):
        pair = np.hstack([render_label("A"), render_label("C")])
        results = decode(pair, (0.5, 0, 1, 1))
        self.assertEqual([r["letter"] for r in results], ["C"])
        self.assertGreater(results[0]["box"][0], 1200)

    def test_upper_camera_wakeup(self):
        frame = cv2.imread(str(Path(__file__).resolve().parents[1] / "docs/upper-wakeup.jpg"))
        self.assertEqual([r["letter"] for r in decode(frame)], ["D", "C"])
        self.assertEqual([r["letter"] for r in decode(frame, (.5, 0, 1, 1))], ["C"])

    def test_garbage_returns_nothing(self):
        rng = np.random.default_rng(3)
        noise = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        self.assertEqual(decode(noise), [])
        self.assertEqual(decode(np.full((480, 640), 255, dtype=np.uint8)), [])


class FakeCamera:
    def __init__(self, image: np.ndarray):
        from viam.media.video import CameraMimeType, NamedImage

        _, jpeg = cv2.imencode(".jpg", image)
        _, depth = cv2.imencode(".png", np.zeros((8, 8), dtype=np.uint16))
        self.frames = [
            NamedImage("depth", depth.tobytes(), CameraMimeType.PNG),
            NamedImage("color", jpeg.tobytes(), CameraMimeType.JPEG),
        ]

    async def get_images(self, **kwargs):
        return self.frames, None


class ServiceTest(unittest.TestCase):
    def setUp(self):
        from viam.components.camera import Camera
        from viam.proto.app.robot import ComponentConfig
        from viam.utils import dict_to_struct

        from models.pill_barcode import PillBarcode

        config = ComponentConfig(
            name="pill-barcode",
            attributes=dict_to_struct({"camera": "wrist-camera", "expected": "B"}),
        )
        self.assertEqual(PillBarcode.validate_config(config), (["wrist-camera"], []))
        self.camera = FakeCamera(render_label("B"))
        self.service = PillBarcode.new(
            config, {Camera.get_resource_name("wrist-camera"): self.camera}
        )

    def test_cloud_shelf_frames(self):
        from viam.components.camera import Camera
        from viam.proto.app.robot import ComponentConfig
        from viam.utils import dict_to_struct
        from models.pill_barcode import PillBarcode

        config = ComponentConfig(name="bottle-letter-detector", attributes=dict_to_struct(
            {"camera": "lower", "other_camera": "upper"}))
        frames = {}
        for name in ("lower", "upper"):
            path = Path(__file__).resolve().parents[1] / "docs" / f"{name}-labels.jpg"
            frames[Camera.get_resource_name(name)] = FakeCamera(cv2.imread(str(path)))
        detector = PillBarcode.new(config, frames)
        for camera, expected in (("lower", ["B", "A"]), ("upper", ["D", "C"])):
            reply = asyncio.run(detector.do_command({"command": "test_barcode", "camera": camera}))
            self.assertEqual(reply["letter"], expected)
            self.assertEqual(reply["value"], [PILLS[k]["label"] for k in expected])
            self.assertEqual([r["code"] for r in reply["codes"]], [PILLS[k]["ean13"] for k in expected])

    def test_wrong_barcode_never_returns_expected_label(self):
        self.camera.frames = FakeCamera(render_label("C")).frames
        output = asyncio.run(self.service.do_command({"command": "scan"}))
        self.assertFalse(output["matched"])
        self.assertEqual(output["letter"], "C")
        self.assertEqual(output["value"], "demo-pill-c")
        self.assertEqual(asyncio.run(self.service.get_detections_from_camera("")), [])

    def test_get_detections_from_image(self):
        from viam.media.video import CameraMimeType, ViamImage

        _, jpeg = cv2.imencode(".jpg", render_label("B"))
        image = ViamImage(jpeg.tobytes(), CameraMimeType.JPEG)
        detections = asyncio.run(self.service.get_detections(image))
        self.assertEqual(len(detections), 1)
        found = detections[0]
        code = PILLS["B"]["ean13"]
        overlay = f"B demo-pill-b Demo Metformin 500 mg {code}"
        self.assertEqual(found.class_name, overlay)
        self.assertEqual(found.confidence, 1.0)
        self.assertLess(found.x_min, found.x_max)
        classes = asyncio.run(self.service.get_classifications(image, 1))
        self.assertEqual([c.class_name for c in classes], ["demo-pill-b"])

    def test_camera_paths_use_color_frame(self):
        result = asyncio.run(
            self.service.capture_all_from_camera(
                "wrist-camera", return_image=True, return_detections=True
            )
        )
        self.assertEqual(result.image.name, "color")
        self.assertEqual(len(result.detections), 1)
        scan = asyncio.run(self.service.do_command({"command": "scan"}))
        self.assertEqual(scan["camera"], "wrist-camera")
        self.assertEqual([c["letter"] for c in scan["codes"]], ["B"])
        self.assertTrue(scan["matched"])
        self.assertEqual(scan["value"], "demo-pill-b")
        self.assertEqual(scan["codes"][0]["code"], "2000000000022")
        self.assertEqual(scan["codes"][0]["dose"], "500 mg")
        properties = asyncio.run(self.service.get_properties())
        self.assertTrue(properties.detections_supported)


if __name__ == "__main__":
    unittest.main()
