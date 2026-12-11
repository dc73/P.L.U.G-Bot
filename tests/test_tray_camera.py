"""Check overhead photographs independently of simulator tablet positions."""
from pathlib import Path
import sys
import unittest

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_tray import observe


class TrayCameraTests(unittest.TestCase):
    def test_seven_wells(self):
        frame = cv2.imread(str(ROOT / "docs/week.jpg"))
        self.assertEqual(observe(frame), {
            "MON": ["A"], "TUE": ["B"], "WED": ["C"], "THU": ["D"],
            "FRI": ["A"], "SAT": ["B"], "SUN": ["C"],
        })

    def test_empty_wells(self):
        frame = cv2.imread(str(ROOT / "docs/plug-tray-AB.jpg"))
        self.assertEqual(list(observe(frame).values()), [["A"], ["B"], [], [], [], [], []])

    def test_no_tray(self):
        frame = cv2.imread(str(ROOT / "docs/grip.jpg"))
        with self.assertRaisesRegex(ValueError, "tray tags"):
            observe(frame)
