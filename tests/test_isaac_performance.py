"""Keep camera optimizations independent of grasp physics and EAN-13 decoding."""
import json
from pathlib import Path
import sys
import unittest

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_v3_config import LEAN_SIZES, tune_rendering
from measure_isaac import rates
from models.barcode import decode


class RenderTests(unittest.TestCase):
    def test_lean_profile_preserves_physics_and_labels(self):
        config = json.loads((ROOT / "machine-configs/plug-v3.json").read_text())
        tune_rendering(config, 60, True)
        attrs = {c["name"]: c["attributes"] for c in config["components"]}
        self.assertEqual(attrs["world"]["physics_dt"], 1/120)
        self.assertEqual(attrs["world"]["rendering_dt"], 1/60)
        self.assertAlmostEqual(attrs["world"]["rendering_dt"] / attrs["world"]["physics_dt"], 2)
        for bay, expected in (("lower", "BA"), ("upper", "DC")):
            camera = attrs[f"labels-{bay}"]
            frame = cv2.imread(str(ROOT / "docs" / f"{bay}-labels.jpg"))
            top = (len(frame) - camera["height"]) // 2
            self.assertEqual(camera["width"], frame.shape[1])
            crop = frame[top:top + camera["height"]]
            self.assertEqual("".join(r["letter"] for r in decode(crop)), expected)
        for camera, size in LEAN_SIZES.items():
            self.assertEqual((attrs[camera]["width"], attrs[camera]["height"]), size)
        for hz in (0, -1, 59, 240):
            with self.assertRaises(ValueError):
                tune_rendering(config, hz, False)

    def test_rates_use_wall_time_and_counter_deltas(self):
        def sample(frames, wall, sim, step):
            return {"cameras": {"on": {"paused": False}, "off": {"paused": True}},
                    "perf_totals": {"playing_loops": frames, "playing_loop_s": wall,
                                    "sim_s": sim, "playing_step_s": step}}
        before = sample(200, 50, 40, 4)
        after = sample(220, 52, 41, 4.4)
        measured = rates(before, after)
        self.assertEqual(measured["render_fps"], 10)
        self.assertEqual(measured["real_time_factor"], .5)
        self.assertEqual(measured["other_ms_per_frame"], 80)
        self.assertEqual(measured["active_cameras_at_end"], ["on"])
        with self.assertRaises(ValueError):
            rates(after, before)
