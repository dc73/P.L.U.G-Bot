"""Write machine-configs/plug-v3.json from layout.py and the built prop list.

    python scripts/make_v3_config.py [--module-version 0.0.3] [--package-version 0.0.1]

Frames are in millimeters, parented to ``world`` unless noted. Camera frames use
Z out of the lens, X right, Y down (viam-isaac-sim convention).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import layout as L  # noqa: E402
from models.plug_controller import rot_to_ov  # noqa: E402

PROPS = ROOT / "assets/pill-station/build/v3/plug-v3-props.json"

# Keep horizontal EAN-13 resolution. Only crop the redundant vertical field.
LEAN_SIZES = {
    "labels-lower": (1920, 192), "labels-upper": (1920, 192),
    "wrist-cam": (640, 360), "shelf-cam": (480, 300),
    "shelf-fisheye": (320, 200), "overhead-cam": (960, 540),
    # camera-1 is the judges' view: 960x600 is sharp in the Control tab. At 1280x720 for both
    # camera-1 and overhead-cam, the cloud GPU degraded the barcode cameras until no label decoded.
    "camera-1": (960, 600),
}


def tune_rendering(config, render_hz, lean_cameras):
    """Change rendering only. A faster render target can slow wall-clock physics."""
    if render_hz <= 0 or 120 % render_hz:
        raise ValueError("render rate must be a positive divisor of 120 Hz")
    for component in config["components"]:
        name, attrs = component["name"], component["attributes"]
        if name == "world":
            attrs["rendering_dt"] = 1 / render_hz
            if lean_cameras:
                attrs["camera_idle_sec"] = 0.75
        elif lean_cameras and name in LEAN_SIZES:
            attrs["width"], attrs["height"] = LEAN_SIZES[name]


def look_at(eye, target):
    """Camera rotation: Z toward the target, Y as close to world -Z as possible."""
    z = np.subtract(target, eye).astype(float)
    z /= np.linalg.norm(z)
    down = np.array([0.0, 0.0, -1.0])
    x = np.cross(down, z) if abs(z @ down) < 0.99 else np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def frame(xyz_m, rotation=None, parent="world"):
    f = {"parent": parent, "translation": dict(zip("xyz", L.mm(xyz_m)))}
    if rotation is not None:
        ov = rot_to_ov(rotation)
        f["orientation"] = {"type": "ov_degrees", "value": {
            "x": round(ov["o_x"], 5), "y": round(ov["o_y"], 5), "z": round(ov["o_z"], 5),
            "th": round(ov["theta"], 3)}}
    return f


def camera(name, eye, target, *, depth=True, width=960, height=600, fov=70, extra=None):
    return {"name": name, "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
            "attributes": {"world": "world", "width": width, "height": height, "fov_deg": fov,
                           "depth": depth, **({"max_depth_m": 3.0} if depth else {}), **(extra or {})},
            "frame": frame(eye, look_at(eye, target))}


def build(module_version, package_version):
    props = json.loads(PROPS.read_text())
    package = "${packages.archive.plug-workcell-v3}"
    detectors = {"A": ("#EB2920", "red-bottle"), "B": ("#1F8FF2", "blue-bottle"),
                 "C": ("#A838DE", "purple-bottle"), "D": ("#4DCC36", "green-bottle")}
    shelf_eye = (L.CABINET_FRONT_X - 0.27, L.CABINET_Y, L.TABLE_TOP + 1.00)  # above the arm's home envelope
    shelf_target = (L.BOTTLE_X, L.CABINET_Y, L.TABLE_TOP + 0.22)
    well_mid = L.WELLS[3]
    # Wrist camera on the side of the hand opposite the hopper, looking along the
    # approach, image up = hand +X (world up at the shelf pose).
    wrist_rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    components = [
        {"name": "world", "api": "rdk:component:generic", "model": "viam-labs:isaac-sim:world",
         "attributes": {"headless": True, "livestream": True, "world_state_store": "world_state_store",
                        "usd_stage": f"{package}/plug-v3.usda", "props": props,
                        "physics_dt": 1 / 120, "rendering_dt": 1 / 5, "camera_idle_sec": 2,
                        "render_quality": "performance"}},
        {"name": "arm-1", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
         "attributes": {"world": "world", "asset": "franka", "end_effector_prim": "/World/arm_1/panda_hand",
                        "joint_names": [f"panda_joint{i}" for i in range(1, 8)],
                        "initial_joint_positions_deg": [0, -40, 0, -135, 0, 95, 135],
                        "move_timeout_sec": 120, "max_joint_deg_s": 55,
                        "kinematics_url": "PRESERVE_LIVE"},
         "frame": frame(L.ARM_BASE)},
        {"name": "gripper", "api": "rdk:component:gripper", "model": "viam-labs:isaac-sim:gripper",
         "attributes": {"world": "world", "arm": "arm-1", "joint_names": ["panda_finger_joint1", "panda_finger_joint2"],
                        "open_position": 0.04, "closed_position": 0, "position_unit": "m", "grab_timeout_sec": 30},
         "frame": {"parent": "arm-1", "translation": {"x": 0, "y": 0, "z": 103},
                   # Wrist hopper envelope in the gripper (TCP) frame, for collision-aware planning.
                   "geometry": {"type": "box", "x": 190, "y": 125, "z": 196, "label": "wrist-hopper",
                                "translation": {"x": 135, "y": 5, "z": -11}}}},
        {"name": "hopper-roller", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
         "attributes": {"world": "world", "usd_path": f"{package}/wrist-hopper.usdc",
                        "mount_prim": "/World/arm_1/panda_hand", "mount_position": [0, 0, 0],
                        "mount_orientation_rpy_deg": [0, 0, 0], "joint_names": ["feeder_roller"],
                        "kinematics_url": f"file://{package}/kinematics/wrist-hopper-roller.json"},
         "frame": {"parent": "arm-1", "translation": {"x": 0, "y": 0, "z": 0}}},
        *[{"name": f"cabinet-{side}", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
           "attributes": {"world": "world", "prim_path": "/World/Cabinet",
                          "joint_names": [f"{side}_hinge"], "end_effector_prim": f"/World/Cabinet/Links/door_{side}",
                          "kinematics_url": f"file://{package}/kinematics/cabinet-{side}.json"},
           # viam-isaac-sim places the shared /World/Cabinet prim at this frame: use the cabinet
           # origin (center of its base). The hinge offsets live in the kinematics files.
           "frame": frame((L.CABINET_FRONT_X + L.CABINET_DEPTH / 2, L.CABINET_Y, L.TABLE_TOP))}
          for side in ()],  # open-front cabinet: no doors
        {"name": "wrist-cam", "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
         "attributes": {"world": "world", "parent_prim": "/World/arm_1/panda_hand", "width": 1280,
                        "height": 720, "fov_deg": 55, "depth": True, "max_depth_m": 1.5},
         "frame": {"parent": "arm-1", "translation": {"x": -85, "y": 0, "z": 70},  # clear of the palm and fingers
                   "orientation": {"type": "ov_degrees", "value": {
                       "x": 0, "y": 0, "z": 1, "th": round(rot_to_ov(wrist_rot)["theta"], 3)}}}},
        # Read both labels in each bay head-on. Keep the tilted shelf camera for color segmentation.
        *[camera(f"labels-{bay}", (.32, L.CABINET_Y, z), (.56, L.CABINET_Y, z),
                 depth=False, width=1920, height=400, fov=94, extra={"near_clip_m": .10})
          for bay, z in zip(("lower", "upper"), (L.TABLE_TOP + h + .024 for h in L.SHELF_TOPS))],
        camera("shelf-cam", shelf_eye, shelf_target, fov=80),
        camera("overhead-cam", (well_mid[0], well_mid[1] + 0.03, L.TABLE_TOP + 0.65),
               (well_mid[0], well_mid[1], L.TABLE_TOP), fov=60, width=1280, height=720),
        # Static scene: each obstacle is an Isaac fixed collider AND a box in Viam's frame
        # system, so Motion plans around exactly what the simulator collides with.
        *[{"name": f"obs-{name}", "api": "rdk:component:generic", "model": "viam-labs:isaac-sim:obstacle",
           "attributes": {"world": "world", "color": list(color),
                          **({"visual_material": "wood"} if name == "table-top" else {})},
           "frame": {"parent": "world", "translation": dict(zip("xyz", L.mm(center))),
                     "geometry": {"type": "box", **dict(zip("xyz", L.mm(size)))}}}
          for name, center, size, color in L.static_obstacles()],
        camera("camera-1", (-0.75, -0.95, 1.75), (0.35, 0.05, 0.95), depth=False, fov=60),
        {"name": "shelf-fisheye", "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:camera",
         "attributes": {"world": "world", "prim_path": "/World/Sensors/shelf_fisheye",
                        "width": 1280, "height": 800}},
        {"name": "wrist-cam-labels", "api": "rdk:component:camera", "model": "transform",
         "attributes": {"source": "wrist-cam", "pipeline": [{"type": "detections", "attributes": {
             "detector_name": "pill-barcode", "confidence_threshold": 0.5}}]}},
    ]
    services = [
        {"name": "world_state_store", "api": "rdk:service:world_state_store", "model": "rdk:builtin:builtin",
         "attributes": {}},
        {"name": "pill-barcode", "api": "rdk:service:vision", "model": "hackathons:plug-bot:pill-barcode",
         "attributes": {"camera": "wrist-cam"}},
        {"name": "bottle-letter-detector", "api": "rdk:service:vision",
         "model": "hackathons:plug-bot:pill-barcode",
         "attributes": {"camera": "labels-lower", "other_camera": "labels-upper"}},
        *[{"name": f"bottle-{k.lower()}-detector", "api": "rdk:service:vision",
           "model": "hackathons:plug-bot:pill-barcode",
           "attributes": {"camera": "labels-lower" if k in "AB" else "labels-upper",
                          "expected": k, "roi": [0.5, 0, 1, 1] if k in "AC" else [0, 0, 0.5, 1]}}
          for k in detectors],
        *[{"name": f"bottle-{k.lower()}-color", "api": "rdk:service:vision", "model": "rdk:builtin:color_detector",
           "attributes": {"camera_name": "shelf-cam", "detect_color": color, "label": label,
                          "hue_tolerance_pct": 0.055, "saturation_cutoff_pct": 0.35,
                          "value_cutoff_pct": 0.16, "segment_size_px": 120}}
          for k, (color, label) in detectors.items()],
        {"name": "bottle-segmenter", "api": "rdk:service:vision", "model": "viam:vision:detections-to-segments",
         "attributes": {"detector_name": "bottle-b-color", "camera_name": "shelf-cam",
                        "confidence_threshold_pct": 0.5, "mean_k": 5, "sigma": 1.25}},
        {"name": "simjam-test", "api": "rdk:service:generic", "model": "hackathons:plug-bot:simjam-test",
         "attributes": {"workflow": "plug-v3", "world": "world", "arm": "arm-1", "gripper": "gripper",
                        "roller": "hopper-roller", "barcode": "pill-barcode",
                        "label_reader": "bottle-letter-detector",
                        "wrist_camera": "wrist-cam", "shelf_camera": "shelf-cam", "schedule": "ABCDABC",
                        "pour_tcp_m": [0.30, -0.10, 1.12],
                        "bottle_detectors": {k: f"bottle-{k.lower()}-color" for k in "ABCD"},
                        "cabinet_layout": {},
                        # Powered hinges until the robot door-pull arcs are recorded (cabinet_layout).
                        "controller": {"doors": "none", "move_timeout_s": 150}}},
    ]
    model_info = ROOT / "assets/pill-station/build/v3/models/pill-classifier.json"
    if model_info.exists():
        info = json.loads(model_info.read_text())
        services.append({"name": "pill-tflite", "api": "rdk:service:mlmodel", "model": "viam:mlmodel-tflite:tflite_cpu",
                         "attributes": {"model_path": f"{package}/models/pill-classifier.tflite",
                                        "label_path": f"{package}/models/labels.txt", "num_threads": 1}})
        classifier = {"mlmodel_name": "pill-tflite", "camera_name": "wrist-cam", "default_minimum_confidence": 0.8}
        classifier.update(info.get("viam_vision_attributes", {}))
        services.append({"name": "pill-tflite-classifier", "api": "rdk:service:vision", "model": "mlmodel",
                         "attributes": classifier})
        modules_extra = [{"type": "registry", "name": "viam_tflite_cpu", "module_id": "viam:tflite_cpu",
                          "version": "latest"}]
    else:
        modules_extra = []
    return {
        "components": components,
        "services": services,
        "modules": [
            {"type": "registry", "name": "viam-labs_isaac-sim", "module_id": "viam-labs:isaac-sim", "version": "latest"},
            {"type": "registry", "name": "hackathons_plug-bot", "module_id": "hackathons:plug-bot",
             "version": module_version},
            {"type": "registry", "name": "viam_detections-to-segments", "module_id": "viam:detections-to-segments",
             "version": "latest"},
            *modules_extra,
        ],
        "packages": [{"name": "plug-workcell-v3", "type": "archive", "version": package_version,
                      "package": "6d6c7293-bc67-43e4-9c8b-31c76aac27d3/plug-workcell-v3"}],
    }


def write_kinematics():
    """One-joint SVA models (mm, degrees) so Viam can place and plan around each door and the roller."""
    out = ROOT / "assets/pill-station/build/v3/kinematics"
    out.mkdir(parents=True, exist_ok=True)
    span, h, t = 1000 * L.DOOR_WIDTH, 1000 * L.CABINET_HEIGHT, 1000 * L.PANEL
    for side, sign in (("left", -1), ("right", 1)):
        model = {
            "name": f"cabinet-{side}", "kinematic_param_type": "SVA",
            "links": [
                {"id": "base_link", "parent": "world", "translation": {
                    "x": -1000 * (L.CABINET_DEPTH / 2 + L.PANEL / 2), "y": sign * 1000 * L.CABINET_WIDTH / 2, "z": 0}},
                {"id": "door", "parent": "hinge", "translation": {"x": 0, "y": 0, "z": 0},
                 "geometry": {"x": t + 60, "y": span, "z": h - 10,
                              "translation": {"x": -30, "y": -sign * span / 2, "z": h / 2}}},
            ],
            "joints": [{"id": "hinge", "type": "revolute", "parent": "base_link",
                        "axis": {"x": 0, "y": 0, "z": -sign}, "min": 0, "max": L.DOOR_OPEN_DEG + 5}],
        }
        (out / f"cabinet-{side}.json").write_text(json.dumps(model, indent=1) + "\n")
    roller = dict(zip("xyz", L.mm(L.HOPPER_ROLLER)))
    model = {
        "name": "wrist-hopper-roller", "kinematic_param_type": "SVA",
        "links": [
            {"id": "base_link", "parent": "world", "translation": roller},
            {"id": "roller", "parent": "feeder_roller", "translation": {"x": 0, "y": 0, "z": 0},
             "geometry": {"r": 20}},
        ],
        "joints": [{"id": "feeder_roller", "type": "revolute", "parent": "base_link",
                    "axis": {"x": 0, "y": 1, "z": 0}, "min": -720, "max": 720}],
    }
    (out / "wrist-hopper-roller.json").write_text(json.dumps(model, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-version", default="0.0.19")
    parser.add_argument("--package-version", default="0.0.10")
    parser.add_argument("--render-hz", type=int, default=15,
                        help="render target per simulated second, e.g. 60 for two physics steps per frame")
    parser.add_argument("--lean-cameras", action=argparse.BooleanOptionalAction, default=True,
                        help="reduce camera pixels and pause unused sensors sooner")
    parser.add_argument("--live", type=Path, help="live config JSON to copy kinematics_url from")
    parser.add_argument("--out", type=Path, default=ROOT / "machine-configs/plug-v3.json")
    args = parser.parse_args()
    write_kinematics()
    config = build(args.module_version, args.package_version)
    tune_rendering(config, args.render_hz, args.lean_cameras)
    kinematics = None
    if args.live:
        live = json.loads(args.live.read_text())
        kinematics = next(c["attributes"].get("kinematics_url") for c in live["components"] if c["name"] == "arm-1")
        if live.get("fragments"):
            config["fragments"] = live["fragments"]  # keep-sim-running and other team fragments
    for c in config["components"]:
        if c["name"] == "arm-1":
            if kinematics:
                c["attributes"]["kinematics_url"] = kinematics
            else:
                c["attributes"].pop("kinematics_url")
    args.out.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {args.out}: {len(config['components'])} components, {len(config['services'])} services")


if __name__ == "__main__":
    main()
