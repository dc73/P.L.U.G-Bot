"""Headless check of the v3 workcell in local Isaac Sim.

Loads ``plug-v3-local.usda``, adds the Franka at ``layout.ARM_BASE`` with the
wrist hopper fixed to ``panda_hand``, drives any installed doors open, settles physics,
and renders the overview, shelf, and wrist-scan viewpoints. Reports door
angles, vial drift, and the barcodes decoded from each scan view.

    OMNI_KIT_ACCEPT_EULA=YES $ISAAC_PY scripts/preview_plug_v3.py --out dist/v3
"""

import argparse
import json
import sys
from math import atan2, degrees
from pathlib import Path

from isaacsim import SimulationApp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=ROOT / "dist/v3")
parser.add_argument("--seconds", type=float, default=4.0)
args = parser.parse_args()
app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics  # noqa: E402

from models import layout as L  # noqa: E402
from models.barcode import decode  # noqa: E402

FRANKA = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/"
          "Isaac/IsaacLab/Robots/FrankaEmika/franka_panda.usda")
BUILD = ROOT / "assets/pill-station/build/v3"
HOME = (0, -40, 0, -135, 0, 95, 135)  # open-front cloud workcell


def look_at(stage, path, eye, target, focal=18.0, aperture=20.955):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(aperture)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    UsdGeom.Xformable(cam).AddTransformOp().Set(m)
    return path


def main():
    args.out.mkdir(parents=True, exist_ok=True)
    context = omni.usd.get_context()
    if not context.open_stage(str(BUILD / "plug-v3-local.usda")):
        raise RuntimeError("could not open the v3 stage")
    stage = context.get_stage()
    physx = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/Physics"))
    physx.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(8192)
    physx.CreateGpuTotalAggregatePairsCapacityAttr().Set(8192)

    franka = UsdGeom.Xform.Define(stage, "/World/arm_1")
    franka.GetPrim().GetReferences().AddReference(FRANKA)
    franka.AddTranslateOp().Set(Gf.Vec3d(*L.ARM_BASE))
    for prim in Usd.PrimRange(franka.GetPrim()):
        if prim.GetName().startswith("panda_joint") and prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTargetPositionAttr().Set(HOME[int(prim.GetName()[-1]) - 1])
            drive.CreateStiffnessAttr().Set(1000)
            drive.CreateDampingAttr().Set(80)
    hand = next(p for p in Usd.PrimRange(franka.GetPrim()) if p.GetName() == "panda_hand")

    hopper = UsdGeom.Xform.Define(stage, f"{hand.GetPath()}/wrist_hopper")
    hopper.GetPrim().GetReferences().AddReference(str(BUILD / "wrist-hopper.usdc"))
    for prim in Usd.PrimRange(hopper.GetPrim()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    bracket = hopper.GetPath().AppendPath("Links/gripper_bracket")
    mount = UsdPhysics.FixedJoint.Define(stage, f"{hand.GetPath()}/hopper_mount")
    mount.CreateBody0Rel().SetTargets([hand.GetPath()])
    mount.CreateBody1Rel().SetTargets([bracket])

    hinges = [stage.GetPrimAtPath(f"/World/Cabinet/Joints/{s}_hinge") for s in ("left", "right")]
    hinges = [hinge for hinge in hinges if hinge.IsValid()]
    for hinge in hinges:
        drive = UsdPhysics.DriveAPI(hinge, "angular")
        drive.GetTargetPositionAttr().Set(L.DOOR_OPEN_DEG)
        drive.GetStiffnessAttr().Set(0.2)
        drive.GetDampingAttr().Set(0.02)

    vials = {k: stage.GetPrimAtPath(f"/World/Vial_{k}") for k in "ABCD"}
    start = {k: L.bottle_position(k) for k in "ABCD"}
    cams = {
        "overview": look_at(stage, "/World/Preview/overview", (-0.75, -0.95, 1.75), (0.35, 0.05, 0.95)),
        "shelf": look_at(stage, "/World/Preview/shelf", (L.CABINET_FRONT_X - 0.27, L.CABINET_Y, L.TABLE_TOP + 1.00),
                         (L.BOTTLE_X, L.CABINET_Y, L.TABLE_TOP + 0.22), focal=11.0),
    }
    for k in "ABCD":
        x, y, z = L.bottle_position(k)
        # Wrist camera at the SCAN pose: 0.20 m back from the grasp, slightly below the label line.
        cams[f"scan_{k}"] = look_at(stage, f"/World/Preview/scan_{k}", (x - 0.17, y, z + 0.035),
                                    (x, y, z + 0.024), focal=24.0)
    cams["fisheye"] = "/World/Sensors/shelf_fisheye"
    products = {n: rep.create.render_product(p, (1280, 720)) for n, p in cams.items()}
    annotators = {}
    for n, rp in products.items():
        a = rep.AnnotatorRegistry.get_annotator("rgb")
        a.attach([rp])
        annotators[n] = a
    depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    depth.attach([products["shelf"]])

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    steps = int(args.seconds * 60)
    for _ in range(steps):
        app.update()
    for _ in range(4):
        rep.orchestrator.step(rt_subframes=8)

    report = {"doors_deg": {}, "vial_drift_mm": {}, "scan_decodes": {}}
    for hinge in hinges:
        door = stage.GetPrimAtPath(UsdPhysics.Joint(hinge).GetBody1Rel().GetTargets()[0])
        d = UsdGeom.Xformable(door).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(
            Gf.Vec3d(1, 0, 0))
        report["doors_deg"][hinge.GetName()] = round(abs(degrees(atan2(d[1], d[0]))), 1)
    for k, prim in vials.items():
        p = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        report["vial_drift_mm"][k] = round(1000 * float(np.linalg.norm(np.array(p) - np.array(start[k]))), 1)
    for n, a in annotators.items():
        rgba = a.get_data()
        if rgba is None or not np.size(rgba):
            continue
        bgr = cv2.cvtColor(np.asarray(rgba)[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(args.out / f"{n}.png"), bgr)
        if n.startswith("scan_"):
            report["scan_decodes"][n] = [r["label"] for r in decode(bgr)]
    d = depth.get_data()
    if d is not None and np.size(d):
        d = np.nan_to_num(np.asarray(d), posinf=0)
        valid = d[d > 0]
        report["shelf_depth_m"] = {"min": round(float(valid.min()), 3), "median": round(float(np.median(valid)), 3)}
    (args.out / "preview-report.json").write_text(json.dumps(report, indent=1))
    print("V3 PREVIEW", json.dumps(report), flush=True)
    timeline.stop()


try:
    main()
finally:
    app.close()
