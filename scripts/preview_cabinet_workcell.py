"""View the Franka workcell and exercise the cabinet hinge in local Isaac Sim."""

import argparse
import asyncio
from math import atan2, degrees
from pathlib import Path

from isaacsim import SimulationApp

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--image", type=Path, help="Save a view of the open cabinet and worktable"
)
args = parser.parse_args()
app = SimulationApp(
    {"headless": False, "width": 1100, "height": 700, "multi_gpu": False}
)
try:
    import omni.timeline
    import omni.usd
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    context = omni.usd.get_context()
    model = root / "assets/pill-station/build/cabinet-workcell.usda"
    if not context.open_stage(str(model)):
        raise RuntimeError(f"Could not load {model}")
    stage = context.get_stage()
    stage.SetEndTimeCode(3600)
    stage.SetEditTarget(stage.GetSessionLayer())
    scene = stage.GetPrimAtPath("/World/Physics")
    physx = PhysxSchema.PhysxSceneAPI.Apply(scene)
    physx.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(4096)
    physx.CreateGpuTotalAggregatePairsCapacityAttr().Set(4096)
    franka = UsdGeom.Xform.Define(stage, "/World/Franka")
    asset = (
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/"
        "Isaac/IsaacLab/Robots/FrankaEmika/franka_panda.usda"
    )
    franka.GetPrim().GetReferences().AddReference(asset)
    franka.AddTranslateOp().Set(Gf.Vec3d(-0.18, -0.19, 0.75))
    if not list(franka.GetPrim().GetChildren()):
        raise RuntimeError("Could not resolve the Franka USD")
    for prim in Usd.PrimRange(franka.GetPrim()):
        if prim.GetName().startswith("panda_joint") and prim.IsA(
            UsdPhysics.RevoluteJoint
        ):
            targets = [0, -20, 0, -125, 0, 105, 35]
            joint_drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            joint_drive.CreateTargetPositionAttr().Set(
                targets[int(prim.GetName()[-1]) - 1]
            )
            joint_drive.CreateStiffnessAttr().Set(1000)
            joint_drive.CreateDampingAttr().Set(80)

    hinge = next(p for p in stage.Traverse() if p.GetName() == "cabinet_hinge")
    door = UsdGeom.Xformable(
        stage.GetPrimAtPath(UsdPhysics.Joint(hinge).GetBody1Rel().GetTargets()[0])
    )
    drive = UsdPhysics.DriveAPI.Apply(hinge, "angular")
    drive.CreateTargetPositionAttr().Set(88)
    drive.CreateStiffnessAttr().Set(3)
    drive.CreateDampingAttr().Set(0.3)
    drive.CreateMaxForceAttr().Set(5)
    set_camera_view(eye=[-0.06, -0.34, 1.56], target=[0.49, 0.13, 0.87])
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    checked = False
    while app.is_running():
        app.update()
        if not checked and timeline.get_current_time() > 3.2:
            direction = door.ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            ).TransformDir(Gf.Vec3d(1, 0, 0))
            angle = -degrees(atan2(direction[1], direction[0]))
            print(
                f"Cabinet hinge preview: {angle:.1f}°; Franka and four bottles composed.",
                flush=True,
            )
            timeline.pause()
            checked = True
            if args.image:
                capture = capture_viewport_to_file(
                    get_active_viewport(), str(args.image.resolve())
                )
                task = asyncio.ensure_future(capture.wait_for_result())
                for _ in range(120):
                    app.update()
                    if task.done():
                        task.result()
                        print(f"Captured {args.image}", flush=True)
                        break
                else:
                    raise RuntimeError("preview capture timed out")
finally:
    app.close()
