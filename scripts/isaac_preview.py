"""Open the local hopper preview and exercise one dispensing stroke."""

import argparse
import asyncio
from math import atan2, degrees
from pathlib import Path

from isaacsim import SimulationApp

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "model",
    nargs="?",
    type=Path,
    default=project / "assets/hopper/build/isaac/model.usdc",
)
parser.add_argument(
    "--inspection-image", type=Path, help="Save a close-up of the landed token"
)
args = parser.parse_args()

app = SimulationApp(
    {"headless": False, "width": 960, "height": 600, "multi_gpu": False}
)
try:
    import omni.timeline
    import omni.usd
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    model = args.model.resolve()
    usd = omni.usd.get_context()
    if not usd.open_stage(str(model)):
        raise RuntimeError(f"Could not open {model}")
    stage = usd.get_stage()
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(3600)
    stage.SetEditTarget(stage.GetSessionLayer())
    gate = next(
        (
            p
            for p in stage.Traverse()
            if p.GetName() in {"metering_gate", "roller_index"}
        ),
        None,
    )
    if gate is None:
        raise RuntimeError("Hopper stage has no metering joint")
    rotary = gate.IsA(UsdPhysics.RevoluteJoint)
    drive = UsdPhysics.DriveAPI.Get(gate, "angular" if rotary else "linear")
    if not drive:
        raise RuntimeError("Hopper metering joint has no position drive")
    preview = "/PlugBotPreview"
    UsdGeom.Xform.Define(stage, preview)
    if not any(prim.IsA(UsdPhysics.Scene) for prim in stage.Traverse()):
        scene = UsdPhysics.Scene.Define(stage, preview + "/Physics")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
    light = UsdLux.DomeLight.Define(stage, preview + "/Light")
    light.CreateIntensityAttr(700)
    token = UsdGeom.Cylinder.Define(stage, preview + "/DemoToken")
    token.CreateRadiusAttr(0.0125)
    token.CreateHeightAttr(0.008)
    token.CreateDisplayColorAttr([Gf.Vec3f(0.3, 0.85, 0.19)])
    token.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.20))
    UsdPhysics.CollisionAPI.Apply(token.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(token.GetPrim())
    UsdPhysics.MassAPI.Apply(token.GetPrim()).CreateMassAttr(0.002)

    material = UsdShade.Material.Define(stage, preview + "/QRMaterial")
    shader = UsdShade.Shader.Define(stage, preview + "/QRMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    texture = UsdShade.Shader.Define(stage, preview + "/QRMaterial/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(str(project / "assets/pills/demo-pill-a.png"))
    )
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.ConnectableAPI(), "rgb"
    )
    reader = UsdShade.Shader.Define(stage, preview + "/QRMaterial/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    # The token can flip during dispensing, so both faces carry the same ID.
    half = 0.008
    face = [(-half, -half), (half, -half), (half, half), (-half, half)]
    for side, z in (("Top", 0.0043), ("Bottom", -0.0043)):
        points = face if z > 0 else face[::-1]
        label = UsdGeom.Mesh.Define(stage, f"{preview}/DemoToken/Label{side}")
        label.CreatePointsAttr([(x, y, z) for x, y in points])
        label.CreateFaceVertexCountsAttr([4])
        label.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        label.CreateSubdivisionSchemeAttr("none")
        uv = UsdGeom.PrimvarsAPI(label).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        )
        uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        UsdShade.MaterialBindingAPI.Apply(label.GetPrim()).Bind(material)

    set_camera_view(eye=[0.36, -0.45, 0.31], target=[0.015, 0, 0.11])
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_looping(False)
    timeline.play()
    print("P.L.U.G Bot hopper loaded and Isaac Sim timeline started", flush=True)
    moved_gate = False
    reported = False
    while app.is_running():
        app.update()
        elapsed = timeline.get_current_time()
        if elapsed > 1.0 and not moved_gate:
            drive.GetTargetPositionAttr().Set(180.0 if rotary else 0.060)
            moved_gate = True
            print("Commanded hopper gate to the release position", flush=True)
        if elapsed > (7.5 if rotary else 3.0) and not reported:
            position = (
                UsdGeom.Xformable(token)
                .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                .ExtractTranslation()
            )
            above_floor = 0.015 < position[2] < 0.04
            if rotary:
                landed = (
                    above_floor
                    and abs(position[0]) < 0.0435
                    and abs(position[1]) < 0.0235
                )
            else:
                landed = (
                    above_floor
                    and 0.0275 < position[0] < 0.1065
                    and abs(position[1]) < 0.0145
                )
            print(
                f"Single-token hopper smoke test: {'PASS' if landed else 'FAIL'}, final pose {position}",
                flush=True,
            )
            if rotary:
                rotor_path = UsdPhysics.Joint(gate).GetBody1Rel().GetTargets()[0]
                rotor = UsdGeom.Xformable(stage.GetPrimAtPath(rotor_path))
                transform = rotor.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                axis = transform.TransformDir(Gf.Vec3d(0, 0, 1))
                print(
                    f"Final roller angle: {degrees(atan2(axis[0], axis[2])):.1f} degrees",
                    flush=True,
                )
            timeline.pause()
            reported = True
            if landed and args.inspection_image:
                image = args.inspection_image.resolve()
                set_camera_view(
                    eye=[position[0], position[1] - 0.001, position[2] + 0.050],
                    target=list(position),
                )
                for _ in range(12):
                    app.update()
                capture = capture_viewport_to_file(get_active_viewport(), str(image))
                pending = asyncio.ensure_future(capture.wait_for_result())
                for _ in range(120):
                    if pending.done():
                        pending.result()
                        print(f"Inspection image saved to {image}", flush=True)
                        break
                    app.update()
                else:
                    pending.cancel()
                    print("Inspection image capture timed out", flush=True)
                set_camera_view(eye=[0.36, -0.45, 0.31], target=[0.015, 0, 0.11])
finally:
    app.close()
