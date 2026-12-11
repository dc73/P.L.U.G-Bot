"""Export the Plug kitchen backdrop as a standalone OpenUSD stage."""

import json
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

root = Path(__file__).resolve().parents[1]
assets = root / "assets" / "kitchen"
output = assets / "kitchen.usda"
output.parent.mkdir(parents=True, exist_ok=True)
stage = Usd.Stage.CreateInMemory()
UsdGeom.SetStageMetersPerUnit(stage, 1)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
world = UsdGeom.Xform.Define(stage, "/World")
stage.SetDefaultPrim(world.GetPrim())
physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
physics.CreateGravityMagnitudeAttr(9.81)
light = UsdLux.DomeLight.Define(stage, "/World/Light")
light.CreateIntensityAttr(850)

props = json.loads((assets / "props.json").read_text())
props.append({
    "name": "floor",
    "position": [0.35, 0.5, -0.035],
    "scale": [3.7, 3.6, 0.07],
    "color": [0.49, 0.46, 0.42],
})
for prop in props:
    path = "/World/" + prop["name"].replace("-", "_")
    part = UsdGeom.Cube.Define(stage, path)
    part.CreateSizeAttr(1)
    part.CreateDisplayColorAttr([Gf.Vec3f(*prop["color"])])
    part.AddTranslateOp().Set(Gf.Vec3d(*prop["position"]))
    part.AddScaleOp().Set(Gf.Vec3f(*prop["scale"]))
    UsdPhysics.CollisionAPI.Apply(part.GetPrim())
output.write_text(stage.GetRootLayer().ExportToString().rstrip() + chr(10))
print(output)
