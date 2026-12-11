"""Compose the tabletop kitchen, cabinet, supplied pills, and detachable hopper."""

import json
import shutil
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "assets/pill-station/build"
COLORS = "ABCD"
WELLS = [(0.45 + 0.061 * day, -0.29, 0.75) for day in range(7)]


def main():
    shutil.copyfile(ROOT / "assets/kitchen/kitchen.usda", BUILD / "kitchen.usda")
    shutil.copyfile(
        ROOT / "assets/cabinet/build/isaac/model.usdc", BUILD / "cabinet.usdc"
    )
    tool = Usd.Stage.Open(str(BUILD / "hopper-tool.usdc"))
    deployed = Usd.Stage.Open(tool.Flatten())
    for prim in list(deployed.Traverse()):
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            if not (
                joint.GetBody0Rel().GetTargets() and joint.GetBody1Rel().GetTargets()
            ):
                prim.SetActive(False)
    UsdPhysics.ArticulationRootAPI.Apply(deployed.GetPrimAtPath("/Asset/Links/housing"))
    deployed.GetRootLayer().Export(str(BUILD / "detachable-hopper.usdc"))

    stage = Usd.Stage.CreateNew(str(BUILD / "cabinet-workcell.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    world.GetPrim().GetReferences().AddReference("./kitchen.usda")

    def place(name, asset, xyz):
        item = UsdGeom.Xform.Define(stage, f"/World/{name}")
        item.GetPrim().GetReferences().AddReference(asset)
        item.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        return item

    fixed_props = []

    def box(name, pos, size, color):
        item = UsdGeom.Cube.Define(stage, f"/World/{name}")
        item.CreateSizeAttr(1)
        item.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        item.AddTranslateOp().Set(Gf.Vec3d(*pos))
        item.AddScaleOp().Set(Gf.Vec3d(*size))
        UsdPhysics.CollisionAPI.Apply(item.GetPrim())
        fixed_props.append({
            "name": name.replace("_", "-").lower(),
            "type": "cube",
            "size": 1,
            "scale": size,
            "position": pos,
            "color": color,
            "fixed": True,
        })

    box("Worktable", (0.41, 0.01, 0.725), (1.45, 1.00, 0.05), (0.48, 0.32, 0.21))
    for i, x in enumerate((-0.25, 1.07)):
        for j, y in enumerate((-0.43, 0.45)):
            box(f"Leg_{i}_{j}", (x, y, 0.35), (0.07, 0.07, 0.70), (0.24, 0.20, 0.17))
    place("Cabinet", "./cabinet.usdc", (0.75, 0.19, 0.750))
    for i, letter in enumerate(COLORS):
        place(
            f"Bottle_{letter}",
            f"./bottle-{letter}.usdc",
            (0.75, 0.07 + 0.08 * i, 0.769),
        )
    place("DockedHopper", "./detachable-hopper.usdc", (0.25, -0.24, 0.751))

    # Individual wells have an open top and a real collidable floor and rim.
    for index, (x, y, z) in enumerate(WELLS, start=1):
        color = (0.31, 0.43, 0.49)
        box(f"Well_{index}_floor", (x, y, z + 0.004), (0.052, 0.057, 0.008), color)
        for side, sign in (("minus", -1), ("plus", 1)):
            box(
                f"Well_{index}_x_{side}",
                (x + sign * 0.024, y, z + 0.016),
                (0.004, 0.057, 0.025),
                color,
            )
            box(
                f"Well_{index}_y_{side}",
                (x, y + sign * 0.026, z + 0.016),
                (0.045, 0.004, 0.025),
                color,
            )
    stage.GetRootLayer().Save()
    # Viam publishes configured props to its 3D viewer. Keep their geometry in
    # the local preview and let Viam spawn the same shapes in the cloud stage.
    cloud_stage = BUILD / "cabinet-viam.usda"
    stage.GetRootLayer().Export(str(cloud_stage))
    cloud = Usd.Stage.Open(str(cloud_stage))
    for prim in list(cloud.GetDefaultPrim().GetChildren()):
        name = prim.GetName()
        if name == "Worktable" or name.startswith(("Well_", "Leg_")):
            cloud.RemovePrim(prim.GetPath())
    cloud.GetRootLayer().Save()
    (BUILD / "cabinet-viam-props.json").write_text(json.dumps(fixed_props, indent=2) + "\n")


if __name__ == "__main__":
    main()
