"""Compose the tabletop kitchen, cabinet, supplied pills, and detachable hopper."""

import json
import shutil
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "assets/pill-station/build"
COLORS = "ABCD"
DISPENSER_POSE = (0.25, -0.24, 0.798)
WELLS = [(DISPENSER_POSE[0], DISPENSER_POSE[1], 0.75)]
WELLS += [(0.45 + 0.061 * day, -0.29, 0.75) for day in range(6)]


def tracked_body(asset, link):
    """Expose the physics body as the asset root so Viam reads its live pose."""
    source = Usd.Stage.Open(str(BUILD / asset))
    stage = Usd.Stage.Open(source.Flatten())
    for origin, destination in ((f"/Asset/Links/{link}", "/Body"),
                                ("/Asset/Looks", "/Body/Looks"),
                                ("/Asset/PhysicsMaterials", "/Body/PhysicsMaterials")):
        editor = Usd.NamespaceEditor(stage)
        editor.MovePrimAtPath(origin, destination)
        if not editor.CanApplyEdits() or not editor.ApplyEdits():
            raise RuntimeError(f"Could not expose the rigid body in {asset}")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Body"))
    stage.RemovePrim("/Asset")
    name = f"tracked-{asset}"
    stage.GetRootLayer().Export(str(BUILD / name))
    return name


def main():
    shutil.copyfile(ROOT / "assets/kitchen/kitchen.usda", BUILD / "kitchen.usda")
    shutil.copyfile(
        ROOT / "assets/cabinet/build/isaac/model.usdc", BUILD / "cabinet.usdc"
    )
    shutil.copyfile(
        ROOT / "assets/pill-station/source/dispenser.usdc",
        BUILD / "supplied-dispenser.usdc",
    )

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
    tracked_props = []
    for i, letter in enumerate(COLORS):
        spawn = (0.615, 0.07 + 0.08 * i, 0.769)
        place(
            f"Bottle_{letter}",
            f"./bottle-{letter}.usdc",
            spawn,
        )
        package = "${packages.archive.plug-vision-workcell}/"
        vial = tracked_body(f"vial-{letter}.usdc", "vial")
        tablet = tracked_body(f"tablet-{letter}.usdc", "pill_01")
        tracked_props.append({"name": f"vial-{letter.lower()}", "type": "usd",
                              "usd_path": package + vial, "position": spawn})
        bottle = Usd.Stage.Open(str(BUILD / f"bottle-{letter}.usdc"))
        for number in range(1, 7):
            prim = bottle.GetPrimAtPath(f"/Asset/Links/pill_{number:02d}")
            offset = UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation()
            tracked_props.append({
                "name": f"tablet-{letter.lower()}-{number}", "type": "usd",
                "usd_path": package + tablet, "position": list(Gf.Vec3d(*spawn) + offset),
                "world_state": False,
            })
    place("DockedHopper", "./supplied-dispenser.usdc", DISPENSER_POSE)
    for side, sign in (("Left", 1), ("Right", -1)):
        x, y, z = DISPENSER_POSE
        box(f"Dock_{side}", (x, y + sign * 0.0245, 0.75 + (z - 0.75) / 2),
            (0.050, 0.012, z - 0.75), (0.23, 0.25, 0.27))

    # Individual wells have an open top and a real collidable floor and rim.
    for index, (x, y, z) in enumerate(WELLS, start=1):
        color = (0.31, 0.43, 0.49)
        if index == 1:
            # The first well fits between the dock supports under the stock outlet.
            box("Well_1_floor", (x, y, z + 0.0015), (0.044, 0.036, 0.003), color)
            for side, sign in (("minus", -1), ("plus", 1)):
                box(f"Well_1_x_{side}", (x + sign * 0.020, y, z + 0.005),
                    (0.004, 0.036, 0.010), color)
                box(f"Well_1_y_{side}", (x, y + sign * 0.016, z + 0.005),
                    (0.038, 0.004, 0.010), color)
            continue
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
    cloud_stage = BUILD / "cabinet-vision-viam.usda"
    stage.GetRootLayer().Export(str(cloud_stage))
    cloud = Usd.Stage.Open(str(cloud_stage))
    # The arm opens the cabinet. The cloud controller holds the measured hinge
    # target after opening, so returning the wrist does not swing the door shut.
    hinge = cloud.GetPrimAtPath("/World/Cabinet/Joints/cabinet_hinge")
    hold = UsdPhysics.DriveAPI.Apply(hinge, "angular")
    hold.CreateStiffnessAttr().Set(2.0)
    hold.CreateDampingAttr().Set(0.25)
    hold.CreateMaxForceAttr().Set(4.0)
    hold.CreateTargetPositionAttr().Set(0.0)
    for prim in list(cloud.GetDefaultPrim().GetChildren()):
        name = prim.GetName()
        if name == "Worktable" or name.startswith(("Well_", "Leg_", "Dock_", "Bottle_")):
            cloud.RemovePrim(prim.GetPath())
    cloud.GetRootLayer().Save()
    (BUILD / "cabinet-viam-props.json").write_text(
        json.dumps(fixed_props + tracked_props, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
