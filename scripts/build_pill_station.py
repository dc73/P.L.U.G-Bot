"""Prepare color variants of the supplied pill-station USD exports."""

import shutil
from math import cos, pi, sin, tan
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
STATION = ROOT / "assets/pill-station"
BUILD = STATION / "build"
COLORS = {
    "A": (0.92, 0.16, 0.12),
    "B": (0.12, 0.56, 0.95),
    "C": (0.66, 0.22, 0.87),
    "D": (0.30, 0.80, 0.21),
}


def linear_color(rgb):
    return Gf.Vec3f(
        *((c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    )


def open_vial_collision(stage):
    """Approximate the supplied hollow vial with an open compound collider."""
    path = "/Asset/Links/vial/Collisions"
    original = stage.GetPrimAtPath(f"{path}/vial_shell/Geom/pill_bottle_obj")
    UsdPhysics.CollisionAPI(original).GetCollisionEnabledAttr().Set(False)
    material = UsdShade.Material.Get(stage, "/Asset/PhysicsMaterials/pet")

    def contact(prim):
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")

    base = UsdGeom.Cylinder.Define(stage, f"{path}/Base")
    base.CreateRadiusAttr(0.028)
    base.CreateHeightAttr(0.004)
    base.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.002))
    contact(base.GetPrim())
    for name, inner, outer, low, high in (
        ("Body", 0.0255, 0.028, 0.004, 0.090),
        ("Neck", 0.0195, 0.022, 0.087, 0.108),
        ("Shoulder", 0.0195, 0.028, 0.086, 0.090),
    ):
        radius = (inner + outer) / 2
        for index in range(16):
            angle = index * pi / 8
            panel = UsdGeom.Cube.Define(stage, f"{path}/{name}_{index}")
            panel.CreateSizeAttr(1)
            panel.AddTranslateOp().Set(Gf.Vec3d(radius * cos(angle), radius * sin(angle), (low + high) / 2))
            panel.AddRotateZOp().Set(angle * 180 / pi)
            panel.AddScaleOp().Set(Gf.Vec3d(outer - inner, 2 * outer * tan(pi / 16), high - low))
            contact(panel.GetPrim())


def bottle_variant(letter, rgb, form):
    source = Usd.Stage.Open(str(STATION / "source/bottle.usdc"))
    stage = Usd.Stage.Open(source.Flatten())
    for material in ("amber_vial", "tablet_white"):
        shader = UsdShade.Shader.Get(stage, f"/Asset/Looks/{material}/PreviewSurface")
        color = linear_color(rgb)
        shader.GetInput("diffuseColor").Set(color)
        shader.GetInput("opacity").Set(1.0)
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color * 0.15)
    for prim in stage.Traverse():
        if "/Visuals/" in str(prim.GetPath()) and prim.IsA(UsdGeom.Gprim):
            UsdGeom.Gprim(prim).CreateDisplayColorAttr().Set([linear_color(rgb)])
        elif prim.GetName() == "Collisions" and prim.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(prim).MakeInvisible()
    links = stage.GetPrimAtPath("/Asset/Links")
    if form != "tablet":
        open_vial_collision(stage)
    if form != "bottle":
        for prim in list(links.GetChildren()):
            if prim.GetName() != ("vial" if form == "vial" else "pill_01"):
                stage.RemovePrim(prim.GetPath())
    if form == "tablet":
        tablet = UsdGeom.Xformable(stage.GetPrimAtPath("/Asset/Links/pill_01"))
        tablet.GetOrderedXformOps()[0].Set(Gf.Vec3d(0))
    stage.GetRootLayer().Export(str(BUILD / f"{form}-{letter}.usdc"))


def scene():
    stage = Usd.Stage.CreateNew(str(BUILD / "station.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(900)
    table = UsdGeom.Cube.Define(stage, "/World/Worktop")
    table.CreateSizeAttr(1)
    table.CreateDisplayColorAttr([Gf.Vec3f(0.46, 0.32, 0.22)])
    table.AddTranslateOp().Set(Gf.Vec3d(0.40, 0.08, -0.025))
    table.AddScaleOp().Set(Gf.Vec3d(1.10, 0.52, 0.05))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())

    def place(name, source, xyz):
        item = UsdGeom.Xform.Define(stage, "/World/" + name)
        item.GetPrim().GetReferences().AddReference("./" + source)
        item.AddTranslateOp().Set(Gf.Vec3d(*xyz))

    for index, letter in enumerate(COLORS):
        x = 0.2 + 0.195 * index
        place("Bottle_" + letter, f"bottle-{letter}.usdc", (x, 0.02, 0.001))
        place("Tray_" + letter, "tray.usdc", (x, 0.02, 0.001))
        place("Sample_" + letter, f"tablet-{letter}.usdc", (x, -0.095, 0.005))
    place("Dispenser", "supplied-dispenser.usdc", (0.14, 0.23, 0.048))
    for label, y in (("Left", 0.2545), ("Right", 0.2055)):
        support = UsdGeom.Cube.Define(stage, f"/World/DispenserDock{label}")
        support.CreateSizeAttr(1)
        support.AddTranslateOp().Set(Gf.Vec3d(0.14, y, 0.024))
        support.AddScaleOp().Set(Gf.Vec3d(0.050, 0.012, 0.048))
        UsdPhysics.CollisionAPI.Apply(support.GetPrim())
    stage.GetRootLayer().Save()


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    for letter, rgb in COLORS.items():
        for form in ("bottle", "vial", "tablet"):
            bottle_variant(letter, rgb, form)
    shutil.copy2(STATION / "source/tray.usdc", BUILD / "tray.usdc")
    shutil.copy2(STATION / "source/dispenser.usdc", BUILD / "supplied-dispenser.usdc")
    scene()


if __name__ == "__main__":
    main()
