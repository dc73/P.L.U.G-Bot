"""Build the bottle and QR-token assets for Plug's Isaac archive package."""

import shutil
from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

root = Path(__file__).resolve().parents[1]
output = root / "assets/workcell/build"


def make_stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    body = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(body.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    return stage, body


def cylinder(stage, name, radius, height, z, color):
    part = UsdGeom.Cylinder.Define(stage, "/Asset/" + name)
    part.CreateRadiusAttr(radius)
    part.CreateHeightAttr(height)
    part.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
    part.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(part.GetPrim())


def token(letter, color):
    texture_path = f"pill-{letter}.png"
    payload = cv2.QRCodeEncoder_create().encode(f"PLUG:{letter}")
    bitmap = cv2.resize(np.pad(payload, 4, constant_values=255), None, fx=12, fy=12,
                        interpolation=cv2.INTER_NEAREST)
    if not cv2.imwrite(str(output / texture_path), bitmap):
        raise RuntimeError("Could not write token texture")
    name = f"token-{letter}.usdc"
    stage, body = make_stage()
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.002)
    cylinder(stage, "Disc", 0.0125, 0.008, 0, color)
    material = UsdShade.Material.Define(stage, "/Asset/QR")
    surface = UsdShade.Shader.Define(stage, "/Asset/QR/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    texture = UsdShade.Shader.Define(stage, "/Asset/QR/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + texture_path))
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    reader = UsdShade.Shader.Define(stage, "/Asset/QR/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    corners = [(-.008,-.008),(.008,-.008),(.008,.008),(-.008,.008)]
    for side, height in (("Top", .0043), ("Bottom", -.0043)):
        mesh = UsdGeom.Mesh.Define(stage, f"/Asset/{side}Label")
        mesh.CreatePointsAttr([(x, y, height) for x,y in (corners if height > 0 else corners[::-1])])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0,1,2,3])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
            [(0,0),(1,0),(1,1),(0,1)]
        )
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Export(str(output / name))


def main():
    output.mkdir(parents=True, exist_ok=True)
    for letter, color in zip("ABCD", ((.75,.28,.12),(.16,.59,.79),(.65,.28,.76),(.66,.75,.18))):
        name = f"bottle-{letter}.usdc"
        stage, body = make_stage()
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(.07)
        cylinder(stage, "Body", .025, .066, 0, color)
        cylinder(stage, "CartridgeNeck", .018, .016, .040, (.88,.88,.84))
        stage.GetRootLayer().Export(str(output / name))
        token(letter, color)
    shutil.copy2(root / "assets/workcell/rail.urdf", output)
    shutil.copy2(root / "assets/roller-hopper/build/isaac/model.usdc", output / "roller.usdc")
    shutil.copy2(root / "LICENSE", output)


if __name__ == "__main__":
    main()
