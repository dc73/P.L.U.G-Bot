"""Build the v3 Plug workcell: double-door cabinet, labeled vials, wrist hopper.

Run with a Python that has OpenUSD, NumPy, and OpenCV, after
``scripts/build_pill_station.py``. Writes ``assets/pill-station/build/v3``:

- ``plug-v3.usda``: cloud stage (plain studio or kitchen backdrop, cabinet, lights, calibration board,
  fisheye sensor prim). Viam spawns the table, wells, vials, and tablets as props.
- ``plug-v3-local.usda``: the same stage plus those props, for local Isaac checks.
- ``wrist-hopper.usdc``: the supplied pill hopper, emptied, with a position drive.
- ``vial-{a..d}.usda``: tracked vial bodies with an EAN-13 label card.
- ``plug-v3-props.json``: Viam world props.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import layout as L  # noqa: E402
from models.barcode import PILLS, render_label  # noqa: E402

BUILD = ROOT / "assets/pill-station/build"
OUT = BUILD / "v3"
PACKAGE = "${packages.archive.plug-workcell-v3}/"
NO_DOORS = True  # open-front cabinet: the shelves are obstacle components, no door joints
CREAM = (0.90, 0.88, 0.82)
STEEL = (0.25, 0.31, 0.34)
LABEL_SIZE = (0.060, 0.032)  # card width (Y) and height (Z), meters
LABEL_CENTER_Z = 0.024  # below the finger pads, which close at GRASP_HEIGHT


def cube(stage, path, center, size, color, collide=True):
    prim = UsdGeom.Cube.Define(stage, path)
    prim.CreateSizeAttr(1)
    prim.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    prim.AddTranslateOp().Set(Gf.Vec3d(*center))
    prim.AddScaleOp().Set(Gf.Vec3f(*size))
    if collide:
        UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
    return prim


def textured_quad(stage, path, texture, width, height, normal_axis="-X", emissive=0.25):
    """A flat card in its local YZ plane facing ``normal_axis``, with ``texture``."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    w, h = width / 2, height / 2
    if normal_axis == "-X":
        points = [(0, w, -h), (0, -w, -h), (0, -w, h), (0, w, h)]
    else:  # +Z, lying on a table
        points = [(-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)]
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(-1, 0, 0) if normal_axis == "-X" else Gf.Vec3f(0, 0, 1)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDoubleSidedAttr(False)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])

    material = UsdShade.Material.Define(stage, f"{path}_Look")
    surface = UsdShade.Shader.Define(stage, f"{path}_Look/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{path}_Look/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    image = UsdShade.Shader.Define(stage, f"{path}_Look/Image")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
    image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    rgb = image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    # A little self-illumination keeps the bars readable in the cabinet shade.
    scale = UsdShade.Shader.Define(stage, f"{path}_Look/Glow")
    scale.CreateIdAttr("UsdUVTexture")
    scale.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
    scale.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    scale.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(emissive, emissive, emissive, 1))
    scale.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        scale.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def link(stage, path, xyz, mass):
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
    UsdPhysics.MassAPI.Apply(xform.GetPrim()).CreateMassAttr(mass)
    return xform


def author_cabinet(stage):
    """Fixed-base articulation: housing, two shelves, two doors on vertical hinges."""
    depth, width, height, t = L.CABINET_DEPTH, L.CABINET_WIDTH, L.CABINET_HEIGHT, L.PANEL
    origin = (L.CABINET_FRONT_X + depth / 2, L.CABINET_Y, L.TABLE_TOP)
    root = UsdGeom.Xform.Define(stage, "/World/Cabinet")
    root.AddTranslateOp().Set(Gf.Vec3d(*origin))
    if not NO_DOORS:
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Cabinet/Links")
    UsdGeom.Scope.Define(stage, "/World/Cabinet/Joints")

    housing = "/World/Cabinet/Links/housing"
    if NO_DOORS:
        housing = None
    # The housing panels and shelves are Viam obstacle components (layout.static_obstacles):
    # one shape for both Isaac's collider and Viam's planner. The housing link only anchors the doors.
    if housing:
        body = link(stage, housing, (0, 0, 0), 9.0)
        UsdPhysics.MassAPI(body.GetPrim()).CreateDiagonalInertiaAttr(Gf.Vec3f(0.3, 0.3, 0.3))
    # Viam builds obstacle colliders after it spawns the props, so the surfaces the vials
    # stand on also exist in the stage from the first physics step (invisible, collision only).
    UsdGeom.Scope.Define(stage, "/World/Supports")
    for name, center, size, _ in L.static_obstacles():
        if name in ("table-top", "cabinet-floor", "cabinet-shelf"):
            support = cube(stage, f"/World/Supports/{name.replace('-', '_')}", center, size, (1, 1, 1))
            UsdGeom.Imageable(support).MakeInvisible()
    if housing:
        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Cabinet/Joints/root_fixed")
        fixed.CreateBody1Rel().SetTargets([housing])

    for side, sign in (() if NO_DOORS else (("left", -1), ("right", 1))):
        hinge_local = (-depth / 2 - t / 2, sign * width / 2, 0)
        door = f"/World/Cabinet/Links/door_{side}"
        link(stage, door, hinge_local, 0.9)
        # Door panel runs from the hinge toward the center seam.
        span = L.DOOR_WIDTH
        cube(stage, f"{door}/panel", (0, -sign * span / 2, height / 2), (t, span, height - 0.01), CREAM)
        handle_y = -sign * (span - 0.035)
        handle_z = L.SHELF_TOPS[1] + 0.05
        for z in (-0.045, 0.045):
            cube(stage, f"{door}/post_{'top' if z > 0 else 'bottom'}",
                 (-t / 2 - 0.018, handle_y, handle_z + z), (0.036, 0.014, 0.014), STEEL)
        cube(stage, f"{door}/handle", (-t / 2 - 0.038, handle_y, handle_z), (0.016, 0.016, 0.11), STEEL)

        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/Cabinet/Joints/{side}_hinge")
        joint.CreateBody0Rel().SetTargets([housing])
        joint.CreateBody1Rel().SetTargets([door])
        joint.CreateAxisAttr("Z")
        joint.CreateLocalPos0Attr(Gf.Vec3f(*hinge_local))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        # Positive angle opens both doors outward: flip the right hinge axis.
        flip = Gf.Quatf(0, 1, 0, 0) if side == "right" else Gf.Quatf(1, 0, 0, 0)
        joint.CreateLocalRot0Attr(flip)
        joint.CreateLocalRot1Attr(flip)
        joint.CreateLowerLimitAttr(0)
        joint.CreateUpperLimitAttr(L.DOOR_OPEN_DEG + 5)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateStiffnessAttr(0.03)  # per degree: weak enough to push open
        drive.CreateDampingAttr(0.004)
        drive.CreateMaxForceAttr(6.0)

    # Interior lights: one panel per bay, plus a warm fill at the opening.
    for bay, (low, high) in enumerate(((L.SHELF_TOPS[0], L.SHELF_TOPS[1] - t),
                                       (L.SHELF_TOPS[1], height - t))):
        light = UsdLux.RectLight.Define(stage, f"/World/Cabinet/BayLight_{bay}")
        light.CreateWidthAttr(depth * 0.7)
        light.CreateHeightAttr(width * 0.8)
        light.CreateIntensityAttr(2500)
        light.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
        light.AddTranslateOp().Set(Gf.Vec3d(-0.04, 0, high - 0.006))
    fill = UsdLux.SphereLight.Define(stage, "/World/CabinetFill")
    fill.CreateRadiusAttr(0.08)
    fill.CreateIntensityAttr(9000)
    fill.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.9))
    fill.AddTranslateOp().Set(Gf.Vec3d(L.CABINET_FRONT_X - 0.35, L.CABINET_Y, L.TABLE_TOP + 1.05))


def calibration_board(stage):
    """ArUco 4x4 grid on the table. Marker 0's center is the board origin."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker, gap, cols, rows = L.CALIBRATION_MARKER_M, 0.01, 3, 2
    board = cv2.aruco.GridBoard((cols, rows), marker, gap, dictionary)
    px_per_m = 4000
    size = (int((cols * marker + (cols - 1) * gap + 0.02) * px_per_m),
            int((rows * marker + (rows - 1) * gap + 0.02) * px_per_m))
    image = board.generateImage(size, marginSize=int(0.01 * px_per_m), borderBits=1)
    cv2.imwrite(str(OUT / "aruco-board.png"), image)
    width, height = size[0] / px_per_m, size[1] / px_per_m
    quad = textured_quad(stage, "/World/CalibrationBoard", "./aruco-board.png", width, height,
                         normal_axis="+Z", emissive=0.0)
    quad.AddTranslateOp().Set(Gf.Vec3d(*L.CALIBRATION_BOARD))
    return {"dictionary": "DICT_4X4_50", "cols": cols, "rows": rows, "marker_m": marker,
            "gap_m": gap, "center_m": L.CALIBRATION_BOARD, "size_m": [width, height]}


def tray_markings(stage):
    """Day cards in front of each well and two ArUco tags (ids 10, 11) at the tray ends."""
    UsdGeom.Scope.Define(stage, "/World/TrayMarkings")
    for day, (tag, (x, y, z)) in enumerate(zip(L.DAY_TAGS, L.WELLS), start=1):
        w, h = L.DAY_TAG_SIZE
        card = np.full((int(h * 6000), int(w * 6000), 3), 255, np.uint8)
        cv2.rectangle(card, (4, 4), (card.shape[1] - 5, card.shape[0] - 5), (60, 60, 60), 3)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 3.0, 6)
        cv2.putText(card, tag, ((card.shape[1] - tw) // 2, (card.shape[0] + th) // 2),
                    cv2.FONT_HERSHEY_DUPLEX, 3.0, (20, 20, 20), 6, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"labels/day-{day}.png"), card)
        quad = textured_quad(stage, f"/World/TrayMarkings/day_{day}", f"./labels/day-{day}.png", w, h,
                             normal_axis="+Z", emissive=0.1)
        quad.AddTranslateOp().Set(Gf.Vec3d(x, L.DAY_TAG_Y, z + 0.0012))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tags = {}
    for marker, (x, y, z) in L.TRAY_TAGS.items():
        px = 600
        image = np.full((px, px), 255, np.uint8)
        inner = int(px * 0.8)
        image[(px - inner) // 2:(px + inner) // 2, (px - inner) // 2:(px + inner) // 2] = \
            cv2.aruco.generateImageMarker(dictionary, marker, inner)
        cv2.imwrite(str(OUT / f"labels/tray-tag-{marker}.png"), image)
        side = L.TRAY_TAG_M / 0.8
        quad = textured_quad(stage, f"/World/TrayMarkings/tag_{marker}", f"./labels/tray-tag-{marker}.png",
                             side, side, normal_axis="+Z", emissive=0.0)
        quad.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        tags[marker] = {"center_m": (x, y, z), "marker_m": L.TRAY_TAG_M}
    return tags


def fisheye_sensor(stage):
    """Equidistant fisheye prim above the cabinet opening, for a Viam prim_path camera."""
    cam = UsdGeom.Camera.Define(stage, "/World/Sensors/shelf_fisheye")
    cam.CreateFocalLengthAttr(1.8)
    cam.CreateHorizontalApertureAttr(5.76)
    cam.CreateVerticalApertureAttr(3.24)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10))
    prim = cam.GetPrim()
    # Legacy Isaac fisheye attributes, then the lens-distortion schema of Isaac 5.
    prim.CreateAttribute("cameraProjectionType", Sdf.ValueTypeNames.Token).Set("fisheyePolynomial")
    for name, value in (("fthetaWidth", 1280.0), ("fthetaHeight", 800.0), ("fthetaCx", 640.0),
                        ("fthetaCy", 400.0), ("fthetaMaxFov", 190.0), ("fthetaPolyA", 0.0),
                        ("fthetaPolyB", 0.00245), ("fthetaPolyC", 0.0), ("fthetaPolyD", 0.0),
                        ("fthetaPolyE", 0.0)):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)
    pose = UsdGeom.Xformable(cam)
    eye = (L.CABINET_FRONT_X - 0.30, L.CABINET_Y, L.TABLE_TOP + L.CABINET_HEIGHT + 0.10)
    pose.AddTranslateOp().Set(Gf.Vec3d(*eye))
    # USD cameras look down -Z with +Y up: aim at the shelves, pitched 35 deg down.
    pose.AddRotateXYZOp().Set(Gf.Vec3f(55, 0, -90))
    return {"prim_path": "/World/Sensors/shelf_fisheye", "position_m": eye}


def wrist_hopper(source):
    """Supplied hopper without its preloaded tablets; position-driven roller."""
    stage = Usd.Stage.Open(Usd.Stage.Open(str(source)).Flatten())
    for index in range(1, 7):
        stage.RemovePrim(f"/Asset/Links/pill_{index:02d}")
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdPhysics.Joint) and prim.GetName().startswith("pill_"):
            stage.RemovePrim(prim.GetPath())
    roller = stage.GetPrimAtPath("/Asset/Joints/feeder_roller")
    drive = UsdPhysics.DriveAPI(roller, "angular")
    drive.GetTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(0.02)  # N·m per degree, ~1.1 N·m/rad
    drive.CreateDampingAttr().Set(0.002)
    drive.CreateTargetPositionAttr().Set(0.0)
    drive.CreateTargetVelocityAttr().Set(0.0)
    for prim in stage.Traverse():
        if prim.GetName() == "Collisions" and prim.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(prim).MakeInvisible()
    stage.GetRootLayer().Export(str(OUT / "wrist-hopper.usdc"))


def grip_pads(stage, base):
    """Rubber grips on the two sides of the vial, with retaining edges for the finger pads."""
    material = UsdShade.Material.Define(stage, base + "/PhysicsMaterials/grip")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(1.3)
    physics.CreateDynamicFrictionAttr(1.05)
    physics.CreateRestitutionAttr(0.0)
    for sign, side in ((1, "left"), (-1, "right")):
        for name, y, z, width, height in (
            ("pad", .027, .069, .006, .031),
            ("low", .030, .056, .012, .004),
            ("high", .030, .085, .012, .004),
        ):
            block = cube(stage, f"{base}/Grip_{side}_{name}", (0, sign*y, z),
                         (.038, width, height), (.2, .2, .2))
            UsdShade.MaterialBindingAPI.Apply(block.GetPrim()).Bind(material, materialPurpose="physics")


def labeled_vial(letter):
    """Tracked vial body with a flat EAN-13 card on the side facing the opening."""
    lower = letter.lower()
    label = render_label(letter, 1200, 640)
    cv2.imwrite(str(OUT / f"labels/label-{letter}.png"), label)
    shutil.copyfile(BUILD / f"tracked-vial-{letter}.usdc", OUT / f"tracked-vial-{letter}.usdc")
    stage = Usd.Stage.CreateNew(str(OUT / f"vial-{lower}.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    body = stage.OverridePrim("/Body")
    body.GetReferences().AddReference(f"./tracked-vial-{letter}.usdc")
    stage.SetDefaultPrim(body)
    grip_pads(stage, "/Body")
    card = textured_quad(stage, "/Body/Visuals/label", f"./labels/label-{letter}.png", *LABEL_SIZE)
    card.AddTranslateOp().Set(Gf.Vec3d(-(L.VIAL_RADIUS + 0.0012), 0, LABEL_CENTER_Z))
    stage.GetRootLayer().Save()
    return f"vial-{lower}.usda"


def small_tablet(letter):
    """Scale the supplied tablet mesh, collision sphere and mass at constant density."""
    name = f"tracked-tablet-{letter}.usdc"
    stage = Usd.Stage.Open(str(BUILD / name))
    sphere = UsdGeom.Sphere.Get(stage, "/Body/Collisions/tablet/Geom")
    radius = L.TABLET_RADIUS
    ratio = radius / sphere.GetRadiusAttr().Get()
    sphere.GetRadiusAttr().Set(radius)
    extent = [Gf.Vec3f(-radius), Gf.Vec3f(radius)]
    sphere.CreateExtentAttr().Set(extent)
    mesh = UsdGeom.Mesh.Get(stage, "/Body/Visuals/tablet/Geom")
    mesh.GetPointsAttr().Set([v * ratio for v in mesh.GetPointsAttr().Get()])
    mesh.GetExtentAttr().Set(extent)
    mass = UsdPhysics.MassAPI(stage.GetDefaultPrim()).GetMassAttr()
    mass.Set(mass.Get() * ratio**3)
    stage.GetRootLayer().Export(str(OUT / name))


def props(stage_local):
    """Viam world props (vials and tablets). Static obstacles go into the local stage only."""
    fixed = []
    for name, center, size, color in L.static_obstacles():
        cube(stage_local, f"/World/Obstacles/{name.replace('-', '_')}", center, size, color)

    tracked = []
    for letter in "ABCD":
        lower = letter.lower()
        spawn = L.bottle_position(letter)
        vial = labeled_vial(letter)
        small_tablet(letter)
        tracked.append({"name": f"vial-{lower}", "type": "usd", "usd_path": PACKAGE + vial,
                        "position": [round(v, 4) for v in spawn]})
        item = UsdGeom.Xform.Define(stage_local, f"/World/Vial_{letter}")
        item.GetPrim().GetReferences().AddReference(f"./{vial}")
        item.AddTranslateOp().Set(Gf.Vec3d(*spawn))
        bottle = Usd.Stage.Open(str(BUILD / f"bottle-{letter}.usdc"))
        for number in range(1, PILLS[letter]["count"] + 1):
            prim = bottle.GetPrimAtPath(f"/Asset/Links/pill_{number:02d}")
            offset = UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation()
            where = [round(v, 4) for v in Gf.Vec3d(*spawn) + offset]
            tracked.append({"name": f"tablet-{lower}-{number}", "type": "usd",
                            "usd_path": PACKAGE + f"tracked-tablet-{letter}.usdc",
                            "position": where, "world_state": False})
            tablet = UsdGeom.Xform.Define(stage_local, f"/World/Tablet_{letter}_{number}")
            tablet.AddTranslateOp().Set(Gf.Vec3d(*where))
            body = UsdGeom.Xform.Define(stage_local, f"/World/Tablet_{letter}_{number}/Body")
            body.GetPrim().GetReferences().AddReference(f"./tracked-tablet-{letter}.usdc")
    return fixed + tracked


def studio_backdrop(path):
    """Plain Isaac-style stage: physics, the kitchen's floor slab, a dome and a key light."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    # Warm tone: a soft 4000 K fill from the dome and a 3200 K key, like indoor lamp light.
    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    dome.CreateIntensityAttr(850)
    dome.CreateEnableColorTemperatureAttr(True)
    dome.CreateColorTemperatureAttr(4000)
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(1500)
    key.CreateAngleAttr(1.0)
    key.CreateEnableColorTemperatureAttr(True)
    key.CreateColorTemperatureAttr(3200)
    key.AddRotateXYZOp().Set(Gf.Vec3f(35, 0, -40))
    # Same slab, pose and collision as the kitchen floor, so props settle identically.
    cube(stage, "/World/floor", (0.35, 0.5, -0.035), (3.7, 3.6, 0.07), (0.56, 0.52, 0.47))
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hopper", type=Path, required=True,
                        help="pill_hopper/export/isaac/model.usdc from the supplied zip")
    parser.add_argument("--backdrop", choices=("plain", "kitchen"), default="plain",
                        help="plain: floor and studio lights only; kitchen: the walls and counters")
    args = parser.parse_args()
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    (OUT / "kitchen.usda").unlink(missing_ok=True)
    (OUT / "studio.usda").unlink(missing_ok=True)
    if args.backdrop == "kitchen":
        shutil.copyfile(ROOT / "assets/kitchen/kitchen.usda", OUT / "kitchen.usda")
    else:
        studio_backdrop(OUT / "studio.usda")
    wrist_hopper(args.hopper)

    stage = Usd.Stage.CreateNew(str(OUT / "plug-v3.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    world.GetPrim().GetReferences().AddReference(f"./{args.backdrop.replace('plain', 'studio')}.usda")
    author_cabinet(stage)
    board = calibration_board(stage)
    tray_tags = tray_markings(stage)
    fisheye = fisheye_sensor(stage)
    stage.GetRootLayer().Save()

    local_path = OUT / "plug-v3-local.usda"
    stage.GetRootLayer().Export(str(local_path))
    local = Usd.Stage.Open(str(local_path))
    all_props = props(local)
    local.GetRootLayer().Save()
    (OUT / "plug-v3-props.json").write_text(json.dumps(all_props, indent=1) + "\n")
    (OUT / "plug-v3-calibration-targets.json").write_text(json.dumps({
        "aruco_board": board, "tray_tags": tray_tags, "fisheye": fisheye,
        "label_size_m": LABEL_SIZE, "label_center_z_m": LABEL_CENTER_Z,
        "bottles": {k: L.bottle_position(k) for k in "ABCD"},
        "wells": L.WELLS,
    }, indent=1) + "\n")
    print(f"Wrote {OUT} with {len(all_props)} props")


if __name__ == "__main__":
    main()
