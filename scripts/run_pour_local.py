"""Physical pick, pour and dispense of the weekly schedule in local Isaac Sim.

Loads ``plug-v3-local.usda`` (plain studio backdrop), mounts the wrist hopper on the
Franka as ``preview_plug_v3.py`` does, and replays ``dist/pour-path.json`` from
``scripts/plan_pour_path.py``. Nothing is teleported: the fingers grip the vial by
friction, joint 7 rolls the vial over so its tablets fall into the hopper, and each
quarter turn of the roller has to push a tablet down the chute into the day's well.
Every well is checked against the tracked tablet bodies.

    OMNI_KIT_ACCEPT_EULA=YES $ISAAC_PY scripts/run_pour_local.py --gui
    OMNI_KIT_ACCEPT_EULA=YES $ISAAC_PY scripts/run_pour_local.py --schedule A --out dist/pour-A

Writes ``report.json`` and snapshots to ``--out``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", type=Path, default=ROOT / "dist/pour-path.json")
parser.add_argument("--schedule", default="ABCDABC", help="one letter per day from Monday")
parser.add_argument("--out", type=Path, default=ROOT / "dist/local-pour")
parser.add_argument("--gui", action="store_true", help="open the Isaac window to watch")
parser.add_argument("--speed", type=float, default=40.0, help="max joint speed, deg/s")
parser.add_argument("--turns", type=int, default=4, help="roller quarter turns to try per day")
args = parser.parse_args()
app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from models import layout as L  # noqa: E402

FRANKA = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/"
          "Isaac/IsaacLab/Robots/FrankaEmika/franka_panda.usda")
BUILD = ROOT / "assets/pill-station/build/v3"
HZ = 60  # app updates per simulated second


class Failed(Exception):
    pass


def look_at(stage, path, eye, target, focal=18.0):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    UsdGeom.Xformable(cam).AddTransformOp().Set(m)
    return path


def world_tf(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def main():
    plan = json.loads(args.plan.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    context = omni.usd.get_context()
    if not context.open_stage(str(BUILD / "plug-v3-local.usda")):
        raise RuntimeError("could not open the v3 stage")
    stage = context.get_stage()
    physx = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/Physics"))
    physx.CreateTimeStepsPerSecondAttr().Set(240)  # 6 mm tablets need small steps
    physx.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(8192)
    physx.CreateGpuTotalAggregatePairsCapacityAttr().Set(8192)

    def drive(prim, kind, stiffness, damping, force):
        actuator = UsdPhysics.DriveAPI.Apply(prim, kind)
        actuator.CreateStiffnessAttr().Set(stiffness)
        actuator.CreateDampingAttr().Set(damping)
        actuator.CreateMaxForceAttr().Set(force)
        return actuator.CreateTargetPositionAttr()

    franka = UsdGeom.Xform.Define(stage, "/World/arm_1")
    franka.GetPrim().GetReferences().AddReference(FRANKA)
    franka.AddTranslateOp().Set(Gf.Vec3d(*L.ARM_BASE))
    prims = {p.GetName(): p for p in Usd.PrimRange(franka.GetPrim())}
    motors = [drive(prims[f"panda_joint{i}"], "angular", 1000, 80, 87 if i <= 4 else 12) for i in range(1, 8)]
    fingers = [drive(prims[f"panda_finger_joint{i}"], "linear", 800, 25, 35) for i in (1, 2)]
    hand = prims["panda_hand"]
    pad = UsdShade.Material.Define(stage, "/World/GripMaterial")
    friction = UsdPhysics.MaterialAPI.Apply(pad.GetPrim())
    friction.CreateStaticFrictionAttr().Set(1.6)
    friction.CreateDynamicFrictionAttr().Set(1.3)
    for name in ("panda_leftfinger", "panda_rightfinger"):
        for prim in Usd.PrimRange(prims[name]):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(pad, materialPurpose="physics")

    hopper = UsdGeom.Xform.Define(stage, f"{hand.GetPath()}/wrist_hopper")
    hopper.GetPrim().GetReferences().AddReference(str(BUILD / "wrist-hopper.usdc"))
    for prim in Usd.PrimRange(hopper.GetPrim()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    mount = UsdPhysics.FixedJoint.Define(stage, f"{hand.GetPath()}/hopper_mount")
    mount.CreateBody0Rel().SetTargets([hand.GetPath()])
    mount.CreateBody1Rel().SetTargets([hopper.GetPath().AppendPath("Links/gripper_bracket")])
    roller = drive(stage.GetPrimAtPath(hopper.GetPath().AppendPath("Joints/feeder_roller")), "angular", 40, 4, 20)
    roller_link = stage.GetPrimAtPath(hopper.GetPath().AppendPath("Links/feeder_roller"))

    def body(path):
        return next(p for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.HasAPI(UsdPhysics.RigidBodyAPI))

    vials = {k: body(f"/World/Vial_{k}") for k in "ABCD"}
    tablets = {}
    for k in "ABCD":
        for n in range(1, 7):
            prim = stage.GetPrimAtPath(f"/World/Tablet_{k}_{n}")
            if prim.IsValid():
                tablets[f"tablet-{k.lower()}-{n}"] = body(prim.GetPath())
                rb = PhysxSchema.PhysxRigidBodyAPI.Apply(tablets[f"tablet-{k.lower()}-{n}"])
                rb.CreateMaxDepenetrationVelocityAttr().Set(0.25)
                rb.CreateEnableCCDAttr().Set(True)

    cams = {"overview": look_at(stage, "/World/Run/overview", (-0.75, -0.95, 1.75), (0.35, -0.1, 0.95)),
            "tray": look_at(stage, "/World/Run/tray", (0.18, -0.36, 1.40), (0.18, -0.415, 0.75), focal=14.0)}
    annotators = {}
    for n, p in cams.items():
        a = rep.AnnotatorRegistry.get_annotator("rgb")
        a.attach([rep.create.render_product(p, (1280, 720))])
        annotators[n] = a

    q_now = np.array(plan["home"], float)
    for motor, value in zip(motors, q_now):
        motor.Set(float(value))
    for f in fingers:
        f.Set(0.04)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(3):
        app.update()
    # Isaac 6 runs physics on Fabric: USD drive targets and transforms are not live after
    # play, so joints and poses go through the physics tensor views.
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    art = Articulation("/World/arm_1")
    names = art.dof_names
    print("DOFS", names, flush=True)
    arm_idx = [names.index(f"panda_joint{i}") for i in range(1, 8)]
    finger_idx = [names.index(f"panda_finger_joint{i}") for i in (1, 2)]
    roller_idx = [names.index("feeder_roller")] if "feeder_roller" in names else None
    q = art.get_dof_positions().numpy()[0]
    q[arm_idx] = np.radians(q_now)
    q[finger_idx] = 0.04
    art.set_dof_positions(q[None])
    art.set_dof_position_targets(q[None])
    body_paths = {"hand": str(hand.GetPath()), **{f"vial-{k.lower()}": str(v.GetPath()) for k, v in vials.items()},
                  **{n: str(t.GetPath()) for n, t in tablets.items()}}
    order = list(body_paths)
    bodies = RigidPrim([body_paths[n] for n in order])
    roller_deg = [0.0]

    def step(seconds):
        for _ in range(max(1, int(seconds * HZ))):
            app.update()

    def poses():
        p, o = bodies.get_world_poses()
        return dict(zip(order, p.numpy())), dict(zip(order, o.numpy()))

    def pos(name):
        return poses()[0][name]

    def set_arm(q_deg):
        art.set_dof_position_targets(np.radians(q_deg)[None], dof_indices=arm_idx)

    def set_fingers(width):
        art.set_dof_position_targets(np.full((1, 2), width), dof_indices=finger_idx)

    def snap(tag):
        # Replicator's step() pauses the timeline by default, which would freeze physics.
        rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
        if not timeline.is_playing():
            timeline.play()
        for n, a in annotators.items():
            rgba = a.get_data()
            if rgba is not None and np.size(rgba):
                cv2.imwrite(str(args.out / f"{tag}-{n}.png"),
                            cv2.cvtColor(np.asarray(rgba)[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR))

    log = []

    def mark(name, **extra):
        entry = {"t": round(time.monotonic() - t0, 1), "step": name,
                 "q_deg": np.round(np.degrees(art.get_dof_positions().numpy()[0][arm_idx]), 1).tolist(),
                 "fingers_m": np.round(art.get_dof_positions().numpy()[0][finger_idx], 4).tolist(), **extra}
        log.append(entry)
        print("STEP", json.dumps(entry), flush=True)

    def move(target, speed=None):
        nonlocal q_now
        target = np.array(target, float)
        span = float(np.max(np.abs(target - q_now)))
        frames = max(2, int(span / (speed or args.speed) * HZ))
        for f in np.linspace(0, 1, frames + 1)[1:]:
            set_arm(q_now + f * (target - q_now))
            app.update()
        q_now = target
        step(0.4)

    def jaw():
        return float(art.get_dof_positions().numpy()[0][finger_idx].sum())

    def in_hand_frame(point):
        p, o = poses()
        w, x, y, z = o["hand"]
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return rot.T @ (point - p["hand"])

    def in_hopper(names):
        out = []
        for name in names:
            x, y, z = in_hand_frame(pos(name))
            if .05 < x < .21 and np.hypot(y, z - .127) < .04:
                out.append(name)
        return out

    def in_well(i):
        x0, y0, z0 = L.WELLS[i]
        p = poses()[0]
        return [n for n in tablets if abs(p[n][0] - x0) < L.WELL_INNER[0] / 2
                and abs(p[n][1] - y0) < L.WELL_INNER[1] / 2 and z0 < p[n][2] < z0 + 0.03]

    def roller_turn(deg):
        start = roller_deg[0]
        for f in np.linspace(0, 1, 31)[1:]:
            if roller_idx:
                art.set_dof_position_targets(np.radians([[start + f * deg]]), dof_indices=roller_idx)
            else:
                roller.Set(start + f * deg)
            app.update()
        roller_deg[0] = start + deg
        step(0.3)

    t0 = time.monotonic()
    step(1.5)
    snap("00-start")
    days = {}
    for i, letter in enumerate(args.schedule):
        days.setdefault(letter, []).append(i)
    result = {"schedule": args.schedule, "days": {}, "bottles": {}}
    try:
        for letter in dict.fromkeys(args.schedule):
            b = plan["bottles"].get(letter, {})
            if "error" in b:
                raise Failed(f"no plan for bottle {letter}: {b['error'][:200]}")
            pick, vial = b["pick"], f"vial-{letter.lower()}"
            mine = [n for n in tablets if n.startswith(f"tablet-{letter.lower()}-")]
            mark(f"go to {letter}")
            move(plan["side"])
            move([pick["OUT"][0] - 70, *pick["OUT"][1:]])
            set_fingers(0.04)
            step(0.6)
            for name in ("OUT", "PRE", "GRASP"):
                move(pick[name], speed=25 if name == "GRASP" else None)
            set_fingers(0.0)
            step(1.2)
            mark(f"grip {letter}", jaw_m=round(jaw(), 4))
            start_z = pos(vial)[2]
            for name in ("LIFT", "BACK", "CLEAR"):
                move(pick[name], speed=20)
            lifted = pos(vial)
            mark(f"extract {letter}", vial_m=lifted.round(4).tolist())
            if lifted[2] < start_z + 0.008 or lifted[0] + L.VIAL_RADIUS > L.CABINET_FRONT_X:
                raise Failed(f"vial {letter} was not lifted clear of the cabinet")
            for q in b["pour"]:
                move(q, speed=25)
            step(2.0)
            poured = in_hopper(mine)
            mark(f"pour {letter}", in_hopper=len(poured), vial_m=pos(vial).round(4).tolist())
            snap(f"pour-{letter}")
            result["bottles"][letter] = {"in_hopper_after_pour": len(poured)}
            last = b["pour"][-1]
            for i in days[letter]:
                well = b["wells"][i]
                for q in [*well["approach"], well["q"]]:
                    move(q, speed=20)
                before = set(in_well(i))
                new = []
                for turn in range(args.turns):
                    roller_turn(90)
                    step(1.5)
                    new = [n for n in in_well(i) if n not in before]
                    if new:
                        break
                ok = len(new) == 1 and new[0] in mine
                result["days"][L.DAY_TAGS[i]] = {"bottle": letter, "landed": new, "turns": turn + 1, "ok": ok}
                mark(f"dispense {L.DAY_TAGS[i]}", landed=new, turns=turn + 1, ok=ok)
                snap(f"day-{i}-{L.DAY_TAGS[i]}")
                for q in reversed(well["approach"]):
                    move(q, speed=20)
                last = well["approach"][0] if well["approach"] else well["q"]
            move(b["pour"][-1], speed=20)
            for q in reversed(b["pour"][:-1]):
                move(q, speed=25)
            step(1.5)
            for name in ("CLEAR", "BACK", "LIFT", "GRASP"):
                move(pick[name], speed=20)
            set_fingers(0.04)
            step(1.0)
            for name in ("PRE", "OUT"):
                move(pick[name])
            seat_err = float(np.linalg.norm(pos(vial) - np.array(L.bottle_position(letter))))
            result["bottles"][letter]["returned_error_mm"] = round(1000 * seat_err, 1)
            mark(f"return {letter}", seat_error_mm=round(1000 * seat_err, 1))
            move([pick["OUT"][0] - 70, *pick["OUT"][1:]])
            move(plan["side"])
        move(plan["home"])
    except Failed as error:
        result["failure"] = str(error)
        mark("failed", reason=str(error))
    step(1.0)
    snap("99-end")
    result["wells"] = {L.DAY_TAGS[i]: in_well(i) for i in range(7)}
    expected = {L.DAY_TAGS[i]: k for i, k in enumerate(args.schedule)}
    result["passed"] = "failure" not in result and all(
        len(v) == 1 and v[0].startswith(f"tablet-{expected[d].lower()}-") for d, v in result["wells"].items() if d in expected)
    result["steps"] = log
    result["wall_s"] = round(time.monotonic() - t0, 1)
    (args.out / "report.json").write_text(json.dumps(result, indent=1))
    print("LOCAL POUR", json.dumps({k: result[k] for k in ("passed", "wells", "bottles", "wall_s")}
                                   | ({"failure": result["failure"]} if "failure" in result else {})), flush=True)
    timeline.stop()


try:
    main()
finally:
    app.close()
