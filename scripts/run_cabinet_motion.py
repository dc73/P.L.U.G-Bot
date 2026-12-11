"""Exercise the Franka cabinet grasp and pull in local Isaac Sim."""

import argparse
import json
import traceback
from math import atan2, degrees
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "assets/pill-station/build/cabinet-workcell.usda"
FRANKA = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/"
    "Isaac/IsaacLab/Robots/FrankaEmika/franka_panda.usda"
)
BASE = (-0.18, -0.19, 0.75)
HOME = (0, -20, 0, -125, 0, 105, 35)
CONTACT_DEPTH = 0.093


def transform(position, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def joint_frame(joint, side):
    pos = getattr(joint, f"GetLocalPos{side}Attr")().Get()
    quat = getattr(joint, f"GetLocalRot{side}Attr")().Get()
    rotation = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])
    return transform(pos, rotation.as_matrix())


def skew(vector):
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def handle_targets(hinge, closed_handle, angle):
    rotation = Rotation.from_euler("z", -angle).as_matrix()
    # Keep the fingers vertical. Let wrist yaw lag slightly so its approach
    # stays within the Panda's limits near the end of the door swing.
    wrist_yaw = Rotation.from_euler("z", -0.8 * angle).as_matrix()
    hand = wrist_yaw @ np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    handle = hinge + rotation @ (closed_handle - hinge)
    return handle, hand


def kinematics(joints, hand_offset, base):
    frames = []
    lower = []
    upper = []
    for joint in joints:
        axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
        frames.append((joint_frame(joint, 0), axis, np.linalg.inv(joint_frame(joint, 1))))
        lower.append(np.deg2rad(joint.GetLowerLimitAttr().Get()) + 0.02)
        upper.append(np.deg2rad(joint.GetUpperLimitAttr().Get()) - 0.02)
    def forward(q, jacobian=False):
        pose = transform(base, np.eye(3))
        origins, axes = [], []
        for value, (parent, axis, child) in zip(q, frames):
            pose = pose @ parent
            if jacobian:
                origins.append(pose[:3, 3])
                axes.append(pose[:3, :3] @ axis)
            r = Rotation.from_rotvec(value * axis).as_matrix()
            pose = pose @ transform((0, 0, 0), r) @ child
        pose = pose @ hand_offset
        if jacobian:
            linear = np.cross(axes, pose[:3, 3] - origins).T
            return pose, linear, np.array(axes).T
        return pose

    def solve(goal, hand, seed):
        def residual(q):
            actual = forward(q)
            rotation = Rotation.from_matrix(hand.T @ actual[:3, :3])
            return np.r_[actual[:3, 3] - goal, 0.20 * rotation.as_rotvec()]

        def derivative(q):
            actual, linear, angular = forward(q, jacobian=True)
            v = Rotation.from_matrix(hand.T @ actual[:3, :3]).as_rotvec()
            length = np.linalg.norm(v)
            cross = skew(v)
            coefficient = (1 / 12 if length < 1e-5 else
                           (1 - length / (2 * np.tan(length / 2))) / length**2)
            inverse_left = np.eye(3) - cross / 2 + coefficient * cross @ cross
            return np.vstack((linear, 0.20 * inverse_left @ hand.T @ angular))

        solution = least_squares(residual, seed, jac=derivative, bounds=(lower, upper),
                                 max_nfev=115, gtol=1e-7)
        return solution.x, residual(solution.x)

    return forward, solve, lower, upper


def plan(joints, hand_offset, base, hinge, closed_handle, max_angle):
    forward, solve, lower, upper = kinematics(joints, hand_offset, base)
    targets = [(0, 0.105), (0, 0.045), (0, 0)]
    targets.extend((np.deg2rad(angle), 0) for angle in range(3, max_angle + 1, 3))
    home = np.deg2rad(HOME)
    generator = np.random.default_rng(41)
    seeds = [home, *generator.uniform(lower, upper, size=(12, 7))]
    best_count = 0
    for flip in (False, True):
        for seed in seeds:
            waypoints = []
            for angle, approach in targets:
                handle, hand = handle_targets(hinge, closed_handle, angle)
                if flip:
                    hand = hand @ np.diag([-1, -1, 1])
                goal = handle - hand[:, 2] * (CONTACT_DEPTH + approach)

                solution, errors = solve(goal, hand, seed)
                if np.linalg.norm(errors[:3]) > 0.004 or np.linalg.norm(errors[3:]) > 0.012:
                    break
                if waypoints and np.max(np.abs(solution - seed)) > 0.50:
                    break
                seed = solution
                waypoints.append(seed)
            if len(waypoints) == len(targets):
                return waypoints, forward
            best_count = max(best_count, len(waypoints))
    raise RuntimeError(f"Found {best_count}/{len(targets)} continuous handle waypoints")


def main():
    from isaacsim import SimulationApp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--approach-only", action="store_true",
                        help="Check handle approach and finger closure without pulling")
    parser.add_argument("--door-path", type=Path, help="Reuse a verified cabinet joint path")
    parser.add_argument("--bottle", choices="ABCD", help="Continue with a scripted bottle pickup")
    parser.add_argument("--pick-only", action="store_true", help="Stop after verifying extraction")
    parser.add_argument("--bottle-path-out", type=Path, help="Save the last completed bottle checkpoint")
    parser.add_argument("--joint-path", type=Path, help="Save the planned joint path in degrees")
    args = parser.parse_args()
    app = SimulationApp({"headless": not args.gui, "multi_gpu": False, "width": 900,
                         "height": 540, "renderer": "RayTracedLighting"})
    try:
        run(app, args)
    except Exception:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()


def run(app, args):
    import omni.timeline
    import omni.usd
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    context = omni.usd.get_context()
    if not context.open_stage(str(STAGE)):
        raise RuntimeError(f"Could not open {STAGE}")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.SetEndTimeCode(3600)
    physics = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/Physics"))
    physics.CreateGpuFoundLostAggregatePairsCapacityAttr().Set(4096)
    physics.CreateGpuTotalAggregatePairsCapacityAttr().Set(4096)
    franka = UsdGeom.Xform.Define(stage, "/World/Franka")
    franka.GetPrim().GetReferences().AddReference(FRANKA)
    franka.AddTranslateOp().Set(Gf.Vec3d(*BASE))
    arm = {p.GetName(): p for p in Usd.PrimRange(franka.GetPrim())}
    links = [UsdPhysics.RevoluteJoint(arm[f"panda_joint{i}"]) for i in range(1, 8)]
    xforms = UsdGeom.XformCache()
    hand_world = xforms.GetLocalToWorldTransform(arm["panda_hand"])
    wrist_world = xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(links[-1].GetBody1Rel().GetTargets()[0]))
    hand_offset = np.asarray(hand_world * wrist_world.GetInverse()).T
    print("Franka asset and joint frames loaded", flush=True)
    hinge = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/World/Cabinet/Joints/cabinet_hinge"))
    door_path = hinge.GetBody1Rel().GetTargets()[0]
    door = UsdGeom.Xformable(stage.GetPrimAtPath(door_path))
    initial_door = door.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pivot = np.asarray(initial_door.ExtractTranslation())
    handle = np.asarray(initial_door.Transform(Gf.Vec3d(-0.041, -0.330, 0)))
    max_angle = 0 if args.approach_only else 75
    if args.door_path:
        recorded = json.loads(args.door_path.read_text())
        waypoints = np.deg2rad(recorded["approach"] + ([] if args.approach_only else recorded["pull"]))
        forward, _, _, _ = kinematics(links, hand_offset, BASE)
    else:
        waypoints, forward = plan(links, hand_offset, BASE, pivot, handle, max_angle)
    print(f"Planned {len(waypoints)} Franka waypoints with {max_angle}° of pull", flush=True)
    if args.joint_path:
        final_approach = forward(waypoints[2])[:3, 3] - BASE
        args.joint_path.write_text(json.dumps({
            "home": HOME,
            "approach": np.rad2deg(waypoints[:3]).tolist(),
            "pull": np.rad2deg(waypoints[3:]).tolist(),
            "hand_target_mm": (final_approach * 1000).tolist(),
        }, indent=2) + "\n")
    if args.plan_only:
        return

    def drive(prim, kind, stiffness, damping, force):
        actuator = UsdPhysics.DriveAPI.Apply(prim, kind)
        actuator.CreateStiffnessAttr().Set(stiffness)
        actuator.CreateDampingAttr().Set(damping)
        actuator.CreateMaxForceAttr().Set(force)
        return actuator.CreateTargetPositionAttr()

    motors = [drive(j.GetPrim(), "angular", 1000, 80, 87 if i < 4 else 12)
              for i, j in enumerate(links)]
    fingers = [drive(arm[f"panda_finger_joint{i}"], "linear", 800, 25, 35)
               for i in (1, 2)]
    if args.bottle:
        vial = stage.GetPrimAtPath(f"/World/Bottle_{args.bottle}/Links/vial")
        PhysxSchema.PhysxContactReportAPI.Apply(vial).CreateThresholdAttr().Set(0.0)
        PhysxSchema.PhysxContactReportAPI.Apply(door.GetPrim()).CreateThresholdAttr().Set(0.0)
        for number in range(1, 7):
            tablet = stage.GetPrimAtPath(f"/World/Bottle_{args.bottle}/Links/pill_{number:02d}")
            dynamics = PhysxSchema.PhysxRigidBodyAPI.Apply(tablet)
            dynamics.CreateMaxDepenetrationVelocityAttr().Set(0.25)
            dynamics.CreateMaxLinearVelocityAttr().Set(1.2)
    for finger in fingers:
        finger.Set(0.04)
    for motor, value in zip(motors, HOME):
        motor.Set(float(value))
    if args.gui:
        set_camera_view(eye=[-0.35, -0.78, 1.52], target=[0.38, 0.06, 0.94])

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    stage_time = timeline.get_current_time()

    def step(seconds):
        nonlocal stage_time
        end = stage_time + seconds
        timeout = monotonic() + 30
        while timeline.get_current_time() < end:
            if not app.is_running() or monotonic() >= timeout:
                raise RuntimeError("Isaac timeline stopped advancing")
            app.update()
        stage_time = timeline.get_current_time()

    def move(previous, destination, duration):
        for fraction in np.linspace(0, 1, max(2, int(duration * 30)) + 1)[1:]:
            for motor, value in zip(motors, np.rad2deg(previous + fraction * (destination - previous))):
                motor.Set(float(value))
            step(1 / 30)

    step(1)
    previous = np.deg2rad(HOME)
    for i, waypoint in enumerate(waypoints):
        move(previous, waypoint, (2.0, 0.7, 0.7)[i] if i < 3 else 0.12)
        previous = waypoint
        if i == 2:
            step(0.4)
            hand_tf = UsdGeom.Xformable(arm["panda_hand"]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            actual = hand_tf.Transform(Gf.Vec3d(0, 0, CONTACT_DEPTH))
            print(json.dumps({"handle_error_m": float(np.linalg.norm(np.asarray(actual) - handle)),
                              "ik_hand_xyz": forward(waypoint)[:3, 3].tolist(),
                              "measured_hand_xyz": list(hand_tf.ExtractTranslation())}), flush=True)
            if np.linalg.norm(np.asarray(actual) - handle) > 0.020:
                raise RuntimeError("Franka missed the pre-grasp handle position")
            for finger in fingers:
                finger.Set(0)
            step(0.44)

    if args.approach_only:
        for finger in fingers:
            finger.Set(0.04)
        step(0.4)
        return

    direction = door.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(1, 0, 0))
    angle = -degrees(atan2(direction[1], direction[0]))
    print(json.dumps({"door_angle_deg": round(angle, 2), "passed": angle >= 70}), flush=True)
    if angle < 70:
        raise RuntimeError("Franka pull did not open the cabinet to 70°")
    if args.bottle:
        hold = drive(hinge.GetPrim(), "angular", 2.0, 0.25, 4.0)
        hold.Set(angle)
        pad = UsdShade.Material.Define(stage, "/World/BottleGraspMaterial")
        friction = UsdPhysics.MaterialAPI.Apply(pad.GetPrim())
        friction.CreateStaticFrictionAttr().Set(1.6)
        friction.CreateDynamicFrictionAttr().Set(1.3)
        for name in ("panda_leftfinger", "panda_rightfinger"):
            for prim in Usd.PrimRange(arm[name]):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(pad, materialPurpose="physics")

        from bottle_motion import run_bottle

        forward, solve, _, _ = kinematics(links, hand_offset, BASE)
        operations = []

        def save_checkpoint(stage_name):
            if args.bottle_path_out:
                args.bottle_path_out.write_text(json.dumps({
                    "bottle": args.bottle,
                    "completed": stage_name,
                    "operations": operations,
                }, indent=2) + "\n")

        run_bottle(stage, args.bottle, previous, forward, solve, move, fingers, step,
                   pick_only=args.pick_only, operations=operations, save_checkpoint=save_checkpoint)
    if args.gui:
        timeline.pause()
        while app.is_running():
            app.update()


if __name__ == "__main__":
    main()
