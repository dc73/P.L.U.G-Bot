"""Scripted pick and pour for the four-bottle Isaac Sim workcell."""

import json
from math import atan2, degrees

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

GRASP_DEPTH = 0.077
SIDE_GRASP = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])


def run_bottle(stage, letter, q, forward, solve, move, fingers, step, *, pick_only,
               operations, save_checkpoint):
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics

    root = f"/World/Bottle_{letter}"
    vial = UsdGeom.Xformable(stage.GetPrimAtPath(f"{root}/Links/vial"))
    robot = {prim.GetName(): UsdGeom.Xformable(prim)
             for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Franka"))
             if prim.GetName() in {"panda_hand", "panda_leftfinger", "panda_rightfinger"}}
    tablets = [UsdGeom.Xformable(stage.GetPrimAtPath(f"{root}/Links/pill_{i:02d}"))
               for i in range(1, 7)]
    time = Usd.TimeCode.Default()
    held_band_in_hand = None
    door = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Cabinet/Links/door"))
    door_contacts = set()

    def world(xform):
        return xform.ComputeLocalToWorldTransform(time)

    def position(xform):
        return np.asarray(world(xform).ExtractTranslation())

    def grip(opened):
        positions = [0.040] if opened else np.linspace(0.040, 0.005, 10)
        for target in positions:
            for finger in fingers:
                finger.Set(float(target))
            step(0.05)
        step(0.30)
        operations.append({"gripper": "open" if opened else "grab"})

    def travel(label, target, rotation, *, segments=8):
        nonlocal q
        target = np.asarray(target)
        origin = forward(q)
        start = origin[:3, 3] + origin[:3, 2] * GRASP_DEPTH
        turns = Slerp([0, 1], Rotation.from_matrix([origin[:3, :3], rotation]))
        waypoints = []
        candidate = q
        for fraction in np.linspace(0, 1, segments + 1)[1:]:
            orientation = turns(fraction).as_matrix()
            tip = start + fraction * (target - start)
            palm = tip - orientation[:, 2] * GRASP_DEPTH
            candidate, error = solve(palm, orientation, candidate)
            if np.linalg.norm(error[:3]) > 0.005 or np.linalg.norm(error[3:]) > 0.015:
                raise RuntimeError(f"{label}: unreachable scripted waypoint at {fraction:.0%}")
            waypoints.append(candidate)
        print(json.dumps({"movement": label, "target_m": target.tolist()}), flush=True)
        for destination in waypoints:
            move(q, destination, 0.12)
            q = destination
        step(0.30)
        normal = world(door).TransformDir(Gf.Vec3d(1, 0, 0))
        if -degrees(atan2(normal[1], normal[0])) < 70:
            raise RuntimeError(f"{label}: cabinet door moved into the working area")
        if door_contacts:
            raise RuntimeError(f"{label}: contact with the cabinet door by {sorted(door_contacts)}")
        palm_tf = forward(q)
        _, _, twist = Rotation.from_matrix(palm_tf[:3, :3]).as_euler("ZYZ", degrees=True)
        operations.append({
            "movement": label,
            "palm": dict(zip(("x", "y", "z", "o_x", "o_y", "o_z", "theta"),
                             [*(palm_tf[:3, 3] * 1000), *palm_tf[:3, 2], twist])),
            "joints_deg": np.rad2deg(waypoints).tolist(),
        })

    def verify_held(label, max_distance=0.035):
        # The vial's origin is its base. Check its grasp band against the TCP.
        band = np.asarray(world(vial).Transform(Gf.Vec3d(0, 0, 0.074)))
        expected = np.asarray(world(robot["panda_hand"]).Transform(held_band_in_hand))
        error = float(np.linalg.norm(expected - band))
        print(json.dumps({"stage": label, "bottle_base_m": position(vial).tolist(),
                          "grasp_error_m": error}), flush=True)
        if error > max_distance:
            raise RuntimeError(f"{label}: bottle did not follow the gripper")

    grip(True)
    wrist = forward(q)
    retreat = Rotation.from_euler("z", 25, degrees=True).as_matrix() @ wrist[:3, :3]
    travel("clear the left edge of the open door", (0.145, 0.330, 0.955), retreat)

    def watch_door(headers, _data):
        for header in headers:
            if header.num_contact_data:
                paths = [PhysicsSchemaTools.intToSdfPath(body) for body in (header.actor0, header.actor1)]
                if door.GetPath() in paths:
                    door_contacts.update(p.name for p in paths if str(p).startswith("/World/Franka/"))

    monitor = get_physx_simulation_interface().subscribe_contact_report_events(watch_door)
    travel("move outside the door sweep", (0.115, 0.330, 0.965), retreat)
    travel("retreat past the door swing", (0.115, 0.180, 0.965), retreat)
    travel("cross to the shelf approach", (0.28, 0.065, 0.93), SIDE_GRASP)

    start = position(vial)
    x, y, z = start
    bottle_grasp = Rotation.from_euler("z", 34, degrees=True).as_matrix() @ SIDE_GRASP
    travel("align with bottle", (0.46, y, z + 0.074), bottle_grasp)
    travel("approach bottle", (x, y, z + 0.074), bottle_grasp)
    save_checkpoint("approach")
    print(json.dumps({"stage": "approach measured",
                      "arm_m": {name: position(part).tolist() for name, part in robot.items()},
                      "bottle_base_m": position(vial).tolist()}), flush=True)
    contacts = set()
    finger_paths = {robot[name].GetPath() for name in ("panda_leftfinger", "panda_rightfinger")}

    def on_contacts(headers, _data):
        for header in headers:
            if header.num_contact_data:
                pair = {PhysicsSchemaTools.intToSdfPath(body) for body in (header.actor0, header.actor1)}
                if vial.GetPath() in pair:
                    contacts.update(pair & finger_paths)

    observation = get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
    grip(False)
    observation = None
    print(json.dumps({"stage": "close fingers",
                      "arm_m": {name: position(part).tolist() for name, part in robot.items()},
                      "bottle_base_m": position(vial).tolist(),
                      "fingers_in_contact": len(contacts)}), flush=True)
    if contacts != finger_paths:
        raise RuntimeError("Both fingers must touch the vial before lifting")
    # Model a secure simulated grasp after bilateral contact. Preserve the
    # measured pose, so creating the constraint cannot move the vial.
    hand = robot["panda_hand"]
    relative = world(vial) * world(hand).GetInverse()
    held_band_in_hand = relative.Transform(Gf.Vec3d(0, 0, 0.074))
    grasp = UsdPhysics.FixedJoint.Define(stage, "/World/BottleGrasp")
    grasp.CreateBody0Rel().SetTargets([hand.GetPath()])
    grasp.CreateBody1Rel().SetTargets([vial.GetPath()])
    grasp.CreateLocalPos0Attr().Set(Gf.Vec3f(relative.ExtractTranslation()))
    grasp.CreateLocalRot0Attr().Set(Gf.Quatf(relative.ExtractRotationQuat()))
    grasp.CreateExcludeFromArticulationAttr().Set(True)
    # The motor remains closed. Filter finger–vial collisions while latched
    # so the closing drive and the grasp constraint do not fight each other.
    filtered = UsdPhysics.FilteredPairsAPI.Apply(vial.GetPrim()).CreateFilteredPairsRel()
    filtered.SetTargets(sorted(finger_paths))
    print(json.dumps({"stage": "grasp", "simulation_grasp_constraint": True}), flush=True)
    step(0.15)
    travel("lift bottle off shelf", (x, y, z + 0.098), bottle_grasp, segments=4)
    verify_held("lift bottle", max_distance=0.023)
    travel("extract bottle from cabinet", (0.44, y, z + 0.098), bottle_grasp)
    verify_held("extract bottle")
    if position(vial)[0] >= 0.52 or position(vial)[2] <= z + 0.012:
        raise RuntimeError("Bottle stayed inside the cabinet or fell")
    operations.append({"check": "extracted"})
    save_checkpoint("extracted")
    if pick_only:
        return

    hopper = UsdGeom.Xformable(stage.GetPrimAtPath("/World/DockedHopper/Links/hopper_shell"))
    hx, hy, hz = position(hopper)
    rim = hz + 0.12
    upright = (hx, hy, rim + 0.10)
    travel("carry bottle over dispenser", upright, bottle_grasp)
    verify_held("carry over dispenser")
    neck_world = world(vial).Transform(Gf.Vec3d(0, 0, 0.108))
    neck_in_hand = np.asarray(world(robot["panda_hand"]).GetInverse().Transform(neck_world))
    # Keep the measured neck over the inlet as the vial turns upside down.
    direction = -1 if q[-1] > 0 else 1
    for tilt in (35, 70, 105, 145, 175):
        rotation = Rotation.from_euler("z", direction * tilt, degrees=True).as_matrix()
        orientation = bottle_grasp @ rotation
        neck_offset = orientation @ (neck_in_hand - np.array([0.0, 0.0, GRASP_DEPTH]))
        tcp = np.array([hx, hy, rim + (0.09 if tilt < 105 else 0.052)]) - neck_offset
        travel(f"tip bottle to {tilt} degrees", tcp, orientation, segments=5)
        verify_held("tilt bottle")
    step(1.35)
    points = np.asarray([position(tablet) for tablet in tablets])
    loaded = np.hypot(points[:, 0] - hx, points[:, 1] - hy) < 0.034
    loaded &= (points[:, 2] > hz + 0.035) & (points[:, 2] < rim + 0.01)
    print(json.dumps({"stage": "pour", "tablets_in_dispenser": int(loaded.sum()),
                      "tablet_positions_m": points.tolist()}), flush=True)
    if not loaded.any():
        raise RuntimeError("No tablet entered the supplied dispenser")
    operations.append({"check": "loaded"})
    save_checkpoint("loaded")

    # The first well is centered directly below the outlet at the dock.
    # Keep the bottle clear while the supplied roller indexes once.
    joint = stage.GetPrimAtPath("/World/DockedHopper/Joints/roller_joint")
    roller = UsdPhysics.DriveAPI.Get(joint, "angular")
    for angle in range(3, 181, 3):
        roller.GetTargetPositionAttr().Set(float(angle))
        step(0.05)
    step(0.60)
    points = np.asarray([position(tablet) for tablet in tablets])
    landed = (np.abs(points[:, 0] - hx) < 0.016)
    landed &= (np.abs(points[:, 1] - hy) < 0.012)
    landed &= (points[:, 2] > 0.752) & (points[:, 2] < 0.762)
    print(json.dumps({"stage": "dispense to Monday", "tablets_in_well": int(landed.sum()),
                      "tablet_positions_m": points.tolist(), "passed": int(landed.sum()) == 1}),
          flush=True)
    if int(landed.sum()) != 1:
        raise RuntimeError("Expected exactly one tablet in the first well")
    operations.append({"check": "dispense"})
    save_checkpoint("dispensed")
    roller.GetTargetPositionAttr().Set(0.0)
