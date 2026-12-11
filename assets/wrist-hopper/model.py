"""Pill hopper on a Franka Panda, on a 5 inch side plate.

The asset frame is panda_hand. +Z is the gripper approach. Fingers open in Y.
A flat adapter plate, 5 inches long, bolts to the flange and runs forward
beside the fingers. At the far end the hopper is turned 90 degrees, so the
mouth faces across toward the gripper (-X). A bottle in the fingers pours
sideways into that opening. The hopper body continues out along +X.

The Panda flange is ISO 9409-1-A50 (4x M6 on a 50 mm circle). The hand joint
yaws -45 degrees, so those holes land on the hand's +X and +Y axes. The
plate foot uses that pattern. The saddle bolts are 1/4-20.

A pocketed roller sits past the mouth. Four pockets, one quarter-turn per
tablet. The shroud keeps a tablet in its pocket until the chute. Tablets are
8 mm spheres. The funnel throat and the chute each pass one tablet and not
two. place_in is omitted. No liquid is modeled.
"""

from __future__ import annotations

import math

import cadquery as cq

from sdk import (
    ArticulatedObject,
    ArticulationType,
    AssetContext,
    BaseMode,
    Box,
    Cylinder,
    Inertial,
    JointDrive,
    MotionLimits,
    MotionProperties,
    Origin,
    PhysxJointFriction,
    RigidBodyProperties,
    Sphere,
    TestContext,
    TestReport,
    estimate_mass_from_density,
    mesh_from_cadquery,
)

# Metres. One quarter-turn of the roller releases one tablet.
PILL_R = 0.004
POCKETS = 4
DISPENSE_RAD = math.tau / POCKETS

WHEEL_R = 0.020
WHEEL_W = 0.012
AXLE_R = 0.0025
AXLE_HALF = 0.0095
POCKET_R = 0.0052
POCKET_CR = 0.0162
SEATED_OUTER_R = POCKET_CR + PILL_R

SHROUD_IR = 0.0216
SHROUD_OR = 0.0248
SHROUD_HALF_Y = 0.0085
CAP_T = 0.0022
AXLE_HOLE_R = 0.006
WHEEL_Z = 0.056

HOPPER_IR = 0.032
HOPPER_OR = 0.036
HOPPER_Z0 = 0.094
HOPPER_H = 0.080
SHELF_Z = 0.112

# 100 mm opening. Common pill-bottle mouths (about 20 mm to 80 mm) fit.
MOUTH_IR = 0.050
MOUTH_WALL = 0.005
FLARE_H = 0.030
FLARE_Z0 = HOPPER_Z0 + HOPPER_H - 0.006
MOUTH_FACE_Z = FLARE_Z0 + FLARE_H

THROAT_R = 0.0075  # 15 mm: one 8 mm tablet, not two
CHUTE_IN = 0.012
CHUTE_OUT = 0.018
CHUTE_LEN = 0.034
CHUTE_X0 = 0.022

# panda_hand frame. TCP is the official panda_hand_tcp offset.
TCP_Z = 0.1034
# Flat plate, 5 inches from the flange face to the mouth.
PLATE_LEN = 5.0 * 0.0254
PLATE_END_Z = PLATE_LEN
# Mouth center. The opening faces -X, toward the fingers.
MOUTH_X = 0.058

# Flange foot. The hand body occupies +Z, so the foot sits on the link8 side of z=0.
PLATE_T = 0.00635  # 1/4 in
PLATE_Z0 = -PLATE_T
PLATE_R = 0.034
M6_BC_R = 0.025
M6_HOLE_R = 0.0033  # 6.6 mm, M6 clearance

# 1/4-20. Clearance drill is 6.8 mm. Hex head is 7/16 in across flats.
QUARTER_SHANK_D = 0.0254 / 4.0
QUARTER_HOLE_D = 0.0068
QUARTER_HEAD_AF = 0.011112
QUARTER_HEAD_H = 0.004

# Plate sits on +Y, outside the finger sweep and outside the hopper bore.
PLATE_Y0 = 0.062
PLATE_X0 = 0.040
PLATE_X1 = 0.120
# Reservoir band the saddle clamps, in the upright housing frame.
CRADLE_OLD_Z = 0.150
RING_IR = HOPPER_OR - 0.0015
RING_OR = PLATE_Y0 + 0.008
RING_T = 0.010

ABS_DENSITY = 1040.0
ALUMINUM_DENSITY = 2700.0
ROLLER_DENSITY = 1150.0
TABLET_DENSITY = 1200.0

PILL_COUNT = 6


def _hand_point(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Upright housing point to panda_hand: Ry(-90) about the mouth, then place it.

    The mouth faces -X. The hopper axis lies along +X. The mouth center is at
    the end of the 5 inch plate.
    """

    return (MOUTH_X + MOUTH_FACE_Z - z, y, PLATE_END_Z + x)


def _housing_shape() -> cq.Workplane:
    """Hollow hopper, wide mouth, shroud, and single-file chute."""

    shroud = (
        cq.Workplane("XZ")
        .circle(SHROUD_OR)
        .extrude(SHROUD_HALF_Y, both=True)
        .cut(
            cq.Workplane("XZ")
            .circle(SHROUD_IR)
            .extrude(SHROUD_HALF_Y + 0.002, both=True)
        )
        .translate((0.0, 0.0, WHEEL_Z))
    )

    def cap(y_start: float) -> cq.Workplane:
        plate = cq.Workplane("XZ").circle(SHROUD_OR).extrude(CAP_T)
        hole = cq.Workplane("XZ").circle(AXLE_HOLE_R).extrude(CAP_T + 0.001)
        return plate.cut(hole).translate((0.0, y_start, WHEEL_Z))

    caps = cap(SHROUD_HALF_Y).union(cap(-SHROUD_HALF_Y - CAP_T))

    hopper = (
        cq.Workplane("XY")
        .circle(HOPPER_OR)
        .extrude(HOPPER_H)
        .cut(
            cq.Workplane("XY")
            .circle(HOPPER_IR)
            .extrude(HOPPER_H + 0.006)
            .translate((0.0, 0.0, -0.003))
        )
        .translate((0.0, 0.0, HOPPER_Z0))
    )

    funnel_h = 0.024
    funnel_z0 = 0.078
    funnel = (
        cq.Workplane("XY")
        .circle(0.028)
        .workplane(offset=funnel_h)
        .circle(HOPPER_OR)
        .loft(combine=True)
        .translate((0.0, 0.0, funnel_z0))
        .cut(
            cq.Workplane("XY")
            .circle(THROAT_R)
            .workplane(offset=funnel_h + 0.008)
            .circle(HOPPER_IR + 0.001)
            .loft(combine=True)
            .translate((0.0, 0.0, funnel_z0 - 0.002))
        )
    )

    chute = (
        cq.Workplane("YZ")
        .rect(CHUTE_OUT, CHUTE_OUT)
        .extrude(CHUTE_LEN)
        .cut(
            cq.Workplane("YZ")
            .rect(CHUTE_IN, CHUTE_IN)
            .extrude(CHUTE_LEN + 0.008)
            .translate((-0.004, 0.0, 0.0))
        )
        .translate((CHUTE_X0, 0.0, WHEEL_Z))
    )

    cheek = cq.Workplane("XY").box(0.034, 0.010, 0.064)
    cheeks = cheek.translate((-0.002, 0.012, 0.040)).union(
        cheek.translate((-0.002, -0.012, 0.040))
    )
    spine = cq.Workplane("XY").box(0.010, 0.016, 0.090).translate((-0.034, 0.0, 0.086))
    shelf = (
        cq.Workplane("XY")
        .circle(HOPPER_IR + 0.001)
        .extrude(0.003)
        .cut(
            cq.Workplane("XY")
            .circle(0.010)
            .extrude(0.004)
            .translate((0.0, 0.0, -0.0005))
        )
        .translate((0.0, 0.0, SHELF_Z - 0.003))
    )
    flare = (
        cq.Workplane("XY")
        .circle(HOPPER_OR + 0.002)
        .workplane(offset=FLARE_H)
        .circle(MOUTH_IR + MOUTH_WALL)
        .loft(combine=True)
        .translate((0.0, 0.0, FLARE_Z0))
        .cut(
            cq.Workplane("XY")
            .circle(HOPPER_IR - 0.001)
            .workplane(offset=FLARE_H + 0.006)
            .circle(MOUTH_IR)
            .loft(combine=True)
            .translate((0.0, 0.0, FLARE_Z0 - 0.002))
        )
    )

    body = (
        shroud.union(caps)
        .union(hopper)
        .union(funnel)
        .union(chute)
        .union(cheeks)
        .union(spine)
        .union(shelf)
        .union(flare)
    )

    exit_cut = cq.Workplane("XY").box(0.016, 0.010, 0.010).translate(
        (SHROUD_IR + 0.002, 0.0, WHEEL_Z)
    )
    intake_cut = cq.Workplane("XY").box(0.012, 0.010, 0.018).translate(
        (0.0, 0.0, WHEEL_Z + SHROUD_IR)
    )
    upright = body.cut(exit_cut).cut(intake_cut)
    # Ry(-90) about the mouth sends the opening from +Z to -X and the body to +X.
    return upright.rotate((0.0, 0.0, MOUTH_FACE_Z), (0.0, 1.0, MOUTH_FACE_Z), -90).translate(
        (MOUTH_X, 0.0, PLATE_END_Z - MOUTH_FACE_Z)
    )


def _roller_shape() -> cq.Workplane:
    """Urethane roller. Rotated with the shell so the inlet faces the mouth."""

    roller = cq.Workplane("XZ").circle(WHEEL_R).extrude(WHEEL_W / 2.0, both=True)
    axle = cq.Workplane("XZ").circle(AXLE_R).extrude(AXLE_HALF, both=True)
    roller = roller.union(axle)
    for index in range(POCKETS):
        theta = math.radians(45.0 + 90.0 * index)
        center = (
            POCKET_CR * math.cos(theta),
            0.0,
            POCKET_CR * math.sin(theta),
        )
        roller = roller.cut(cq.Workplane("XY").sphere(POCKET_R).translate(center))
    return roller.rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -90)


def _pill_slots() -> list[tuple[float, float, float]]:
    """Six tablets on the shelf, in the panda_hand frame."""

    slots: list[tuple[float, float, float]] = []
    ring_r = 0.018
    for index in range(PILL_COUNT):
        angle = index * math.tau / PILL_COUNT
        slots.append(
            _hand_point(
                ring_r * math.cos(angle),
                ring_r * math.sin(angle),
                SHELF_Z + PILL_R,
            )
        )
    return slots


def _hex_head(across_flats: float, height: float) -> cq.Workplane:
    """Hex prism along +Z. CadQuery's polygon diameter is corner to corner."""

    corner_diameter = across_flats / math.cos(math.pi / 6.0)
    return cq.Workplane("XY").polygon(6, corner_diameter).extrude(height)


def _quarter_bolt(
    junction: tuple[float, float, float], direction: tuple[float, float, float]
) -> cq.Workplane:
    """1/4-20 hex bolt. Head sits opposite ``direction``; shank follows it into the part.

    ``junction`` is the face where the head meets the shank.
    """

    head = _hex_head(QUARTER_HEAD_AF, QUARTER_HEAD_H).translate((0.0, 0.0, -QUARTER_HEAD_H))
    shank = (
        cq.Workplane("XY")
        .circle(QUARTER_SHANK_D / 2.0)
        .extrude(0.016)
        .translate((0.0, 0.0, -0.001))
    )
    bolt = head.union(shank)
    dx, dy, dz = direction
    if abs(dz - 1.0) < 1e-9:
        pass
    elif abs(dz + 1.0) < 1e-9:
        bolt = bolt.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 180)
    elif abs(dx - 1.0) < 1e-9:
        bolt = bolt.rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 90)
    elif abs(dx + 1.0) < 1e-9:
        bolt = bolt.rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -90)
    elif abs(dy - 1.0) < 1e-9:
        bolt = bolt.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -90)
    elif abs(dy + 1.0) < 1e-9:
        bolt = bolt.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 90)
    else:
        raise ValueError(direction)
    return bolt.translate(junction)


def _bracket_shape() -> cq.Workplane:
    """5 inch side plate, flange foot, saddle, and 1/4-20 bolts. One solid."""

    foot = (
        cq.Workplane("XY")
        .circle(PLATE_R)
        .extrude(PLATE_T)
        .translate((0.0, 0.0, PLATE_Z0))
    )
    for angle in (0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0):
        hole = (
            cq.Workplane("XY")
            .circle(M6_HOLE_R)
            .extrude(PLATE_T + 0.004)
            .translate((M6_BC_R * math.cos(angle), M6_BC_R * math.sin(angle), PLATE_Z0 - 0.002))
        )
        foot = foot.cut(hole)

    # Pad in the flange plane from the bolt circle out to the side plate.
    pad = cq.Workplane("XY").box(PLATE_X1 - 0.012, PLATE_Y0 + PLATE_T + 0.016, PLATE_T)
    pad = pad.translate(((PLATE_X1 + 0.020) / 2.0, (PLATE_Y0 + PLATE_T) / 2.0 - 0.004, PLATE_Z0 + PLATE_T / 2.0))

    # 5 inch plate beside the fingers. Thickness is in Y, length is along Z.
    length = PLATE_END_Z - PLATE_Z0
    side = cq.Workplane("XY").box(PLATE_X1 - PLATE_X0, PLATE_T, length)
    side = side.translate(
        ((PLATE_X0 + PLATE_X1) / 2.0, PLATE_Y0 + PLATE_T / 2.0, PLATE_Z0 + length / 2.0)
    )

    cradle_x = MOUTH_X + MOUTH_FACE_Z - CRADLE_OLD_Z
    ring = (
        cq.Workplane("YZ")
        .circle(RING_OR)
        .extrude(RING_T)
        .cut(
            cq.Workplane("YZ")
            .circle(RING_IR)
            .extrude(RING_T + 0.004)
            .translate((-0.002, 0.0, 0.0))
        )
        .translate((cradle_x - RING_T / 2.0, 0.0, PLATE_END_Z))
    )

    body = foot.union(pad).union(side).union(ring)

    bolts: cq.Workplane | None = None
    for z_off in (-0.012, 0.012):
        junction = (cradle_x, PLATE_Y0 + PLATE_T / 2.0, PLATE_END_Z + z_off)
        bolt = _quarter_bolt(junction, (0.0, -1.0, 0.0))
        bolts = bolt if bolts is None else bolts.union(bolt)

    return body.union(bolts)


def _mass_from_shape(
    shape: cq.Workplane, density: float
) -> tuple[float, tuple[float, float, float], tuple[float, float, float]]:
    solid = shape.val()
    volume = float(solid.Volume())
    center = solid.Center()
    box = solid.BoundingBox()
    mass = volume * density
    com = (float(center.x), float(center.y), float(center.z))
    size = (float(box.xlen), float(box.ylen), float(box.zlen))
    return mass, com, size


def build_object_model() -> ArticulatedObject:
    assets = AssetContext.from_script(__file__)
    model = ArticulatedObject(
        name="pill_hopper",
        assets=assets,
        base_mode=BaseMode.FLOATING,
    )
    model.meta["mode"] = "articulated"
    model.rotational_symmetry(1)

    model.physics_material(
        "aluminum",
        static_friction=0.40,
        dynamic_friction=0.30,
        restitution=0.05,
        density=ALUMINUM_DENSITY,
    )
    model.physics_material(
        "abs",
        static_friction=0.45,
        dynamic_friction=0.32,
        restitution=0.08,
        density=ABS_DENSITY,
    )
    model.physics_material(
        "urethane",
        static_friction=0.95,
        dynamic_friction=0.75,
        restitution=0.15,
        density=ROLLER_DENSITY,
    )
    model.physics_material(
        "tablet",
        static_friction=0.50,
        dynamic_friction=0.35,
        restitution=0.04,
        density=TABLET_DENSITY,
    )

    bracket_finish = model.material(
        "bracket_aluminum", rgba=(0.72, 0.74, 0.76, 1.0), metallic=0.85, roughness=0.35
    )
    housing_finish = model.material("hopper_black", rgba=(0.12, 0.13, 0.14, 1.0), roughness=0.55)
    roller_finish = model.material("roller_orange", rgba=(0.92, 0.42, 0.08, 1.0), roughness=0.45)
    tablet_finish = model.material("tablet_white", rgba=(0.94, 0.94, 0.90, 1.0), roughness=0.40)

    bracket_cq = _bracket_shape()
    bracket_mass, bracket_com, bracket_size = _mass_from_shape(bracket_cq, ALUMINUM_DENSITY)
    bracket = model.part(
        "gripper_bracket",
        inertial=Inertial.from_geometry(
            Box(bracket_size),
            mass=bracket_mass,
            origin=Origin(xyz=bracket_com),
        ),
        rigid_body=RigidBodyProperties(physics_material="aluminum"),
    )
    bracket.visual(
        mesh_from_cadquery(bracket_cq, "gripper_bracket", assets=assets),
        material=bracket_finish,
        name="bracket_shell",
    )

    housing_cq = _housing_shape()
    housing_mass, housing_com, housing_size = _mass_from_shape(housing_cq, ABS_DENSITY)
    housing = model.part(
        "hopper",
        inertial=Inertial.from_geometry(
            Box(housing_size),
            mass=housing_mass,
            origin=Origin(xyz=housing_com),
        ),
        rigid_body=RigidBodyProperties(physics_material="abs"),
    )
    housing.visual(
        mesh_from_cadquery(housing_cq, "hopper_shell", assets=assets),
        material=housing_finish,
        name="hopper_shell",
    )

    roller_cq = _roller_shape()
    roller_mass, _, _ = _mass_from_shape(roller_cq, ROLLER_DENSITY)
    roller_proxy = Cylinder(WHEEL_R, WHEEL_W)
    roller = model.part(
        "feeder_roller",
        inertial=Inertial.from_geometry(
            roller_proxy,
            mass=roller_mass,
            origin=Origin(rpy=(-math.pi / 2.0, 0.0, 0.0)),
        ),
        rigid_body=RigidBodyProperties(
            physics_material="urethane",
            collision_approximation="convexDecomposition",
        ),
    )
    roller.visual(
        mesh_from_cadquery(roller_cq, "feeder_roller", assets=assets),
        material=roller_finish,
        name="feeder_roller",
    )

    model.articulation(
        "bracket_to_hopper",
        ArticulationType.FIXED,
        bracket,
        housing,
    )

    wheel_xyz = _hand_point(0.0, 0.0, WHEEL_Z)
    # Housing and roller are both turned -90 deg about Y, so the axle stays +Y.
    # Positive rotation carries a pocket from the mouth-side inlet to the chute.
    roller_effort = 0.20
    model.articulation(
        "feeder_roller",
        ArticulationType.REVOLUTE,
        housing,
        roller,
        origin=Origin(xyz=wheel_xyz),
        axis=(0.0, 1.0, 0.0),
        motion_limits=MotionLimits(
            effort=roller_effort,
            velocity=8.0,
            lower=-4.0 * math.pi,
            upper=4.0 * math.pi,
        ),
        motion_properties=MotionProperties(damping=0.0, friction=0.008),
        physx_joint_resistance=PhysxJointFriction.from_breakaway_effort(
            0.008, dynamic_ratio=0.7
        ),
        # The bracket and shell are hundreds of times the roller inertia.
        # Armature here is joint-axis inertia so PhysX can drive the wheel.
        physx_armature=1.2e-4,
        drive=JointDrive(
            mode="force",
            target_velocity=0.0,
            stiffness=0.0,
            damping=0.02,
            max_force=roller_effort,
        ),
        meta={"gravity_hold": False},
    )

    pill_shape = Sphere(PILL_R)
    pill_mass = estimate_mass_from_density(pill_shape, TABLET_DENSITY)
    for index, xyz in enumerate(_pill_slots(), start=1):
        pill = model.part(
            f"pill_{index:02d}",
            inertial=Inertial.from_geometry(pill_shape, mass=pill_mass),
            rigid_body=RigidBodyProperties(physics_material="tablet"),
        )
        pill.visual(pill_shape, material=tablet_finish, name="tablet")
        # Parent is the bracket, not the hopper, so tablets collide with the shell.
        model.articulation(
            f"pill_{index:02d}_seat",
            ArticulationType.FLOATING,
            bracket,
            pill,
            origin=Origin(xyz=xyz),
        )

    model.mount(
        "gripper_bracket",
        reason="fixed to panda_hand; M6 into the Panda flange, 1/4-20 through the saddle",
    )
    model.interaction(
        "carry_bracket",
        "pick",
        bracket,
        point=((PLATE_X0 + PLATE_X1) / 2.0, PLATE_Y0 + PLATE_T, PLATE_LEN / 2.0),
        approach=(0.0, 1.0, 0.0),
        closing=(0.0, 0.0, 1.0),
        width=0.04,
    )
    model.interaction(
        "dispense_one_pill",
        "turn",
        roller,
        point=(0.0, AXLE_HALF, 0.0),
        approach=(0.0, 1.0, 0.0),
        joint="feeder_roller",
        target=DISPENSE_RAD,
    )
    model.action_tests("joint_sweep", "open_close")
    return model


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    ctx.allow_overlap(
        "gripper_bracket",
        "hopper",
        reason="saddle ring clamps onto the hopper wall",
    )
    ctx.allow_overlap(
        "hopper",
        "feeder_roller",
        reason="roller axle seats in the shroud bearing cheeks",
    )
    for index in range(1, PILL_COUNT + 1):
        ctx.allow_overlap(
            "hopper",
            f"pill_{index:02d}",
            reason="tablet rests on the singulator shelf",
        )

    throat_diameter = 2.0 * THROAT_R
    ctx.check(
        "throat passes one tablet only",
        throat_diameter > 2.0 * PILL_R and throat_diameter < 4.0 * PILL_R,
    )
    ctx.check(
        "chute passes one tablet only",
        CHUTE_IN > 2.0 * PILL_R and CHUTE_IN < 4.0 * PILL_R,
    )
    ctx.check(
        "shroud retains a seated tablet",
        SHROUD_IR > SEATED_OUTER_R and SHROUD_IR < SEATED_OUTER_R + 2.0 * PILL_R,
    )
    ctx.check(
        "quarter turn is one pocket",
        abs(DISPENSE_RAD - math.pi / 2.0) < 1e-9 and POCKETS == 4,
    )
    ctx.check(
        "adapter plate is 5 inches long",
        abs(PLATE_LEN - 5.0 * 0.0254) < 1e-9 and PLATE_END_Z > TCP_Z,
    )
    ctx.check(
        "mouth accepts bottle mouths up to 90 mm",
        MOUTH_IR >= 0.045 and MOUTH_IR <= 0.055,
    )
    ctx.check(
        "quarter-inch clearance hole clears a 1/4-20 shank",
        QUARTER_HOLE_D > QUARTER_SHANK_D and QUARTER_HOLE_D < 0.008,
    )
    ctx.check(
        "plate stays outside the open fingers",
        PLATE_Y0 > 0.050,
    )

    bracket_bounds = ctx.part_world_aabb("gripper_bracket")
    hopper_bounds = ctx.part_world_aabb("hopper")
    ctx.check(
        "adapter plate runs from the flange to the mouth",
        bracket_bounds is not None
        and bracket_bounds[0][2] < 0.0
        and bracket_bounds[1][2] > PLATE_END_Z - 1e-4,
    )
    ctx.check(
        "mouth faces the gripper at the end of the plate",
        hopper_bounds is not None
        and abs(hopper_bounds[0][0] - MOUTH_X) < 1e-3
        and hopper_bounds[1][0] > MOUTH_X + 0.08
        and hopper_bounds[0][1] < -MOUTH_IR + 0.01
        and hopper_bounds[0][2] < PLATE_END_Z - 0.04
        and hopper_bounds[1][2] > PLATE_END_Z + 0.04,
    )

    wheel = _hand_point(0.0, 0.0, WHEEL_Z)
    roller_at_rest = ctx.part_world_position("feeder_roller")
    ctx.check(
        "roller is outboard of the mouth on the plate end",
        roller_at_rest is not None
        and abs(roller_at_rest[0] - wheel[0]) < 1e-6
        and abs(roller_at_rest[1] - wheel[1]) < 1e-6
        and abs(roller_at_rest[2] - PLATE_END_Z) < 1e-6
        and roller_at_rest[0] > MOUTH_X + 0.05,
    )
    with ctx.pose(feeder_roller=DISPENSE_RAD):
        posed = ctx.part_world_position("feeder_roller")
        ctx.check(
            "one dispense keeps the roller on its axle",
            posed is not None
            and abs(posed[0] - wheel[0]) < 1e-6
            and abs(posed[1] - wheel[1]) < 1e-6
            and abs(posed[2] - wheel[2]) < 1e-6,
        )

    for index, expected in enumerate(_pill_slots(), start=1):
        center = ctx.part_world_position(f"pill_{index:02d}")
        ctx.check(
            f"pill_{index:02d} starts in the hopper bore",
            center is not None
            and all(abs(center[axis] - expected[axis]) < 1e-6 for axis in range(3))
            and math.hypot(center[1], center[2] - PLATE_END_Z) + PILL_R < HOPPER_IR - 0.002
            and center[0] > MOUTH_X,
        )
    return ctx.report()


object_model = build_object_model()
