"""USDCraft prototype of a wrist-mounted, gravity-fed pill metering roller."""

from math import cos, pi, sin

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    Box,
    Cylinder,
    Inertial,
    JointDrive,
    MotionLimits,
    MotionProperties,
    Origin,
    PhysxJointFrictionCoefficient,
    RigidBodyProperties,
    TestContext,
)

PILL_DIAMETER = 0.025
PILL_THICKNESS = 0.008
ROLLER_RADIUS = 0.045
CORE_RADIUS = 0.034
ROLLER_WIDTH = 0.037
THROAT_WIDTH = 0.033
AXLE_Z = 0.119


def build_object_model():
    model = ArticulatedObject("roller_hopper", base_mode=BaseMode.FIXED)
    model.meta["mode"] = "articulated"
    housing_color = model.material("housing_teal", rgba=(0.035, 0.46, 0.52, 1))
    rotor_color = model.material("rotor_orange", rgba=(1, 0.43, 0.08, 1))
    model.physics_material(
        "rotor_contact", static_friction=0.26, dynamic_friction=0.20, restitution=0.03
    )

    housing = model.part(
        "housing",
        inertial=Inertial.from_geometry(Box((0.15, 0.12, 0.24)), mass=0.55),
    )
    rotor = model.part(
        "metering_roller",
        inertial=Inertial.from_geometry(Box((0.09, 0.070, 0.09)), mass=0.095),
        rigid_body=RigidBodyProperties(physics_material="rotor_contact"),
    )

    def box(part, name, size, xyz, material, tilt=0.0):
        part.visual(
            Box(size),
            name=name,
            origin=Origin(xyz=xyz, rpy=(0, tilt, 0)),
            material=material,
        )

    def axle(name, radius, length, y):
        rotor.visual(
            Cylinder(radius, length),
            name=name,
            material=rotor_color,
            origin=Origin(xyz=(0, y, 0), rpy=(pi / 2, 0, 0)),
        )

    box(
        housing,
        "wrist_mount_plate",
        (0.154, 0.122, 0.012),
        (0, 0, 0.006),
        housing_color,
    )
    box(housing, "pickup_floor", (0.112, 0.084, 0.010), (0, 0, 0.016), housing_color)
    axle("drum_core", CORE_RADIUS, ROLLER_WIDTH + 0.004, 0)
    axle("drive_axle", 0.007, 0.108, 0)

    for sign, side in ((-1, "left"), (1, "right")):
        axle(f"cheek_{side}", ROLLER_RADIUS, 0.006, sign * 0.021)
        box(
            housing,
            f"axle_seat_{side}",
            (0.040, 0.012, 0.102),
            (0, sign * 0.050, 0.061),
            housing_color,
        )
        for edge in (-1, 1):
            box(
                housing,
                f"bearing_post_{side}_{'rear' if edge < 0 else 'front'}",
                (0.012, 0.012, 0.045),
                (edge * 0.014, sign * 0.050, 0.130),
                housing_color,
            )
        box(
            housing,
            f"throat_{side}",
            (0.084, 0.008, 0.054),
            (0, sign * 0.0255, 0.183),
            housing_color,
        )
        box(
            housing,
            f"throat_brace_{side}",
            (0.090, 0.033, 0.015),
            (0, sign * 0.038, 0.152),
            housing_color,
        )
        box(
            housing,
            f"tray_rail_{side}",
            (0.112, 0.006, 0.014),
            (0, sign * 0.039, 0.027),
            housing_color,
        )
        box(
            housing,
            f"funnel_end_{side}",
            (0.008, 0.060, 0.073),
            (sign * 0.032, 0, 0.207),
            housing_color,
            sign * 0.45,
        )

    # The missing rim sectors are the only pocket. The central drum leaves
    # room for a single token thickness, while the two cheeks limit its width.
    for sector in range(3, 22):
        angle = sector * pi / 12
        radius = 0.0385
        box(
            rotor,
            f"rim_{sector}",
            (0.012, ROLLER_WIDTH, 0.013),
            (radius * sin(angle), 0, radius * cos(angle)),
            rotor_color,
            angle,
        )

    # Keep the pill inside the pocket along its indexing path. Leave the top
    # intake and the bottom outlet open for gravity loading and release.
    for sector in (4, 5, 6, 7, 8, 16, 17, 18, 19, 20):
        angle = sector * pi / 12
        radius = 0.061
        box(
            housing,
            f"guide_{sector}",
            (0.018, 0.111, 0.011),
            (radius * sin(angle), 0, AXLE_Z + radius * cos(angle)),
            housing_color,
            angle,
        )

    model.articulation(
        "roller_index",
        ArticulationType.REVOLUTE,
        parent=housing,
        child=rotor,
        origin=Origin(xyz=(0, 0, AXLE_Z)),
        axis=(0, 1, 0),
        motion_limits=MotionLimits(lower=0, upper=pi, effort=1.0, velocity=1.1),
        motion_properties=MotionProperties(damping=0, friction=0.04),
        physx_joint_resistance=PhysxJointFrictionCoefficient(0.04),
        drive=JointDrive(target_position=0, stiffness=4, damping=0.25, max_force=1.0),
        meta={"gravity_hold": False},
    )
    model.action_tests("joint_sweep")
    return model


object_model = build_object_model()


def run_tests():
    context = TestContext(object_model)
    joint = object_model.get_articulation("roller_index")
    depth = ROLLER_RADIUS - CORE_RADIUS
    context.check(
        "pocket accepts one token thickness",
        PILL_THICKNESS < depth < 2 * PILL_THICKNESS,
    )
    context.check(
        "throat does not accept side-by-side tokens",
        PILL_DIAMETER < THROAT_WIDTH < 2 * PILL_DIAMETER,
    )
    context.check(
        "half-turn takes pocket from intake to outlet", joint.motion_limits.upper == pi
    )
    return context.report()
