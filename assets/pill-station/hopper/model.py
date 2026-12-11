"""Provisional end effector based on the supplied hopper render and 8 mm tablets."""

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

TABLET = 0.008
INTAKE = 0.046
AXLE_Z = 0.060
CORE_RADIUS = 0.012
RIM_RADIUS = 0.022
TRACK_WIDTH = 0.011


def build_object_model():
    model = ArticulatedObject("pill_station_tool", base_mode=BaseMode.FIXED)
    model.meta["mode"] = "articulated"
    shell = model.material("shell", rgba=(0.20, 0.30, 0.34, 1))
    wheel = model.material("wheel", rgba=(0.95, 0.37, 0.08, 1))
    model.physics_material(
        "roller_contact", static_friction=0.30, dynamic_friction=0.22, restitution=0.02
    )
    housing = model.part(
        "housing", inertial=Inertial.from_geometry(Box((0.12, 0.080, 0.14)), mass=0.18)
    )
    rotor = model.part(
        "roller",
        inertial=Inertial.from_geometry(Box((0.044, 0.040, 0.044)), mass=0.025),
        rigid_body=RigidBodyProperties(physics_material="roller_contact"),
    )

    def box(part, name, dim, pos, material=shell, tilt=0):
        part.visual(
            Box(dim),
            name=name,
            material=material,
            origin=Origin(xyz=pos, rpy=(0, tilt, 0)),
        )

    def drum(name, radius, width, y):
        rotor.visual(
            Cylinder(radius, width),
            name=name,
            material=wheel,
            origin=Origin(xyz=(0, y, 0), rpy=(pi / 2, 0, 0)),
        )

    box(housing, "mount", (0.090, 0.080, 0.008), (0, 0, 0.004))
    box(housing, "grasp_tab_mount", (0.036, 0.040, 0.008), (0, -0.053, 0.004))
    box(housing, "grasp_tab", (0.026, 0.020, 0.031), (0, -0.064, 0.021))
    box(housing, "outlet_chute", (0.090, 0.017, 0.006), (0.033, 0, 0.026), tilt=0.11)
    for sign, label in ((-1, "left"), (1, "right")):
        box(
            housing,
            f"chute_wall_{label}",
            (0.089, 0.004, 0.012),
            (0.033, sign * 0.009, 0.030),
            tilt=0.11,
        )
        box(
            housing, f"upright_{label}", (0.042, 0.007, 0.112), (0, sign * 0.021, 0.061)
        )
        box(
            housing,
            f"cup_side_{label}",
            (0.062, 0.007, 0.056),
            (0, sign * (INTAKE / 2 + 0.0035), 0.115),
        )
        box(
            housing,
            f"cup_end_{label}",
            (0.007, 0.057, 0.056),
            (sign * (INTAKE / 2 + 0.0035), 0, 0.115),
        )
        box(
            housing,
            f"funnel_x_{label}",
            (0.007, 0.050, 0.044),
            (sign * 0.016, 0, 0.087),
            tilt=sign * 0.55,
        )
        drum(f"roller_cheek_{label}", RIM_RADIUS, 0.005, sign * 0.008)
    drum("roller_core", CORE_RADIUS, TRACK_WIDTH + 0.003, 0)
    drum("axle", 0.0025, 0.033, 0)
    for i in range(2, 23):
        a = i * pi / 12
        box(
            rotor,
            f"rim_{i}",
            (0.006, TRACK_WIDTH, 0.012),
            (0.016 * sin(a), 0, 0.016 * cos(a)),
            wheel,
            a,
        )
    for i in (4, 5, 6, 7, 8, 16, 17, 18, 19, 20):
        a = i * pi / 12
        box(
            housing,
            f"guide_{i}",
            (0.010, 0.046, 0.005),
            (0.029 * sin(a), 0, AXLE_Z + 0.029 * cos(a)),
            tilt=a,
        )

    model.articulation(
        "feeder_roller",
        ArticulationType.REVOLUTE,
        parent=housing,
        child=rotor,
        origin=Origin(xyz=(0, 0, AXLE_Z)),
        axis=(0, 1, 0),
        motion_limits=MotionLimits(lower=0, upper=pi, effort=0.25, velocity=2),
        motion_properties=MotionProperties(damping=0, friction=0.02),
        physx_joint_resistance=PhysxJointFrictionCoefficient(0.02),
        drive=JointDrive(
            target_position=0, stiffness=1.2, damping=0.07, max_force=0.25
        ),
        meta={"gravity_hold": False},
    )
    model.action_tests("joint_sweep")
    return model


object_model = build_object_model()


def run_tests():
    context = TestContext(object_model)
    context.check(
        "intake clears 44 mm bottle neck and stops at 56 mm shoulder",
        0.044 < INTAKE < 0.056,
    )
    context.check("one tablet fits the track", TABLET < TRACK_WIDTH < 2 * TABLET)
    context.check(
        "one tablet fits the radial pocket",
        TABLET < RIM_RADIUS - CORE_RADIUS < 2 * TABLET,
    )
    return context.report()
