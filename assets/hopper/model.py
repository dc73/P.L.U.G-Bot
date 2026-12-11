"""USDCraft source for the simulated P.L.U.G Bot hopper."""

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    Box,
    Inertial,
    JointDrive,
    MotionLimits,
    MotionProperties,
    Origin,
    PhysxJointFrictionCoefficient,
    RigidBodyProperties,
    TestContext,
)

GATE_TRAVEL_M = 0.060
GATE_THICKNESS_M = 0.007
POCKET_WIDTH_M = 0.032
POCKET_FLOOR_FRONT_M = 0.040
GATE_BACK_REACH_M = 0.093
THROAT_INNER_WIDTH_M = 0.036


def build_object_model():
    model = ArticulatedObject("pill_hopper", base_mode=BaseMode.FIXED)
    model.meta["mode"] = "articulated"
    housing = model.material("teal_housing", rgba=(0.05, 0.48, 0.49, 1.0))
    gate_color = model.material("orange_gate", rgba=(0.96, 0.43, 0.08, 1.0))
    model.physics_material(
        "gate_contact", static_friction=0.30, dynamic_friction=0.22, restitution=0.05
    )
    base = model.part(
        "housing",
        inertial=Inertial.from_geometry(Box((0.24, 0.16, 0.22)), mass=0.7),
    )
    gate = model.part(
        "slide_gate",
        rigid_body=RigidBodyProperties(physics_material="gate_contact"),
        inertial=Inertial.from_geometry(
            Box((0.158, 0.07, GATE_THICKNESS_M)),
            mass=0.06,
            origin=Origin(xyz=(-0.014, 0, 0)),
        ),
    )

    def panel(part, name, size, xyz, material, rpy=(0, 0, 0)):
        part.visual(
            Box(size), name=name, origin=Origin(xyz=xyz, rpy=rpy), material=material
        )

    panel(base, "baseplate", (0.24, 0.16, 0.012), (0.015, 0, 0.006), housing)
    panel(base, "rear_support", (0.043, 0.10, 0.098), (-0.073, 0, 0.059), housing)
    panel(
        base,
        "pocket_floor",
        (0.112, 0.07, 0.009),
        (POCKET_FLOOR_FRONT_M - 0.056, 0, 0.111),
        housing,
    )
    panel(base, "pickup_floor", (0.110, 0.065, 0.010), (0.070, 0, 0.016), housing)
    panel(base, "landing_end_wall", (0.006, 0.065, 0.016), (0.122, 0, 0.0285), housing)
    for side in (-1, 1):
        end = "negative" if side < 0 else "positive"
        panel(
            base, f"post_{end}", (0.065, 0.012, 0.14), (0, side * 0.043, 0.081), housing
        )
        panel(
            base, f"brace_{end}", (0.045, 0.027, 0.012), (0, side * 0.032, 0.137), housing
        )
        panel(
            base,
            f"throat_x_{end}",
            (0.006, 0.045, 0.045),
            (side * 0.021, 0, 0.148),
            housing,
        )
        panel(
            base,
            f"throat_y_{end}",
            (THROAT_INNER_WIDTH_M, 0.006, 0.045),
            (0, side * 0.021, 0.148),
            housing,
        )
        panel(
            base,
            f"funnel_x_{end}",
            (0.006, 0.13, 0.086),
            (side * 0.043, 0, 0.203),
            housing,
            (0, side * 0.51, 0),
        )
        panel(
            base,
            f"funnel_y_{end}",
            (0.13, 0.006, 0.086),
            (0, side * 0.043, 0.203),
            housing,
            (-side * 0.51, 0, 0),
        )
        panel(
            base,
            f"landing_wall_{end}",
            (0.110, 0.006, 0.016),
            (0.070, side * 0.030, 0.0285),
            housing,
        )

        # Four box colliders form an open pocket through the plate.
        half_pocket = POCKET_WIDTH_M / 2
        end_reach = GATE_BACK_REACH_M if side < 0 else 0.065
        half_width = 0.035
        panel(
            gate,
            f"end_{end}",
            (end_reach - half_pocket, 2 * half_width, GATE_THICKNESS_M),
            (side * (end_reach + half_pocket) / 2, 0, 0),
            gate_color,
        )
        panel(
            gate,
            f"rail_{end}",
            (POCKET_WIDTH_M, half_width - half_pocket, GATE_THICKNESS_M),
            (0, side * (half_width + half_pocket) / 2, 0),
            gate_color,
        )

    model.articulation(
        "metering_gate",
        ArticulationType.PRISMATIC,
        parent=base,
        child=gate,
        origin=Origin(xyz=(0, 0, 0.119)),
        axis=(1, 0, 0),
        motion_limits=MotionLimits(
            lower=0.0, upper=GATE_TRAVEL_M, effort=25.0, velocity=0.12
        ),
        motion_properties=MotionProperties(damping=0.0, friction=0.05),
        physx_joint_resistance=PhysxJointFrictionCoefficient(0.05),
        drive=JointDrive(
            target_position=0.0, stiffness=650.0, damping=12.0, max_force=25.0
        ),
        meta={"gravity_hold": False},
    )
    model.action_tests("joint_sweep")
    return model


object_model = build_object_model()


def run_tests():
    context = TestContext(object_model)
    joint = object_model.get_articulation("metering_gate")
    context.check(
        "gate moves the pocket beyond the support floor",
        joint.motion_limits.upper - POCKET_WIDTH_M / 2 > POCKET_FLOOR_FRONT_M,
    )
    context.check(
        "gate covers the feed throat at full stroke",
        joint.motion_limits.upper - GATE_BACK_REACH_M < -THROAT_INNER_WIDTH_M / 2,
    )
    context.check(
        "gate pocket fits a nominal 25 mm token", 0.025 < POCKET_WIDTH_M < 2 * 0.025
    )
    return context.report()
