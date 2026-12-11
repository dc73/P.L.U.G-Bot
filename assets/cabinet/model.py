"""USDCraft swing-door cabinet for the bottle-retrieval task."""

from math import pi

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    Box,
    Inertial,
    MotionLimits,
    MotionProperties,
    Origin,
    PhysxJointFrictionCoefficient,
    RigidBodyProperties,
    TestContext,
)


def build_object_model():
    model = ArticulatedObject("bottle_cabinet", base_mode=BaseMode.FIXED)
    model.meta["mode"] = "articulated"
    finish = model.material("cream", rgba=(0.86, 0.82, 0.72, 1))
    steel = model.material("handle", rgba=(0.25, 0.31, 0.34, 1))
    model.physics_material(
        "door_contact", static_friction=0.6, dynamic_friction=0.4, restitution=0
    )
    housing = model.part(
        "housing", inertial=Inertial.from_geometry(Box((0.33, 0.40, 0.36)), mass=2)
    )
    door = model.part(
        "door",
        inertial=Inertial.from_geometry(
            Box((0.022, 0.376, 0.34)), mass=0.55, origin=Origin(xyz=(0, -0.186, 0))
        ),
        rigid_body=RigidBodyProperties(physics_material="door_contact"),
    )

    def panel(part, name, dim, pos, material=finish):
        part.visual(Box(dim), name=name, origin=Origin(xyz=pos), material=material)

    for side, y in (("left", 0.19), ("right", -0.19)):
        panel(housing, side, (0.33, 0.018, 0.36), (0, y, 0.18))
    panel(housing, "back", (0.018, 0.40, 0.36), (0.156, 0, 0.18))
    panel(housing, "bottom", (0.33, 0.40, 0.018), (0, 0, 0.009))
    panel(housing, "top", (0.33, 0.40, 0.018), (0, 0, 0.351))
    panel(door, "door_panel", (0.020, 0.377, 0.337), (0, -0.185, 0))
    for z in (-0.030, 0.030):
        panel(
            door,
            f"handle_post_{'top' if z > 0 else 'bottom'}",
            (0.037, 0.014, 0.014),
            (-0.022, -0.330, z),
            steel,
        )
    panel(door, "pull_handle", (0.016, 0.016, 0.084), (-0.041, -0.330, 0), steel)

    model.articulation(
        "cabinet_hinge",
        ArticulationType.REVOLUTE,
        parent=housing,
        child=door,
        origin=Origin(xyz=(-0.175, 0.19, 0.18)),
        axis=(0, 0, -1),
        motion_limits=MotionLimits(lower=0, upper=pi * 0.60, effort=5, velocity=1.5),
        motion_properties=MotionProperties(damping=0.15, friction=0.025),
        physx_joint_resistance=PhysxJointFrictionCoefficient(0.025),
        meta={"gravity_hold": False},
    )
    model.action_tests("joint_sweep")
    return model


object_model = build_object_model()


def run_tests():
    context = TestContext(object_model)
    joint = object_model.get_articulation("cabinet_hinge")
    context.check("door swings past a right angle", joint.motion_limits.upper > pi / 2)
    return context.report()
