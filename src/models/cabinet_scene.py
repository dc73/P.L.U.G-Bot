"""Measured cabinet obstacles shared by Viam's cabinet motion routines."""

from math import cos, degrees, radians, sin

from viam.proto.common import GeometriesInFrame, Geometry, Pose, RectangularPrism, Vector3, WorldState

OPEN_ANGLE = radians(70)


async def hinge_angle(cabinet):
    result = await cabinet.do_command({"command": "get_joint_positions_radians"}, timeout=5)
    return result["values"][0]


def cabinet_world_state(angle, nearby_vials=()):
    """Door and shelf geometry in the Viam world frame, in millimeters."""
    def box(name, center, size, yaw=0):
        x, y, z = center
        dx, dy, dz = size
        return Geometry(
            label=name, center=Pose(x=x, y=y, z=z, o_z=1, theta=yaw),
            box=RectangularPrism(dims_mm=Vector3(x=dx, y=dy, z=dz)),
        )

    def door_box(name, dx, dy, size):
        return box(
            name,
            (575 + dx * cos(angle) + dy * sin(angle),
             380 - dx * sin(angle) + dy * cos(angle), 930),
            size, -degrees(angle),
        )

    obstacles = [
        door_box("open-cabinet-panel", 0, -185, (28, 383, 343)),
        door_box("open-cabinet-handle", -28, -330, (44, 22, 90)),
        box("cabinet-side-low-y", (750, 0, 930), (330, 18, 360)),
        box("cabinet-side-high-y", (750, 380, 930), (330, 18, 360)),
        box("cabinet-back", (906, 190, 930), (18, 400, 360)),
        box("cabinet-roof", (750, 190, 1101), (330, 400, 18)),
        box("cabinet-shelf", (750, 190, 759), (330, 400, 18)),
        box("worktable-surface", (410, 10, 725), (1450, 1000, 50)),
        box("docked-dispenser", (250, -240, 845), (85, 85, 160)),
    ]
    for name, (x, y, z) in nearby_vials:
        obstacles.append(box(name, (1000 * x, 1000 * y, 1000 * z + 54), (58, 58, 110)))
    return WorldState(obstacles=[GeometriesInFrame(reference_frame="world", geometries=obstacles)])
