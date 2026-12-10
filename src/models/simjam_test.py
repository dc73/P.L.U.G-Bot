"""The simjam-test service: reset the scene, run the task once, report the result.

Judges and the Sim Jam check script send this service three DoCommands:

    {"command": "reset"}   -> {"reset": true}
    {"command": "run"}     -> {"passed": true, "summary": "<one line>", "metrics": {...}}
    {"command": "status"}  -> the last run's result

Fill in `reset`, `run` and `status`. Add attributes and dependencies as your
scene needs them.
"""

from typing import ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.generic import Generic as GenericComponent
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import ValueTypes, struct_to_dict


class SimJamTest(Generic, EasyResource):
    # TODO: replace "simjam-template" with your module's name, here and in meta.json.
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "simjam-template"), "simjam-test")

    world: GenericComponent
    last_result: Optional[dict] = None

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        """Check the attributes and return the names of the resources this service depends on.

        viam-server starts the required dependencies first and passes them to
        `new` and `reconfigure`. TODO: add your arm, gripper, camera, ...
        """
        attrs = struct_to_dict(config.attributes)
        world = str(attrs.get("world", "sim-world"))
        return [world], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        world = str(attrs.get("world", "sim-world"))
        self.world = dependencies[GenericComponent.get_resource_name(world)]
        # TODO: read your other attributes and dependencies here.

    async def reset(self) -> dict:
        """Put the scene back to its starting state."""
        # The world's own reset sends arms home and props back to their spawn poses.
        await self.world.do_command({"command": "reset"})
        self.last_result = None
        # TODO: anything else your scene needs before a run.
        return {"reset": True}

    async def run(self) -> dict:
        """Do the task once and decide whether it passed."""
        # TODO: drive the robot, then measure the result.
        self.last_result = {"passed": False, "summary": "TODO: not implemented", "metrics": {}}
        return self.last_result

    async def status(self) -> dict:
        """The result of the last run."""
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "reset":
            return await self.reset()
        if cmd == "run":
            return await self.run()
        if cmd == "status":
            return await self.status()
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run or status.")
