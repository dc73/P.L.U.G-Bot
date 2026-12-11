"""Start Isaac Lab PPO on Plug's Franka swing-door opening subtask."""

import sys
from pathlib import Path

import gymnasium as gym

ROOT = Path(__file__).resolve().parents[1]
TASK = "Plug-Open-Cabinet-Franka-v0"


def door_progress(env, asset_cfg):
    angle = env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids][:, 0]
    return angle.clamp(0, 1.22) / 1.22 + 2 * (angle >= 1.22)


def environment():
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg
    from isaaclab.sim import UsdFileCfg
    from isaaclab_tasks.core.cabinet.config.franka.joint_pos_env_cfg import (
        FrankaCabinetEnvCfg,
    )

    cfg = FrankaCabinetEnvCfg()
    cabinet = cfg.scene.cabinet
    cabinet.spawn.usd_path = str(ROOT / "assets/cabinet/build/isaac/model.usdc")
    cabinet.init_state.pos = (0.68, 0, 0.32)
    cabinet.init_state.rot = (1, 0, 0, 0)
    cabinet.init_state.joint_pos = {"cabinet_hinge": 0}
    actuator = cabinet.actuators["doors"]
    actuator.joint_names_expr = ["cabinet_hinge"]
    actuator.stiffness = 0
    actuator.damping = 0.15
    cabinet.actuators = {"doors": actuator}
    frame = cfg.scene.cabinet_frame
    frame.prim_path = "{ENV_REGEX_NS}/Cabinet/Links/housing"
    frame.debug_vis = False
    handle = frame.target_frames[0]
    handle.prim_path = "{ENV_REGEX_NS}/Cabinet/Links/door"
    handle.name = "pull_handle"
    handle.offset.pos = (-0.043, -0.330, 0)
    cfg.events.cabinet_physics_material.params["asset_cfg"].body_names = ["door"]
    for obs in (
        cfg.observations.policy.cabinet_joint_pos,
        cfg.observations.policy.cabinet_joint_vel,
    ):
        obs.params["asset_cfg"] = SceneEntityCfg(
            "cabinet", joint_names=["cabinet_hinge"]
        )
    cfg.rewards.open_drawer_bonus = None
    cfg.rewards.multi_stage_open_drawer = RewardTermCfg(
        func=door_progress,
        weight=7.5,
        params={"asset_cfg": SceneEntityCfg("cabinet", joint_names=["cabinet_hinge"])},
    )
    cfg.scene.bottle = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bottle",
        spawn=UsdFileCfg(usd_path=str(ROOT / "assets/pill-station/build/vial-A.usdc")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.66, -0.08, 0.341)),
    )
    return cfg


def main():
    from isaaclab_rl.entrypoints.dispatch import run_train_cli

    gym.register(
        id=TASK,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": environment,
            "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.cabinet.config.franka.agents.rsl_rl_ppo_cfg:CabinetPPORunnerCfg",
        },
    )
    sys.argv.extend(["--task", TASK])
    return run_train_cli()


if __name__ == "__main__":
    raise SystemExit(main())
