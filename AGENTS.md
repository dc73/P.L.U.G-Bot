# Plug robotics project

## Current training task

Use one simulated Franka to open the hinged kitchen cabinet and retrieve the demo bottle inside it. Train door opening first. Add bottle grasp, extraction, and placement once the door baseline is repeatable. The success checks are door angle at least 70°, the bottle fully outside the cabinet, and the bottle held or placed at the designated handoff. Measure task success from Isaac contact and poses.

Keep the existing weekly sorter available as a separate workflow. Its camera classifies inert QR tokens. The sorter uses a scripted cartridge feed. The cabinet retrieval task should use the robot's grasp and contact to move the bottle.

## Project entry points

- `assets/cabinet/model.py` authors the cabinet and its hinge with USDCraft. Use the pinned checkout in `assets/hopper/README.md`.
- `training/cabinet_train.py` registers the Isaac Lab door-opening environment and starts PPO.
- `assets/workcell/build/bottle-A.usdc` comes from `scripts/build_workcell.py`.
- `machine-configs/isaac-cabinet.json` is the standalone cabinet machine configuration. `machine-configs/isaac.json` is the earlier rail sorter draft.
- `src/models/simjam_test.py` owns the Viam `reset`, `run`, and `status` contract.

## Working on the repo

Keep all physical dimensions in meters in USD and URDF. Viam frame translations and Motion poses use millimeters. Keep policy artifacts, secrets, and generated assets under ignored build directories. Verify an asset export, a simulation run, and the camera view before describing them as working. Report training coverage by subtask and distinguish a training reward from a verified successful rollout.

Develop the cabinet task locally. Apply changes to the live Hackathons → Sim Jam → Plug machine when deployment is requested and the required files are available. Check that the scene camera opens after restarting Isaac.
