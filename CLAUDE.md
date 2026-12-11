# P.L.U.G Bot handoff

Status as of December 11, 2026. Read [AGENTS.md](AGENTS.md) for repository conventions and [the cabinet workflow guide](assets/pill-station/CABINET_WORKFLOW.md) for the scene layout.

## Goal and scope

Use one simulated Franka to open the kitchen cabinet and leave it open, identify the requested color-coded vial, lift it out, pour its tablets into the supplied dispenser, and put one tablet in a well per dispense. Use scripted robot movements with Viam Motion for collision-aware moves and Viam Vision for identification. The older PPO experiment is background.

The cabinet workcell uses the original [supplied dispenser USD](assets/pill-station/source/dispenser.usdc) from `single_pill_dispenser.zip`. It is currently docked over the first well. Wrist pickup and dispensing across the rest of the tray still need calibration. Keep the earlier QR rail sorter available through [its separate configuration](machine-configs/isaac.json).

## Last verified results

| Step | Evidence and limits |
| --- | --- |
| Open and hold the door on Plug | The cloud inspection opened the door to 74.99°. Viam Motion completed the collision-aware retreat and the door remained at 73.36°. After the final pickup attempt and arm stop, the hinge was still at 74.98°. |
| Identify shelf bottles on Plug | The live cabinet camera showed red A, blue B, purple C, and green D. The four Viam Vision color detectors returned all four labels. Collision panels had been visible over the colored surfaces. The exporter now hides the collision meshes from rendering, retains their physics, and authors opaque, lightly emissive materials. |
| Extract the blue vial locally | The local run opened the door to 73.52°, measured contact on both fingers, then created a simulated grasp constraint. It carried the blue vial fully outside the cabinet to roughly `(0.478, 0.175, 0.789)` m. The door angle and contact guards were active during the retreat and extraction. Cloud gripper hold has yet to pass. |
| Extract a vial on Plug | The planner completed the shelf alignment. At the final approach it rejected candidate paths where the wrist or palm would hit the red vial or the near cabinet side. Additional wrist headings and a setback based on the measured finger-pad location did not produce a verified cloud grasp. The arm was stopped after the planning timeout. |
| Pour and dispense | No end-to-end pass. Local runs reached the dispenser and tipped the vial, but the inverted vial initially retained the tablets. Tests with an open compound collider showed unstable tablet physics. The stock roller moved on Plug, but no verified tablet settled in the well. Its pocket was designed for a 5 × 12 mm capsule, and the supplied tablets are 8 mm spheres. |

Local evidence is generated under the ignored `dist/` directory. If available in this checkout, see `plug-vision-inspection-final.log`, `plug-vision-shelf-clean.jpg`, `plug-collision-checked-pick.log`, and `plug-planned-bottle-pick-4.log`. Regenerate the evidence on a fresh checkout.

## Deployment and code map

- GitHub is [dc73/P.L.U.G-Bot](https://github.com/dc73/P.L.U.G-Bot). This handoff starts from implementation commit `b657f3e` on `main`.
- The cloud machine is [Plug in Hackathons → Sim Jam](https://app.viam.com/machine/a82f1705-1414-4985-8643-3c121ad0a073/configure/builder?org=6d6c7293-bc67-43e4-9c8b-31c76aac27d3). Its address is `plug-main.npt87cjkka.viam.cloud`. Use **Control → camera-1** for the workcell and **Control → cabinet-camera** for the shelf.
- The [standalone cabinet machine config](machine-configs/isaac-cabinet.json) pins `hackathons:plug-bot` at `0.0.2`, workcell archive `plug-vision-workcell` at `0.0.2`, and the `cabinet-vision-v2.usda` stage. The Franka resource has a pinned URDF URL so Viam can link the gripper to the arm and plan for the whole chain.
- The [pill asset builder](scripts/build_pill_station.py) and [cabinet scene builder](scripts/build_cabinet_workcell.py) generate the local scene and Viam archive contents. Viam uses named rigid bodies `vial-a` through `vial-d` and `tablet-a-1` through `tablet-d-6` for live pose checks. Use meters for USD and simulator prop poses. Use millimeters and degrees for Viam Motion poses.
- [Local motion](scripts/run_cabinet_motion.py) opens the door and exports joint paths. [Bottle motion](scripts/bottle_motion.py) implements the guarded retreat, pickup, carry, and experimental dispensing sequence. [Cloud replay](scripts/replay_cabinet_motion.py) performs the measured inspection and pickup attempts. [Cabinet obstacle geometry](src/models/cabinet_scene.py) converts the measured hinge angle into the Viam Motion world state.
- [The module entry point](src/models/simjam_test.py) exposes `reset`, `run`, and `status`. [The cabinet workflow](src/models/cabinet_workflow.py) consumes the configured detectors and calibrated paths. Plug's published configuration has the detector map and the `cabinet-to-tray` workflow selected. It still needs `cabinet_layout` calibration before `simjam-test` can run the full task.

Use `VIAM_API_KEY` and `VIAM_API_KEY_ID` in the environment when running cloud scripts. Keep credentials, raw machine backups, and generated artifacts out of Git.

## Reproduce the current checkpoints

From the repository root, build the cabinet asset with the [USDCraft workflow](training/README.md#start-the-local-ppo-run). Point `ISAAC_PY` at an Isaac Sim Python with OpenUSD, NumPy, and SciPy. Install the project SDK dependencies for the cloud replay with [the setup instructions](README.md#build-locally).

~~~bash
mkdir -p dist
"$ISAAC_PY" scripts/build_pill_station.py
"$ISAAC_PY" scripts/build_cabinet_workcell.py
"$ISAAC_PY" scripts/run_cabinet_motion.py \
  --plan-only --joint-path dist/cabinet-path.json
"$ISAAC_PY" scripts/run_cabinet_motion.py \
  --door-path dist/cabinet-path.json --bottle B --pick-only \
  --bottle-path-out dist/bottle-pick-path.json
~~~

The first path export solves the scripted door pull. The second command validates the pull and extraction in physics. Its bottle path records the last completed checkpoint. Check that the bottle JSON reports `"completed": "extracted"` before replaying a pickup.

With authorization to move the cloud simulation, run the inspection first. It opens the door, plans a retreat, captures detections, and leaves the door open. Run the pickup from that state.

~~~bash
venv/bin/python scripts/replay_cabinet_motion.py \
  plug-main.npt87cjkka.viam.cloud dist/cabinet-path.json \
  --inspect --image dist/shelf.jpg
venv/bin/python scripts/replay_cabinet_motion.py \
  plug-main.npt87cjkka.viam.cloud dist/cabinet-path.json \
  --from-open --bottle-path dist/bottle-pick-path.json
~~~

## Resume here

The v3 workcell (wrist hopper, double-door cabinet, barcodes, RGB-D and fisheye cameras) supersedes the steps below. Its status and next steps are in [PLUG_V3_STATUS.md](PLUG_V3_STATUS.md).

1. **Resolve the final cloud approach to the blue vial.** Start after a successful inspection retreat. Use the measured cabinet angle and live vial transforms to compare the rejected poses with the actual geometry. The Franka palm collision capsule measured about 200 mm across, and the finger pads are about 104 mm forward of the palm frame. Check a different approach height or grasp direction with the real dimensions before pursuing another lateral offset. Keep the door and adjacent vials in the planner's obstacle model. Verify a physical hold and measure the vial clear of the cabinet after lifting.
2. **Verify a controlled pour and one metered tablet.** Test an open vial collider in isolation with the supplied 8 mm tablets, then verify that the arm transfers the grasped vial over the stock dispenser and the tablets reach the inlet. Tune the roller against the supplied geometry and verify exactly one tracked tablet stays in the first well. Treat the roller angle as a motion measurement.
3. **Connect the validated steps to the Sim Jam service.** Populate the calibrated cabinet layout and keep the `reset`, `run`, and `status` responses stable. Verify the camera, detector output, actual extraction, and tablet count on Plug before recording a full-task pass.
