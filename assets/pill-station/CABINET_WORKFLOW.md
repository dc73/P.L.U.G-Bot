# Cabinet to individual pill wells

The workcell starts with four supplied bottle colors on the shelf behind the closed kitchen cabinet door and seven separate wells on the table. The supplied dispenser sits on two supports that clear its bottom outlet. It has a `roller_joint` position drive and a `dispense_tip` outlet. The intended sequence opens the cabinet, checks the shelf camera for the requested bottle, and tips that bottle into the dispenser. Using the dispenser as the Franka's tool still requires a calibrated grasp or attachment. One supplied bottle holds six tablets.

## Local Isaac view

Build the colored station assets following [the pill-station README](README.md) and compile the [cabinet asset](../../training/README.md). Then run:

```sh
python scripts/build_cabinet_workcell.py
/path/to/isaac/python -u scripts/preview_cabinet_workcell.py \
  --image assets/pill-station/build/cabinet-preview.png
```

The preview uses the cabinet hinge drive to show the open shelf. This is a scene and physics check. In the robot workflow the Franka must grasp the handle and pull the door open.

Use `scripts/run_cabinet_motion.py` with Isaac Sim Python to solve and exercise the Franka's handle approach, finger closure, and pull. Use `--plan-only` for the inverse-kinematics check, `--approach-only` for a handle reach and finger closure check, or `--gui` to watch the pull. The full pull measures the resulting hinge angle and requires at least 70°.

## Viam workflow configuration

To check just the door motion on Plug, export the local joint path, then replay it using the same cabinet scene and Franka placement. Set `VIAM_API_KEY` and `VIAM_API_KEY_ID` for the machine. The replay checks the grasp and hinge angle and resets the scene when it ends.

```sh
/path/to/isaac/python scripts/run_cabinet_motion.py --plan-only --joint-path cabinet-path.json
venv/bin/python scripts/replay_cabinet_motion.py plug-main.npt87cjkka.viam.cloud cabinet-path.json
```

Add `--inspect --image dist/shelf.jpg` to hold the open door, use Viam Motion to plan the arm's retreat, and capture shelf detections. Plug's four built-in color detectors read the same shelf frame through the Viam Vision API. The open door, cabinet panels, table, and dispenser are explicit obstacles for the retreat. Bottle pickup also includes other bottles as obstacles and stops when the hinge angle falls below 70°.

The local `--bottle B` sequence uses scripted joint waypoints and a simulated grasp constraint established only after both fingers contact the vial. `--bottle-path-out` saves the last completed checkpoint. The cloud replay uses the cloud gripper and checks the tracked vial pose after extraction. A pickup or pour checkpoint does not count as a successful dispense.

Use `--from-open --bottle-path <json-file>` after the inspection retreat to attempt a bottle pickup without closing the cabinet. Viam replans the shelf approach with the neighboring vials and door in its collision model. It can try another wrist heading when the initial heading has no safe route.

Select `"workflow": "cabinet-to-tray"` on `simjam-test` once the Isaac machine has the named resources and the motion calibration below. Call `{"command":"reset"}`, then `{"command":"run","bottle":"B"}`. The sequence confirms 70° of hinge travel, rejects ambiguous shelf colors, checks grip state during transfer, and counts tracked tablets in each well.

The workflow uses the existing `world`, `gripper`, `motion`, and `roller` attributes and adds `cabinet` (an arm resource exposing the hinge joint) and `cabinet_camera` (the shelf camera). The `cabinet_layout` attribute contains these calibrated paths:

- `handle_approach`, `door_arc`, and `inspection_approach`
- Four `bottle_slots`, each with an `roi` in normalized image coordinates, `approach` and `extract` paths, and its six individually tracked `tablets`
- `pour_into_hopper`, `set_bottle_down`, `bottle_retreat`, `hopper_grasp`, `hopper_lift`, and `dock_hopper`
- One `wells` entry per planned dispense, with `name`, `waypoints`, and its world-space `center_m`

Paths are lists of Viam pose objects in world coordinates. Use millimeters for pose translations and meters for the well center. For Viam pose verification, configure each tablet as a distinct named USD prop, initially placed inside its associated single-body vial. The local preview composes each loaded bottle and its six bodies in one reference. The full workflow still needs bottle selection crops, extraction and transfer waypoints, and validation of pouring and tool pickup.
