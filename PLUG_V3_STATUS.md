# P.L.U.G Bot v3: what is done and what is left

## December 11, 2026 update

Start with the [live demo commands](README.md#run-the-v3-demo-in-plug). Plug now uses module 0.0.17 and archive 0.0.9. The default `week` path combines a physical pickup of A with barcode-gated scripted dispensing. The cabinet is open-front. No hinged-door motion or trained policy is involved in this trial.

### Evidence from Plug

- Local Isaac contact reports traced the approach stall to the wrist hopper shell hitting the shelf. Raising the upper shelf from 1.21 m to 1.30 m and raising the roof by the same 90 mm cleared its path. Side grip pads and retaining edges on the vials stabilize the grasp.
- In the [physical pickup trial](docs/pick.json), the gripper opened to 80 mm, closed to 60 mm, lifted vial A by 21 mm and pulled its center to x = 0.362 m. Its 28 mm radius cleared the cabinet front at x = 0.420 m. The gripper reopened and returned A within 1 mm of its seat. The vial moved by contact. See the [shelf camera](docs/grip.jpg).
- The [combined Plug run](docs/week.json) on 0.0.17 passed in 436.65 seconds before camera tuning. It physically retrieved and replaced A, read all four bottle labels and verified seven distinct simulated tablets by pose. An independent check of the [overhead image](docs/week.jpg) after the arm returned home found one colored tablet per day in order ABCDABC. Each feed to the chute was scripted. Full physical transfer through the roller remains unverified.
- The [barcode checks](docs/barcode-readings.json) cover all four seat services plus the two views on `bottle-letter-detector`. The detector now accepts `Test_barcode` and returns all observed labels for a multi-bottle frame. The old ambiguous result appeared as zero in Viam.

## Earlier workcell history

The remaining notes refer to older experiments. For current commands and versions use the README.

- the wrist-mounted pill hopper from `pill_hopper-20261211T180935Z-1-001.zip`;
- a larger double-door cabinet with two bottles on each shelf;
- barcode-labeled bottles;
- RGB-D and fisheye cameras.

[CLAUDE.md](CLAUDE.md) records the older single-door workcell, which predates the v3 deployment.

The judging rubric drives the priorities:

| Criterion | Points | What answers it |
| --- | --- | --- |
| A developer new to the sim can run it | 35 | [Quick start](#quick-start), one generated config, `describe`, tests that need no simulator |
| Useful to the Viam community | 20 | `pill-barcode` vision model, guarded controller, calibration script, per-door kinematics |
| A real test that resets and can fail | 20 | `reset`, `run` modes `identify` and `full`, the `force_seat` wrong-pill test, measured checks at every step |
| Fun or interesting | 15 | Barcode overlay on the wrist camera, fisheye shelf view, the robot carries its own dispenser |
| Efficient | 10 | 120 Hz physics with a 30 Hz render, camera idle shutdown, `identify` runs in about a minute |

## Quick start

To check the logic without a simulator, from the repository root:

```sh
./setup.sh
venv/bin/python -m unittest discover -s tests
```

To view the scene in local Isaac Sim, point `ISAAC_PY` at an Isaac Sim Python. Unzip the supplied hopper first.

```sh
"$ISAAC_PY" scripts/build_pill_station.py
"$ISAAC_PY" scripts/build_plug_v3.py --hopper /path/to/pill_hopper/export/isaac/model.usdc
OMNI_KIT_ACCEPT_EULA=YES "$ISAAC_PY" scripts/preview_plug_v3.py --out dist/v3
```

The preview prints `V3 PREVIEW {...}` with door angles, vial drift, and the barcodes decoded from each scan view. It also writes `overview.png`, `shelf.png`, `fisheye.png`, and `scan_A..D.png`.

To run on Viam:
1. Build the config with `venv/bin/python scripts/make_v3_config.py --live <exported machine JSON>`. The `--live` file only supplies the Franka `kinematics_url`.
2. Paste `machine-configs/plug-v3.json` into **CONFIGURE → JSON** and save. Wait for the Isaac world in **LOGS**.
3. In **CONTROL → simjam-test → DoCommand**, send the requests below.

| Request | Response |
| --- | --- |
| `{"command":"describe"}` | Request formats, bottle seats, and well positions |
| `{"command":"reset"}` | `{"reset": true}` |
| `{"command":"run","mode":"identify"}` | Opens the doors, surveys the shelves, and reads every barcode with the wrist camera |
| `{"command":"run"}` | Full week `ABCDABC`: pick, pour into the wrist hopper, dispense one tablet per day, and return each bottle |
| `{"command":"run","schedule":"A","force_seat":"B"}` | The wrong-pill test. It must fail at `scan barcode` with `expected demo-pill-a` |
| `{"command":"status"}` | The last result |

You can run the same checks from a terminal with `VIAM_API_KEY` and `VIAM_API_KEY_ID` set. Each command exits 0 when its check passes.

```sh
venv/bin/python scripts/demo.py <machine-address> --mode identify
venv/bin/python scripts/demo.py <machine-address>                                      # full week
venv/bin/python scripts/demo.py <machine-address> --schedule A --force-seat B --expect-fail
```

The `run` result has `passed`, a one-line `summary`, and `metrics`. `metrics` has:
- `days[]` with `day`, `expected`, `observed`, `well`, `tablet`, and `status`;
- `first_failure` with `step` and `error`;
- `current_step`, `run_time_s`, and `steps[]`, a timestamped trace;
- `barcodes`, `survey`, and `door_angles_deg`.

## Layout

All dimensions live in [layout.py](src/models/layout.py), in meters, world frame. Viam frames use millimeters.

| Item | Value |
| --- | --- |
| Franka base | (−0.05, 0.12, 0.75) m on the table, facing +X. Home is joint 1 at 160°, behind the base and clear of both door sweeps. |
| Cabinet | 0.66 m wide, 0.36 m deep, 0.80 m tall. Front face at x = 0.42 m. Two doors, each 0.33 m wide, open 100° to the sides. |
| Shelves | Tops at 0.03 m and 0.40 m above the table. Each bay has 0.35 m of headroom for the hopper, which sits above the vial at grasp. |
| Bottles | Two per shelf, 0.30 m apart: A and B on the lower shelf, C and D on the upper. Each is 0.14 m inside the opening. |
| Wells | Seven wells at y = −0.36 m, x = 0.00 to 0.36 m, one per day |
| Lighting | One rectangular light per bay (2500 nits, warm white) plus a sphere fill light at the opening |
| Calibration target | ArUco DICT_4X4_50 3×2 grid on the table at (0.25, −0.10) m |

## Cameras and vision

| Camera | Type | Job |
| --- | --- | --- |
| `wrist-cam` | RGB-D, 1280×720, 55°, on `panda_hand` opposite the hopper | Reads barcodes, checks depth before the grasp |
| `wrist-cam-labels` | Transform camera with a `detections` overlay from `pill-barcode` | Shows the decoded pill on the stream, such as `B demo-pill-b Demo Metformin 500 mg 2000000000022` |
| `shelf-cam` | RGB-D, 80°, in front of the cabinet | Color segmentation of the four vials, and point clouds for `bottle-segmenter` |
| `shelf-fisheye` | Equidistant fisheye prim (`fisheyePolynomial`, 190°) authored in the stage | Shows both shelves and the arm in one view |
| `overhead-cam` | RGB-D, 60°, above the wells | Tablet counting and well checks |
| `camera-1` | RGB overview | Judges' view |

The vision services are:
- `pill-barcode` (new, `hackathons:plug-bot:pill-barcode`): OpenCV EAN-13 reader. It provides classifications, detections, `capture_all`, and a `scan` DoCommand.
- `bottle-{a..d}-detector`: built-in color detectors.
- `bottle-segmenter`: `viam:vision:detections-to-segments`, 3D segmentation on the RGB-D shelf camera.
- `pill-tflite` and `pill-tflite-classifier` (optional): a TFLite classifier through `viam:mlmodel-tflite:tflite_cpu` and the `mlmodel` Vision service. Its status is in the table below.

Each bottle's identity is in its barcode:

| Seat | EAN-13 | Pill | Color |
| --- | --- | --- | --- |
| A | 2000000000015 | Demo Vitamin D3 1000 IU | red |
| B | 2000000000022 | Demo Metformin 500 mg | blue |
| C | 2000000000039 | Demo Magnesium 250 mg | purple |
| D | 2000000000046 | Demo Vitamin C 500 mg | green |

## Control algorithm

[plug_controller.py](src/models/plug_controller.py) is a guarded state machine. Each state has an entry check, a measured exit check, and a bounded retry. Any failure records `first_failure`, marks the remaining days `not run`, and stops the arm.

```
OPEN_DOORS → SURVEY → for each bottle in the schedule:
    SCAN (wrist barcode, up to 3 viewpoints) → REFINE (vial within 15 mm of its seat)
    → GRASP (pre-grasp 150 mm out, linear approach, finger contact) → EXTRACT (linear, vial must clear x < 0.39 m)
    → POUR (roll joint 7 by 180°: the vial mouth turns down into the hopper mouth)
    → DISPENSE for each scheduled day (chute 45 mm over the well, roller +90°,
      exactly one new tablet from this bottle in the well; on zero, back 15° and retry)
    → UNPOUR (roll back: leftover tablets fall back into the vial) → RETURN → HOME
```

Planning and safety:
- Every move goes through Viam Motion.
- The world state carries the cabinet panels, table, and the other three vials as live prop poses. The vial in hand is excluded.
- The planner sees the open doors through the per-door kinematics, at their measured angles.
- The gripper frame carries a 190 × 125 × 196 mm hopper box, so the planner keeps the hopper clear.
- Approach and extraction use linear constraints with 8 mm and 4° tolerance.
- Any door below 80° stops the move.

Pouring uses the hopper geometry. With hand +X up at the grasp, the vial mouth meets the hopper mouth at x = 58 mm. A 180° roll of joint 7 inverts both parts about the approach axis. The hopper ends up upright under the vial, so the vial acts as the hopper's lid while it dispenses.

## Calibration

Viam reported `no kinematics file known for arm cabinet` and the same for `hopper-roller`. v3 fixes this as follows:
- `cabinet-left` and `cabinet-right` share the cabinet prim. Each has a one-joint SVA model with its door panel as geometry (`kinematics/cabinet-*.json` in the package).
- `hopper-roller` has a one-joint model at the roller axle in the hand frame.
- `arm-1` keeps its pinned Franka URDF.

[calibrate.py](scripts/calibrate.py) audits and calibrates every robot and camera over the Viam API:
1. Checks the kinematics of every arm.
2. Checks frame parents.
3. Reads camera intrinsics.
4. Locates each fixed camera from the ArUco board with `solvePnP`. It reports the position and rotation error against the config, and `--write` stores the measured frame.
5. Checks the TCP offset, which should be 103 mm.
6. Checks a quarter turn of the roller and reads back both doors.

## Done and verified

| Item | Evidence |
| --- | --- |
| Hopper from the supplied zip, emptied, with a position-driven roller, fixed to `panda_hand` | Local Isaac preview: the hopper composes on the hand. `wrist-hopper.usdc` is in the package. |
| Larger double-door cabinet with two shelves and interior lights | Local preview: both doors reach 100.0° and the bays render evenly lit (`dist/v3/shelf.png`). |
| Two bottles per shelf, 0.30 m apart, labeled | Local preview: no vial drift (0.0 mm) after 4 s of physics. |
| Barcodes readable from the wrist scan viewpoint | Local preview decodes `demo-pill-a`, `-b`, `-c`, and `-d` from `scan_A..D.png`. |
| Fisheye camera | The stage prim renders a true fisheye in local Isaac (`dist/v3/fisheye.png`). |
| Arm home clear of both doors | The first two previews proved that tucking the arm forward or sideways blocks a door. Home is now behind the base. |
| Barcode decoder and Vision service | 9 unit tests. Decoding holds down to 1.2 px per module with blur and JPEG. |
| Controller state machine | 3 tests against simulated Viam resources: the full week passes, `force_seat` fails at `scan barcode`, and a closed door fails. |
| Per-door and roller kinematics, and the v3 machine config | Generated by `make_v3_config.py` |
| Workcell package and module | `plug-workcell-v3` 0.0.1 uploaded to the org. Module `hackathons:plug-bot` 0.0.3 built locally (see below). |
| Reachability | `scripts/check_reach.py` (results below) |

## Deployed on Plug (December 11, 2026, about 1:55 PM EST)

[apply_config.py](scripts/apply_config.py) applied `machine-configs/plug-v3.json` to Plug. The previous config is in `dist/plug-config-backup-pre-v3.json`, and the same script restores it.

| Check on Plug | Result |
| --- | --- |
| Packages and modules | `plug-workcell-v3` 0.0.3, `hackathons:plug-bot` 0.0.3, `viam:detections-to-segments`, and `viam:tflite_cpu` all download and build. |
| Fragments | `keep-sim-running` and `ViamShellDanger` are kept. |
| Kinematics | `cabinet-left`, `cabinet-right`, and `hopper-roller` build with their own kinematics files. The `no kinematics file known` warnings are gone. |
| Cameras | `camera-1`, `shelf-cam` (RGB-D), `wrist-cam` (RGB-D), `overhead-cam` (RGB-D), `wrist-cam-labels`, and `shelf-fisheye` all return frames through the API (`scripts/snapshot_cloud.py`). |
| Fisheye | viam-isaac-sim keeps the stage prim's fisheye projection, so the image is a true fisheye. |
| Vision | `pill-barcode`, `pill-tflite-classifier` (TFLite through `tflite_cpu`, which answers `none` at 0.976 when no bottle is in view), the four color detectors, and `bottle-segmenter` are all up. |
| `simjam-test` | `reset` returns `{"reset": true}`. `describe` returns the request formats, seats, and wells. |
| Lesson | viam-isaac-sim places a `prim_path` arm at its component frame. Both door components must therefore be framed at the cabinet origin, with the hinge offsets in the kinematics files. The first attempt framed them at the hinges, which shifted the cabinet and dropped bottles B and D onto the table. |

## Live test log on Plug (December 11, 2026, 2:20 to 3:10 PM EST)

`scripts/run_cloud_tests.py` saves every run to `dist/report/tests.json`, and `scripts/make_report.py` builds the PDF.

| Module | Result | What it showed |
| --- | --- | --- |
| 0.0.5 | `reset` and `describe` pass. A full run read bottle A's barcode live (`demo-pill-a`), then stopped at grasp. | With the shelf 30 mm above the table, Viam Motion found no grasp IK without `panda_link7` hitting the cabinet floor. The shelves were raised 70 mm. |
| 0.0.7 and 0.0.8 | The shelf camera's color segmentation found all four bottles in their seats. The scan pose was refused. | First the hopper box hit the middle shelf edge, then a 270 mm standoff made link 2 and link 4 self-collide. |
| 0.0.9 and 0.0.10 | The rolled-hand scan (hopper toward the open center) was refused. | First the hopper box hit the cabinet plinth; after raising the TCP, the 200 mm standoff still self-collided. |
| 0.0.12 and 0.0.13 | Doors removed, giving an open-front cabinet. The scan from 100 to 160 mm out is now planned by Viam Motion. | Executing that path fails in the simulator: `error moving component arm-1 to inputs` after up to 126 s, on the long swing from the home pose (joint 1 at 160 deg). The 40 s client timeout was raised to 150 s first. |

**State at 3:20 PM EST:**
- `reset`, `run`, `status`, and `describe` answer on Plug. `run` is a real test: it fails with the step and the reason, and it has never passed by accident.
- In the dispense mode, the prescription week (11 tablets, 1 to 2 per day) has passed with simulated resources (unit tests) but not yet on Plug.
- The barcode read worked live once, in run 1 (`demo-pill-a`).

**Next step:** move the arm's home pose to face the cabinet (joint 1 at 0) now that there are no doors. Then confirm the scan move executes, and run the week.

Every refusal was Viam Motion enforcing the shared collision model: the 22 obstacles, the door kinematics, and the gripper's hopper box. The arm never forced its way through.

## Not done yet, in order

1. **Check the live scene after the restart.** Confirm that the cabinet is at (0.60, 0.12) m and that all four bottles sit on their shelves. Use `snapshot_cloud.py` and the fisheye view.
2. **Run `scripts/calibrate.py --write`** with `VIAM_API_KEY` and `VIAM_API_KEY_ID`. Then confirm three things:
   - every arm reports kinematics;
   - `shelf-cam` and `overhead-cam` are within 10 mm and 2° of the board fit;
   - the TCP offset is 103 mm.

   Also check whether Viam's `arm-1` end frame is `panda_hand` or `panda_link8`. If it is the flange, rotate `wrist-cam`, `gripper`, and `hopper-roller` by −45° about Z.
3. **Record the door arcs.** `cabinet_layout.left_door_arc` and `right_door_arc` are Viam poses along each handle's arc. Record them with `scripts/run_cabinet_motion.py` adapted to the two hinges, or by hand in CONTROL. Until they exist, `run` reports `left_door_arc is not calibrated` unless the doors are already open.
4. **`identify` on Plug.** This is the first live end-to-end pass to record.
5. **Full run on Plug:** grasp, extraction, pour, and dispense. In order:
   - tune the `tcp_depth_m` setting;
   - check that the joint 7 roll stays within ±166°, using the joint 7 margins from the reach report;
   - tune the roller drive (stiffness 0.02 N·m/deg);
   - measure the hopper chute exit against the well with `overhead-cam`.
6. **TFLite classifier:** a second opinion next to the barcode. See the status table.
7. **Release:** update `meta.json`, push, and paste the final sanitized machine JSON into the submission.

## Known limits

- Tablet physics: 8 mm spheres in a four-pocket roller have not been run end to end in v3. The dispense check counts tracked tablet props in each well, so a silent miss can't pass.
- Reachability is a geometric study: capsule links and an analytic Franka model. It is not the Viam planner. Collision margins in the lower bay are tight.
- The wrist barcode reads assume the label faces the opening. A bottle rotated by more than about 50° needs a re-scan from another angle; the controller tries 3 viewpoints.
