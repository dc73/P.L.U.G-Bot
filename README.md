# P.L.U.G Bot

P.L.U.G Bot is a Viam Sim Jam project for Isaac Sim. One Franka uses a wrist-mounted roller hopper, four EAN-13 labeled demo bottles and a seven-day organizer. The live scene uses an open cabinet. The arm physically retrieves and replaces bottle A. The weekly routine scripts the transfer of individual simulated tablets to the chute, then measures where they land.

- Module ID for development `hackathons:plug-bot`
- Implementation brief [BUILD_PROMPT.md](BUILD_PROMPT.md)
- Slide hopper [asset source and deployment](assets/hopper/README.md)
- Roller hopper prototype [asset source and preview](assets/roller-hopper/README.md)
- Kitchen background [Viam props and Isaac stage](assets/kitchen/README.md)
- First training task [Franka cabinet opening and bottle retrieval](training/README.md)
- Supplied pill station [colored bottles, tablets, and metering dispenser](assets/pill-station/README.md)
- Cabinet-to-table workflow [Isaac preview and Viam control configuration](assets/pill-station/CABINET_WORKFLOW.md)

The earlier rail workcell remains available as a separate draft with a fixed roller and QR-labeled tokens.

## Run the v3 demo in Plug

On [Plug](https://app.viam.com/machine/a82f1705-1414-4985-8643-3c121ad0a073/control), open **Control → simjam-test**. Send each command separately and wait for the response. Use **camera-1** to watch the Franka or **overhead-cam** to see the wells. The [v3 config](machine-configs/plug-v3.json) uses module 0.0.17 and archive 0.0.9.

| DoCommand | What to expect |
| --- | --- |
| `{"command":"reset"}` | Home the arm, restore the bottles and load six 6 mm demo tablets per bottle. Use before each trial. |
| `{"command":"run"}` | Run the default week. Scan A, open the fingers, grip, lift, extract, return and release it. Read both shelves, then dispense ABCDABC from Monday through Sunday. |
| `{"command":"status"}` | Read the result of the last run, including measured joints, barcodes, roller angles and tablet positions in meters. |
| `{"command":"run","mode":"pick"}` | Test the physical pickup and release of A only. |
| `{"command":"run","mode":"tray","schedule":"ABCDABC"}` | Skip pickup and verify the requested wells. Use one to seven letters A–D starting on Monday, up to six per bottle. |
| `{"command":"run","mode":"pour"}` | Experimental physical pour of A. Count tablets inside the hopper at inversion and return the vial. Tablets can spill during reversal. Reset afterward. |

The default week requires seven days beginning with A. Only the A seat has a calibrated grasp. The controller checks the requested labels at their expected seats, verifies chute alignment and waits for each 90° roller turn. It moves one tablet from its bottle to the chute exit by script. Isaac simulates the fall. The controller checks all 24 tablet poses for exactly one expected tablet per requested well. Physical metering from the hopper remains experimental.

![Seven simulated tablets in the Monday through Sunday wells](docs/week.jpg)

[Combined weekly run measurements](docs/week.json) · [Gripper camera](docs/grip.jpg) · [Physical pickup measurements](docs/pick.json)

For a separate visual check, run `venv/bin/python scripts/verify_tray.py docs/week.jpg` or pass a saved overhead JPEG. This uses the two tray markers and counts visible colored objects. Keep both markers and all wells visible. The command exits with an error for a missing marker, empty well or wrong color. The cloud controller uses pose measurements for its pass result.

## Check the bottle barcodes

In **Control → bottle-letter-detector** send either command. The detector reads the selected camera, checks the EAN-13 and returns the decoded labels in image order. A single match returns a string, several matches return a list and no match returns an empty list. See [recorded Viam responses](docs/barcode-readings.json).

| Command | Observed letters | Observed `value` |
| --- | --- | --- |
| `{"command":"Test_barcode","camera":"labels-lower"}` | B, A | `["demo-pill-b","demo-pill-a"]` |
| `{"command":"Test_barcode","camera":"labels-upper"}` | D, C | `["demo-pill-d","demo-pill-c"]` |

The four seat services `bottle-a-detector` through `bottle-d-detector` each read one half of one image. Send `{"command":"test_barcode"}` to see the observed value, the expected letter and whether they match. The color detectors are separate services named `bottle-a-color` through `bottle-d-color`. To run the barcode tests with the project dependencies, use `venv/bin/python -m unittest -v tests.test_barcode` after setup.

## v3 workcell

The v3 scene uses:
- an open-front cabinet with two shelves and lit bays;
- four EAN-13-labeled bottles, two per shelf;
- the supplied pill hopper bolted to the Franka's hand;
- wrist RGB-D, shelf RGB-D, overhead RGB-D, and fisheye cameras.

[PLUG_V3_STATUS.md](PLUG_V3_STATUS.md) has the quick start, the `simjam-test` request and response format, the control algorithm, calibration, and what is verified and what is left. To check the logic without a simulator:

```sh
./setup.sh && venv/bin/python -m unittest discover -s tests
```

## Build locally

You can use Python 3.10+ with virtual environment support. From this directory, run:

```sh
./setup.sh && ./build.sh
```

If your system Python is missing `venv` support and you have uv, seed a compatible environment and install the dependencies before running the build:

```sh
uv venv --seed venv
uv pip install --python venv/bin/python -r requirements.txt
./build.sh
```

The build creates `dist/main` and `dist/archive.tar.gz`.

## Preview the hopper in local Isaac Sim

Run the preview with the Python from your Isaac Sim installation:

```sh
~/.local/share/robotics/isaacsim-env/bin/python scripts/isaac_preview.py
```

The preview opens the compiled hopper, adds one QR-labeled token, and commands the gate to release it. It reports where the token lands and leaves the window open. The preview exercises the hopper on its own.

## Classify QR tokens in the earlier rail draft

The draft configuration adds a close-up `pill-inspection-cam` and a `pill-classifier` Viam Vision service. The workcell generator applies QR textures for pill types A–D to both faces. Park the hopper upright in a calibrated inspection pose before calling `GetClassificationsFromCamera`. The classifier returns one of `demo-pill-a` through `demo-pill-d` for a single recognized code. An unreadable, unknown, or ambiguous view yields no classification. Keep the overhead camera for counting pills in the tray wells.

The inspection camera coordinates in the draft are provisional. Frame the complete code, including its white border, and optionally set the classifier's `roi` to normalized `[left, top, right, bottom]` bounds around the pickup pocket. The weekly organizer task can compare the returned label with its synthetic schedule before placing the pill. [Viam Vision API](https://docs.viam.com/reference/apis/services/vision/)

## Connect the Isaac Sim workcell

1. Use the existing [Plug machine](https://app.viam.com/machine/a82f1705-1414-4985-8643-3c121ad0a073/configure/builder?org=6d6c7293-bc67-43e4-9c8b-31c76aac27d3) in **Hackathons → Sim Jam**. Review its resources in CONFIGURE → JSON. The [cabinet machine configuration](machine-configs/isaac-cabinet.json) pins the cabinet asset archive and the control module.
2. Start the cloud simulator and check LOGS for the Isaac world startup. In CONFIGURE, select the camera and add it to Quick Test from Test → Control. Allow several minutes for a cold start. [Viam simulator setup](https://docs.viam.com/simulate/set-up-a-simulation/)
3. For a new machine, upload or grant access to the cabinet asset archive and apply the cabinet configuration. For the earlier rail prototype, use its [draft configuration](machine-configs/isaac.json) and [asset package](assets/workcell/README.md).
4. For development, run `viam module reload --part-id <part-id>` against a cloud development machine after authenticating with `viam login`. Before judging, release the tested module through the Registry.

## View Plug in Viam

Open Plug and select **3D SCENE → Monitor** for the live robot frames and registered tabletop and well geometry. Select **CONTROL → camera-1** for the rendered kitchen workcell or **cabinet-camera** for the shelf view. [Viam 3D Scene](https://docs.viam.com/visualization/3d-scene/)

## Release for judging

Once the live workcell passes, update the URL in `meta.json` to the team’s public repository. One teammate with access to the event namespace registers and releases the module.

```sh
viam login
viam module create --name plug-bot --public-namespace hackathons
viam module update
viam module build start --version 0.0.1 --from-source --wait
```

Use an unused module name and an unused version if those values are already taken. Deploy the full release on the judged machine, install the generic service as `simjam-test`, and check LOGS. Export the final machine JSON to `machine-configs/isaac.json` after removing credentials. [Viam module CLI](https://docs.viam.com/cli/build-and-deploy-modules/)

## Run the judge demo

Set `VIAM_API_KEY` and `VIAM_API_KEY_ID` in your shell. Use the machine address from the Viam Connect tab.

```sh
venv/bin/python scripts/demo.py <machine-address>
```

The runner resets the simulation, runs the task once, prints the result and PASS or FAIL, and returns a matching exit code. In the Viam app, use the `simjam-test` service's DoCommand control to call the same operations.

| Command | Expected response |
| --- | --- |
| `{"command":"reset"}` | `{"reset":true}` |
| `{"command":"run"}` | Result with `passed`, `summary`, and `metrics` |
| `{"command":"status"}` | Most recent result, or an empty result after reset |

The submission needs a live PASS and failure cases, a deployed module release, and the final sanitized machine JSON in the public repository. Submit the team name, repository, Viam machine link, simulator, and a short description of a passing run by **4:30 p.m. Eastern on December 11**. Keep the machine online for judging and the judges’ recording. [Sim Jam submission form](https://github.com/viamrobotics/sim-jam/issues/new?template=submission.yml)

## License

Apache-2.0. See [LICENSE](LICENSE).
