# P.L.U.G Bot

P.L.U.G Bot is a Viam Sim Jam project for Isaac Sim. One rail-mounted Franka serves four bottle cartridges in a row and fills a Monday–Sunday organizer from a fixed roller dispenser. The close-up camera classifies each token before placement. The controller uses simulator poses to verify the final well positions.

- Module ID for development `hackathons:plug-bot`
- Implementation brief [BUILD_PROMPT.md](BUILD_PROMPT.md)
- Slide hopper [asset source and deployment](assets/hopper/README.md)
- Roller hopper prototype [asset source and preview](assets/roller-hopper/README.md)
- Kitchen background [Viam props and Isaac stage](assets/kitchen/README.md)
- First training task [Franka cabinet opening and bottle retrieval](training/README.md)
- Supplied pill station [colored bottles, tablets, and wrist-tool prototype](assets/pill-station/README.md)
- Cabinet-to-table workflow [Isaac preview and Viam control configuration](assets/pill-station/CABINET_WORKFLOW.md)

The single-arm workcell uses a scripted cartridge handoff in Isaac Sim. After the Franka docks a bottle, the controller introduces one corresponding pre-staged token at the hopper intake. The roller then moves that token through physics. Bottle bulk flow and live workcell calibration are pending.

## Build locally

Use Python 3.10+ with virtual environment support. From this directory, run:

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

## Classify pills at pickup

The draft configuration adds a close-up `pill-inspection-cam` and a `pill-classifier` Viam Vision service. The workcell generator applies QR textures for pill types A–D to both faces. Park the hopper upright in a calibrated inspection pose before calling `GetClassificationsFromCamera`. The classifier returns one of `demo-pill-a` through `demo-pill-d` for a single recognized code. An unreadable, unknown, or ambiguous view yields no classification. Keep the overhead camera for counting pills in the tray wells.

The inspection camera coordinates in the draft are provisional. Frame the complete code, including its white border, and optionally set the classifier's `roi` to normalized `[left, top, right, bottom]` bounds around the pickup pocket. The weekly organizer task can compare the returned label with its synthetic schedule before placing the pill. [Viam Vision API](https://docs.viam.com/reference/apis/services/vision/)

## Connect the Isaac Sim workcell

1. Use the existing [Plug machine](https://app.viam.com/machine/a82f1705-1414-4985-8643-3c121ad0a073/configure/builder?org=6d6c7293-bc67-43e4-9c8b-31c76aac27d3) in **Hackathons → Sim Jam**. Review its resources in CONFIGURE → JSON. The [draft Isaac configuration](machine-configs/isaac.json) uses the existing `world`, a rail-mounted Franka with a gripper, four upright bottles, a fixed roller dispenser, a seven-well tray, and three cameras. The asset and module entries require the corresponding Registry packages.
2. Start the cloud simulator and check LOGS for the Isaac world startup. In CONFIGURE, select the camera and add it to Quick Test from Test → Control. Allow several minutes for a cold start. [Viam simulator setup](https://docs.viam.com/simulate/set-up-a-simulation/)
3. Upload the [workcell asset package](assets/workcell/README.md), deploy the module, and apply the Isaac machine config. Verify the mounted Franka prim path, grasp and dock poses, rail travel, and inspection camera crop before triggering a run.
4. For development, run `viam module reload --part-id <part-id>` against a cloud development machine after authenticating with `viam login`. Before judging, release the tested module through the Registry.

## View Plug in Viam

Open Plug and select **3D SCENE → Monitor** for the live robot frames and geometry. The configured `world_state_store` lets the Isaac world publish simulation props there as they are added. Select **CONTROL → camera-1** for the rendered scene. The overhead and close-up camera views serve inspection and tray verification. [Viam 3D Scene](https://docs.viam.com/visualization/3d-scene/)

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
