# Hopper for Isaac Sim

[model.py](model.py) is an original [USDCraft](https://github.com/NVlabs/USDCraft) SDK model of a fixed funnel, a driven sliding pocket, and a landing area. It uses meters and +Z up. A nominal 25 mm × 8 mm inert demo token fits the 32 mm pocket. The prismatic joint `metering_gate` travels from 0 m at the fill position to +0.060 m at the release position.

From the root of a USDCraft checkout pinned to `8522224eb333df7752bd7b8fe291720e3e54e467`:

```sh
uv sync --frozen
uv run usdcraft check /absolute/path/to/ViamCode/assets/hopper/model.py
uv run usdcraft compile /absolute/path/to/ViamCode/assets/hopper/model.py --output /absolute/path/to/ViamCode/assets/hopper/build --no-render
```

Load `build/isaac/asset.usda` in Isaac Sim, keeping its sibling layers together. For a single flattened layer, use `build/isaac/model.usdc`. The URDF output is `build/model.urdf`. Verify the joint limits in the importer’s articulation view, then set a position target at each end and inspect contact behavior with one token, a stack, and an empty throat. Use the joint’s initial target as the reset target. The asset compiler checks structure and export consistency. Contact-driven singulation still needs Isaac Sim verification.

## Deploy the file to the Viam cloud machine

Package the flattened USD and its license from the ViamCode repository root:

```sh
tar -czf assets/hopper/build/plug-bot-hopper.tar.gz \
  -C assets/hopper/build/isaac model.usdc -C ../../../.. LICENSE
viam packages upload --path=assets/hopper/build/plug-bot-hopper.tar.gz \
  --org-id=<org-id> --name=plug-bot-hopper --version=0.0.1 --type=archive
```

In the machine JSON, add an archive package named `plug-bot-hopper` with package ID `<org-id>/plug-bot-hopper` and the uploaded version. Reference `${packages.archive.plug-bot-hopper}/model.usdc` from the component or stage configuration that loads the hopper. Keep the compiled assets in the Registry package and include the authoring source and setup steps in Git. [Viam file package instructions](https://docs.viam.com/simulate/add-a-robot-model/)

## Mount on Plug’s second arm

The draft uses `arm-2` as a UR5e and `hopper-gate` as the single-joint tool controller. The Viam Isaac Sim module references the USD under the arm, removes its standalone world anchor, and adds a fixed joint from the wrist to the hopper housing. The `metering_gate` slide stays actuated.

The draft uses `/World/arm_2/wrist_3_link` and a provisional 150 mm wrist offset. Confirm both the physics link and the corresponding Viam tool frame, then calibrate an upright loading and pickup pose with clearance. Run a 0 to 60 mm gate stroke on the mounted tool and confirm the token lands in its pickup pocket. [Viam Isaac Sim mounting support](https://github.com/viam-modules/viam-isaac-sim#mounting-an-arm-on-another-robot)

## External references

| Reference | What it offers |
| --- | --- |
| [Shaztech Pilldispenser](https://github.com/Shaztech/Pilldispenser) | Printable CAD referenced from the README. Check the CAD download’s license before redistributing it. |
| [PAQ6809 pill dispenser robot](https://github.com/PAQ6809/pill-dispenser-robot) | A rotary pocket and feed tube mechanism reference. |
| [ForageFeeder](https://pmc.ncbi.nlm.nih.gov/articles/PMC10026035/) | Open-source funnel CAD under GPLv3, suitable as a geometry reference. |

The references are mechanism and CAD examples. The repository uses an original USDCraft model because no ready-to-import open-source pill-hopper URDF was verified. The model source is available under this repository’s Apache-2.0 license.
