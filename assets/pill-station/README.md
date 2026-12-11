# Supplied pill station

The source bottle and eight-well tray USDs came from `pill_station-20261211T165009Z-1-001.zip`. The bottle carries six independently simulated 8 mm spherical tablets. The station script refers to a hopper USD outside that bundle. The cabinet workcell uses the original [dispenser export](source/dispenser.usdc) from the companion `single_pill_dispenser.zip` in `files.zip`. The export contains the hopper shell, metering roller, and bottom outlet. The scene builder copies that USD byte for byte.

| Type | Bottle and tablet color | Classifier label |
| --- | --- | --- |
| A | Red | `demo-pill-a` |
| B | Blue | `demo-pill-b` |
| C | Purple | `demo-pill-c` |
| D | Green | `demo-pill-d` |

## Build

Build the colored station with OpenUSD Python:

```sh
python scripts/build_pill_station.py
```

Open `build/station.usda` in Isaac Sim to inspect the four loaded bottles, matching sample tablets, and trays. `vial-A.usdc` through `vial-D.usdc` retain the supplied bottle geometry as single rigid bodies for grasp training. The filled `bottle-*.usdc` exports retain the original independent tablet bodies. Use the [cabinet scene](CABINET_WORKFLOW.md) to view the supplied dispenser with the Franka.

Choose `"method": "color"` in the existing Viam `pill-classifier` service to identify these tablets. Keep its region of interest on a neutral pickup pocket with one exposed tablet and keep the colored bottles outside that crop. The default classifier remains QR for the original workcell tokens.

The supplied dispenser's `roller_joint` drives the metering roller. Its pocket was modeled for a 5 × 12 mm capsule. Verify whether the supplied 8 mm spheres meter singly before treating a roller rotation as a successful dispense.
