# Supplied pill station

The source bottle and eight-well tray USDs came from `pill_station-20261211T165009Z-1-001.zip`. The bottle carries six independently simulated 8 mm spherical tablets. The station script in the ZIP refers to a hopper USD outside the bundle. [The hopper render](source/hopper-reference.png) guided the separate [wrist-tool prototype](hopper/model.py), with a 46 mm intake to fit the supplied 44 mm neck and 56 mm shoulder, an indexed roller, and a chute.

| Type | Bottle and tablet color | Classifier label |
| --- | --- | --- |
| A | Red | `demo-pill-a` |
| B | Blue | `demo-pill-b` |
| C | Purple | `demo-pill-c` |
| D | Green | `demo-pill-d` |

## Build

Compile the hopper using the pinned [USDCraft checkout](../hopper/README.md), then build the colored station with OpenUSD Python:

```sh
uv run --project /path/to/USDCraft usdcraft compile "$PWD/assets/pill-station/hopper/model.py" \
  --output "$PWD/assets/pill-station/hopper/build" --no-render
python scripts/build_pill_station.py
```

Open `build/station.usda` in Isaac Sim. The assembly includes the four loaded bottles, matching sample tablets, trays, and the prototype tool. `vial-A.usdc` through `vial-D.usdc` retain the supplied bottle geometry as single rigid bodies for grasp training. The filled `bottle-*.usdc` exports retain the original independent tablet bodies.

Choose `"method": "color"` in the existing Viam `pill-classifier` service to identify these tablets. Keep its region of interest on a neutral pickup pocket with one exposed tablet and keep the colored bottles outside that crop. The default classifier remains QR for the original workcell tokens.

The prototype housing is the wrist attachment body and `feeder_roller` is the actuation joint. Before deployment, calibrate the wrist mount and check bottle seating, repeated 8 mm tablet feeds, and tray alignment. The archive's eight-well ring and 8 mm tablets have a different geometry from the existing seven-well QR workcell. [Viam Isaac Sim mounting support](https://github.com/viam-modules/viam-isaac-sim#mounting-an-arm-on-another-robot)
