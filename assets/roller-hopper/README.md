# Indexed roller hopper

This USDCraft concept gives Plug's second arm a gravity-fed hopper with a single-pocket drum at the outlet. The `roller_index` revolute joint turns about the local Y axis. The pocket faces the intake at 0°, rotates 180° under the chute to drop its token into the pickup pocket, then returns empty. For consecutive dispenses, confirm one token landed and the pickup pocket is clear before indexing again.

The prototype uses inert simulation tokens 25 mm in diameter and 8 mm thick. These dimensions and the wrist footprint are provisional. Use a camera or crossing sensor to detect an empty feed, a jam, or a double feed. Qualify repeatability with a full hopper and both token types before using this model in the weekly cycle.

## Compile and preview

Use the same pinned [USDCraft checkout](../hopper/README.md) as the sliding-gate model. From that checkout:

```sh
uv run usdcraft check /absolute/path/to/ViamCode/assets/roller-hopper/model.py
uv run usdcraft compile /absolute/path/to/ViamCode/assets/roller-hopper/model.py \
  --output /absolute/path/to/ViamCode/assets/roller-hopper/build --no-render
```

The export includes `build/isaac/model.usdc` for Isaac and `build/model.urdf` for URDF import. Run the standalone local preview from the project root:

```sh
~/.local/share/robotics/isaacsim-env/bin/python scripts/isaac_preview.py \
  assets/roller-hopper/build/isaac/model.usdc
```

The standalone Isaac preview passed one dispense with one token loaded. The roller reached 179.8°, the token settled in the pickup pocket, and the rendered inspection image decoded as `demo-pill-a`. Bulk loading and repeated strokes remain to be verified.

When the wrist design is ready, mount the housing at the measured tool flange and drive only `roller_index`. The half-turn is 180 degrees in the USD drive attribute and π radians in the URDF. Keep the deployed slide configuration until the roller has been checked on the arm. [Viam Isaac Sim mounting support](https://github.com/viam-modules/viam-isaac-sim#mounting-an-arm-on-another-robot)
