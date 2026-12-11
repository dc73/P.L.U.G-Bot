# Plug kitchen

Open [kitchen.usda](kitchen.usda) in Isaac Sim for the original kitchen stage. It includes a cabinet run, countertop, sink, faucet, backsplash, and medicine cabinet. The standalone stage contains the room geometry. Plug adds its robot and cameras through Viam.

[props.json](props.json) contains the same backdrop as fixed Isaac world props. The checked-in [machine config](../../machine-configs/isaac.json) includes them for the single-Franka workflow. On the live Plug machine, use **CONTROL → camera-1** to see the room and arm, or **CONTROL → overhead-cam** for the top-down work area.

Regenerate the standalone stage from the project root with `python scripts/build_kitchen.py` in an environment with OpenUSD Python bindings. All kitchen geometry is authored in this repository. The [Imagine.io SimReady Homes dataset](https://huggingface.co/datasets/imagineio/PhysicalAI-SimReady-Homes) was considered as a source and requires gated download access.
