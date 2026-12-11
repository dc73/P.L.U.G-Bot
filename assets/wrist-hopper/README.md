# Wrist pill hopper

This is the source of the supplied hopper from `pill_hopper-20261211T180935Z-1-001.zip`. It is a USDCraft model of a hopper that bolts to the Franka's `panda_hand` on a 5 inch side plate.
- Its mouth faces the fingers, so a vial held in the gripper pours sideways into it.
- Its four-pocket roller drops one 8 mm tablet per quarter turn.

The compiled `export/isaac/model.usdc` from the zip is the input to the scene builder:

```sh
"$ISAAC_PY" scripts/build_plug_v3.py --hopper /path/to/pill_hopper/export/isaac/model.usdc
```

The builder makes two changes and writes the result to `wrist-hopper.usdc` in the Plug workcell package:
- it removes the six preloaded tablets, because the vial supplies them;
- it gives the `feeder_roller` joint a position drive, so Viam can command quarter turns.

On the machine, the `hopper-roller` arm component mounts it on `/World/arm_1/panda_hand` with `mount_prim`. Its one-joint kinematics are in `kinematics/wrist-hopper-roller.json`.
