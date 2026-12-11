# Single-Franka workcell assets

`rail.urdf` defines the 0.90 m carriage travel. The workcell archive combines the rail, compiled roller USD, four upright cartridge bodies, and four QR-textured token types. The generator uses OpenCV and OpenUSD in a Python environment that provides `cv2` and `pxr`.

From the repository root, after compiling the [roller prototype](../roller-hopper/README.md):

```sh
python scripts/build_workcell.py
tar -czf assets/workcell/build/plug-workcell.tar.gz -C assets/workcell/build .
viam packages upload --path=assets/workcell/build/plug-workcell.tar.gz \
  --org-id=6d6c7293-bc67-43e4-9c8b-31c76aac27d3 --name=plug-workcell --version=0.0.1 --type=archive
```

The bottle is an upright cartridge prop. Its tokens are pre-staged offscreen and enter the hopper through the scripted handoff once the bottle is docked. Verify the rail carriage link, Franka mount, and gripper frame path on the version of the Isaac module installed on Plug. The draft poses are starting coordinates.
