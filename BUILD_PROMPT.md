# P.L.U.G_Bot build brief

Use the existing Plug machine in Hackathons → Sim Jam. Build a one-arm Isaac Sim workcell with a Franka on an x-axis rail, a row of four inert pill cartridges A–D, a fixed indexed roller hopper, a close-up QR camera, and seven tray wells. Keep the overhead camera and world state store for observing the scene.

1. Move the rail to the day's bottle and use the Franka to dock it at the dispenser. In the first simulation, introduce one pre-staged token corresponding to the docked bottle as a scripted feed.
2. Index the roller by 180 degrees and verify the pill lands in the pickup pocket.
3. Read the QR with the inspection camera, compare it with the planned type, and only then move the token into the correct well.
4. Return the bottle to its row and reset the roller to its load position. The demo schedule is A, B, C, D, A, B, C. Verify that every token stays in its assigned well.

Expose `reset`, `run`, and `status` through the Viam Python module's `simjam-test` service. A run reports the current step and expected and observed pill types for each day, the first failure, and elapsed time. Calibrate all transforms on the cloud machine and demonstrate a clean run and a wrong-class failure before submitting.
