# Cabinet and bottle retrieval

The kitchen task starts with the cabinet closed and an upright bottle inside. The first PPO stage uses the Franka's physical contact to learn to open the cabinet. The bottle is in the scene for the subsequent retrieval stage. A door-only checkpoint is a warm start for the full task.

## Start the local PPO run

Compile the cabinet using the pinned USDCraft checkout, then run Isaac Lab with Isaac Sim and RSL-RL installed. From the project root:

```sh
uv run --project /path/to/USDCraft usdcraft compile "$PWD/assets/cabinet/model.py" \
  --output "$PWD/assets/cabinet/build" --no-render
python scripts/build_pill_station.py
python training/cabinet_train.py --rl_library rsl_rl --num_envs 16 --max_iterations 6 --seed 42 --experiment_name plug_cabinet_door physics=isaacsim_physx --viz none
```

The first reward targets a 70° door opening. For retrieval, add observations and rewards for finger contact, bottle lift, bottle clearance from the door, and handoff placement. Evaluate completed episodes from contact and poses. Keep standalone preview, training, and live Viam verification results distinct. [Isaac Lab imitation learning](https://isaac-sim.github.io/IsaacLab/main/source/features/imitation-learning/index.html)
