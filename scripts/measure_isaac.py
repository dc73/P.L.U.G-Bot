"""Measure Isaac render throughput without requesting frames or moving the arm."""
import argparse
import asyncio
import json
import os

from viam.components.generic import Generic
from viam.robot.client import RobotClient


def rates(start, end):
    a, b = start["perf_totals"], end["perf_totals"]
    loops = int(b["playing_loops"] - a["playing_loops"])
    wall = b["playing_loop_s"] - a["playing_loop_s"]
    simulated = b["sim_s"] - a["sim_s"]
    step = b["playing_step_s"] - a["playing_step_s"]
    if loops <= 0 or wall <= 0 or simulated <= 0 or step < 0:
        raise ValueError("No continuous run detected. Check world status and sample for longer.")
    return {
        "frames": loops, "wall_s": round(wall, 3), "sim_s": round(simulated, 3),
        "render_fps": round(loops / wall, 3), "real_time_factor": round(simulated / wall, 3),
        "step_ms_per_frame": round(1000 * step / loops, 2),
        "other_ms_per_frame": round(1000 * (wall - step) / loops, 2),
        "active_cameras_at_end": sorted(n for n, c in end["cameras"].items() if not c["paused"]),
    }


async def measure(address, seconds):
    opts = RobotClient.Options.with_api_key(api_key=os.environ["VIAM_API_KEY"],
                                           api_key_id=os.environ["VIAM_API_KEY_ID"])
    async with await RobotClient.at_address(address, opts) as machine:
        world = Generic.from_robot(machine, "world")

        async def status():
            sample = await world.do_command({"command": "status"}, timeout=30)
            if sample.get("mock") or not sample.get("playing"):
                raise RuntimeError("Expected a playing Isaac Sim world")
            return sample

        start = await status()
        await asyncio.sleep(seconds)
        return rates(start, await status())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address")
    parser.add_argument("--seconds", type=float, default=20)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(measure(args.address, args.seconds)), indent=2))
