"""Physical pour and roller dispense on the Plug cloud machine, driven over the Viam API.

Nothing is teleported. The Franka grips bottle A, carries it out and rolls joint 7 so
the tablets fall into the wrist hopper. The chute then goes over each requested well
and the roller turns in quarter steps until a tablet lands, measured from the tracked
tablet poses. Joint paths come from ``dist/pour-path.json`` (scripts/plan_pour_path.py).

    VIAM_API_KEY=... VIAM_API_KEY_ID=... venv/bin/python scripts/cloud_pour.py --days MON

Writes ``dist/cloud-pour/report.json`` and camera snapshots.
"""
import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.robot.client import RobotClient
from viam.services.generic import Generic as Service

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import layout as L  # noqa: E402

ADDRESS = "plug-main.npt87cjkka.viam.cloud"
DAYS = list(L.DAY_TAGS)


class Failed(Exception):
    pass


def quat_rot(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "dist/pour-path.json")
    parser.add_argument("--bottle", default="A")
    parser.add_argument("--days", default="MON", help="comma-separated days to fill from this bottle")
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/cloud-pour")
    parser.add_argument("--no-reset", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(args.plan.read_text())
    bottle = plan["bottles"][args.bottle]
    days = [DAYS.index(d.strip().upper()) for d in args.days.split(",") if d.strip()]
    letter = args.bottle.lower()
    mine = [f"tablet-{letter}-{n}" for n in range(1, 7)]
    everyone = [f"tablet-{k}-{n}" for k in "abcd" for n in range(1, 7)]

    opts = RobotClient.Options.with_api_key(os.environ["VIAM_API_KEY"], os.environ["VIAM_API_KEY_ID"])
    async with await RobotClient.at_address(ADDRESS, opts) as robot:
        arm = Arm.from_robot(robot, "arm-1")
        roller = Arm.from_robot(robot, "hopper-roller")
        gripper = Gripper.from_robot(robot, "gripper")
        world = Generic.from_robot(robot, "world")
        test = Service.from_robot(robot, "simjam-test")
        t0 = time.monotonic()
        log = []

        def mark(step, **extra):
            entry = {"t": round(time.monotonic() - t0, 1), "step": step, **extra}
            log.append(entry)
            print("STEP", json.dumps(entry), flush=True)

        async def joints(a=arm):
            return np.degrees((await a.do_command({"command": "get_joint_positions_radians"}, timeout=10))["values"])

        async def goto(name, target, tol=1.0, limit=120):
            await arm.do_command({"command": "set_joint_targets_radians",
                                  "values": np.radians(target).tolist()}, timeout=10)
            deadline = time.monotonic() + limit
            while time.monotonic() < deadline:
                q = await joints()
                if np.max(np.abs(q - np.asarray(target))) < tol:
                    return
                await asyncio.sleep(0.25)
            raise Failed(f"{name}: arm stalled at {np.round(q, 1).tolist()}")

        async def prop(name):
            r = await world.do_command({"command": "get_prop_pose", "prop": name}, timeout=10)
            return np.array(r["pose"]["position"]), r["pose"]["orientation_wxyz"]

        async def hand():
            p = await arm.get_end_position(timeout=10)
            from viam.proto.common import Orientation  # noqa: F401
            # Viam orientation vector -> rotation (same convention as plug_controller.ov_to_rot)
            from models.plug_controller import ov_to_rot
            return L.ARM_BASE + np.array([p.x, p.y, p.z]) / 1000, ov_to_rot(p.o_x, p.o_y, p.o_z, p.theta)

        async def in_hopper():
            origin, rot = await hand()
            out = {}
            for name in mine:
                x, y, z = rot.T @ ((await prop(name))[0] - origin)
                out[name] = [round(x, 3), round(y, 3), round(z, 3)]
            inside = [n for n, (x, y, z) in out.items() if .05 < x < .21 and math.hypot(y, z - .127) < .04]
            return inside, out

        async def in_well(i):
            x0, y0, z0 = L.WELLS[i]
            found = []
            for name in everyone:
                x, y, z = (await prop(name))[0]
                if abs(x - x0) < L.WELL_INNER[0] / 2 and abs(y - y0) < L.WELL_INNER[1] / 2 and z0 < z < z0 + 0.03:
                    found.append(name)
            return found

        async def snap(tag):
            for cam in ("camera-1", "overhead-cam"):
                try:
                    img = (await Camera.from_robot(robot, cam).get_images(timeout=15))[0][0]
                    (args.out / f"{tag}-{cam}.jpg").write_bytes(img.data)
                except Exception as error:  # noqa: BLE001 - snapshots are evidence only
                    print("snapshot failed", cam, error, flush=True)

        async def roller_turn(deg):
            now = (await roller.do_command({"command": "get_joint_positions_radians"}, timeout=5))["values"][0]
            target = now + math.radians(deg)
            await roller.do_command({"command": "set_joint_targets_radians", "values": [target]}, timeout=5)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                now = (await roller.do_command({"command": "get_joint_positions_radians"}, timeout=5))["values"][0]
                if abs(now - target) < math.radians(4):
                    return round(math.degrees(now), 1)
                await asyncio.sleep(0.1)
            raise Failed(f"roller stalled at {math.degrees(now):.0f} deg")

        async def holding():
            s = await gripper.is_holding_something(timeout=10)
            return s.is_holding_something, (getattr(s, "meta", None) or {}).get("jaw_m")

        report = {"bottle": args.bottle, "days": {}, "steps": log}
        try:
            if not args.no_reset:
                mark("reset", result=await test.do_command({"command": "reset"}, timeout=180))
            pick = bottle["pick"]
            await goto("clear shelves", plan["side"])
            await goto("orient fingers", [pick["OUT"][0] - 70, *pick["OUT"][1:]])
            await gripper.open(timeout=30)
            await asyncio.sleep(1.0)
            for name in ("OUT", "PRE", "GRASP"):
                await goto(name, pick[name], tol=0.5)
            mark("straddle", vial=np.round((await prop(f"vial-{letter}"))[0], 4).tolist())
            await gripper.grab(timeout=40)
            held, jaw = await holding()
            mark("grip", holding=held, jaw_m=jaw)
            if not held:
                raise Failed("no grip on the vial")
            seat_z = L.bottle_position(args.bottle)[2]
            for name in ("LIFT", "BACK", "CLEAR"):
                await goto(name, pick[name], tol=0.85)
            vial = (await prop(f"vial-{letter}"))[0]
            mark("extracted", vial=np.round(vial, 4).tolist())
            if vial[2] < seat_z + .008 or vial[0] + L.VIAL_RADIUS >= L.CABINET_FRONT_X:
                raise Failed("vial not lifted clear of the cabinet")
            await snap("1-extracted")
            for i, q in enumerate(bottle["pour"]):
                await goto(f"pour {i}", q, tol=0.95)
                if not (await holding())[0]:
                    raise Failed("lost grip during the pour")
            await asyncio.sleep(2.5)
            inside, hand_frame = await in_hopper()
            mark("poured", in_hopper=len(inside), hand_frame=hand_frame,
                 vial=np.round((await prop(f"vial-{letter}"))[0], 4).tolist())
            await snap("2-poured")
            used = set()
            for i in days:
                well = bottle["wells"][i]
                for q in [*well["approach"], well["q"]]:
                    await goto(f"over {DAYS[i]}", q, tol=0.8)
                await asyncio.sleep(1.0)
                before = set(await in_well(i))
                new, turns = [], 0
                for turns in range(1, args.turns + 1):
                    angle = await roller_turn(90)
                    await asyncio.sleep(2.0)
                    new = [n for n in await in_well(i) if n not in before]
                    inside, _ = await in_hopper()
                    mark(f"turn {DAYS[i]}", roller_deg=angle, new_in_well=new, in_hopper=len(inside))
                    if new:
                        break
                ok = len(new) == 1 and new[0] in mine and new[0] not in used
                used.update(new)
                report["days"][DAYS[i]] = {"landed": new, "turns": turns, "ok": ok}
                await snap(f"3-{DAYS[i]}")
                for q in reversed(well["approach"]):
                    await goto("leave well", q, tol=1.0)
            await goto("back to pour", bottle["pour"][-1], tol=1.0)
            for q in reversed(bottle["pour"][:-1]):
                await goto("unpour", q, tol=1.0)
            await asyncio.sleep(1.5)
            for name in ("CLEAR", "BACK", "LIFT", "GRASP"):
                await goto(f"return {name}", pick[name], tol=0.85)
            await gripper.open(timeout=30)
            await asyncio.sleep(1.0)
            for name in ("PRE", "OUT"):
                await goto(f"retreat {name}", pick[name], tol=1.0)
            await goto("orient back", [pick["OUT"][0] - 70, *pick["OUT"][1:]])
            await goto("side", plan["side"])
            await goto("home", plan["home"])
            placed = (await prop(f"vial-{letter}"))[0]
            mark("returned", seat_error_mm=round(1000 * float(np.linalg.norm(placed - L.bottle_position(args.bottle))), 1))
        except Failed as error:
            report["failure"] = str(error)
            mark("failed", reason=str(error))
            await arm.stop(timeout=10)
        report["wells"] = {DAYS[i]: await in_well(i) for i in range(7)}
        report["passed"] = "failure" not in report and all(d["ok"] for d in report["days"].values())
        report["run_s"] = round(time.monotonic() - t0, 1)
        await snap("4-end")
        (args.out / "report.json").write_text(json.dumps(report, indent=1))
        print("CLOUD POUR", json.dumps({k: report[k] for k in ("passed", "days", "wells", "run_s")}
                                       | ({"failure": report["failure"]} if "failure" in report else {})), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
