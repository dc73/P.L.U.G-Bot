#!/usr/bin/env python3
"""Reset and run the Sim Jam task on a configured Viam machine."""

import argparse
import asyncio
import json
import os

from viam.robot.client import RobotClient
from viam.services.generic import Generic


async def run(address: str, timeout: float) -> int:
    try:
        key = os.environ.get("VIAM_API_KEY")
        key_id = os.environ.get("VIAM_API_KEY_ID")
        if not key or not key_id:
            raise ValueError("Set VIAM_API_KEY and VIAM_API_KEY_ID")
        options = RobotClient.Options.with_api_key(key, key_id)
        machine = await asyncio.wait_for(
            RobotClient.at_address(address, options), timeout
        )
        try:
            service = Generic.from_robot(machine, "simjam-test")
            reset = await service.do_command({"command": "reset"}, timeout=timeout)
            if reset.get("reset") is not True:
                raise RuntimeError("simjam-test did not confirm reset")
            result = await service.do_command({"command": "run"}, timeout=timeout)
        finally:
            await machine.close()
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}")
        return 1

    passed = result.get("passed") is True
    print(json.dumps(result, indent=2, sort_keys=True))
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", help="Machine address from the Viam Connect tab")
    parser.add_argument(
        "--timeout", type=float, default=900, help="Timeout per operation in seconds"
    )
    args = parser.parse_args()
    return asyncio.run(run(args.address, args.timeout))


if __name__ == "__main__":
    raise SystemExit(main())
