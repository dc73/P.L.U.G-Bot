"""Replace a machine part's configuration with a JSON file through the Viam app API.

    venv/bin/python scripts/apply_config.py <part-id> machine-configs/plug-v3.json \
        --backup dist/plug-config-backup.json

Authenticates with VIAM_API_KEY and VIAM_API_KEY_ID, or with VIAM_ACCESS_TOKEN
(for example the token of a ``viam login`` session). The current configuration
is saved to --backup before it is replaced, so it can be restored with this
same script.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

from viam.app.app_client import AppClient
from viam.app.viam_client import ViamClient
from viam.rpc.dial import DialOptions, _dial_app
from viam.utils import struct_to_dict


async def app_client():
    if os.environ.get("VIAM_API_KEY") and os.environ.get("VIAM_API_KEY_ID"):
        viam = await ViamClient.create_from_env_vars()
        return viam.app_client, viam.close
    token = os.environ.get("VIAM_ACCESS_TOKEN")
    if not token:
        raise SystemExit("Set VIAM_API_KEY and VIAM_API_KEY_ID, or VIAM_ACCESS_TOKEN")
    channel = await _dial_app("app.viam.com")
    client = AppClient(channel, {"authorization": f"Bearer {token}"})

    def close():
        channel.close()

    return client, close


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part_id")
    parser.add_argument("config", type=Path)
    parser.add_argument("--backup", type=Path, required=True)
    args = parser.parse_args()
    new = json.loads(args.config.read_text())
    client, close = await app_client()
    try:
        part = await client.get_robot_part(args.part_id)
        old = part.robot_config if isinstance(part.robot_config, dict) else struct_to_dict(part.robot_config)
        args.backup.parent.mkdir(parents=True, exist_ok=True)
        args.backup.write_text(json.dumps(old, indent=2) + "\n")
        updated = await client.update_robot_part(args.part_id, part.name, new)
        config = updated.robot_config if isinstance(updated.robot_config, dict) else struct_to_dict(updated.robot_config)
        names = [c["name"] for c in config.get("components", [])]
        print(f"Updated {part.name}: {len(names)} components. Backup: {args.backup}")
    finally:
        result = close()
        if asyncio.iscoroutine(result):
            await result


if __name__ == "__main__":
    asyncio.run(main())
