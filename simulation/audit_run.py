"""Independently score one captured Gazebo flight using its frozen registration."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from experiments.audit_gazebo_main_v93 import audit, read


ARMS = ("window_online", "fixed_suffix_q24", "dense_q24", "uast_common_planar")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.run / "manifest.json")
    registration_bytes = args.registration.read_bytes()
    if sha256(registration_bytes).hexdigest() != manifest["registration_sha256"]:
        raise ValueError("The supplied registration differs from the captured run")
    if sha256((args.run / "world.sdf").read_bytes()).hexdigest() != manifest["sdf_sha256"]:
        raise ValueError("The captured world differs from the run manifest")
    arm = manifest["arm"]
    if arm not in ARMS:
        raise ValueError(f"Unsupported simulation arm {arm}")
    registry = json.loads(registration_bytes)
    case, = [row for row in registry["cases"] if row["case"] == manifest["case"]]
    result = audit(args.run, case, arm)
    result.pop("source")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["actor_route_matches"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
