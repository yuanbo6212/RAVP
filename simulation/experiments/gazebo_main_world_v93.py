"""Build the registered V93 occluding 3D corridors and drive their physical actors."""

from argparse import ArgumentParser
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from xml.etree import ElementTree as ET

from gazebo_moving_world_v80 import TARGET_CMD_TOPIC, TARGET_ODOM_TOPIC
from gazebo_rgbd_world_v76 import (
    BLOCKER_ODOMETRY_TOPIC, BLOCKER_TWIST_TOPIC, add, box_model, inertia,
    plugin, wall_planning_bounds, write_world as base_world,
)


DURATION_S = 14.
TARGET_HALF_M = (.17, .23, .80)
TARGET_PRIOR_SPEED_MS = .95
BLOCKER_PRIOR_SPEED_MS = .90
TARGET_COLOR = (.07, .90, .05, 1.)
BLOCKER_COLOR = (.72, .13, .10, 1.)
WALL_COLOR = (.56, .50, .42, 1.)


def control_knot(seconds):
    return ceil(seconds*10-1e-8)/10


def make_case(name, kind, sign, wall_x, wall_y, wall_width, turn, crossing, *, development=False):
    walls = []
    if kind != "dynamic":
        walls.append({"xyz_m": [wall_x, sign*wall_y, 1.30], "size_m": [.52, wall_width, 2.60]})
    if kind in {"offset_walls", "mixed_dual"}:
        walls.append({"xyz_m": [wall_x+.68, -sign*1.85, 1.25], "size_m": [.70, .62, 2.50]})
    turns = kind != "dynamic"
    target = {"initial_xyz_m": [5.60, -sign*(.55 if turns else .09), .80], "half_m": TARGET_HALF_M,
              "velocity_schedule": [[0., .11, 0.], [control_knot(turn), .10, sign*(.62 if turns else .12)],
                                    [control_knot(turn+4.6), .085, -sign*(.51 if turns else .19)]]}
    blocker = None
    crossing_x = wall_x+{"dynamic": .47, "mixed": .80, "mixed_dual": 1.45}.get(kind, .47)
    if kind in {"dynamic", "mixed", "mixed_dual"}:
        blocker = {"initial_xyz_m": [crossing_x, -sign*1.50, 1.14], "half_m": [.38, .43, 1.14],
                   "velocity_schedule": [[0., 0., 0.], [control_knot(crossing), 0., sign*.58],
                                         [control_knot(crossing+4.5), 0., 0.],
                                         [control_knot(crossing+5.4), 0., -sign*.48],
                                         [control_knot(crossing+10.), 0., 0.]]}
    return {"case": name, "family": kind, "development": development, "seed": int(name.split("_")[-1]),
            "duration_s": DURATION_S, "start_xyzh": [0., -sign*.12, 1.75, 0.], "walls": walls,
            "anchors_xy_m": [[x, y] for x in (-.8, .25, 1.35, 2.45) for y in (-2.50, -1.30, 0., 1.30, 2.50)],
            "target": target, "blocker": blocker, "target_prior_m": [5.85, 0., .85],
            "blocker_prior_m": [crossing_x-.03, -sign*1.6, 1.14] if blocker else [100., 100., 1.]}


def validate_actor_clearance(fixture):
    for key in ("target", "blocker"):
        actor = fixture[key]
        if actor is None or not actor.get("collision", True):
            continue
        location = actor["initial_xyz_m"].copy()
        knots = actor["velocity_schedule"] + [[fixture["duration_s"], 0., 0.]]
        for (start, vx, vy), (end, _, _) in zip(knots, knots[1:]):
            following = [location[0]+vx*(end-start), location[1]+vy*(end-start), location[2]]
            for wall in fixture["walls"]:
                bounds = wall_planning_bounds(wall["xyz_m"], [h/2 for h in wall["size_m"]], wall.get("yaw_rad", 0.))
                for lower, upper in bounds:
                    overlap = all(min(a,b) < hi+padding and max(a,b) > lo-padding
                                  for a, b, lo, hi, padding in zip(location, following, lower, upper,
                                                                  actor["half_m"], strict=True))
                    if overlap:
                        raise ValueError(f"{fixture['case']} {key} overlaps a static wall")
            location = following


def registration():
    scored = [make_case(*values) for values in (
        ("wall_crossover_93010", "static", 1, 3.12, .88, 1.11, 2.45, 0.),
        ("wall_offset_93011", "static", -1, 3.73, .97, 1.20, 2.78, 0.),
        ("staggered_walls_93012", "offset_walls", 1, 3.34, 1.00, 1.28, 2.85, 0.),
        ("traffic_near_93013", "dynamic", -1, 3.02, 0., 0., 3.12, 1.75),
        ("traffic_far_93014", "dynamic", 1, 4.24, 0., 0., 3.55, 2.95),
        ("mixed_near_93015", "mixed", 1, 3.16, .83, 1.16, 2.63, 2.17),
        ("mixed_offset_93016", "mixed", -1, 3.60, 1.04, 1.32, 2.49, 3.04),
        ("mixed_two_walls_93017", "mixed_dual", -1, 3.39, .95, 1.19, 3.02, 2.54),
    )]
    development = make_case("mixed_development_93000", "mixed", 1, 3.28, .88, 1.18, 2.69, 2.25,
                            development=True)
    for case in [development, *scored]:
        validate_actor_clearance(case)
    return {"schema": "v93_gazebo_traffic_and_facades", "duration_s": DURATION_S,
            "observation": "causally delivered 20 Hz RGB-D + 50 Hz UAV odometry",
            "target_route_information": "actor driver and evaluation only",
            "runtime_inputs": "static map, shared coarse priors, delivered camera frames, current state and applied commands",
            "scored_cases": [case["case"] for case in scored], "cases": [development, *scored]}


def configure_actor(world, name, actor, color, command_topic, odometry_topic):
    model = box_model(world, name, tuple(actor["initial_xyz_m"]), tuple(2*v for v in actor["half_m"]), color)
    model.find("static").text = "false"
    link = model.find("link")
    if not actor.get("collision", True):
        link.remove(link.find("collision"))
    add(link, "gravity", "false")
    inertia(link, 24., (5., 5., 3.))
    plugin(model, "velocity-control", "VelocityControl", {"topic": command_topic})
    plugin(model, "odometry-publisher", "OdometryPublisher", {
        "dimensions": 3, "odom_publish_frequency": 50, "odom_topic": odometry_topic,
    })


def write_world(path, fixture):
    with TemporaryDirectory(prefix="ravp_v93_world_") as cache:
        skeleton = Path(cache)/"skeleton.sdf"
        base_world(skeleton, "static_corner")
        tree = ET.parse(skeleton)
    world = tree.find("world")
    for name in ("wall", "target_marker"):
        world.remove(world.find(f"model[@name='{name}']"))
    for index, wall in enumerate(fixture["walls"]):
        model = box_model(world, f"registered_wall_{index}", tuple(wall["xyz_m"]), tuple(wall["size_m"]), WALL_COLOR)
        yaw = wall.get("yaw_rad", 0.)
        if yaw:
            model.find("pose").text = " ".join(map(str, (*wall["xyz_m"], 0, 0, yaw)))
    configure_actor(world, "target_marker", fixture["target"], TARGET_COLOR, TARGET_CMD_TOPIC, TARGET_ODOM_TOPIC)
    if fixture["blocker"] is not None:
        configure_actor(world, "blocker", fixture["blocker"], BLOCKER_COLOR, BLOCKER_TWIST_TOPIC, BLOCKER_ODOMETRY_TOPIC)
    x, y, z, yaw = fixture["start_xyzh"]
    world.find("model[@name='ravp_quad']/pose").text = f"{x} {y} {z} 0 0 {yaw}"
    ET.indent(tree)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def publish_velocity(actor, publisher, seconds):
    from gz.msgs10.twist_pb2 import Twist

    _, vx, vy = next(knot for knot in reversed(actor["velocity_schedule"]) if seconds+1e-8 >= knot[0])
    message = Twist()
    message.linear.x, message.linear.y = vx, vy
    if not publisher.publish(message):
        raise RuntimeError("Gazebo refused a registered actor velocity")
    return [vx, vy, 0.]


def drive_scene(fixture, streams, actor_publisher, current_time):
    target = publish_velocity(fixture["target"], actor_publisher, current_time)
    blocker = fixture["blocker"]
    return {"target_velocity_ms": target,
            "blocker_velocity_ms": publish_velocity(blocker, streams.blocker, current_time) if blocker else None}


def simulator_command(path, fixture):
    # Public command replay begins at t=0, so wait for transport discovery while paused.
    start = [] if fixture.get("source_split") else ["-r"]
    return ["gz", "sim", "-s", *start, "--headless-rendering", "--seed", str(fixture["seed"]),
            "-v", "3", str(path.resolve())]


def start_public_replay(streams, actor_publisher, process, fixture):
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.world_control_pb2 import WorldControl

    limit = monotonic() + 15.
    while not (actor_publisher.has_connections() and streams.vehicle.has_connections()):
        if process.poll() is not None or monotonic() >= limit:
            raise RuntimeError("Gazebo command subscribers were unavailable before public replay")
        sleep(.02)
    drive_scene(fixture, streams, actor_publisher, 0.)
    ok, reply = streams.node.request("/world/ravp_v76/control", WorldControl(pause=False),
                                     WorldControl, Boolean, 2000)
    if not ok or not reply.data:
        raise RuntimeError("Gazebo did not start the public replay clock")


def get_case(path, name):
    registry = json.loads(path.read_bytes())
    fixture, = [entry for entry in registry["cases"] if entry["case"] == name]
    return fixture


def write_registration(path):
    locked = json.dumps(registration(), indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_bytes() != locked.encode("utf-8"):
        raise ValueError("Existing registration has different bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(locked.encode("utf-8"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    arguments = parser.parse_args()
    write_registration(arguments.registration)
