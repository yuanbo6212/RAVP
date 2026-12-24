"""Export Masnavi et al.'s six-wall scene and recorded target commands.

The public ROS1 bags contain body-frame Twist commands without odometry.
The exported poses reconstruct the commanded planar paths from the launch
pose using zero-order hold, with time measured from the first bag message.
"""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from struct import Struct
from urllib.request import urlopen
from xml.etree import ElementTree


REPOSITORY = "https://github.com/Houman-HM/cem_batch_projection_vis_planner"
COMMIT = "0dcd2635af7c376c8082958d6b985a4f292bff55"
RAW_ROOT = (
    "https://raw.githubusercontent.com/Houman-HM/cem_batch_projection_vis_planner/"
    f"{COMMIT}/cem_vis_planner"
)
LAUNCH = "launch/6_wall_world.launch"
WALLS = tuple(f"urdf/big_wall_{i}.urdf" for i in range(1, 7))
TARGET = "urdf/target.urdf"
BAGS = {
    "target_vel_05": ("target_trajectory_bag_files/6_wall_target_vel_05.bag", 0.5),
    "target_vel_1": ("target_trajectory_bag_files/6_wall_target_vel_1.bag", 1.0),
}
SOURCE_HASHES = {
    LAUNCH: "0152dfdf77cce783f7842931f73a800eb1069d278dd1d49723c35ab6066f9174",
    WALLS[0]: "88145044e033061ce54612169c0deedaa0b9e495ee885e56b87ecd838aa46354",
    WALLS[1]: "a0dab85937de37a16c4a8c527e78bca44d07c8fce19065abd328befc965f2b77",
    WALLS[2]: "b50a73a4533b9c05ebeec039c90571876e95dc35bde692ecf984d2a1662877ff",
    WALLS[3]: "60f035270817a16d957a7c4b9ec603d6703fe995c55c216a55afd2c08a9213ec",
    WALLS[4]: "ff79cc9f2a614bf01bf71ddcb43d7fa1493df9d11c1807f7f300c98946a80843",
    WALLS[5]: "9085af12ee6aee8a308940ff51e03ef7d34b6a081db3b31530f3af3f77cbd8a5",
    TARGET: "443c45e1665ae2a92ae5b08b7fef9a4f7257cf7badc9db9c1d4993dd250c0dca",
    BAGS["target_vel_05"][0]: "6db93f89d504685d85a2636f3a723101f30e93eca6cbe7946bae85511c49719f",
    BAGS["target_vel_1"][0]: "03d8d744c8b84d013c5f524ffa48d61c20b7cd152317353659edd251d80fa0db",
}
PLANAR_MOVE_SOURCE = (
    "https://github.com/ros-simulation/gazebo_ros_pkgs/blob/noetic-devel/"
    "gazebo_plugins/src/gazebo_ros_planar_move.cpp"
)
NS = 1_000_000_000
U32 = Struct("<I")
ROS_TIME = Struct("<II")
TWIST = Struct("<6d")
TARGET_TOPIC = b"/target/cmd_vel"
TWIST_TYPE = b"geometry_msgs/Twist"


def read_source(relative_path, source_root):
    if source_root is None:
        with urlopen(f"{RAW_ROOT}/{relative_path}", timeout=30) as response:
            data = response.read()
    else:
        data = (source_root / relative_path).read_bytes()
    digest = sha256(data).hexdigest()
    if digest != SOURCE_HASHES[relative_path]:
        raise ValueError(f"SHA-256 mismatch for {relative_path}: {digest}")
    return data


def xml_vector(text):
    values = [float(component) for component in text.split()]
    if len(values) != 3:
        raise ValueError(f"Expected three XML vector components: {text}")
    return values


def read_world(sources):
    launch = ElementTree.fromstring(sources[LAUNCH])
    args = {node.attrib["name"]: node.attrib["default"] for node in launch.findall("arg")}
    walls = []
    for index, path in enumerate(WALLS, 1):
        urdf = ElementTree.fromstring(sources[path])
        collision_size = xml_vector(urdf.find(".//collision/geometry/box").attrib["size"])
        visual_size = xml_vector(urdf.find(".//visual/geometry/box").attrib["size"])
        if visual_size != collision_size:
            raise ValueError(f"Collision and visual geometry disagree in {path}")
        walls.append({
            "name": args[f"robot_{index}_name"],
            "xyz_m": [float(args[f"{axis}_{index}"]) for axis in ("x", "y", "z")],
            "size_m": collision_size,
            "rpy_rad": [float(args[f"{axis}_{index}"]) for axis in ("roll", "pitch", "yaw")],
        })

    target = ElementTree.fromstring(sources[TARGET])
    target_link = target.find("link[@name='pillar_box']")
    cylinder = target_link.find("visual/geometry/cylinder")
    origin = target.find("joint[@name='pillar_box_base_link_joint']/origin")
    return {
        "walls": walls,
        "drone_start_xyz_m": [float(args[f"drone_{axis}"]) for axis in ("x", "y", "z")],
        "drone_start_rpy_rad": [0.0, 0.0, float(args["drone_yaw"])],
        "target_start_xyz_m": [float(args[f"{axis}_target"]) for axis in ("x", "y", "z")],
        "target_start_rpy_rad": [
            float(args[f"{axis}_target"]) for axis in ("roll", "pitch", "yaw")
        ],
        "target_visual": {
            "radius_m": float(cylinder.attrib["radius"]),
            "length_m": float(cylinder.attrib["length"]),
            "offset_xyz_m": xml_vector(origin.attrib["xyz"]),
            "has_collision": target_link.find("collision") is not None,
        },
    }


def read_block(stream):
    """Read one ROS bag length-prefixed block."""
    length, = U32.unpack(stream.read(U32.size))
    block = stream.read(length)
    if len(block) != length:
        raise ValueError("Truncated ROS bag block")
    return block


def header_fields(payload):
    stream = BytesIO(payload)
    fields = {}
    while stream.tell() < len(payload):
        key, separator, value = read_block(stream).partition(b"=")
        if not separator or key in fields:
            raise ValueError("Invalid ROS bag header field")
        fields[key] = value
    return fields


def bag_records(payload):
    stream = BytesIO(payload)
    while stream.tell() < len(payload):
        header = header_fields(read_block(stream))
        data = read_block(stream)
        if header[b"op"] == b"\x05":
            if header[b"compression"] != b"none":
                raise ValueError("The original public ROS bags use uncompressed chunks")
            yield from bag_records(data)
        else:
            yield header, data


def target_commands(bag):
    magic = b"#ROSBAG V2.0\n"
    if not bag.startswith(magic):
        raise ValueError("Expected a ROSBAG V2.0 file")
    connections = {}
    messages = []
    for header, data in bag_records(bag[len(magic):]):
        operation = header[b"op"]
        if operation == b"\x07":
            connections[header[b"conn"]] = (header[b"topic"], header_fields(data)[b"type"])
        elif operation == b"\x02":
            messages.append((header, data))
    if set(connections.values()) != {(TARGET_TOPIC, TWIST_TYPE)}:
        raise ValueError("Expected only the original target Twist topic, without odometry")
    commands = []
    for header, data in messages:
        if header[b"conn"] not in connections:
            raise ValueError("Message uses an unregistered ROS bag connection")
        seconds, nanos = ROS_TIME.unpack(header[b"time"])
        command = TWIST.unpack(data)
        time_ns = seconds * NS + nanos
        if commands and time_ns <= commands[-1][0]:
            raise ValueError("Original target command times must be strictly increasing")
        if not all(math.isfinite(value) for value in command):
            raise ValueError("Non-finite target command")
        commands.append((time_ns, *command))
    if len(commands) < 2:
        raise ValueError("Expected at least two recorded target commands")
    return commands


def integrate_planar_commands(commands, start_xyz, start_yaw):
    """Integrate the body-frame velocities between consecutive command stamps."""
    x, y, z = start_xyz
    yaw = start_yaw
    origin_ns = commands[0][0]
    samples = []
    distance = 0.0
    for current, upcoming in zip(commands, commands[1:]):
        stamp, vx, vy, _, _, _, omega = current
        dt = (upcoming[0] - stamp) / NS
        samples.append([(stamp - origin_ns) / NS, x, y, z, yaw])
        half_turn = 0.5 * omega * dt
        distance_scale = dt * (math.sin(half_turn) / half_turn if half_turn else 1.0)
        mid_yaw = yaw + half_turn
        cos_yaw = math.cos(mid_yaw)
        sin_yaw = math.sin(mid_yaw)
        x += distance_scale * (cos_yaw * vx - sin_yaw * vy)
        y += distance_scale * (sin_yaw * vx + cos_yaw * vy)
        yaw += 2.0 * half_turn
        distance += dt * math.hypot(vx, vy)
    samples.append([(commands[-1][0] - origin_ns) / NS, x, y, z, yaw])
    return samples, distance


def export_assets(source_root=None):
    sources = {name: read_source(name, source_root) for name in SOURCE_HASHES}
    world = read_world(sources)
    routes = []
    for name, (bag_path, nominal_speed) in BAGS.items():
        commands = target_commands(sources[bag_path])
        samples, distance = integrate_planar_commands(
            commands, world["target_start_xyz_m"], world["target_start_rpy_rad"][2]
        )
        first_ns = commands[0][0]
        routes.append({
            "id": name,
            "source_bag": bag_path,
            "topic": TARGET_TOPIC.decode(),
            "message_type": TWIST_TYPE.decode(),
            "bag_start_time_ns": first_ns,
            "nominal_speed_mps": nominal_speed,
            "peak_command_speed_mps": max(math.hypot(row[1], row[2]) for row in commands),
            "duration_s": samples[-1][0],
            "commanded_distance_m": distance,
            "command_columns": ["offset_ns", "vx", "vy", "vz", "wx", "wy", "wz"],
            "commands": [[row[0] - first_ns, *row[1:]] for row in commands],
            "sample_columns": ["t_s", "x_m", "y_m", "z_base_m", "yaw_rad"],
            "samples": samples,
        })
    return {
        "schema": "masnavi_six_wall_assets_v1",
        "source": {
            "repository": REPOSITORY,
            "commit": COMMIT,
            "doi": "10.1109/LRA.2022.3190087",
            "files": [
                {"path": name, "sha256": SOURCE_HASHES[name], "size_bytes": len(data)}
                for name, data in sources.items()
            ],
        },
        "world": world,
        "route_reconstruction": {
            "type": "zero_order_hold_body_frame_twist",
            "reference": PLANAR_MOVE_SOURCE,
            "time_origin": "first recorded command",
            "pose_reference": "target base with initial pose from the original launch file",
        },
        "routes": routes,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path,
                        help="Local cem_vis_planner directory at the pinned source revision")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assets = export_assets(args.source_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(assets, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    for route in assets["routes"]:
        print(f"{route['id']}: {len(route['samples'])} samples, {route['duration_s']:.2f} s, "
              f"{route['commanded_distance_m']:.2f} m")


if __name__ == "__main__":
    main()
