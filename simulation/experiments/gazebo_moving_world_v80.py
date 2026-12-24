"""Create and drive an observed moving marker in the Gazebo layouts."""

from xml.etree import ElementTree as ET

from gazebo_rgbd_world_v76 import add, inertia, plugin, write_world


TARGET_CMD_TOPIC = "/ravp/target/cmd_vel"
TARGET_ODOM_TOPIC = "/ravp/target/odom"

# Simulator-only route. Controllers receive the coarse corridor prior in the runner.
TARGET_SCRIPT = ((0.0, 0.13, -0.15), (3.5, 0.15, 0.28), (6.0, 0.12, -0.40))


def target_velocity(time_s):
    for begin, vx, vy in reversed(TARGET_SCRIPT):
        if time_s >= begin:
            return vx, vy
    return 0.0, 0.0


def write_moving_world(path, scene):
    write_world(path, scene)
    tree = ET.parse(path)
    target = tree.find("world/model[@name='target_marker']")
    target.find("static").text = "false"
    link = target.find("link")
    add(link, "gravity", "false")
    inertia(link, 30.0, (7.0, 7.0, 1.0))
    plugin(target, "velocity-control", "VelocityControl", {"topic": TARGET_CMD_TOPIC})
    plugin(target, "odometry-publisher", "OdometryPublisher", {
        "dimensions": 3, "odom_publish_frequency": 50, "odom_topic": TARGET_ODOM_TOPIC,
    })
    ET.indent(tree)
    tree.write(path, encoding="utf-8", xml_declaration=True)
