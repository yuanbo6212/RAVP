"""Generate a self-contained Gazebo Harmonic RGB-D quadrotor test world."""

from math import cos, sin
from pathlib import Path
from xml.etree import ElementTree as ET


VEHICLE = "ravp_quad"
CAMERA_PITCH = 0.18
FOV = 1.20
START = (0.0, -0.15, 1.75)
TARGET = (7.0, -0.16, 0.80)
CAMERA_TOPIC = "/ravp/rgbd"
VEHICLE_TWIST_TOPIC = "/ravp/quad/cmd_vel"
ODOMETRY_TOPIC = "/ravp/quad/odom"
BLOCKER_TWIST_TOPIC = "/ravp/blocker/cmd_vel"
BLOCKER_ODOMETRY_TOPIC = "/ravp/blocker/odom"
BLOCKER_MOVE_START = 2.0
BLOCKER_MOVE_END = 5.0
BLOCKER_LATERAL_SPEED = -0.60


def add(parent, tag, value=None, **attributes):
    child = ET.SubElement(parent, tag, attributes)
    if value is not None:
        child.text = " ".join(map(str, value)) if isinstance(value, tuple) else str(value)
    return child


def plugin(parent, filename, name, settings=None):
    system = add(parent, "plugin", filename=f"gz-sim-{filename}-system", name=f"gz::sim::systems::{name}")
    for key, value in (settings or {}).items():
        add(system, key, value)
    return system


def box(link, dimensions, color, collision=True):
    if collision:
        add(add(add(add(link, "collision", name="collision"), "geometry"), "box"), "size", dimensions)
    visual = add(link, "visual", name="visual")
    add(add(add(visual, "geometry"), "box"), "size", dimensions)
    material = add(visual, "material")
    add(material, "ambient", color)
    add(material, "diffuse", color)


def inertia(link, mass, diagonal):
    inertial = add(link, "inertial")
    add(inertial, "mass", mass)
    tensor = add(inertial, "inertia")
    for key, value in zip(("ixx", "iyy", "izz"), diagonal, strict=True):
        add(tensor, key, value)


def box_model(world, name, position, dimensions, color, moving=False):
    model = add(world, "model", name=name)
    add(model, "static", str(not moving).lower())
    add(model, "pose", (*position, 0, 0, 0))
    link = add(model, "link", name="link")
    box(link, dimensions, color)
    if moving:
        add(link, "gravity", "false")
        inertia(link, 20, (4, 4, 4))
        plugin(model, "velocity-control", "VelocityControl", {"topic": BLOCKER_TWIST_TOPIC})
        plugin(model, "odometry-publisher", "OdometryPublisher", {
            "dimensions": 3, "odom_publish_frequency": 50, "odom_topic": BLOCKER_ODOMETRY_TOPIC,
        })
    return model


def wall_planning_bounds(centre, half, yaw):
    """Cover an oriented wall by four AABBs along its longest horizontal axis."""
    if not yaw:
        return [(tuple(c-h for c, h in zip(centre, half, strict=True)),
                 tuple(c+h for c, h in zip(centre, half, strict=True)))]
    c, s = cos(yaw), sin(yaw)
    x, y, z = centre
    hx, hy, hz = half
    if hx >= hy:
        hx /= 4
        ux, uy, width = c, s, hx
    else:
        hy /= 4
        ux, uy, width = -s, c, hy
    ex, ey = abs(c)*hx+abs(s)*hy, abs(s)*hx+abs(c)*hy
    boxes = []
    for index in (-3, -1, 1, 3):
        px, py = x+index*width*ux, y+index*width*uy
        boxes.append(((px-ex, py-ey, z-hz), (px+ex, py+ey, z+hz)))
    return boxes


def quadrotor(world):
    model = add(world, "model", name=VEHICLE)
    add(model, "pose", (*START, 0, 0, 0))
    base = add(model, "link", name="base_link")
    inertia(base, 1.15, (0.019, 0.019, 0.031))
    box(base, (0.24, 0.17, 0.09), (0.18, 0.22, 0.25, 1))

    camera = add(base, "sensor", name="rgbd", type="rgbd_camera")
    add(camera, "pose", (0.14, 0, 0, 0, CAMERA_PITCH, 0))
    add(camera, "always_on", "true")
    add(camera, "update_rate", 20)
    add(camera, "topic", CAMERA_TOPIC)
    intrinsics = add(camera, "camera")
    add(intrinsics, "horizontal_fov", FOV)
    image = add(intrinsics, "image")
    add(image, "width", 160)
    add(image, "height", 120)
    add(image, "format", "R8G8B8")
    clipping = add(intrinsics, "clip")
    add(clipping, "near", 0.1)
    add(clipping, "far", 30)

    force_constant = 8.54858e-6
    moment_constant = 0.016
    controller = plugin(model, "multicopter-control", "MulticopterVelocityControl", {
        "robotNamespace": "ravp/quad", "commandSubTopic": "cmd_vel", "enableSubTopic": "enable",
        "comLinkName": "base_link", "velocityGain": (2.7, 2.7, 2.7),
        "attitudeGain": (2, 3, 0.15), "angularRateGain": (0.4, 0.52, 0.18),
        "maximumLinearAcceleration": (2.0, 2.0, 2.0),
    })
    configuration = add(controller, "rotorConfiguration")
    for index, (x, y, direction) in enumerate(((.19, .19, 1), (-.19, -.19, 1), (-.19, .19, -1), (.19, -.19, -1))):
        rotor_name = f"rotor_{index}"
        joint_name = f"{rotor_name}_joint"
        rotor_link = add(model, "link", name=rotor_name)
        add(rotor_link, "pose", (x, y, 0.04, 0, 0, 0))
        inertia(rotor_link, 0.012, (1.8e-5, 1.8e-5, 3e-5))
        box(rotor_link, (0.15, 0.02, 0.008), (0.40, 0.40, 0.40, 1), collision=False)
        joint = add(model, "joint", name=joint_name, type="revolute")
        add(joint, "parent", "base_link")
        add(joint, "child", rotor_name)
        add(add(joint, "axis"), "xyz", (0, 0, 1))

        rotor = add(configuration, "rotor")
        add(rotor, "jointName", joint_name)
        add(rotor, "forceConstant", force_constant)
        add(rotor, "momentConstant", moment_constant)
        add(rotor, "direction", direction)
        plugin(model, "multicopter-motor-model", "MulticopterMotorModel", {
            "robotNamespace": "ravp/quad", "jointName": joint_name, "linkName": rotor_name,
            "turningDirection": "ccw" if direction == 1 else "cw", "timeConstantUp": 0.0125,
            "timeConstantDown": 0.025, "maxRotVelocity": 800, "motorConstant": force_constant,
            "momentConstant": moment_constant, "rotorDragCoefficient": 8.06428e-5,
            "rollingMomentCoefficient": 1e-6, "commandSubTopic": "command/motor_speed",
            "actuator_number": index, "motorSpeedPubTopic": f"motor_speed/{index}",
            "rotorVelocitySlowdownSim": 10, "motorType": "velocity",
        })
    plugin(model, "odometry-publisher", "OdometryPublisher", {
        "dimensions": 3, "odom_publish_frequency": 50, "odom_topic": ODOMETRY_TOPIC,
    })


def write_world(path: Path, scene: str, real_time_factor: float = 1.0):
    root = ET.Element("sdf", version="1.9")
    world = add(root, "world", name="ravp_v76")
    physics = add(world, "physics", name="step_5ms", type="ignored")
    add(physics, "max_step_size", 0.005)
    add(physics, "real_time_factor", real_time_factor)
    plugin(world, "physics", "Physics")
    plugin(world, "scene-broadcaster", "SceneBroadcaster")
    plugin(world, "user-commands", "UserCommands")
    plugin(world, "sensors", "Sensors", {"render_engine": "ogre2"})

    light = add(world, "light", name="sun", type="directional")
    add(light, "pose", (0, 0, 10, 0, 0, 0))
    add(light, "diffuse", (0.85, 0.85, 0.85, 1))
    add(light, "specular", (0.18, 0.18, 0.18, 1))
    add(light, "direction", (-.35, .25, -.9))
    add(light, "cast_shadows", "false")

    box_model(world, "ground", (2, 0, -.1), (30, 30, .2), (.38, .40, .42, 1))
    box_model(world, "target_marker", TARGET, (.25, .45, 1.6), (.07, .90, .05, 1))
    if scene in {"static_corner", "mixed"}:
        box_model(world, "wall", (3.35, -.05, 1.40), (.60, 1.28, 2.8), (.56, .50, .42, 1))
    if scene in {"dynamic_crossing", "mixed"}:
        box_model(world, "blocker", (4.7, 1.27, 1.25), (.60, .78, 2.5), (.72, .13, .10, 1), moving=True)
    quadrotor(world)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
