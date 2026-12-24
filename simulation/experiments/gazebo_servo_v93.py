"""One calibrated Gazebo servo for all V93 reference sources."""

from math import cos, sin

from gz.msgs10.twist_pb2 import Twist
import numpy as np

from run_gazebo_rgbd_v76 import wrap


class StrictServo:
    acceleration_command_limit = 1.33
    velocity_command_limit = 3.23
    velocity_gain = .925
    velocity_time_constant = .47

    def command(self, state, reference, reference_acceleration_xy):
        position_error = reference.position - state.position
        velocity_error = reference.velocity - state.velocity
        acceleration = (np.asarray(reference_acceleration_xy) + 1.8*position_error[:2]
                        + 2.4*velocity_error[:2])
        acceleration /= max(1., np.linalg.norm(acceleration)/self.acceleration_command_limit)
        horizontal = (state.velocity[:2] + self.velocity_time_constant*acceleration)/self.velocity_gain
        vertical = reference.velocity[2] + 1.45*position_error[2] + .22*velocity_error[2]
        velocity = np.r_[horizontal, vertical]
        vx, vy, vz = velocity/max(1., np.linalg.norm(velocity)/self.velocity_command_limit)
        c, s = cos(state.yaw), sin(state.yaw)
        command = Twist()
        command.linear.x, command.linear.y, command.linear.z = c*vx+s*vy, -s*vx+c*vy, vz
        command.angular.z = float(np.clip(2.*wrap(reference.yaw-state.yaw), -.8, .8))
        return command
