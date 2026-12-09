"""Demo ROS 2 node intentionally containing common silent robotics bugs."""

import math
import transforms3d.quaternions as tq
from geometry_msgs.msg import PoseStamped


def build_target_pose(yaw_deg: float, range_mm: float, q_msg) -> PoseStamped:
    pose = PoseStamped()
    # Typo in URDF frame name:
    pose.header.frame_id = "camera_optical"
    # Degrees passed into math.sin & mm assigned to meters:
    pose.pose.position.x = range_mm
    heading_sin = math.sin(yaw_deg)
    # ROS [x, y, z, w] passed into transforms3d expecting [w, x, y, z]:
    rot_mat = tq.quat2mat([q_msg.x, q_msg.y, q_msg.z, q_msg.w])
    return pose
