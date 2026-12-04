"""Unitree L2 lidar over Ethernet + its mount on the P3-AT (static TF).

Publishes /unilidar/cloud (x, y, z, intensity, ring, time) and /unilidar/imu.
TF: base_link -> unilidar_imu (mount rotation only) -> unilidar_lidar (mount offset + factory offset).
The driver's own TF (unilidar_imu_initial -> unilidar_imu, which rotates with the IMU's
orientation estimate) is moved off /tf, or unilidar_imu would have two parents.

Mount args are the IMU frame's pose on the robot, measured from base_link (centre of the
robot, at axle height): metres and radians, x forward, y left, z up.

lidar_upside_down:=true for the L2 mounted dome-down (3 Dec): keep lidar_roll 0 and the flip goes
between unilidar_imu and unilidar_lidar. Measured on the robot: the cloud comes out upside down
(the floor ~1.2 m along the cloud's +z), but /unilidar/imu still reads +9.8 m/s2 on z, as it did
mounted upright. With lidar_roll:=pi instead, RKO-LIO started the robot 174 deg from level.

unilidar_imu is published AT base_link (rotation only); the mount offset goes into
unilidar_imu -> unilidar_lidar, so base_link -> unilidar_lidar (what the clouds use) is unchanged.
Why: with an IMU-to-base offset RKO-LIO corrects every IMU sample for the lever arm with a finite-
difference angular acceleration, d(gyro)/dt. Our IMU stamps come in bursts (deltas down to 0.03 ms;
RKO-LIO only skips < 0.2 ms), so gyro noise over a 0.3 ms gap x the ~1 m lever arm gave garbage
accelerations: RKO-LIO started 41-57 deg from level on a still robot, accel bias ~2.5 m/s2 (3 Dec).
Treating the IMU as at base_link ignores the real lever-arm terms instead: ~0.3 m/s2 at our speeds.
"""
import math

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

MOUNT = {'lidar_x': '0.0', 'lidar_y': '0.0', 'lidar_z': '0.30',
         'lidar_roll': '0.0', 'lidar_pitch': '0.0', 'lidar_yaw': '0.0'}
FACTORY_IMU_TO_LIDAR = (0.007698, 0.014655, -0.00667)   # copied from the driver (unitree_lidar_ros2.h)


def _rotation(roll, pitch, yaw):
    """3x3 rotation, static_transform_publisher's convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def _mount_tf(context):
    v = {k: float(LaunchConfiguration(k).perform(context)) for k in MOUNT}
    upside_down = LaunchConfiguration('lidar_upside_down').perform(context).lower() in ('true', '1')
    rpy = (v['lidar_roll'], v['lidar_pitch'], v['lidar_yaw'])
    r = _rotation(*rpy)
    t = (v['lidar_x'], v['lidar_y'], v['lidar_z'])
    # the mount offset expressed in the (rotated) IMU frame: R^T t
    offset = [sum(r[i][j] * t[i] for i in range(3)) for j in range(3)]
    fx, fy, fz = FACTORY_IMU_TO_LIDAR
    # Upside down: the factory offset turned 180 deg about x, and the cloud flipped (roll pi).
    factory, flip = ((fx, -fy, -fz), math.pi) if upside_down else ((fx, fy, fz), 0.0)
    xyz = [f'{o + f:.6f}' for o, f in zip(offset, factory)]
    return [
        Node(package='tf2_ros', executable='static_transform_publisher', name='lidar_mount_tf',
             arguments=['--roll', str(rpy[0]), '--pitch', str(rpy[1]), '--yaw', str(rpy[2]),
                        '--frame-id', 'base_link', '--child-frame-id', 'unilidar_imu']),
        Node(package='tf2_ros', executable='static_transform_publisher', name='lidar_imu_tf',
             arguments=['--x', xyz[0], '--y', xyz[1], '--z', xyz[2], '--roll', str(flip),
                        '--frame-id', 'unilidar_imu', '--child-frame-id', 'unilidar_lidar']),
    ]


def generate_launch_description():
    return LaunchDescription([
        # Our L2 is not on the factory settings (192.168.1.62 -> port 6201): tcpdump on the
        # Jetson showed 192.168.1.63:6101 -> 192.168.1.2:6202 (2026-11-04).
        DeclareLaunchArgument('lidar_ip', default_value='192.168.1.63'),
        DeclareLaunchArgument('lidar_port', default_value='6101'),
        DeclareLaunchArgument('local_ip', default_value='192.168.1.2',
                              description='Jetson Ethernet address the lidar sends to'),
        DeclareLaunchArgument('local_port', default_value='6202',
                              description='Jetson UDP port the lidar sends to'),
        *[DeclareLaunchArgument(k, default_value=v) for k, v in MOUNT.items()],
        DeclareLaunchArgument('lidar_upside_down', default_value='false',
                              description='true = L2 mounted dome-down (see the top of this file)'),
        # Scan packets per published cloud; each is ~5.6 ms of the L2's sweep (18 = 0.1 s, 54 = 0.3 s).
        # 0.1 s clouds are too sparse for RKO-LIO (and KISS-ICP, since removed): on a stationary robot both spun up to
        # ~10 deg/s (point-to-point ICP locks onto the L2's rotating scan pattern instead of the walls).
        # Offline on a still bag (2026-11-18), 115 s: 18 -> -382 deg, 54 -> -5..-11 deg, 90 -> ~1 deg.
        # Keep <= ~80: wait_for_data.py needs a cloud every 0.5 s.
        DeclareLaunchArgument('cloud_scan_num', default_value='54'),

        Node(
            package='unitree_lidar_ros2', executable='unitree_lidar_ros2_node',
            name='unitree_lidar', output='screen',
            remappings=[('/tf', '/unilidar/tf')],
            parameters=[{
                'initialize_type': 2,  # UDP
                'work_mode': 0,
                'use_system_timestamp': True,  # cloud and IMU on the Jetson clock
                # Drop self-hits: with 54-scan clouds the L2 returns ~20 points/cloud at 7-28 cm,
                # ~5 cm above the sensor (its own housing / mount), which RTAB-Map's grid marked as
                # obstacles under the robot, so NavFn had no free start cell (2026-11-19).
                'range_min': 0.3,
                'range_max': 50.0,
                'cloud_scan_num': ParameterValue(LaunchConfiguration('cloud_scan_num'), value_type=int),
                'lidar_ip': LaunchConfiguration('lidar_ip'),
                'lidar_port': LaunchConfiguration('lidar_port'),
                'local_ip': LaunchConfiguration('local_ip'),
                'local_port': LaunchConfiguration('local_port'),
                'cloud_frame': 'unilidar_lidar',
                'cloud_topic': 'unilidar/cloud',
                'imu_frame': 'unilidar_imu',
                'imu_topic': 'unilidar/imu',
            }],
        ),
        OpaqueFunction(function=_mount_tf),
    ])
