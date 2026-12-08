"""Autonomous point-to-point navigation (Nav2) on top of a running SLAM session.

Start SLAM first (ros2 run p3at_real run_slam.sh <name>), wait until RTAB-Map is running, then in a
second terminal:

    ros2 launch p3at_real nav.launch.py

  /unilidar/cloud ─► pointcloud_to_laserscan ─► /scan ─► local + global costmaps, collision_monitor
  /map (RTAB-Map)  ─► global costmap static layer
  goal ─► planner (NavFn) ─► controller (Regulated Pure Pursuit) ─┐
          behaviours (spin / backup / ...) ───────────────────────┴► /cmd_vel_nav
       ─► velocity_smoother ─► /cmd_vel_smoothed ─► collision_monitor ─► /cmd_vel_nav_safe
       ─► cmd_vel_mux (robot.launch.py; teleop + e-stop win) ─► /cmd_vel ─► p2os_driver

The Nav2 servers are started here rather than via nav2_bringup's navigation_launch.py because
Humble's version sends the behaviour server straight to /cmd_vel, past the smoother and any
safety layer. Here every Nav2 command goes through the collision monitor (stop / slow-down
zones, see nav2_params.yaml) and the mux, which also drops Nav2 commands if /scan goes stale.

No AMCL or map_server: RTAB-Map already publishes /map and the map -> odom TF.
Goals: RViz "Nav2 Goal" (fixed frame: map), or
    ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
      "{pose: {header: {frame_id: map}, pose: {position: {x: 1.0, y: 0.0}, orientation: {w: 1.0}}}}"
The map frame starts where SLAM started, facing the robot's start heading (x forward, y left).

Teleop overrides Nav2 at any time (the goal resumes 0.5 s after you let go). E-stop: E in the
teleop window, or `ros2 topic pub -w 1 --once /estop std_msgs/msg/Bool "{data: true}"`. It
blocks all motion and cancels the goal; release with U / data: false. The physical stop is
still the last resort.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml

# Lifecycle order as in nav2_bringup, plus the collision monitor (Nav2 does not start without it).
LIFECYCLE_NODES = ['controller_server', 'smoother_server', 'planner_server', 'behavior_server',
                   'bt_navigator', 'waypoint_follower', 'velocity_smoother', 'collision_monitor']


# params_file with every odom_topic (bt_navigator, controller_server, velocity_smoother) set to the
# odom_topic argument, so Nav2 reads the odometry that owns odom -> base_link (8 Dec: it still read
# /rko_lio/odom after odom_fusion.py took over).
PARAMS = RewrittenYaml(source_file=LaunchConfiguration('params_file'),
                       param_rewrites={'odom_topic': LaunchConfiguration('odom_topic')},
                       convert_types=True)


def nav2_node(package, executable, remappings=()):
    return Node(
        package=package, executable=executable, name=executable, output='screen',
        parameters=[PARAMS],
        remappings=list(remappings))


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable('RCUTILS_LOGGING_BUFFERED_STREAM', '1'),
        DeclareLaunchArgument(
            'params_file',
            default_value=PathJoinSubstitution([FindPackageShare('p3at_real'), 'config', 'nav2_params.yaml'])),
        # /odometry/fused (odom_fusion.py, odometry.launch.py odom_source:=fused, the default) or
        # /rko_lio/odom (odom_source:=lio)
        DeclareLaunchArgument('odom_topic', default_value='/odometry/fused'),
        # Height band (m, in base_link: axle height, floor at about -0.11) that counts as an obstacle.
        # Same band as the RTAB-Map grid in slam.launch.py.
        # Lower edge 0.10 = 21 cm above the floor (3 Dec): the dome-down lidar, 1.26 m up, sees the floor at
        # grazing angles and its returns reach up to ~-0.05 m (half the floor cells) and +0.11 m (1 %).
        # With -0.05 the floor filled the costmap (5134 inscribed cells, 132 free) and every plan failed.
        DeclareLaunchArgument('scan_min_height', default_value='0.10'),
        DeclareLaunchArgument('scan_max_height', default_value='0.35'),

        # 3D L2 cloud -> 2D 360° scan in base_link, for the costmaps
        Node(
            package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
            name='cloud_to_scan', output='screen',
            remappings=[('cloud_in', '/unilidar/cloud'), ('scan', '/scan')],
            parameters=[{
                'target_frame': 'base_link',
                'transform_tolerance': 0.1,
                'min_height': LaunchConfiguration('scan_min_height'),
                'max_height': LaunchConfiguration('scan_max_height'),
                'angle_min': -3.14159,
                'angle_max': 3.14159,
                'angle_increment': 0.0087,  # 0.5°
                'scan_time': 0.1,
                # drop returns from the robot's own body, measured from base_link. The dome-down lidar
                # (3 Dec) sees down onto the robot: /scan had hits at 0.40-0.49 m on the left and rear in
                # 50-86 % of scans, turning with the robot; Nav2 inflated them into a lethal ring around it
                # and the search found no free goal. Footprint corners are at 0.33 m.
                'range_min': 0.55,
                'range_max': 15.0,
                'use_inf': True,
            }],
        ),

        # Nav2 servers (what nav2_bringup navigation_launch.py starts) + collision monitor
        nav2_node('nav2_controller', 'controller_server', [('cmd_vel', 'cmd_vel_nav')]),
        nav2_node('nav2_smoother', 'smoother_server'),
        nav2_node('nav2_planner', 'planner_server'),
        nav2_node('nav2_behaviors', 'behavior_server', [('cmd_vel', 'cmd_vel_nav')]),
        nav2_node('nav2_bt_navigator', 'bt_navigator'),
        nav2_node('nav2_waypoint_follower', 'waypoint_follower'),
        nav2_node('nav2_velocity_smoother', 'velocity_smoother', [('cmd_vel', 'cmd_vel_nav')]),
        nav2_node('nav2_collision_monitor', 'collision_monitor'),  # topics set in nav2_params.yaml
        Node(
            package='nav2_lifecycle_manager', executable='lifecycle_manager',
            name='lifecycle_manager_navigation', output='screen',
            parameters=[{'use_sim_time': False, 'autostart': True, 'node_names': LIFECYCLE_NODES}],
        ),
    ])
