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

Composition (use_composition:=true, the default since 9 Dec): the Nav2 servers and their lifecycle manager
run as components in one process (nav2_container, component_container_isolated: one executor thread per
server, as in separate processes). On 8 Dec 18:44 the nine separate Nav2 processes used 6-16 % of a core
each on the loaded cores 3-5, much of it per-process ROS overhead (even the idle lifecycle manager: 11 %).
Their log lines then go to ~/.ros/log/component_container_isolated_*.log (each line names its node).
use_composition:=false = separate processes, as before.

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
from launch.actions import DeclareLaunchArgument, GroupAction, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml

# Lifecycle order as in nav2_bringup, plus the collision monitor (Nav2 does not start without it).
LIFECYCLE_NODES = ['controller_server', 'smoother_server', 'planner_server', 'behavior_server',
                   'bt_navigator', 'waypoint_follower', 'velocity_smoother', 'collision_monitor']
LIFECYCLE_PARAMS = {'use_sim_time': False, 'autostart': True, 'node_names': LIFECYCLE_NODES}
# (package, executable = node name, component plugin, remappings)
NAV2_SERVERS = [
    ('nav2_controller', 'controller_server', 'nav2_controller::ControllerServer', [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_smoother', 'smoother_server', 'nav2_smoother::SmootherServer', []),
    ('nav2_planner', 'planner_server', 'nav2_planner::PlannerServer', []),
    ('nav2_behaviors', 'behavior_server', 'behavior_server::BehaviorServer', [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_bt_navigator', 'bt_navigator', 'nav2_bt_navigator::BtNavigator', []),
    ('nav2_waypoint_follower', 'waypoint_follower', 'nav2_waypoint_follower::WaypointFollower', []),
    ('nav2_velocity_smoother', 'velocity_smoother', 'nav2_velocity_smoother::VelocitySmoother',
     [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_collision_monitor', 'collision_monitor', 'nav2_collision_monitor::CollisionMonitor', []),  # topics in nav2_params.yaml
]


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


def nav2_component(package, name, plugin, remappings=()):
    return ComposableNode(package=package, plugin=plugin, name=name, parameters=[PARAMS],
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
        DeclareLaunchArgument('use_composition', default_value='true',
                              description='true = all Nav2 servers in one process (less CPU); '
                                          'false = one process per server'),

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
        ComposableNodeContainer(
            condition=IfCondition(LaunchConfiguration('use_composition')),
            name='nav2_container', namespace='', package='rclcpp_components',
            executable='component_container_isolated', output='screen',
            # The params file on the container itself (--params-file for the whole process), as nav2_bringup
            # does: the costmaps are extra nodes the planner / controller create inside the process
            # (global_costmap, local_costmap), and a component's own parameters never reach them. Without
            # this they ran on Nav2 defaults (9 Dec 20:53): no /scan obstacle source, default footprint,
            # and /global_costmap/costmap sent only on resize, so the search never saw it ("waiting for
            # nav2_costmap").
            parameters=[PARAMS],
            composable_node_descriptions=[nav2_component(pkg, name, plugin, remap)
                                          for pkg, name, plugin, remap in NAV2_SERVERS] + [
                ComposableNode(package='nav2_lifecycle_manager',
                               plugin='nav2_lifecycle_manager::LifecycleManager',
                               name='lifecycle_manager_navigation', parameters=[LIFECYCLE_PARAMS])],
        ),
        GroupAction(condition=UnlessCondition(LaunchConfiguration('use_composition')), actions=[
            *[nav2_node(pkg, name, remap) for pkg, name, _plugin, remap in NAV2_SERVERS],
            Node(
                package='nav2_lifecycle_manager', executable='lifecycle_manager',
                name='lifecycle_manager_navigation', output='screen',
                parameters=[LIFECYCLE_PARAMS],
            ),
        ]),
    ])
