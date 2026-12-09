"""Teleoperated odometry run on the Jetson: robot + L2 lidar + RKO-LIO + bag.

Nothing drives autonomously: the robot only moves on /cmd_vel from remote_teleop.py
(laptop -> teleop_receiver). Three estimates of the same drive are produced:
  /odometry/fused  odom_fusion.py: wheel distance + IMU gyro heading, held still when the wheels are
                   (owns the odom -> base_link TF with odom_source:=fused, the default since 8 Dec)
  /rko_lio/odom    RKO-LIO, lidar + IMU (owns the TF with odom_source:=lio, as before 8 Dec). With
                   fused it is off unless lio:=true (then its TF goes to /rko_lio/tf, comparison only)
  /odom            wheel odometry from p2os (its TF is switched off)
Why fused: on 8 Dec RKO-LIO "drove" 0.02-0.14 m/s for minutes on a robot standing still and saw
forward motion while it turned on the spot (45.7 m of path for 2.2 m of wheel travel). See
scripts/odom_fusion.py. robot:=false (no wheels) always uses RKO-LIO.
The raw lidar + IMU go into the bag too, so the odometry can be re-run offline later.
KISS-ICP (lidar only) used to run next to RKO-LIO for comparison; removed 4 Dec, RKO-LIO only.

Use scripts/run_odometry.sh, which makes the run folder and keeps the console log.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo,
                            RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

SHARE = FindPackageShare('p3at_real')
RECORD_TOPICS = [
    '/unilidar/cloud', '/unilidar/imu',           # raw sensors, for offline re-runs
    '/rko_lio/odom', '/odom',                     # the two estimates
    '/tf', '/tf_static', '/cmd_vel', '/battery_state', '/motor_stall',
    '/map',                                       # 2D map, when slam.launch.py runs
    '/cmd_vel_teleop', '/estop', '/cmd_vel_mux/active',  # cmd_vel_mux inputs + state
    '/scan', '/plan', '/cmd_vel_nav',             # Nav2, when nav.launch.py runs
    '/cmd_vel_smoothed', '/cmd_vel_nav_safe',     # smoother out, collision_monitor out
    '/global_costmap/costmap', '/local_costmap/costmap',            # 1 Hz / 2 Hz, full grids
    '/goal_pose', '/navigate_to_pose/_action/status',               # goals (status is a hidden topic)
    '/goto/goal', '/goto/status',                                   # goto_point.py requests + alerts
    # marco_search demo (standard message types only, so the recorder needs no Marco workspace)
    '/marco/search/state', '/marco/search/phase', '/marco/search/events', '/marco/search/goal',
    '/marco/search/sensing', '/marco/belief/grid', '/marco/belief/estimate', '/marco/belief/summary',
    '/marco/speech/say', '/marco/speech/active', '/diagnostics',
    '/marco/search/command', '/marco/face/active', '/marco/face/result',   # starts, face checks
    '/radar/targets',                             # LD2450 people (10 Hz, tiny): shows a silent radar
]
RAW_TOPICS = ['/unilidar/cloud', '/unilidar/imu']
# record_raw:=false: everything above but the raw lidar cloud and IMU. Recording those costs the
# recorder ~60 % of a core; with Nav2 and the marco_search demo also running, the lidar driver then
# fell behind, dropped packets and RKO-LIO's pose ran away (26 Nov).
LIGHT_TOPICS = [t for t in RECORD_TOPICS if t not in RAW_TOPICS]

# SLAM_AUX_CPUS (environment, e.g. "3-5", set by marco_search/scripts/run_demo.sh): CPUs for the
# bag recorder and run_logger, which only record and need not share SLAM's cores. Together they used
# ~45 % of a core there (30 Nov), next to the lidar driver, RKO-LIO and RTAB-Map at 92-94 % busy,
# and RKO-LIO's pose ran away. Low priority (nice 10) on those cores, below Nav2 and the search.
_AUX_CPUS = os.environ.get('SLAM_AUX_CPUS', '').strip()
AUX_PREFIX = f'taskset -c {_AUX_CPUS} nice -n 10' if _AUX_CPUS else None


def default_run_dir():
    """<slam workspace>/runs/latest, from <ws>/install/p3at_real/share/p3at_real."""
    ws = get_package_share_directory('p3at_real')
    for _ in range(4):
        ws = os.path.dirname(ws)
    return os.path.join(ws, 'runs', 'latest')


def start_when_ready(waiter, actions, what):
    """Start `actions` once the wait_for_data.py process `waiter` exits 0 (its data is streaming)."""
    def on_exit(event, context):
        if event.returncode == 0:
            return actions
        return [LogInfo(msg=f'{what} NOT started: no steady data (see the wait_for_data error above)')]
    return RegisterEventHandler(OnProcessExit(target_action=waiter, on_exit=on_exit))


def generate_launch_description():
    run_dir = LaunchConfiguration('run_dir')
    # odom_fusion.py owns odom -> base_link: odom_source:=fused and the robot (wheels) is there
    fused = PythonExpression(["'", LaunchConfiguration('odom_source'), "' == 'fused' and '",
                              LaunchConfiguration('robot'), "' == 'true'"])
    lio_on = LaunchConfiguration('lio')
    # lio:=auto (default): RKO-LIO only when it owns odom -> base_link (odom_source:=lio, or no robot).
    # With fused odometry it was a comparison only and cost ~25 % of a SLAM core (rko_lio + cloud_gate,
    # 8 Dec 18:44). lio:=true runs it for comparison anyway, lio:=false never.
    lio_owner = PythonExpression(["'", lio_on, "' != 'false' and not (", fused, ")"])
    lio_compare = PythonExpression(["'", lio_on, "' == 'true' and (", fused, ")"])
    lio_any = PythonExpression(["(", lio_owner, ") or (", lio_compare, ")"])
    rko_lio_params = [
        PathJoinSubstitution([SHARE, 'config', 'rko_lio_l2.yaml']),
        # trajectory + config written to <run_dir>/rko_lio_run_<n>/ on shutdown
        {'dump_results': True, 'results_dir': run_dir, 'run_name': 'rko_lio_run',
         'lidar_topic': '/rko_lio/cloud_in'},   # through cloud_gate.py
    ]
    # After the driver resets the L2, IMU data comes at once but clouds only after 15+ s. Odometry
    # started in that gap fails, so it starts when the clouds are steady. Keep the robot still until
    # RKO-LIO reports "Odometry map frame initialized".
    wait_for_lidar = Node(package='p3at_real', executable='wait_for_data.py', name='wait_for_lidar',
                          arguments=['lidar'], output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('run_dir', default_value=default_run_dir(),
                              description='Folder for the bag and odometry results'),
        # robot:=false = lidar + odometry only (no p2os / teleop), e.g. carrying the lidar by hand
        DeclareLaunchArgument('robot', default_value='true'),
        DeclareLaunchArgument('lio', default_value='auto',
                              description='auto = RKO-LIO only when it owns the TF (odom_source:=lio or no '
                                          'robot); true = also next to fused odometry, for comparison; '
                                          'false = never'),
        DeclareLaunchArgument('odom_source', default_value='fused',
                              description='fused = odom_fusion.py (wheels + gyro) owns odom -> base_link; '
                                          'lio = RKO-LIO owns it (before 8 Dec)'),
        DeclareLaunchArgument('python_nodes', default_value='false',
                              description='true = the Python odom_fusion.py / body_filter.py instead of the '
                                          'C++ nodes (same behaviour, ~5x the CPU): a fallback'),
        DeclareLaunchArgument('lio_stack', default_value='2',
                              description='lidar clouds stacked per RKO-LIO input (cloud_gate.py); 1 = off'),
        DeclareLaunchArgument('record', default_value='true'),
        DeclareLaunchArgument('record_raw', default_value='true',
                              description='false = leave /unilidar/cloud and /unilidar/imu out of the bag'),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([SHARE, 'launch', 'robot.launch.py'])),
            launch_arguments={'remote_teleop': 'true', 'publish_tf': 'false'}.items(),
            condition=IfCondition(LaunchConfiguration('robot')),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([SHARE, 'launch', 'lidar.launch.py'])),
        ),

        # Wheels + gyro odometry: needs only /odom (p2os) and /unilidar/imu, so it does not wait for
        # the clouds. Publishes nothing until the first wheel message.
        # gyro_frame: the gyro shares the lidar's axes, and unilidar_lidar is the frame that carries the
        # upside-down flip (unilidar_imu does not, see lidar.launch.py). With unilidar_imu the heading
        # turned the wrong way (8 Dec, NAV_DIAGNOSIS_2026-12-08.md). Correct for an upright mount too.
        # C++ (src/odom_fusion.cpp) unless python_nodes:=true: the Python node used ~58 % of a SLAM core
        # on the 750 Hz IMU (8 Dec 18:44) and dropped IMU messages; 9 Dec bag replay: 73 % -> 12 %.
        Node(package='p3at_real', executable=PythonExpression(
                 ["'odom_fusion.py' if '", LaunchConfiguration('python_nodes'), "' == 'true' else 'odom_fusion'"]),
             name='odom_fusion', output='screen',
             condition=IfCondition(fused),
             parameters=[{'gyro_frame': 'unilidar_lidar'}]),

        wait_for_lidar,
        start_when_ready(wait_for_lidar, what='odometry', actions=[
            # RKO-LIO's lidar input: held back until 3 s of steady IMU (it estimates gravity + gyro bias
            # once, from the IMU before its first cloud), then the last lio_stack clouds stacked
            # (one cloud is too thin for its scan matching: still robot ran off 60-84 deg). cloud_gate.py.
            Node(package='p3at_real', executable='cloud_gate.py', name='cloud_gate', output='screen',
                 condition=IfCondition(lio_any),
                 parameters=[{'stack': ParameterValue(LaunchConfiguration('lio_stack'), value_type=int)}]),
            # RKO-LIO owning odom -> base_link (odom_source:=lio, or no robot)
            Node(
                package='rko_lio', executable='online_node', name='rko_lio', output='screen',
                condition=IfCondition(lio_owner),
                respawn=True, respawn_delay=2.0,  # if it still dies, come back (new rko_lio_run_<n>)
                parameters=rko_lio_params,
            ),
            # RKO-LIO for comparison only (odom_source:=fused lio:=true): its TF goes to /rko_lio/tf, not
            # /tf. /rko_lio/odom is published and logged (trajectory.csv lio_* columns).
            Node(
                package='rko_lio', executable='online_node', name='rko_lio', output='screen',
                condition=IfCondition(lio_compare),
                respawn=True, respawn_delay=2.0,
                parameters=rko_lio_params,
                remappings=[('/tf', '/rko_lio/tf')],
            ),
        ]),

        ExecuteProcess(
            condition=IfCondition(PythonExpression(["'", LaunchConfiguration('record'), "' == 'true' and '",
                                                    LaunchConfiguration('record_raw'), "' == 'true'"])),
            cmd=['ros2', 'bag', 'record', '--include-hidden-topics',
                 '-o', PathJoinSubstitution([run_dir, 'bag']), *RECORD_TOPICS],
            prefix=AUX_PREFIX,
            output='screen',
        ),
        ExecuteProcess(
            condition=IfCondition(PythonExpression(["'", LaunchConfiguration('record'), "' == 'true' and '",
                                                    LaunchConfiguration('record_raw'), "' != 'true'"])),
            cmd=['ros2', 'bag', 'record', '--include-hidden-topics',
                 '-o', PathJoinSubstitution([run_dir, 'bag']), *LIGHT_TOPICS],
            prefix=AUX_PREFIX,
            output='screen',
        ),
        # nav_goals.csv + trajectory.csv: plain-text summaries that survive an unclean shutdown
        Node(
            package='p3at_real', executable='run_logger.py', name='run_logger', output='screen',
            condition=IfCondition(LaunchConfiguration('record')),
            prefix=AUX_PREFIX,
            parameters=[{'run_dir': run_dir}],
        ),
    ])
