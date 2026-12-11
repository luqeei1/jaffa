"""Teleoperated full SLAM on the Jetson: odometry.launch.py + RTAB-Map loop closure and maps.

  odom_fusion (wheels + gyro) ─► TF odom -> base_link    smooth odometry (odom_source:=lio: RKO-LIO)
  /unilidar/cloud ─► body_filter ─► lidar_deskewing ─► point_cloud_assembler (1 s of scans, ~10 L2 frames)
                 ─► rtabmap ─► TF map -> odom           drift correction from loop closures
                             /map (2D occupancy grid)   for navigation
                             <run_dir>/rtabmap.db       every keyframe + graph (3D map, poses)

Start-up order: lidar ─► (clouds steady) RKO-LIO ─► (odometry steady) RTAB-Map, each gated by
wait_for_data.py, so nothing runs on missing data. With odom_source:=fused (default since 8 Dec)
RTAB-Map waits for /odometry/fused instead, and refines every odometry step with lidar ICP
(RGBD/NeighborLinkRefining), so the slow drift of wheels + gyro is corrected scan by scan.

Based on rtabmap_examples/lidar3d_assemble.launch.py with external odometry. Settings for a ground
robot indoors: planar graph (3 DoF), 0.1 m ICP voxels, a 2D grid of obstacles between the floor and
the robot's height. Use scripts/run_slam.sh, which makes the run folder and keeps the console log.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

VOXEL = 0.1  # m, ICP downsampling (RTAB-Map suggests 0.1-0.3 indoors)


def default_run_dir():
    """<slam workspace>/runs/latest, from <ws>/install/p3at_real/share/p3at_real."""
    ws = get_package_share_directory('p3at_real')
    for _ in range(4):
        ws = os.path.dirname(ws)
    return os.path.join(ws, 'runs', 'latest')


def generate_launch_description():
    run_dir = LaunchConfiguration('run_dir')

    slam_nodes = [
        # Drop the robot's own body (a box around base_link) before RTAB-Map: its ICP had no body filter,
        # and the dome-down L2 sees ~2300 body points per cloud (8 Dec). /scan and RKO-LIO keep the raw cloud.
        # C++ (src/body_filter.cpp) unless python_nodes:=true (odometry.launch.py): the Python node used
        # ~51 % of a SLAM core (8 Dec 18:44); 9 Dec bag replay: 37 % -> 3 %, identical clouds.
        Node(package='p3at_real', executable=PythonExpression(
                 ["'body_filter.py' if '", LaunchConfiguration('python_nodes', default='false'),
                  "' == 'true' else 'body_filter'"]),
             name='body_filter', output='screen',
             parameters=[{'input': '/unilidar/cloud', 'output': '/unilidar/cloud/no_body'}]),
        # De-skew each scan with the odometry (per-point `time`), then stack 1 s of them
        Node(package='rtabmap_util', executable='lidar_deskewing', name='lidar_deskewing',
             output='screen', remappings=[('input_cloud', '/unilidar/cloud/no_body')],
             parameters=[{'fixed_frame_id': 'odom', 'wait_for_transform': 0.6, 'slerp': True}]),  # >= one cloud period (0.3 s) + RKO-LIO time: the end-of-sweep pose only arrives with the next cloud
        Node(package='rtabmap_util', executable='point_cloud_assembler', name='cloud_assembler',
             output='screen', remappings=[('cloud', '/unilidar/cloud/no_body/deskewed')],  # lidar_deskewing publishes <input>/deskewed
             parameters=[{'assembling_time': 1.0, 'fixed_frame_id': 'odom'}]),

        Node(package='rtabmap_slam', executable='rtabmap', name='rtabmap', output='screen',
             arguments=['-d'],  # start a fresh database (each run has its own folder anyway)
             remappings=[('scan_cloud', 'assembled_cloud')],
             parameters=[{
                 'frame_id': 'base_link',
                 'odom_frame_id': 'odom',        # odometry from TF (odom_fusion.py, or RKO-LIO)
                 'map_frame_id': 'map',
                 'database_path': PathJoinSubstitution([run_dir, 'rtabmap.db']),
                 'subscribe_depth': False, 'subscribe_rgb': False,
                 'subscribe_odom_info': False, 'subscribe_scan_cloud': True,
                 'approx_sync': False, 'wait_for_transform': 0.2, 'qos': 1,
                 'topic_queue_size': 40, 'sync_queue_size': 40,
                 # keyframes and loop closure
                 'Rtabmap/DetectionRate': '0',   # one update per assembled cloud (1 Hz)
                 'RGBD/LinearUpdate': '0.05', 'RGBD/AngularUpdate': '0.05',
                 'RGBD/ProximityMaxGraphDepth': '0', 'RGBD/ProximityPathMaxNeighbors': '1',
                 # ICP between consecutive keyframes corrects the odometry step (8 Dec, wheel + gyro
                 # odometry). If ICP fails for a step, the odometry's own step is kept.
                 'RGBD/NeighborLinkRefining': 'true',
                 'Mem/NotLinkedNodesKept': 'false', 'Mem/STMSize': '30',
                 'Reg/Strategy': '1',            # ICP (lidar) registration
                 'Reg/Force3DoF': 'true',        # flat floors: x, y, yaw only
                 'Icp/PointToPlane': 'true', 'Icp/Iterations': '10',
                 'Icp/VoxelSize': str(VOXEL), 'Icp/MaxCorrespondenceDistance': str(VOXEL * 10),
                 'Icp/Epsilon': '0.001', 'Icp/PointToPlaneK': '20', 'Icp/PointToPlaneRadius': '0',
                 'Icp/MaxTranslation': '3', 'Icp/Strategy': '1', 'Icp/OutlierRatio': '0.7',
                 'Icp/CorrespondenceRatio': '0.2',  # min scan overlap to accept a loop closure
                 # 2D occupancy grid (z in base_link, which is at axle height ~0.11 m above the floor)
                 'RGBD/CreateOccupancyGrid': 'true', 'Grid/Sensor': '0',
                 'Grid/CellSize': '0.05', 'Grid/RangeMax': '15', 'Grid/RayTracing': 'true',
                 'Grid/RangeMin': '0.4',         # lidar self-hits (from the lidar: the robot body is further, below)
                 # The robot's own body, mast and sensors (lidar 1.1 m up, dome-down, since 3 Dec): a box
                 # around base_link a little larger than the Nav2 footprint (0.48 x 0.45 m). Left in, they
                 # inflate into a lethal blob under the robot -> no Nav2 plan.
                 # 1.1 x 1.1 m: covers the self-hits up to 0.49 m from the centre that /scan also drops.
                 'Grid/FootprintLength': '1.1', 'Grid/FootprintWidth': '1.1', 'Grid/FootprintHeight': '1.2',
                 'Grid/NormalsSegmentation': 'false',
                 'Grid/MaxGroundHeight': '0.10',    # below: floor (free). 21 cm above it: see nav.launch.py scan_min_height
                 'Grid/MaxObstacleHeight': '0.35',  # up to robot height + margin: obstacle; above: ignored
                 # Drop lone points (8 Dec): the L2 gives ~40 stray points per cloud in the obstacle band,
                 # each seen in < 20 % of clouds. On 20 s of still clouds, 0.1 m / 3 neighbours kept 95 % of
                 # the real obstacles (walls, chair bases, desk edges) and removed about half the strays.
                 'Grid/NoiseFilteringRadius': '0.1', 'Grid/NoiseFilteringMinNeighbors': '3',
             }]),

        # Save the 2D map every few seconds, so the latest one survives Ctrl-C
        ExecuteProcess(cmd=['bash', '-c', [
            'while sleep ', LaunchConfiguration('map_save_period'), '; do '
            'ros2 run nav2_map_server map_saver_cli -t /map -f ', run_dir, '/map2d '
            '--ros-args -p save_map_timeout:=5.0 > /dev/null 2>&1; done']],
            output='log'),
    ]

    # RTAB-Map needs the odom -> base_link TF from RKO-LIO, which itself waits for the lidar
    # (odom_source:=fused with the robot: /odometry/fused; otherwise RKO-LIO's /rko_lio/odom)
    odom_kind = PythonExpression(["'fused' if '", LaunchConfiguration('odom_source', default='fused'),
                                  "' == 'fused' and '", LaunchConfiguration('robot', default='true'),
                                  "' == 'true' else 'odom'"])
    wait_for_odom = Node(package='p3at_real', executable='wait_for_data.py', name='wait_for_odom',
                         arguments=[odom_kind, '--timeout', '300'], output='screen')

    def start_slam(event, context):
        if event.returncode == 0:
            return slam_nodes
        return [LogInfo(msg='RTAB-Map NOT started: no odometry (see the wait_for_data error above)')]

    return LaunchDescription([
        DeclareLaunchArgument('run_dir', default_value=default_run_dir()),
        DeclareLaunchArgument('map_save_period', default_value='15',
                              description='seconds between 2D map saves to <run_dir>/map2d.pgm/.yaml'),

        # Robot, teleop, L2 lidar, RKO-LIO (odom -> base_link) and the bag recorder
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare('p3at_real'), 'launch', 'odometry.launch.py']))),

        wait_for_odom,
        RegisterEventHandler(OnProcessExit(target_action=wait_for_odom, on_exit=start_slam)),
    ])
