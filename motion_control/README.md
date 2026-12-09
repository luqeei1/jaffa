# Motion control: MPPI controller for Marco

**Responsible:** Sara Denti — motion control. I integrated the Model Predictive Path Integral (MPPI) controller in ROS 2 Nav2, configured and tuned it, and adapted it to the real Pioneer 3-AT.

| Path | Description |
|---|---|
| `config/nav2_mppi_sim.yaml` | Nav2 + MPPI configuration used for the final simulation runs (Tables 1 and 2, Section 4) |
| `config/rtabmap_params.yaml` | RTAB-Map parameters used to build the map in simulation |
| `config/marco_office.rviz` | RViz configuration (map, costmaps, global path, sampled MPPI trajectories) |
| `simulator/p3at_sim/` (repository root) | ROS 2 package with the simulated Pioneer 3-AT and the office world. Written by Aadin Patel (original commit on branch `dump`); copied to `main` by Sara Denti for the final submission |
| `figures/` | Gazebo setup of the three scenarios and RViz views of the final runs |
| `videos/` | Recordings of the final runs in the three scenarios |
| `rosbags/` | Raw recordings of the runs reported in Tables 3 and 4 |
| `slam/src/p3at_real/config/nav2_mppi_params.yaml` | MPPI configuration for the real Pioneer 3-AT (Section 5) |

## 1. Marco's model

For autonomous navigation, the robot is modelled as a planar, nonholonomic unicycle:

```math
\begin{pmatrix}\dot x(t)\\ \dot y(t)\\ \dot\theta(t)\end{pmatrix}
=
\begin{pmatrix}\cos\theta(t) & 0\\ \sin\theta(t) & 0\\ 0 & 1\end{pmatrix}
\begin{pmatrix}v(t)\\ \omega(t)\end{pmatrix}
```

where $`\mathbf{x}(t) = (x(t), y(t), \theta(t))^T`$ represents the robot's 2D position and orientation, and $`\mathbf{u}(t) = (v(t), \omega(t))^T`$ represents the linear and angular velocity inputs.

## 2. MPPI algorithm

The Model Predictive Path Integral (MPPI) algorithm is a sampling-based control method that determines an appropriate control sequence by evaluating multiple predicted trajectories. In robot navigation, it can be used to guide a robot towards a target location while avoiding obstacles and satisfying motion constraints. The algorithm consists of three main stages:

1. **Forward simulations:** generate candidate trajectories and evaluate their costs.
2. **Control update:** update the control sequence using the costs of the simulated trajectories.
3. **Execution and sliding window:** execute the first optimised control command and repeat the optimisation with updated state information.

### 2.1 Forward simulations

At each iteration, the algorithm generates $`K`$ candidate trajectories over a prediction horizon of $`N`$ time steps. Let the nominal control sequence be

```math
U = (\mathbf{u}_0, \mathbf{u}_1, \dots, \mathbf{u}_{N-1}).
```

For each trajectory $`k = 1, \dots, K`$:

- initialise the state using the robot's current state: $`\mathbf{x}_0^{(k)} = \mathbf{x}_{\text{current}}`$;
- for each time step $`i = 0, \dots, N-1`$:
  - generate a Gaussian random vector $`\boldsymbol{\varepsilon}_{i,k} \sim \mathcal{N}(0, I)`$;
  - compute the next state with the dynamics in Eq. (1) below;
  - update the trajectory cost: $`\tilde S^{(k)} \leftarrow \tilde S^{(k)} + \tilde q(\mathbf{x}_i^{(k)}, \mathbf{u}_i, \boldsymbol{\varepsilon}_{i,k}, t_i)`$.

The next state is computed as

```math
\mathbf{x}_{i+1}^{(k)} = \mathbf{x}_i^{(k)} + f(\mathbf{x}_i^{(k)}, t_i)\,\Delta t + G(\mathbf{x}_i^{(k)}, t_i)\left(\mathbf{u}_i + \frac{L\,\boldsymbol{\varepsilon}_{i,k}}{\sqrt{\Delta t}}\right)\Delta t \qquad (1)
```

where $`LL^T = \Sigma`$ and, for the unicycle model, $`f = 0`$.

Here $`\tilde q`$ is the instantaneous penalty for what the robot is doing at that moment:

```math
\tilde q(\mathbf{x}_i, \mathbf{u}_i, \boldsymbol{\varepsilon}_{i,k}, t_i) = \left(q(\mathbf{x}_i) + \tfrac12\,\mathbf{u}_i^T R\,\mathbf{u}_i\right)\Delta t + \sqrt{\Delta t}\;\mathbf{u}_i^T \Sigma^{-1} L\,\boldsymbol{\varepsilon}_{i,k}
```

It is composed of:

- $`q(\mathbf{x}_i)`$ — **Marco's objective and constraints:**
  - penalises how far Marco is from the target location;
  - assigns a high penalty if the state $`\mathbf{x}_i`$ gets too close to or collides with an obstacle;
  - penalises an excessive angular rate.
- $`\tfrac12\,\mathbf{u}_i^T R\,\mathbf{u}_i`$ — **motor effort:** penalises large control effort to save battery, reduce mechanical wear and prevent jerky motion.
- $`\sqrt{\Delta t}\;\mathbf{u}_i^T \Sigma^{-1} L\,\boldsymbol{\varepsilon}_{i,k}`$ — **noise–control interaction:** accounts for the interaction between the nominal control input and the stochastic perturbation. It arises from the importance-sampling formulation of MPPI and influences the relative costs assigned to sampled trajectories. The inverse covariance matrix $`\Sigma^{-1}`$ weights the interaction according to the noise intensity in different control directions.

### 2.2 Control update

Once all $`K`$ trajectories have been simulated and evaluated, the algorithm assigns a weight to each trajectory according to its total cost. The weight of the $`k`$-th trajectory is

```math
w_k = \frac{\exp\!\left(-\dfrac{\tilde S^{(k)} - \rho}{\lambda}\right)}{\displaystyle\sum_{j=1}^{K}\exp\!\left(-\dfrac{\tilde S^{(j)} - \rho}{\lambda}\right)},
\qquad \rho = \min_{k=1,\dots,K}\tilde S^{(k)},
```

where $`\lambda > 0`$ is the temperature parameter. The weights satisfy $`0 < w_k < 1`$ and $`\sum_{k=1}^{K} w_k = 1`$. Therefore:

- trajectories with low cost receive a higher weight and have a larger influence on the control update;
- trajectories with high cost receive a lower weight and contribute less to the control update.

The parameter $`\lambda`$ controls how strongly the algorithm favours low-cost trajectories:

- if $`\lambda`$ is small, the lowest-cost trajectories dominate the update;
- if $`\lambda`$ is large, the weights become more uniform, and a broader range of trajectories contributes to the update.

The nominal control sequence is updated using the weighted average of the sampled control perturbations:

```math
\mathbf{u}_i \leftarrow \mathbf{u}_i + \sum_{k=1}^{K} w_k\,\frac{L\,\boldsymbol{\varepsilon}_{i,k}}{\sqrt{\Delta t}}.
```

Thus, perturbations associated with low-cost trajectories have a greater influence on the updated control sequence.

### 2.3 Execution and sliding window

Once the controls have been updated, the algorithm:

- sends only the first optimised control command $`\mathbf{u}_0`$ to the robot's actuators;
- shifts the remaining control sequence backward by one step: $`\mathbf{u}_i = \mathbf{u}_{i+1}`$, for $`i = 0, \dots, N-2`$;
- re-initialises the last step with a default value: $`\mathbf{u}_{N-1} = \mathbf{u}_{\text{init}}`$;
- receives state feedback from the sensors to record the new position, and repeats the entire three-part cycle for the next time step.

## 3. Parameters

The configuration starts from the Nav2 Humble default parameter file (`nav2_bringup/params/nav2_params.yaml`), with the DWB controller replaced by MPPI. The tables below compare the parameters I used with that Nav2 reference and, for the MPPI controller, with the example configuration in the `nav2_mppi_controller` README (Humble branch). The following parameters differ.

### Table 1 — Parameters chosen

The controller plugin (`FollowPath/plugin`) was changed from `dwb_core::DWBLocalPlanner` to `nav2_mppi_controller::MPPIController`: MPPI was selected over DWB, Regulated Pure Pursuit and nonlinear MPC (see Section 3.3.2 of the report). The other parameters that differ are:

| Parameter | Nav2 | Used | Reason |
|---|---|---|---|
| `controller_frequency` | 20 Hz | 10 Hz | Lower CPU load |
| `batch_size` | 2000 | 500 | Lower computational cost at 10 Hz |
| `time_steps` | 56 | 40 | Extends the prediction horizon to 4 s, so the robot sees obstacles earlier |
| `PathAlignCritic/cost_weight` | 14.0 | 6.0 | Makes the trajectory more fluid |
| `PathFollowCritic/cost_weight` | 5.0 | 3.0 | As above |
| `PathAngleCritic/max_angle_to_furthest` | 1.0 rad | 1.4 rad | The robot turns while moving instead of stopping to re-orient |
| `vx_min` | −0.35 m/s | 0 | No reversing: the robot only drives forward, as on the real robot, whose collision monitor covers only the front |
| `xy_goal_tolerance` | 0.25 m | 0.27 m | The robot stopped slightly too far from the goal for 0.25 m to accept it. Side effect: runs end about 0.25 m from the goal |
| `visualize` | false | true | Shows the sampled trajectories in RViz. No effect on control |
| Obstacle critic | `CostCritic` | `ObstaclesCritic` | Obstacle critic of the original Humble MPPI |
| `robot_radius` | 0.22 m | 0.35 m | Pioneer 3-AT (about 0.51 × 0.50 m) instead of TurtleBot3 |
| `robot_base_frame` | `base_link` | `base_footprint` | Root frame of the P3-AT model |
| Costmap obstacle sensor | LaserScan `/scan` | PointCloud2 `/points` | The robot has a 3D lidar |
| Global costmap update / publish | 1.0 / 1.0 Hz | 5.0 / 2.0 Hz | Newly seen obstacles reach the global plan faster |
| Global costmap `track_unknown_space` | true | false | The map is built while driving; unexplored cells must not block planning |

### Table 2 — Parameters that follow from Table 1

These are the parameters that I did not choose freely: each one had to change as a consequence of a choice in Table 1, so that the controller stays consistent with the control rate, the velocity smoother, the robot's kinematics and the costmap. The column *Follows from* shows which choice forced each change.

| Parameter | Nav2 | Used | Follows from | Why |
|---|---|---|---|---|
| `model_dt` | 0.05 s | 0.1 s | `controller_frequency` 10 Hz | MPPI's time step must equal the control period, 1/10 Hz |
| `vx_max` | 0.5 m/s | 0.25 m/s | velocity smoother max 0.26 m/s | Above the smoother limit, MPPI would plan speeds that are then clipped, so its predictions would not match the motion |
| `wz_max` | 1.9 rad/s | 1.0 rad/s | velocity smoother max 1.0 rad/s | Same reason as `vx_max`, for rotation |
| `vx_std` | 0.2 m/s | 0.15 m/s | `vx_max` halved | Sampling noise scaled down with the lower speed range |
| `min_y_velocity_threshold` | 0.5 m/s | 0.001 m/s | DiffDrive motion model | The robot cannot move sideways, so the lateral threshold is set practically to zero |
| `ObstaclesCritic/cost_scaling_factor` | 10.0 | 3.0 | inflation layer `cost_scaling_factor` 3.0 | The critic recovers obstacle distance from cell cost; its parameters must match the costmap's inflation |
| `static_layer/map_topic` | `map` | `/map` | RTAB-Map as map source | RTAB-Map publishes the occupancy grid on `/map` |

## 4. Simulation results

### Setup

The controller was tested in Gazebo (ROS 2 Humble) on a simulated Pioneer 3-AT in an office world, with RTAB-Map building the map and NavFn as the global planner. Every run started at (0 m, 0 m, 0 rad) in the odom frame, with the goal at (3 m, 0 m, 0 rad). Three scenarios were tested:

1. **No obstacle**
2. **Cube beside the path:** cube at (1.5 m, −0.95 m)
3. **Cube in the path:** cube at (1.5 m, 0 m)

| No obstacle | Cube beside the path | Cube in the path |
|---|---|---|
| ![](figures/gazebo_no_cube.png) | ![](figures/gazebo_cube_beside.png) | ![](figures/gazebo_cube_in_path.png) |

*Gazebo office world used for the three scenarios.*

### How to reproduce

Requirements: Ubuntu 22.04, ROS 2 Humble, Gazebo, Nav2 and RTAB-Map. The simulated Pioneer 3-AT and the office world are in the `p3at_sim` package (`simulator/p3at_sim`, written by Aadin Patel). Build it once:

```bash
mkdir -p ~/marco_mppi_ws/src
cp -r ../simulator/p3at_sim ~/marco_mppi_ws/src/
cd ~/marco_mppi_ws && colcon build
```

Then run the commands below from the `motion_control` folder. In every terminal:

```bash
source /opt/ros/humble/setup.bash
source ~/marco_mppi_ws/install/setup.bash
```

**Terminal 1 – Gazebo**
```bash
ros2 launch p3at_sim sim.launch.py world:=office x:=0.0 y:=-4.0 yaw:=0.0
```

**Terminal 2 – Mapping (RTAB-Map)**
```bash
ros2 run rtabmap_slam rtabmap --delete_db_on_start \
  --ros-args --params-file config/rtabmap_params.yaml -r scan_cloud:=/points
```

**Terminal 3 – Nav2 with MPPI**
```bash
ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true autostart:=true \
  params_file:=$(pwd)/config/nav2_mppi_sim.yaml
```

**Terminal 4 – RViz**
```bash
rviz2 -d config/marco_office.rviz
```

**Terminal 5 – Check that Nav2 is active, then record the run**
```bash
ros2 lifecycle get /planner_server
ros2 lifecycle get /controller_server
ros2 lifecycle get /bt_navigator
ros2 bag record -o run_X /odom /cmd_vel /plan /tf /tf_static \
  /local_costmap/costmap /global_costmap/costmap /behavior_tree_log /rosout
```

**Terminal 6 – Send the goal**
```bash
ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: odom}, pose: {position: {x: 3.0, y: 0.0, z: 0.0}, orientation: {z: 0.0, w: 1.0}}}}" --feedback
```

For the obstacle scenarios, place the cube in Gazebo at the position listed above before sending the goal.

Every run was recorded with `ros2 bag` to measure time to goal, path length, velocities, lateral deviation and distance from the cube.

**Map fix.** The first runs failed for a reason outside the controller: RTAB-Map marked the floor as an obstacle, so the global planner could not find a path. I found the cause in the logs and fixed the ground segmentation of the occupancy grid in `config/rtabmap_params.yaml`: `Grid/NormalsSegmentation: false` with `Grid/MaxGroundHeight: 0.05` (points below 5 cm are treated as ground), `Grid/MaxObstacleHeight: 1.0`, `Grid/RayTracing: true` to clear free space, `Grid/3D: false` for a 2D grid and `Reg/Force3DoF: true` for planar registration.

### Tuning: from configuration A to configuration B

I tuned MPPI in two steps. Configuration A kept the critic weights of the Nav2 MPPI example and only fixed the inconsistencies listed in Table 2. It worked well without the cube and with the cube beside the path, but not with the cube in the path (run 8): NavFn returned a path with a sharp 90° bend around the cube, and MPPI followed it closely. The robot turned up to 97°, then almost stopped for about 6 s to re-orient, issuing 4 reverse commands before continuing.

To fix this, configuration B changed four MPPI parameters:

- `PathAlignCritic/cost_weight` from 14.0 to 6.0 and `PathFollowCritic/cost_weight` from 5.0 to 3.0, so that MPPI can cut the corners of the global path instead of tracking them exactly. Clearance from obstacles is still enforced by `ObstaclesCritic`, which was not changed;
- `PathAngleCritic/max_angle_to_furthest` from 1.0 to 1.4 rad, so that the robot turns while moving instead of stopping to re-orient;
- `time_steps` from 30 to 40, extending the prediction horizon from 3 s to 4 s (about 1 m at 0.25 m/s), so that the detour is planned earlier; `batch_size` was kept at 500 and no *Control loop missed its desired rate* warning appeared.

Finally, `vx_min` was set from −0.15 to 0.0 m/s to disable reversing, as on the real robot. The final runs (15–17) were repeated with this value and gave the same results as the earlier runs with configuration B (9–14) within a few centimetres and tenths of a second.

**Table 3 — Configuration A and B with the cube in the path**

| Cube in the path | A (run 8) | B (run 17) |
|---|---|---|
| Time to goal (simulated) | 22.2 s | 18.9 s |
| Path length | 4.27 m | 4.07 m |
| Average velocity | 0.205 m/s | 0.222 m/s |
| Maximum yaw in turn | 97° | 74.2° |
| Maximum angular velocity | 0.90 rad/s | 0.59 rad/s |
| RMS angular velocity | 0.31 rad/s | 0.27 rad/s |
| Reversing / hesitations | 4 commands / about 6 s | 0 / none |
| Maximum lateral deviation | 1.23 m | 1.25 m |
| Minimum distance from cube | 0.58 m | 0.56 m |
| Final error | 0.22 m / −12.8° | 0.21 m / −13.1° |

Configuration B reduced the time to the goal by 15% and removed the hesitation and the reversing, with a smoother turn (maximum yaw 74° instead of 97°, maximum angular velocity 0.59 instead of 0.90 rad/s). The price is a slightly smaller clearance: the minimum distance from the cube dropped from 0.58 m to 0.56 m, just outside the inflation radius (0.55 m) and still about 0.3 m from the side of the robot. The width of the detour (about 1.25 m) and the diagonal arrival at the goal did not change, because they depend on the global planner, not on MPPI.

In the other two scenarios configuration B did not degrade performance: without the cube the time changed from 11.3 to 11.8 s and the lateral deviation fell from 0.016 to 0.005 m; with the cube beside the path the time changed from 11.6 to 12.0 s and the deviation stayed at about 0.20 m. Since these parameters were changed together, the improvement cannot be attributed to any single one of them. Configuration A was tested only once with the cube in the path.

### Final trials

**Table 4 — Final trials with configuration B**

| | No cube (run 15) | Cube beside (run 16) | Cube in the path (run 17) |
|---|---|---|---|
| Time to goal (simulated) | 11.8 s | 12.0 s | 18.9 s |
| Path length | 2.75 m | 2.78 m | 4.07 m |
| Average velocity | 0.235 m/s | 0.232 m/s | 0.222 m/s |
| Maximum yaw in turn | 1.3° | 14.6° | 74.2° |
| Maximum angular velocity | 0.05 rad/s | 0.17 rad/s | 0.59 rad/s |
| RMS angular velocity | 0.013 rad/s | 0.070 rad/s | 0.27 rad/s |
| Reversing / hesitations | 0 / none | 0 / none | 0 / none |
| Maximum lateral deviation | 0.005 m | 0.20 m | 1.25 m |
| Minimum distance from cube | – | 0.56 m | 0.56 m |
| Final error | 0.25 m / −0.4° | 0.27 m / −6.1° | 0.21 m / −13.1° |

Times are simulated time from the first to the last robot motion (Gazebo ran at about 0.75 of real time); distances to the cube are measured from the robot centre.

Configuration B reached the goal in all three scenarios with no collisions and no recovery behaviours, and each scenario gave almost identical results when repeated (runs 11–12 and 15, 13–14 and 16, 9–10 and 17).

- **Without the cube** the robot drove in a straight line: the maximum lateral deviation was 5 mm and the angular velocity never exceeded 0.05 rad/s. The robot travelled at about 0.24 m/s, close to `vx_max` (0.25 m/s), so the time to the goal is set mainly by the path length.
- **With the cube beside the path** the robot moved about 0.20 m to the left while passing the cube and then returned towards the goal. Its minimum distance from the cube (0.56 m from the robot centre) is just outside the inflation radius of 0.55 m: the robot moved only as far as needed to leave the costly area. This detour cost only 0.2 s and 3 cm compared with the scenario without the cube.
- **With the cube in the path** the robot went around the cube on the left with a continuous curve, without stopping or reversing. Compared with the scenario without the cube, the path was 48% longer and the time 60% longer, and the average velocity dropped slightly because of the turns. The detour was wide (1.25 m of lateral deviation) because NavFn places the path outside the inflated area around the cube; MPPI follows that path, so the width of the detour depends on the planner rather than on the controller.

In all scenarios the robot stopped about 0.25 m before the goal, because the goal checker accepts the goal as soon as the robot enters the 0.27 m tolerance (`xy_goal_tolerance`). With the cube in the path the final heading error (−13.1°) is close to the yaw tolerance (0.25 rad ≈ 14.3°), because the robot arrives at the goal diagonally after the detour and has little room to straighten.

![Trajectories of the final runs](figures/trajectories.png)

*Figure 1. RViz view of the final runs in the three scenarios: global path from NavFn (green line), MPPI sampled trajectories (green, in front of the robot) and costmap inflation around the obstacles.*

Videos of the final runs: [no obstacle](videos/without_cube.mov) · [cube beside the path](videos/cube_right.mov) · [cube in the path](videos/cube_path.mov) (click *View raw* or the download button to play them)

Raw data: the rosbags of runs 8, 15, 16 and 17 are in `rosbags/` (topics `/odom`, `/cmd_vel`, `/plan`, `/tf`, `/tf_static`, local and global costmaps, `/behavior_tree_log`, `/rosout`).

## 5. Real robot

The configuration was adapted to the real Pioneer 3-AT and the team's safety layer, and is now used by the team on the real robot: `slam/src/p3at_real/config/nav2_mppi_params.yaml`. The MPPI critic weights of configuration B are kept; the other changes follow the real robot's setup:

| Parameter | Simulation | Real robot | Why |
|---|---|---|---|
| `use_sim_time` | true | false | Real clock |
| Odometry | `/odom` (Gazebo) | `/rko_lio/odom` | Odometry from the team's LiDAR-inertial SLAM |
| Costmap obstacle sensor | PointCloud2 `/points` | LaserScan `/scan` | Same input as the collision monitor |
| Footprint | circle, radius 0.35 m | rectangle 0.48 × 0.45 m, padding 0.03 m | Measured robot body |
| `wz_max` | 1.0 rad/s | 0.6 rad/s | Angular limit of the velocity smoother and `cmd_vel_mux` |
| `wz_std` | 0.4 | 0.3 | Sampling noise scaled with `wz_max` |
| `time_steps` | 40 (4 s) | 30 (3 s) | The Jetson CPU is shared with RTAB-Map and RKO-LIO |
| Global costmap `track_unknown_space` | false | true | Nav2 default; the planner still allows unknown cells (`allow_unknown: true`) |
| `visualize` | true | false | Saves CPU |

`vx_min` stays at 0 because the collision monitor zones cover only the front of the robot.

## References

- G. Williams, A. Aldrich, E. A. Theodorou, "Model predictive path integral control: From theory to parallel computation," *J. Guid. Control Dyn.*, vol. 40, no. 2, pp. 344–357, 2017.
- Open Navigation LLC, "Model Predictive Path Integral Controller," Nav2 documentation. https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/controller_plugins/mppi_controller/configuring_mppic/
