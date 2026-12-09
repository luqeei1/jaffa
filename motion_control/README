# Motion control: MPPI controller for Marco

**Responsible:** Sara Denti — motion control. I integrated the Model Predictive Path Integral (MPPI) controller in ROS 2 Nav2, configured and tuned it, and adapted it to the real Pioneer 3-AT.

| File | Description |
|---|---|
| `slam/src/p3at_real/config/nav2_mppi_params.yaml` | MPPI configuration for the real Pioneer 3-AT |

## 1. Marco's model

For autonomous navigation, the robot is modelled as a planar, nonholonomic unicycle:

$$
\begin{pmatrix}\dot x(t)\\ \dot y(t)\\ \dot\theta(t)\end{pmatrix}
=
\begin{pmatrix}\cos\theta(t) & 0\\ \sin\theta(t) & 0\\ 0 & 1\end{pmatrix}
\begin{pmatrix}v(t)\\ \omega(t)\end{pmatrix}
$$

where $\mathbf{x}(t) = (x(t), y(t), \theta(t))^T$ represents the robot's 2D position and orientation, and $\mathbf{u}(t) = (v(t), \omega(t))^T$ represents the linear and angular velocity inputs.

## 2. MPPI algorithm

The Model Predictive Path Integral (MPPI) algorithm is a sampling-based control method that determines an appropriate control sequence by evaluating multiple predicted trajectories. In robot navigation, it can be used to guide a robot towards a target location while avoiding obstacles and satisfying motion constraints. The algorithm consists of three main stages:

1. **Forward simulations:** generate candidate trajectories and evaluate their costs.
2. **Control update:** update the control sequence using the costs of the simulated trajectories.
3. **Execution and sliding window:** execute the first optimised control command and repeat the optimisation with updated state information.

### 2.1 Forward simulations

At each iteration, the algorithm generates $K$ candidate trajectories over a prediction horizon of $N$ time steps. Let the nominal control sequence be

$$
U = (\mathbf{u}_0, \mathbf{u}_1, \dots, \mathbf{u}_{N-1}).
$$

For each trajectory $k = 1, \dots, K$:

- initialise the state using the robot's current state: $\mathbf{x}_0^{(k)} = \mathbf{x}_{\text{current}}$;
- for each time step $i = 0, \dots, N-1$:
  - generate a Gaussian random vector $\boldsymbol{\varepsilon}_{i,k} \sim \mathcal{N}(0, I)$;
  - compute the next state

    $$
    \mathbf{x}_{i+1}^{(k)} = \mathbf{x}_i^{(k)} + f(\mathbf{x}_i^{(k)}, t_i)\,\Delta t + G(\mathbf{x}_i^{(k)}, t_i)\left(\mathbf{u}_i + \frac{L\,\boldsymbol{\varepsilon}_{i,k}}{\sqrt{\Delta t}}\right)\Delta t
    $$

    where $LL^T = \Sigma$ and, for the unicycle model, $f = 0$;
  - update the trajectory cost: $\tilde S^{(k)} \leftarrow \tilde S^{(k)} + \tilde q(\mathbf{x}_i^{(k)}, \mathbf{u}_i, \boldsymbol{\varepsilon}_{i,k}, t_i)$.

Here $\tilde q$ is the instantaneous penalty for what the robot is doing at that moment:

$$
\tilde q(\mathbf{x}_i, \mathbf{u}_i, \boldsymbol{\varepsilon}_{i,k}, t_i) = \left(q(\mathbf{x}_i) + \tfrac12\,\mathbf{u}_i^T R\,\mathbf{u}_i\right)\Delta t + \sqrt{\Delta t}\;\mathbf{u}_i^T \Sigma^{-1} L\,\boldsymbol{\varepsilon}_{i,k}
$$

It is composed of:

- $q(\mathbf{x}_i)$ — **Marco's objective and constraints:**
  - penalises how far Marco is from the target location;
  - assigns a high penalty if the state $\mathbf{x}_i$ gets too close to or collides with an obstacle;
  - penalises an excessive angular rate.
- $\tfrac12\,\mathbf{u}_i^T R\,\mathbf{u}_i$ — **motor effort:** penalises large control effort to save battery, reduce mechanical wear and prevent jerky motion.
- $\sqrt{\Delta t}\;\mathbf{u}_i^T \Sigma^{-1} L\,\boldsymbol{\varepsilon}_{i,k}$ — **noise–control interaction:** accounts for the interaction between the nominal control input and the stochastic perturbation. It arises from the importance-sampling formulation of MPPI and influences the relative costs assigned to sampled trajectories. The inverse covariance matrix $\Sigma^{-1}$ weights the interaction according to the noise intensity in different control directions.

### 2.2 Control update

Once all $K$ trajectories have been simulated and evaluated, the algorithm assigns a weight to each trajectory according to its total cost. The weight of the $k$-th trajectory is

$$
w_k = \frac{\exp\!\left(-\dfrac{\tilde S^{(k)} - \rho}{\lambda}\right)}{\displaystyle\sum_{j=1}^{K}\exp\!\left(-\dfrac{\tilde S^{(j)} - \rho}{\lambda}\right)},
\qquad \rho = \min_{k=1,\dots,K}\tilde S^{(k)},
$$

where $\lambda > 0$ is the temperature parameter. The weights satisfy $0 < w_k < 1$ and $\sum_{k=1}^{K} w_k = 1$. Therefore:

- trajectories with low cost receive a higher weight and have a larger influence on the control update;
- trajectories with high cost receive a lower weight and contribute less to the control update.

The parameter $\lambda$ controls how strongly the algorithm favours low-cost trajectories:

- if $\lambda$ is small, the lowest-cost trajectories dominate the update;
- if $\lambda$ is large, the weights become more uniform, and a broader range of trajectories contributes to the update.

The nominal control sequence is updated using the weighted average of the sampled control perturbations:

$$
\mathbf{u}_i \leftarrow \mathbf{u}_i + \sum_{k=1}^{K} w_k\,\frac{L\,\boldsymbol{\varepsilon}_{i,k}}{\sqrt{\Delta t}}.
$$

Thus, perturbations associated with low-cost trajectories have a greater influence on the updated control sequence.

### 2.3 Execution and sliding window

Once the controls have been updated, the algorithm:

- sends only the first optimised control command $\mathbf{u}_0$ to the robot's actuators;
- shifts the remaining control sequence backward by one step: $\mathbf{u}_i = \mathbf{u}_{i+1}$, for $i = 0, \dots, N-2$;
- re-initialises the last step with a default value: $\mathbf{u}_{N-1} = \mathbf{u}_{\text{init}}$;
- receives state feedback from the sensors to record the new position, and repeats the entire three-part cycle for the next time step.

## 3. Parameters

The configuration starts from the Nav2 Humble default parameter file (`nav2_bringup/params/nav2_params.yaml`), with the DWB controller replaced by MPPI. The tables below compare the parameters I used with that Nav2 reference and, for the MPPI controller, with the example configuration in the `nav2_mppi_controller` README (Humble branch). The following parameters differ.

### Table 1 — Parameters chosen

| Parameter | Nav2 | Used | Reason |
|---|---|---|---|
| `FollowPath/plugin` | `dwb_core::DWBLocalPlanner` | `nav2_mppi_controller::MPPIController` | MPPI was selected over DWB, Regulated Pure Pursuit and nonlinear MPC (see Section 3.3.2 of the report) |
| `controller_frequency` | 20 Hz | 10 Hz | Lower CPU load |
| `batch_size` | 2000 | 1000 | Enough samples for the 4 s horizon without missing the control rate |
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

## 4. Real robot

The configuration was adapted to the real Pioneer 3-AT and the team's safety layer, and is now used by the team on the real robot: `slam/src/p3at_real/config/nav2_mppi_params.yaml`.

## References

- G. Williams, A. Aldrich, E. A. Theodorou, "Model predictive path integral control: From theory to parallel computation," *J. Guid. Control Dyn.*, vol. 40, no. 2, pp. 344–357, 2017.
- Open Navigation LLC, "Model Predictive Path Integral Controller," Nav2 documentation. https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/controller_plugins/mppi_controller/configuring_mppic/
