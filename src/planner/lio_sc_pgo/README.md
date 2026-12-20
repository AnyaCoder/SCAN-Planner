# lio_sc_pgo

ROS 2 Foxy port of the public
[`gisbi-kim/FAST_LIO_SLAM`](https://github.com/gisbi-kim/FAST_LIO_SLAM)
SC-PGO pipeline. It keeps the public algorithm structure:

1. Scan Context with 20 rings, 60 sectors, ring-key KD-tree candidates,
   sector-key alignment, and column-wise cosine distance.
2. PCL point-to-point ICP between the current keyframe and a local history
   submap around the Scan Context candidate.
3. GTSAM ISAM2 pose-graph optimization with fixed odometry factors and a
   Cauchy robust kernel on loop factors.

The ROS 1 reference uses keyframe-only output. This package adds the transport
layer required by SCAN-Planner without changing the loop-detection or
pose-graph method: continuous corrected odometry, input health, and an explicit
coordinate reset epoch.

## Data flow

```text
FAST-LIO2
  -> /Odometry
  -> /cloud_registered_body
       -> lio_sc_pgo
            -> /LIO/pgo/odom
            -> /LIO/pgo/health
            -> /LIO/pgo/pose_reset_epoch
            -> /LIO/pgo/status
            -> /LIO/pgo/loop_markers
                 -> lio_bridge
                      -> /LIO/odom_vehicle
                      -> /LIO/odom_imu
                      -> /LIO/clouds_lidar
                      -> /LIO/health
                      -> /LIO/pose_reset_epoch
                           -> SCAN-Planner
```

`lio_sc_pgo` does not publish TF. `lio_bridge` remains the single owner of the
`world -> base -> body` transform tree, L1 point-cloud fusion, and chassis
velocity estimation.

## Algorithm

- Keyframes are created when continuous translation or rotation accumulation
  crosses `0.5 m` or `10 deg`.
- Each keyframe cloud is cropped and voxel-filtered at `0.4 m` before Scan
  Context and ICP.
- Scan Context queries only history before the current keyframe and excludes
  the most recent `30` keyframes. The descriptor implementation and the
  `0.1` sector-key local rotation search follow the public implementation.
- A candidate passes only when PCL ICP converges and its fitness score is at
  most `0.3`.
- GTSAM uses:
  - `PriorFactor` at the first keyframe;
  - `BetweenFactor` for adjacent raw keyframes, with fixed translation variance
    `1e-6` and rotation variance `1e-4`;
  - robust Cauchy `BetweenFactor` for loops, with scale `1.0` and variance
    `0.5`.
- GTSAM's `IncrementalFixedLagSmoother` keeps at most `max_keyframes` active
  keyframes (default `500`) and marginalizes older poses with the standard
  ISAM2 leaf-marginalization operation.
- The keyframe cloud, Scan Context descriptor, ring key, loop record, and
  GTSAM variable are removed from the same oldest window together, so memory
  is bounded by the configured window rather than total travel distance.
- When GTSAM's factor-slot vector exceeds four windows, all live factors,
  including linear marginal factors, are copied into a fresh fixed-lag
  smoother. This preserves the graph while reclaiming the null slots left by
  marginalization.
- Smoothing runs in a worker thread. ICP never runs in the odometry callback.

The relative loop measurement is `T_candidate_current`. Both the history
submap and ICP initial guess use the same candidate-keyframe frame, so the
final ICP transform is added directly as the candidate-to-current graph
factor.

## Continuous correction and SCAN safety

For every incoming FAST-LIO odometry frame:

```text
T_correction = T_optimized_latest_keyframe * inverse(T_raw_latest_keyframe)
T_output     = T_correction * T_raw
```

This preserves the FAST-LIO frame rate instead of publishing only optimized
keyframe poses. When graph optimization changes `T_correction` by at least
`0.25 m` or `5 deg`, the node publishes a new
`/LIO/pgo/pose_reset_epoch` before continuing with the new coordinates.

The node also resets its graph and emits a reset epoch when:

- FAST-LIO reports `/fastlio/valid=false`;
- synchronized input disappears for `0.6 s` and later resumes;
- the raw odometry has a timestamp gap or a discontinuity larger than `3 m`.

Health is published periodically so a late-starting `lio_bridge` observes the
current state.

## Build

GTSAM 4.x is required. The current workstation has a compatible GTSAM 4.2
installation under `~/.local/calib_deps`. For example:

```bash
source /opt/ros/foxy/setup.bash
colcon build --packages-select lio_sc_pgo --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/.local/calib_deps"
```

`tools/install_gtsam_foxy.sh` provides a reproducible installation path on a
new host.

## Main parameters

See `config/sc_pgo.yaml`. The defaults preserve the public SC-PGO algorithms
and use Go2-specific integration parameters:

- `scan_context_lidar_height: 0.22` shifts the body-frame cloud to floor height
  for the maximum-height Scan Context descriptor.
- `scan_context_max_radius: 25.0` fits the Go2 indoor operating range.
- `scan_context_distance_threshold: 0.30`.
- `loop_history_search_radius: 25` keyframes around the candidate.
- `loop_fitness_score_threshold: 0.3`.
- `max_keyframes: 500` bounds the complete SC-PGO history window.

No synthetic correctness tests are included here. Validation uses public
LiDAR data and the real Go2 sensor stream.
