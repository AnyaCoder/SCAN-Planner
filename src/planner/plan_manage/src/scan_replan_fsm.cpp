
#include <plan_manage/scan_replan_fsm.h>
#include "go2_collision.hpp"
#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <visualization_msgs/msg/marker.hpp>

namespace
{
  template <typename T>
  T load_parameter(rclcpp::Node *node, const std::string &name, const T &default_value)
  {
    if (!node->has_parameter(name)) node->declare_parameter<T>(name, default_value);
    return node->get_parameter(name).get_value<T>();
  }

  const char *fsmStateName(int state)
  {
    static const std::array<const char *, 7> names = {
        "INIT", "WAIT_TARGET", "GEN_NEW_TRAJ", "REPLAN_TRAJ",
        "EXEC_TRAJ", "EMERGENCY_STOP", "RECOVERY_BACKUP"};
    return state >= 0 && state < static_cast<int>(names.size()) ? names[state] : "UNKNOWN";
  }

  std::string escapeJson(const std::string &text)
  {
    std::ostringstream escaped;
    for (char value : text)
    {
      switch (value)
      {
      case '\\':
        escaped << "\\\\";
        break;
      case '"':
        escaped << "\\\"";
        break;
      case '\n':
        escaped << "\\n";
        break;
      case '\r':
        escaped << "\\r";
        break;
      case '\t':
        escaped << "\\t";
        break;
      default:
        escaped << value;
        break;
      }
    }
    return escaped.str();
  }

  constexpr double kLoopDetectionWindowSec = 12.0;
  constexpr double kLoopDetectionSampleSec = 0.2;
  constexpr double kLoopDetectionMinPathM = 0.75;
  constexpr double kLoopDetectionMaxProgressM = 0.10;
  constexpr double kLoopDetectionProgressResetM = 0.10;
  constexpr double kLoopDetectionMaxProgressRatio = 0.15;
  constexpr double kLoopDetectionMaxRadiusM = 0.55;
  constexpr double kLoopDetectionMaxDisplacementRatio = 0.35;
  constexpr double kLoopDetectionMinTurnRad = 4.1887902047863905; // 240 degrees
  constexpr double kLoopDetectionMinWinding = 0.75;
  constexpr int kLoopDetectionMinReversals = 2;
  constexpr double kLoopDetectionHoldSec = 2.0;
  constexpr double kLoopDetectionGoalToleranceM = 0.45;

  std::string goalIdFromStamp(const builtin_interfaces::msg::Time &stamp)
  {
    return std::to_string(stamp.sec) + ":" + std::to_string(stamp.nanosec);
  }
} // namespace

namespace scan_planner
{
  SCANReplanFSM::SCANReplanFSM() = default;
  SCANReplanFSM::~SCANReplanFSM() = default;

  void SCANReplanFSM::init(rclcpp::Node *node)
  {
    node_ = node;
    current_wp_ = 0;
    exec_state_ = FSM_EXEC_STATE::INIT;
    trigger_ = false;
    have_target_ = false;
    have_odom_ = false;
    have_new_target_ = false;
    go2_execution_frozen_ = false;
    flag_escape_emergency_ = true;
    need_hover_stop_ = false;
    replan_fail_count_ = 0;
    last_freeze_update_time_ = node_->now();

    /*  fsm param  */
    navi_mode_ = load_parameter<int>(node_, "fsm.navi_mode", -1);
    replan_thresh_ = load_parameter<double>(node_, "fsm.thresh_replan", -1.0);
    no_replan_thresh_ = load_parameter<double>(node_, "fsm.thresh_no_replan", -1.0);
    planning_horizon_ = load_parameter<double>(node_, "fsm.planning_horizon", -1.0);
    emergency_time_ = load_parameter<double>(node_, "fsm.emergency_time", 1.0);
    enable_fail_safe_ = load_parameter<bool>(node_, "fsm.fail_safe", true);
    max_replan_fail_count_ = load_parameter<int>(node_, "fsm.max_replan_fail_count", 5);
    replan_cooldown_sec_ = load_parameter<double>(node_, "fsm.replan_cooldown", 0.2);
    recovery_enable_ = load_parameter<bool>(node_, "fsm.recovery_backup_enable", true);
    recovery_backup_distance_ =
        load_parameter<double>(node_, "fsm.recovery_backup_distance", 0.35);
    recovery_min_distance_ = load_parameter<double>(node_, "fsm.recovery_min_distance", 0.12);
    recovery_speed_ = load_parameter<double>(node_, "fsm.recovery_speed", 0.15);
    recovery_timeout_sec_ = load_parameter<double>(node_, "fsm.recovery_timeout", 5.0);
    if (recovery_speed_ <= 0.0)
      recovery_speed_ = 0.15;
    if (recovery_timeout_sec_ <= 0.0)
      recovery_timeout_sec_ = 5.0;
    self_inflation_z_up_ = load_parameter<double>(node_, "grid_map.obstacles_inflation_z_up", 0.0);
    self_inflation_z_down_ = load_parameter<double>(node_, "grid_map.obstacles_inflation_z_down", 0.0);
    self_double_cylinder_radius_ = load_parameter<double>(node_, "grid_map.double_cylinder_radius", 0.0);
    self_double_cylinder_offset_ = load_parameter<double>(node_, "grid_map.double_cylinder_offset", 0.0);
    self_double_cylinder_shift_ = load_parameter<double>(node_, "grid_map.double_cylinder_shift", 0.0);
    body_height_ = load_parameter<double>(node_, "grid_map.body_height", 0.4);
    self_inflation_frame_id_ = load_parameter<std::string>(node_, "grid_map.frame_id", "world");
    const auto virtual_terrain_scene = load_parameter<std::string>(
        node_, "fsm.virtual_terrain_scene", "");
    if (!virtual_terrain_scene.empty())
    {
      const auto virtual_terrain_transform =
          load_parameter<std::vector<double>>(
              node_, "fsm.virtual_terrain_transform", {});
      virtual_terrain_ = std::make_shared<Go2Collision>(
          body_height_, self_double_cylinder_radius_,
          self_double_cylinder_offset_, self_inflation_z_down_,
          self_inflation_z_up_, self_double_cylinder_shift_,
          body_height_);
      virtual_terrain_->load(
          virtual_terrain_scene, virtual_terrain_transform);
      RCLCPP_INFO(
          node_->get_logger(),
          "Loaded virtual terrain reference: %s",
          virtual_terrain_scene.c_str());
    }

    if (navi_mode_ == NAVI_MODE::PRESET_TARGET)
    {
      const auto flat_waypoints = load_parameter<std::vector<double>>(node_, "fsm.waypoints", {});
      if (flat_waypoints.empty() || flat_waypoints.size() % 3 != 0)
        throw std::runtime_error("navi_mode=2 requires non-empty fsm.waypoints with x,y,z triples");
      preset_waypoints_.resize(flat_waypoints.size() / 3);
      for (size_t i = 0; i < preset_waypoints_.size(); ++i)
      {
        preset_waypoints_[i] = Eigen::Vector3d(flat_waypoints[3 * i], flat_waypoints[3 * i + 1],
                                               flat_waypoints[3 * i + 2]);
      }
    }

    /* initialize main modules */
    visualization_.reset(new PlanningVisualization(node_));
    planner_manager_.reset(new SCANPlannerManager);
    planner_manager_->initPlanModules(node_, visualization_);
    cautious_mode_pub_ = node_->create_publisher<std_msgs::msg::Bool>(
        "planning/cautious_mode", rclcpp::QoS(1).reliable().transient_local());
    setCautiousMode(load_parameter<bool>(node_, "fsm.cautious_mode", true));

    /* callback */
    exec_timer_ = node_->create_wall_timer(std::chrono::milliseconds(10),
                                           std::bind(&SCANReplanFSM::execFSMCallback, this));
    safety_timer_ = node_->create_wall_timer(std::chrono::milliseconds(50),
                                             std::bind(&SCANReplanFSM::checkCollisionCallback, this));
    odom_sub_ = node_->create_subscription<nav_msgs::msg::Odometry>(
        "body_pose", rclcpp::SensorDataQoS(),
        std::bind(&SCANReplanFSM::odometryCallback, this, std::placeholders::_1));
    lio_health_sub_ = node_->create_subscription<std_msgs::msg::Bool>(
        "/LIO/health", rclcpp::QoS(1).reliable().transient_local(),
        std::bind(&SCANReplanFSM::lioHealthCallback, this, std::placeholders::_1));
    lio_pose_reset_epoch_sub_ =
        node_->create_subscription<std_msgs::msg::UInt64>(
            "/LIO/pose_reset_epoch", rclcpp::QoS(1).reliable().transient_local(),
            std::bind(
                &SCANReplanFSM::lioPoseResetEpochCallback, this,
                std::placeholders::_1));
    go2_execution_frozen_sub_ = node_->create_subscription<std_msgs::msg::Bool>(
        "planning/go2_execution_frozen", 10,
        std::bind(&SCANReplanFSM::go2ExecutionFrozenCallback, this, std::placeholders::_1));
    recovery_done_sub_ = node_->create_subscription<std_msgs::msg::Bool>(
        "planning/recovery_done", 10,
        std::bind(&SCANReplanFSM::recoveryDoneCallback, this, std::placeholders::_1));

    bspline_pub_ = node_->create_publisher<scan_planner_msgs::msg::Bspline>("planning/bspline", 10);
    data_disp_pub_ = node_->create_publisher<scan_planner_msgs::msg::DataDisp>("planning/data_display", 100);
    recovery_backup_pub_ =
        node_->create_publisher<std_msgs::msg::Float32>("planning/recovery_backup", 10);
    navigation_status_pub_ = node_->create_publisher<std_msgs::msg::String>(
        "planning/navigation_status", rclcpp::QoS(10).reliable().transient_local());
    mission_goal_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
        "planning/mission_goal", 10,
        [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) { acceptNavigationGoal(msg, true); });
    navigation_command_sub_ = node_->create_subscription<std_msgs::msg::String>(
        "planning/navigation_command", 10,
        [this](std_msgs::msg::String::ConstSharedPtr msg) { navigationCommandCallback(msg); });
    turn_cloud_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
        "cloud", rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
          if (msg->width > 0 && msg->height > 0) last_cloud_at_ = node_->now();
        });
    execute_turn_pub_ = node_->create_publisher<std_msgs::msg::Float64>("planning/execute_turn", 10);
    cancel_execution_pub_ = node_->create_publisher<std_msgs::msg::Bool>("planning/cancel_execution", 10);
    self_inflation_pub_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "self_inflation", rclcpp::QoS(1).reliable().transient_local());

    if (navi_mode_ == NAVI_MODE::MANUAL_TARGET)
    {
      goal_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
          "move_base_simple/goal", 1,
          std::bind(&SCANReplanFSM::rvizGoalCallback, this, std::placeholders::_1));
      clicked_point_sub_ =
          node_->create_subscription<geometry_msgs::msg::PointStamped>(
              "clicked_point", 1,
              std::bind(
                  &SCANReplanFSM::clickedPointCallback,
                  this, std::placeholders::_1));
    }
    else if (navi_mode_ == NAVI_MODE::REFERENCE_PATH)
      path_sub_ = node_->create_subscription<nav_msgs::msg::Path>(
          "initial_path", 1, std::bind(&SCANReplanFSM::pathCallback, this, std::placeholders::_1));
    else if (navi_mode_ == NAVI_MODE::PRESET_TARGET)
      RCLCPP_INFO(node_->get_logger(), "Preset waypoint mode will start after the first odometry message");
    else
      throw std::runtime_error("fsm.navi_mode must be 1, 2, or 3");
  }

  void SCANReplanFSM::planGlobalTrajbyGivenWps()
  {
    std::vector<Eigen::Vector3d> wps = preset_waypoints_;

    for (size_t i = 0; i < wps.size(); i++)
    {
      visualization_->displayGoalPoint(wps[i], Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, i);
    }

    active_waypoints_ = wps;
    current_wp_ = 0;
    trigger_ = true;
    replan_fail_count_ = 0;
    recovery_attempts_ = 0;
    recovery_done_ = false;
    next_replan_attempt_sec_ = 0.0;

    if (planNextWaypoint())
    {
      changeFSMExecState(GEN_NEW_TRAJ, "TRIG");
    }
    else
    {
      RCLCPP_ERROR(node_->get_logger(), "Unable to generate global trajectory to first preset waypoint");
    }
  }

  void SCANReplanFSM::rvizGoalCallback(geometry_msgs::msg::PoseStamped::ConstSharedPtr msg)
  {
    acceptNavigationGoal(msg, false, false);
  }

  void SCANReplanFSM::clickedPointCallback(
      geometry_msgs::msg::PointStamped::ConstSharedPtr msg)
  {
    if (!msg ||
        !std::isfinite(msg->point.x) ||
        !std::isfinite(msg->point.y) ||
        !std::isfinite(msg->point.z))
      return;

    auto goal = std::make_shared<geometry_msgs::msg::PoseStamped>();
    goal->header = msg->header;
    goal->pose.position = msg->point;
    goal->pose.orientation.w = 1.0;
    acceptNavigationGoal(goal, false, true);
  }

  bool SCANReplanFSM::resolveGoalBodyZ(
    const geometry_msgs::msg::PoseStamped &goal,
    geometry_msgs::msg::PoseStamped &resolved,
    bool surface_hint) const
  {
    if (!planner_manager_ || !planner_manager_->grid_map_)
      return false;

    const Eigen::Vector2d goal_xy(
        goal.pose.position.x, goal.pose.position.y);
    double goal_body_z = 0.0;
    const auto &grid_map = *planner_manager_->grid_map_;
    if (surface_hint && virtual_terrain_ &&
        std::isfinite(goal.pose.position.z))
    {
      double scene_surface_z = 0.0;
      if (virtual_terrain_->supportHeight(
              goal_xy.x(), goal_xy.y(), goal.pose.position.z,
              scene_surface_z) &&
          std::abs(scene_surface_z - goal.pose.position.z) <= 0.10)
      {
        resolved = goal;
        resolved.pose.position.z =
            scene_surface_z + body_height_;
        return std::isfinite(resolved.pose.position.z);
      }
    }
    if (grid_map.getTerrainBodyZ(goal_xy, goal_body_z))
    {
      resolved = goal;
      resolved.pose.position.z = goal_body_z;
      return std::isfinite(goal_body_z);
    }

    if (virtual_terrain_)
    {
      const double current_surface_z = odom_pos_(2) - body_height_;
      double scene_surface_z = 0.0;
      if (virtual_terrain_->supportHeight(
              goal_xy.x(), goal_xy.y(), current_surface_z,
              scene_surface_z))
      {
        resolved = goal;
        resolved.pose.position.z =
            scene_surface_z + body_height_;
        return true;
      }
    }

    if (!grid_map.getObservedTerrainBodyZ(goal_xy, goal_body_z))
      return false;

    resolved = goal;
    resolved.pose.position.z = goal_body_z;
    return std::isfinite(goal_body_z);
  }

  void SCANReplanFSM::acceptNavigationGoal(
    const geometry_msgs::msg::PoseStamped::ConstSharedPtr &msg,
    bool mission, bool surface_hint)
  {
    if (!msg)
      return;

    const std::string goal_id = goalIdFromStamp(msg->header.stamp);
    if (!lio_healthy_ || lio_pose_reset_pending_)
    {
      const char *reason = !lio_healthy_ ?
                           "LIO localization is unhealthy" :
                           "LIO pose reset is settling";
      RCLCPP_WARN(node_->get_logger(), "Reject goal: %s", reason);
      if (mission)
        publishNavigationStatus("plan_rejected", reason, goal_id);
      return;
    }

    if (mission_goal_)
    {
      if (mission)
      {
        publishNavigationStatus(
            "plan_rejected", "SCAN mission is already active", goal_id);
        return;
      }
      cancelMissionGoal("Superseded by a manual goal");
    }

    if (mission &&
        (navi_mode_ != MANUAL_TARGET || have_target_ ||
         (exec_state_ != INIT && exec_state_ != WAIT_TARGET)))
    {
      publishNavigationStatus(
          "plan_rejected", "SCAN is already executing a goal", goal_id);
      return;
    }
    if (!have_odom_)
    {
      RCLCPP_WARN(node_->get_logger(), "Ignore RViz goal before receiving initial body pose");
      if (mission)
        publishNavigationStatus(
            "plan_rejected", "No initial body pose", goal_id);
      return;
    }

    mission_goal_ = mission;
    if (mission)
    {
      navigation_goal_id_ = goal_id;
      navigation_requested_xy_ << msg->pose.position.x, msg->pose.position.y;
      resetMissionLoopMonitor();
      mission_loop_progress_reference_ =
          (navigation_requested_xy_ - odom_pos_.head<2>()).norm();
    }
    else
    {
      navigation_goal_id_.clear();
      navigation_requested_xy_.setZero();
      resetMissionLoopMonitor();
    }

    geometry_msgs::msg::PoseStamped goal;
    if (!resolveGoalBodyZ(*msg, goal, surface_hint))
    {
      if (mission)
      {
        RCLCPP_WARN(
            node_->get_logger(),
            "Reject mission goal: no reachable terrain under [%.2f, %.2f]",
            msg->pose.position.x, msg->pose.position.y);
        publishNavigationStatus(
            "plan_rejected",
            "No reachable terrain under the requested goal", goal_id);
        mission_goal_ = false;
        navigation_goal_id_.clear();
        navigation_requested_xy_.setZero();
        resetMissionLoopMonitor();
        return;
      }

      // Upstream SCAN accepts 2D goals without requiring the target cell to
      // have been observed. Keep that fallback for empty RViz areas while
      // using the resolved 2.5D surface height whenever one is available.
      goal = *msg;
      goal.pose.position.z = odom_pos_(2);
      RCLCPP_WARN(
          node_->get_logger(),
          "No terrain observed under RViz goal [%.2f, %.2f]; "
          "trying approximate goal at current body z %.3f",
          msg->pose.position.x, msg->pose.position.y,
          goal.pose.position.z);
    }
    auto path = std::make_shared<nav_msgs::msg::Path>();
    path->header = goal.header;
    path->poses.push_back(goal);
    waypointCallback(path);
  }

  void SCANReplanFSM::waypointCallback(nav_msgs::msg::Path::ConstSharedPtr msg)
  {
    if (!msg || msg->poses.empty())
    {
      RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
                           "Empty waypoint message; ignoring");
      return;
    }

    cout << "Triggered!" << endl;
    trigger_ = true;
    replan_fail_count_ = 0;
    recovery_attempts_ = 0;
    recovery_done_ = false;
    next_replan_attempt_sec_ = 0.0;

    end_pt_ << msg->poses[0].pose.position.x, msg->poses[0].pose.position.y, msg->poses[0].pose.position.z;
    bool success = planner_manager_->planGlobalTraj(odom_pos_, odom_vel_, Eigen::Vector3d::Zero(), end_pt_, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());

    if (success)
      success = adjustGlobalTargetIfOccupied();

    visualization_->displayGoalPoint(end_pt_, Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, 0);

    if (success)
    {

      /*** display ***/
      constexpr double step_size_t = 0.1;
      int i_end = floor(planner_manager_->global_data_.global_duration_ / step_size_t);
      vector<Eigen::Vector3d> gloabl_traj(i_end);
      for (int i = 0; i < i_end; i++)
      {
        gloabl_traj[i] = planner_manager_->global_data_.global_traj_.evaluate(i * step_size_t);
      }

      end_vel_.setZero();
      have_target_ = true;
      have_new_target_ = true;
      if (mission_goal_)
        publishNavigationStatus(
            "goal_accepted",
            "SCAN accepted a collision-adjusted trajectory to the target");

      /*** FSM ***/
      if (exec_state_ == WAIT_TARGET)
        changeFSMExecState(GEN_NEW_TRAJ, "TRIG");
      else if (exec_state_ == EXEC_TRAJ)
        changeFSMExecState(REPLAN_TRAJ, "TRIG");

      visualization_->displayGlobalPathList(gloabl_traj, 0.1, 0);
    }
    else
    {
      if (mission_goal_)
      {
        publishNavigationStatus(
            "plan_rejected",
            "Unable to generate a collision-free global trajectory");
      }
      mission_goal_ = false;
      navigation_goal_id_.clear();
      navigation_requested_xy_.setZero();
      resetMissionLoopMonitor();
      RCLCPP_ERROR(node_->get_logger(), "Unable to generate global trajectory");
    }
  }

  bool SCANReplanFSM::planGlobalTrajByWaypoints(const std::vector<Eigen::Vector3d> &waypoints)
  {
    if (waypoints.empty())
    {
      RCLCPP_WARN(node_->get_logger(), "No waypoint supplied for global trajectory");
      return false;
    }

    end_pt_ = waypoints.back();

    for (size_t i = 0; i < waypoints.size(); i++)
    {
      visualization_->displayGoalPoint(waypoints[i], Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, i);
    }

    bool success = planner_manager_->planGlobalTrajWaypoints(
        odom_pos_,
        odom_vel_,
        Eigen::Vector3d::Zero(),
        waypoints,
        Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero());

    if (!success)
    {
      RCLCPP_ERROR(node_->get_logger(), "Unable to generate global trajectory from waypoints");
      return false;
    }

    if (!adjustGlobalTargetIfOccupied())
      return false;

    constexpr double step_size_t = 0.1;
    int i_end = floor(planner_manager_->global_data_.global_duration_ / step_size_t);
    std::vector<Eigen::Vector3d> gloabl_traj(i_end);
    for (int i = 0; i < i_end; i++)
    {
      gloabl_traj[i] = planner_manager_->global_data_.global_traj_.evaluate(i * step_size_t);
    }

    end_vel_.setZero();
    have_target_ = true;
    have_new_target_ = true;
    visualization_->displayGlobalPathList(gloabl_traj, 0.1, 0);
    visualization_->displayGoalPoint(end_pt_, Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, static_cast<int>(waypoints.size()) - 1);

    return true;
  }

  bool SCANReplanFSM::planNextWaypoint()
  {
    if (current_wp_ < 0 || current_wp_ >= (int)active_waypoints_.size())
    {
      RCLCPP_WARN(node_->get_logger(), "[navi_mode=%d] No active waypoint to plan", navi_mode_);
      return false;
    }

    end_pt_ = active_waypoints_[current_wp_];
    setStartStateFromOdomOrCurrentTraj();

    bool success = planner_manager_->planGlobalTraj(
        start_pt_,
        start_vel_,
        start_acc_,
        end_pt_,
        Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero());

    if (!success)
    {
      RCLCPP_ERROR(node_->get_logger(), "[navi_mode=%d] Unable to generate trajectory to waypoint %d",
                   navi_mode_, current_wp_ + 1);
      return false;
    }

    if (!adjustGlobalTargetIfOccupied())
      return false;

    constexpr double step_size_t = 0.1;
    int i_end = floor(planner_manager_->global_data_.global_duration_ / step_size_t);
    std::vector<Eigen::Vector3d> gloabl_traj(i_end);
    for (int i = 0; i < i_end; i++)
    {
      gloabl_traj[i] = planner_manager_->global_data_.global_traj_.evaluate(i * step_size_t);
    }

    end_vel_.setZero();
    have_target_ = true;
    have_new_target_ = true;
    visualization_->displayGlobalPathList(gloabl_traj, 0.1, 0);
    visualization_->displayGoalPoint(end_pt_, Eigen::Vector4d(0, 0.5, 0.5, 1), 0.3, current_wp_);
    RCLCPP_INFO(node_->get_logger(), "[navi_mode=%d] Planning to waypoint %d/%zu: [%.2f, %.2f, %.2f]",
                navi_mode_, current_wp_ + 1, active_waypoints_.size(), end_pt_(0), end_pt_(1), end_pt_(2));

    return true;
  }

  bool SCANReplanFSM::isWaypointSequenceMode() const
  {
    return navi_mode_ == NAVI_MODE::PRESET_TARGET;
  }

  bool SCANReplanFSM::adjustGlobalTargetIfOccupied()
  {
    auto map = planner_manager_->grid_map_;
    auto &global_data = planner_manager_->global_data_;
    const double duration = global_data.global_duration_;
    if (!map || duration < 1e-3)
      return true;

    constexpr double sample_dt = 0.05;
    const int sample_num = std::max(1, static_cast<int>(std::ceil(duration / sample_dt)));
    const auto resolveTerrain = [&](Eigen::Vector3d point) {
      double body_z = 0.0;
      if (map->getTerrainBodyZ(point.head<2>(), body_z))
        point(2) = body_z;
      return point;
    };
    const Eigen::Vector3d final_pt =
        resolveTerrain(global_data.global_traj_.evaluate(duration));
    const Eigen::Vector3d final_prev = global_data.global_traj_.evaluate(duration * (sample_num - 1) / sample_num);
    const int final_occ = map->getInflateOccupancy(final_pt, estimateYawFromSegment(final_prev, final_pt));
    if (final_occ <= 0)
      return true;

    for (int i = sample_num; i >= 0; --i)
    {
      const double t = duration * i / sample_num;
      const double prev_t = duration * std::max(0, i - 1) / sample_num;
      const Eigen::Vector3d pt =
          resolveTerrain(global_data.global_traj_.evaluate(t));
      const Eigen::Vector3d prev_pt = global_data.global_traj_.evaluate(prev_t);

      if (map->getInflateOccupancy(pt, estimateYawFromSegment(prev_pt, pt)) == 0)
      {
        const Eigen::Vector3d raw_end = end_pt_;
        end_pt_ = pt;
        global_data.global_duration_ = t;
        global_data.last_progress_time_ = std::min(global_data.last_progress_time_, t);
        RCLCPP_WARN(node_->get_logger(),
                    "Target [%.2f, %.2f, %.2f] is occupied; using [%.2f, %.2f, %.2f]",
                    raw_end(0), raw_end(1), raw_end(2), end_pt_(0), end_pt_(1), end_pt_(2));
        return true;
      }
    }

    RCLCPP_ERROR(node_->get_logger(),
                 "Target is occupied and no collision-free point was found on the global trajectory");
    return false;
  }

  void SCANReplanFSM::pathCallback(nav_msgs::msg::Path::ConstSharedPtr msg)
  {
    if (!msg || msg->poses.empty())
    {
      RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
                           "Received empty initial_path; ignoring");
      return;
    }

    trigger_ = true;
    replan_fail_count_ = 0;
    recovery_attempts_ = 0;
    recovery_done_ = false;
    next_replan_attempt_sec_ = 0.0;

    std::vector<Eigen::Vector3d> waypoints;
    waypoints.reserve(msg->poses.size());

    for (const auto& pose_stamped : msg->poses)
    {
      Eigen::Vector3d wp;
      wp(0) = pose_stamped.pose.position.x;
      wp(1) = pose_stamped.pose.position.y;
      wp(2) = pose_stamped.pose.position.z + body_height_; // Adjust for body height
      waypoints.push_back(wp);
    }
    bool success = planGlobalTrajByWaypoints(waypoints);

    if (success)
    {
      /*** FSM ***/
      if (exec_state_ == WAIT_TARGET)
      {
        changeFSMExecState(GEN_NEW_TRAJ, "TRIG");
      }
      else if (exec_state_ == EXEC_TRAJ)
      {
        changeFSMExecState(REPLAN_TRAJ, "TRIG");
      }

      RCLCPP_INFO(node_->get_logger(), "Reference path accepted");
    }
    else
    {
      RCLCPP_ERROR(node_->get_logger(), "Unable to generate global trajectory from reference path");
    }
  }

  void SCANReplanFSM::odometryCallback(nav_msgs::msg::Odometry::ConstSharedPtr msg)
  {
    odom_pos_(0) = msg->pose.pose.position.x;
    odom_pos_(1) = msg->pose.pose.position.y;
    odom_pos_(2) = msg->pose.pose.position.z;

    odom_vel_(0) = msg->twist.twist.linear.x;
    odom_vel_(1) = msg->twist.twist.linear.y;
    odom_vel_(2) = msg->twist.twist.linear.z;

    odom_orient_.w() = msg->pose.pose.orientation.w;
    odom_orient_.x() = msg->pose.pose.orientation.x;
    odom_orient_.y() = msg->pose.pose.orientation.y;
    odom_orient_.z() = msg->pose.pose.orientation.z;

    if (lio_pose_reset_pending_)
    {
      const double sample_time = node_->now().seconds();
      if (!pose_reset_position_samples_.empty() &&
          (pose_reset_position_samples_.back().second - odom_pos_).norm() > 0.015)
        pose_reset_position_samples_.clear();
      pose_reset_position_samples_.emplace_back(sample_time, odom_pos_);
      while (!pose_reset_position_samples_.empty() &&
             sample_time - pose_reset_position_samples_.front().first > 1.0)
        pose_reset_position_samples_.pop_front();
    }

    have_odom_ = true;
    last_odom_at_ = node_->now();
    publishSelfInflationMarker();
    if (navi_mode_ == NAVI_MODE::PRESET_TARGET && !preset_started_)
    {
      preset_started_ = true;
      planGlobalTrajbyGivenWps();
    }
  }

  void SCANReplanFSM::lioHealthCallback(
    std_msgs::msg::Bool::ConstSharedPtr msg)
  {
    if (!msg)
      return;
    const bool was_healthy = lio_healthy_;
    lio_healthy_ = msg->data;
    if (!lio_healthy_ && was_healthy)
    {
      RCLCPP_WARN(
          node_->get_logger(),
          "LIO health lost; cancelling the active SCAN target");
      std_msgs::msg::Bool cancel;
      cancel.data = true;
      if (cancel_execution_pub_)
        cancel_execution_pub_->publish(cancel);

      if (mission_goal_ && !navigation_goal_id_.empty())
        publishNavigationStatus(
            "plan_failed", "FAST-LIO/SC-PGO localization became unhealthy");

      have_target_ = have_new_target_ = trigger_ = false;
      active_waypoints_.clear();
      mission_goal_ = mission_turn_ = false;
      navigation_goal_id_.clear();
      navigation_requested_xy_.setZero();
      replan_fail_count_ = 0;
      recovery_attempts_ = 0;
      pose_reset_position_samples_.clear();
      resetMissionLoopMonitor();
      changeFSMExecState(WAIT_TARGET, "LIO_UNHEALTHY");
    }
    else if (lio_healthy_ && !was_healthy)
    {
      RCLCPP_INFO(node_->get_logger(), "LIO health restored; waiting for a new target");
    }
  }

  void SCANReplanFSM::lioPoseResetEpochCallback(
    std_msgs::msg::UInt64::ConstSharedPtr msg)
  {
    if (!msg)
      return;
    if (!lio_pose_reset_epoch_seen_)
    {
      lio_pose_reset_epoch_seen_ = true;
      last_lio_pose_reset_epoch_ = msg->data;
      return;
    }
    if (msg->data == last_lio_pose_reset_epoch_)
      return;
    last_lio_pose_reset_epoch_ = msg->data;

    lio_pose_reset_pending_ = true;
    pose_reset_position_samples_.clear();
    std_msgs::msg::Bool cancel;
    cancel.data = true;
    if (cancel_execution_pub_)
      cancel_execution_pub_->publish(cancel);

    if (mission_goal_ && !navigation_goal_id_.empty())
      publishNavigationStatus(
          "plan_failed", "LIO pose reset after loop-closure correction");

    have_target_ = have_new_target_ = trigger_ = false;
    active_waypoints_.clear();
    mission_goal_ = mission_turn_ = false;
    navigation_goal_id_.clear();
    navigation_requested_xy_.setZero();
    replan_fail_count_ = 0;
    recovery_attempts_ = 0;
    resetMissionLoopMonitor();
    changeFSMExecState(WAIT_TARGET, "LIO_POSE_RESET");
    RCLCPP_WARN(
        node_->get_logger(),
        "LIO pose reset epoch %llu received; stopping before clearing the local map",
        static_cast<unsigned long long>(msg->data));
  }

  void SCANReplanFSM::tryCompleteLioPoseReset()
  {
    if (!lio_pose_reset_pending_ || !lio_healthy_ || !have_odom_ ||
        pose_reset_position_samples_.size() < 2)
      return;

    const double now_sec = node_->now().seconds();
    const double settled_for =
        now_sec - pose_reset_position_samples_.front().first;
    const Eigen::Vector3d reference =
        pose_reset_position_samples_.front().second;
    double maximum_offset = 0.0;
    for (const auto & sample : pose_reset_position_samples_)
      maximum_offset = std::max(maximum_offset, (sample.second - reference).norm());

    if (settled_for < 0.4 || maximum_offset > 0.04)
      return;

    planner_manager_->resetAfterPoseReset();
    odom_vel_.setZero();
    pose_reset_position_samples_.clear();
    lio_pose_reset_pending_ = false;
    RCLCPP_INFO(
        node_->get_logger(),
        "Robot settled after LIO pose reset; cleared the local map and released the old goal");
    changeFSMExecState(WAIT_TARGET, "LIO_RESET_READY");
    publishSelfInflationMarker();
  }

  void SCANReplanFSM::go2ExecutionFrozenCallback(std_msgs::msg::Bool::ConstSharedPtr msg)
  {
    go2_execution_frozen_ = msg->data;
  }

  void SCANReplanFSM::recoveryDoneCallback(std_msgs::msg::Bool::ConstSharedPtr msg)
  {
    if (msg && msg->data)
      recovery_done_ = true;
  }

  void SCANReplanFSM::updateLocalTrajTimeFreeze()
  {
    const rclcpp::Time now = node_->now();
    double dt = (now - last_freeze_update_time_).seconds();
    last_freeze_update_time_ = now;

    if (dt <= 0.0 || dt > 0.2)
      return;

    LocalTrajData *info = &planner_manager_->local_data_;
    if (go2_execution_frozen_ && info->start_time_.seconds() > 1e-5)
      info->start_time_ += rclcpp::Duration::from_seconds(dt);
  }

  double SCANReplanFSM::getOdomYaw() const
  {
    Eigen::Vector3d heading = odom_orient_.toRotationMatrix().col(0);
    if (heading.head<2>().squaredNorm() < 1e-8)
      return 0.0;
    return std::atan2(heading(1), heading(0));
  }

  double SCANReplanFSM::estimateYawFromSegment(const Eigen::Vector3d &from, const Eigen::Vector3d &to) const
  {
    Eigen::Vector2d diff(to(0) - from(0), to(1) - from(1));
    if (diff.squaredNorm() < 1e-8)
      return getOdomYaw();
    return std::atan2(diff(1), diff(0));
  }

  void SCANReplanFSM::publishSelfInflationMarker()
  {
    const double radius = std::max(0.0, self_double_cylinder_radius_);
    const double z_up = std::max(0.0, self_inflation_z_up_);
    const double z_down = std::max(0.0, self_inflation_z_down_);
    const double height = std::max(1e-3, z_up + z_down);

    Eigen::Vector3d center = odom_pos_;
    center(2) += 0.5 * (z_up - z_down);

    const double yaw = getOdomYaw();
    const Eigen::Vector3d heading(std::cos(yaw), std::sin(yaw), 0.0);
    center += self_double_cylinder_shift_ * heading;
    Eigen::Vector3d front = center + self_double_cylinder_offset_ * heading;
    Eigen::Vector3d rear = center - self_double_cylinder_offset_ * heading;

    auto &markers = self_inflation_markers_.markers;
    markers.resize(2);
    const rclcpp::Time stamp = node_->now();
    for (int id = 0; id < 2; ++id)
    {
      auto &marker = markers[id];
      const Eigen::Vector3d &position = id == 0 ? front : rear;
      marker.header.frame_id =
          self_inflation_frame_id_.empty() ? "world" : self_inflation_frame_id_;
      marker.header.stamp = stamp;
      marker.ns = "self_inflation";
      marker.id = id;
      marker.type = visualization_msgs::msg::Marker::CYLINDER;
      marker.action = visualization_msgs::msg::Marker::ADD;
      marker.pose.orientation.w = 1.0;
      marker.pose.position.x = position(0);
      marker.pose.position.y = position(1);
      marker.pose.position.z = position(2);
      marker.scale.x = 2.0 * radius;
      marker.scale.y = 2.0 * radius;
      marker.scale.z = height;
      marker.color.r = 0.1;
      marker.color.g = 0.6;
      marker.color.b = 1.0;
      marker.color.a = 0.4;
      marker.lifetime = rclcpp::Duration::from_seconds(0.2);
    }
    self_inflation_pub_->publish(self_inflation_markers_);
  }

  void SCANReplanFSM::changeFSMExecState(FSM_EXEC_STATE new_state, const std::string &pos_call)
  {

    if (new_state == exec_state_)
      continuously_called_times_++;
    else
      continuously_called_times_ = 1;

    int pre_s = int(exec_state_);
    exec_state_ = new_state;
    cout << "[" + pos_call + "]: from " + fsmStateName(pre_s) + " to " +
                fsmStateName(int(new_state))
         << endl;
  }

  void SCANReplanFSM::printFSMExecState()
  {
    cout << "[FSM]: state: " + string(fsmStateName(int(exec_state_))) << endl;
  }

  void SCANReplanFSM::execFSMCallback()
  {
    if (lio_pose_reset_pending_)
    {
      tryCompleteLioPoseReset();
      return;
    }
    if (!lio_healthy_)
      return;

    if (mission_turn_)
    {
      const auto now = node_->now();
      const double error = std::remainder(mission_yaw_ - getOdomYaw(), 2.0 * M_PI);
      const auto blocked = turnBlocked(error);
      if (!blocked.empty() || now >= turn_deadline_)
        finishMissionTurn("plan_failed", blocked.empty() ? "Turn timed out" : blocked);
      else if (std::abs(error) > 0.05)
        turn_aligned_since_ = now;
      else if (now - turn_aligned_since_ >= rclcpp::Duration::from_seconds(0.4))
        finishMissionTurn("goal_reached", "Reached requested heading");
      return;
    }
    updateLocalTrajTimeFreeze();

    static int fsm_num = 0;
    fsm_num++;
    if (fsm_num == 100)
    {
      printFSMExecState();
      if (!have_odom_)
        cout << "no odom." << endl;
      if (!trigger_)
        cout << "wait for goal." << endl;
      fsm_num = 0;
    }

    switch (exec_state_)
    {
    case INIT:
    {
      if (!have_odom_)
      {
        return;
      }
      if (!trigger_)
      {
        return;
      }
      changeFSMExecState(WAIT_TARGET, "FSM");
      break;
    }

    case WAIT_TARGET:
    {
      if (!have_target_)
        return;
      else
      {
        changeFSMExecState(GEN_NEW_TRAJ, "FSM");
      }
      break;
    }

    case GEN_NEW_TRAJ:
    {
      if (node_->now().seconds() < next_replan_attempt_sec_)
        return;
      setStartStateFromOdomOrCurrentTraj();

      const bool flag_random_poly_init = continuously_called_times_ != 1;
      bool success = callReboundReplan(true, flag_random_poly_init);
      if (success)
      {

        replan_fail_count_ = 0;
        recovery_attempts_ = 0;
        next_replan_attempt_sec_ = 0.0;
        changeFSMExecState(EXEC_TRAJ, "FSM");
        flag_escape_emergency_ = true;
      }
      else
      {
        replan_fail_count_++;
        next_replan_attempt_sec_ = node_->now().seconds() + replan_cooldown_sec_;
        changeFSMExecState(GEN_NEW_TRAJ, "FSM");
      }
      break;
    }

    case REPLAN_TRAJ:
    {
      // The trajectory optimizer cannot generate a segment shorter than 0.2 m.
      const bool reached_terminal_goal =
          (end_pt_ - odom_pos_).norm() < 0.2 &&
          (!mission_goal_ ||
           (withinNavigationGoalTolerance() && odom_vel_.norm() < 0.1));
      if (reached_terminal_goal)
      {
        if (mission_goal_)
          finishNavigationGoal();
        else
          have_target_ = false;
        replan_fail_count_ = 0;
        changeFSMExecState(WAIT_TARGET, mission_goal_ ? "MISSION" : "GOAL");
        return;
      }
      if (node_->now().seconds() < next_replan_attempt_sec_)
        return;

      if (planFromCurrentTraj())
      {
        replan_fail_count_ = 0;
        recovery_attempts_ = 0;
        next_replan_attempt_sec_ = 0.0;
        changeFSMExecState(EXEC_TRAJ, "FSM");
      }
      else
      {
        replan_fail_count_++;
        next_replan_attempt_sec_ = node_->now().seconds() + replan_cooldown_sec_;
        changeFSMExecState(REPLAN_TRAJ, "FSM");
      }

      break;
    }

    case EXEC_TRAJ:
    {
      /* determine if need to replan */
      LocalTrajData *info = &planner_manager_->local_data_;
      rclcpp::Time time_now = node_->now();
      double t_cur = (time_now - info->start_time_).seconds();
      t_cur = min(info->duration_, t_cur);

      Eigen::Vector3d pos = info->position_traj_.evaluateDeBoorT(t_cur);

      if (isWaypointSequenceMode() &&
          current_wp_ + 1 < (int)active_waypoints_.size() &&
          (end_pt_ - odom_pos_).norm() < 0.5)
      {
        current_wp_++;
        if (planNextWaypoint())
        {
          changeFSMExecState(GEN_NEW_TRAJ, "FSM");
          return;
        }
        replan_fail_count_++;
        changeFSMExecState(GEN_NEW_TRAJ, "FSM");
        return;
      }

      /* && (end_pt_ - pos).norm() < 0.5 */
      if (t_cur > info->duration_ - 1e-2)
      {
        if (isWaypointSequenceMode() && current_wp_ + 1 < (int)active_waypoints_.size())
        {
          current_wp_++;
          if (planNextWaypoint())
          {
            changeFSMExecState(GEN_NEW_TRAJ, "FSM");
            return;
          }
          replan_fail_count_++;
          changeFSMExecState(GEN_NEW_TRAJ, "FSM");
          return;
        }

        if (isWaypointSequenceMode())
        {
          active_waypoints_.clear();
          current_wp_ = 0;
        }

        if ((end_pt_ - odom_pos_).norm() >= 0.2)
        {
          changeFSMExecState(REPLAN_TRAJ, "FSM");
          return;
        }

        std_msgs::msg::Bool cancel;
        cancel.data = true;
        if (cancel_execution_pub_)
          cancel_execution_pub_->publish(cancel);
        have_target_ = false;
        if (!navigation_goal_id_.empty())
          finishNavigationGoal();

        changeFSMExecState(WAIT_TARGET, "FSM");
        return;
      }
      if ((end_pt_ - pos).norm() < no_replan_thresh_ ||
          (info->start_pos_ - pos).norm() < replan_thresh_)
        return;
      changeFSMExecState(REPLAN_TRAJ, "FSM");
      break;
    }

    case EMERGENCY_STOP:
    {

      if (flag_escape_emergency_) // Avoiding repeated calls
      {
        callEmergencyStop(odom_pos_);
      }
      else
      {
        if (enable_fail_safe_ && !need_hover_stop_ && odom_vel_.norm() < 0.1)
          changeFSMExecState(GEN_NEW_TRAJ, "FSM");
        else if (enable_fail_safe_ && need_hover_stop_ && odom_vel_.norm() < 0.1)
        {
          RCLCPP_INFO(node_->get_logger(),
                      "Exiting EMERGENCY_STOP; switching to WAIT_TARGET for a new target");
          need_hover_stop_ = false;
          have_target_ = false;
          trigger_ = false;
          if (!navigation_goal_id_.empty())
          {
            publishNavigationStatus("plan_failed", "SCAN stopped and released the goal");
            navigation_goal_id_.clear();
            mission_goal_ = false;
            mission_turn_ = false;
            navigation_requested_xy_.setZero();
            resetMissionLoopMonitor();
          }
          changeFSMExecState(WAIT_TARGET, "EMERGENCY_EXIT");
        }
      }

      flag_escape_emergency_ = false;
      break;
    }

    case RECOVERY_BACKUP:
    {
      if (!recovery_done_ && node_->now() < recovery_deadline_)
        break;

      if (!recovery_done_)
      {
        RCLCPP_ERROR(node_->get_logger(), "Recovery backup timed out");
        need_hover_stop_ = true;
        flag_escape_emergency_ = true;
        changeFSMExecState(EMERGENCY_STOP, "RECOVERY");
        break;
      }

      recovery_done_ = false;
      RCLCPP_INFO(node_->get_logger(), "Recovery backup finished; retrying planning");
      if (have_target_)
      {
        trigger_ = true;
        changeFSMExecState(GEN_NEW_TRAJ, "RECOVERY");
      }
      else
      {
        changeFSMExecState(WAIT_TARGET, "RECOVERY");
      }
      break;
    }
    }

    if (mission_goal_ && have_target_)
      updateMissionLoopMonitor();

    finishProcess();

    data_disp_.header.stamp = node_->now();
    data_disp_pub_->publish(data_disp_);
  }

  void SCANReplanFSM::finishProcess()
  {
    if (exec_state_ == RECOVERY_BACKUP)
      return;

    if (!mission_goal_ && recovery_enable_ && replan_fail_count_ > 0 &&
        tryStartRecoveryBackup())
    {
      replan_fail_count_ = 0;
      return;
    }

    if (mission_goal_)
    {
      if (replan_fail_count_ >= max_replan_fail_count_)
      {
        failMissionGoal(
            "Planning failed after reaching the retry limit");
      }
      return;
    }

    if (replan_fail_count_ >= max_replan_fail_count_)
    {
      RCLCPP_WARN(node_->get_logger(),
                  "Replan failed %d times; emergency stop and wait for a new target", replan_fail_count_);
      replan_fail_count_ = 0;
      need_hover_stop_ = true;
      flag_escape_emergency_ = true;
      changeFSMExecState(EMERGENCY_STOP, "finishProcess");
    }
  }

  void SCANReplanFSM::publishNavigationStatus(
    const std::string &event,
    const std::string &detail,
    const std::string &goal_id)
  {
    if (!navigation_status_pub_)
      return;

    const std::string &active_id =
        goal_id.empty() ? navigation_goal_id_ : goal_id;
    std::ostringstream payload;
    payload << "{\"event\":\"" << escapeJson(event)
            << "\",\"detail\":\"" << escapeJson(detail)
            << "\",\"goal_id\":\"" << escapeJson(active_id) << "\"}";
    std_msgs::msg::String message;
    message.data = payload.str();
    navigation_status_pub_->publish(message);
  }

  bool SCANReplanFSM::withinNavigationGoalTolerance() const
  {
    return (navigation_requested_xy_ - odom_pos_.head<2>()).norm() <= 0.45;
  }

  void SCANReplanFSM::finishNavigationGoal()
  {
    if (!mission_goal_)
      return;
    std_msgs::msg::Bool cancel;
    cancel.data = true;
    cancel_execution_pub_->publish(cancel);
    if (withinNavigationGoalTolerance())
      publishNavigationStatus("goal_reached", "Robot reached the requested goal");
    else
      publishNavigationStatus("plan_failed", "Trajectory ended outside the goal tolerance");
    have_target_ = false;
    navigation_goal_id_.clear();
    navigation_requested_xy_.setZero();
    mission_goal_ = false;
    resetMissionLoopMonitor();
  }

  void SCANReplanFSM::finishMissionTurn(const std::string &event, const std::string &detail)
  {
    std_msgs::msg::Bool cancel;
    cancel.data = true;
    cancel_execution_pub_->publish(cancel);
    publishNavigationStatus(event, detail);
    navigation_goal_id_.clear();
    navigation_requested_xy_.setZero();
    mission_turn_ = mission_goal_ = false;
    resetMissionLoopMonitor();
  }

  void SCANReplanFSM::cancelMissionGoal(const std::string &reason)
  {
    if (mission_turn_)
    {
      finishMissionTurn("goal_cancelled", reason);
      return;
    }
    std_msgs::msg::Bool cancel;
    cancel.data = true;
    cancel_execution_pub_->publish(cancel);
    have_target_ = have_new_target_ = trigger_ = false;
    go2_execution_frozen_ = need_hover_stop_ = false;
    replan_fail_count_ = 0;
    changeFSMExecState(WAIT_TARGET, "MISSION");
    publishNavigationStatus("goal_cancelled", reason);
    navigation_goal_id_.clear();
    navigation_requested_xy_.setZero();
    mission_goal_ = false;
    resetMissionLoopMonitor();
  }

  void SCANReplanFSM::failMissionGoal(const std::string &reason)
  {
    if (!mission_goal_)
      return;
    const bool stopping_turn = mission_turn_;
    std_msgs::msg::Bool cancel;
    cancel.data = true;
    if (cancel_execution_pub_)
      cancel_execution_pub_->publish(cancel);
    have_target_ = false;
    have_new_target_ = false;
    trigger_ = false;
    need_hover_stop_ = !stopping_turn;
    flag_escape_emergency_ = !stopping_turn;
    replan_fail_count_ = 0;
    publishNavigationStatus("plan_failed", reason);
    mission_turn_ = false;
    mission_goal_ = false;
    navigation_goal_id_.clear();
    navigation_requested_xy_.setZero();
    resetMissionLoopMonitor();
    changeFSMExecState(
        stopping_turn ? WAIT_TARGET : EMERGENCY_STOP, "MISSION_FAILED");
  }

  void SCANReplanFSM::resetMissionLoopMonitor()
  {
    mission_pose_samples_.clear();
    mission_loop_progress_reference_ = 0.0;
    mission_loop_suspect_since_ = -1.0;
    mission_last_sample_sec_ = 0.0;
    mission_has_sample_ = false;
  }

  void SCANReplanFSM::updateMissionLoopMonitor()
  {
    const double now = node_->now().seconds();
    const Eigen::Vector2d goal = navigation_requested_xy_;
    const Eigen::Vector2d position = odom_pos_.head<2>();
    const double goal_distance = (goal - position).norm();

    if (goal_distance <= kLoopDetectionGoalToleranceM) {
      mission_loop_suspect_since_ = -1.0;
      return;
    }

    if (mission_loop_progress_reference_ - goal_distance >=
        kLoopDetectionProgressResetM) {
      mission_pose_samples_.clear();
      mission_loop_progress_reference_ = goal_distance;
      mission_loop_suspect_since_ = -1.0;
    }

    if (mission_has_sample_ &&
        now - mission_last_sample_sec_ < kLoopDetectionSampleSec)
      return;

    mission_has_sample_ = true;
    mission_last_sample_sec_ = now;
    mission_pose_samples_.push_back({now, position});
    while (!mission_pose_samples_.empty() &&
           now - mission_pose_samples_.front().time_sec >
               kLoopDetectionWindowSec) {
      mission_pose_samples_.pop_front();
    }

    if (mission_pose_samples_.size() < 3) {
      mission_loop_suspect_since_ = -1.0;
      return;
    }

    const auto &first = mission_pose_samples_.front();
    const auto &last = mission_pose_samples_.back();
    const double first_goal_distance = (first.position - goal).norm();
    const double progress = first_goal_distance - goal_distance;
    const double net_displacement = (last.position - first.position).norm();

    double path_length = 0.0;
    double accumulated_turn = 0.0;
    double goal_winding = 0.0;
    int reversals = 0;
    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    Eigen::Vector2d previous_direction = Eigen::Vector2d::Zero();
    bool have_previous_direction = false;
    double previous_bearing =
        std::atan2(first.position.y() - goal.y(),
                   first.position.x() - goal.x());

    for (size_t i = 0; i < mission_pose_samples_.size(); ++i) {
      const auto &sample = mission_pose_samples_[i];
      centroid += sample.position;
      if (i == 0)
        continue;

      const Eigen::Vector2d step =
          sample.position - mission_pose_samples_[i - 1].position;
      const double step_length = step.norm();
      path_length += step_length;

      if (step_length > 1e-3) {
        const Eigen::Vector2d direction = step / step_length;
        if (have_previous_direction) {
          const double dot = std::max(
              -1.0, std::min(1.0, previous_direction.dot(direction)));
          const double cross =
              previous_direction.x() * direction.y() -
              previous_direction.y() * direction.x();
          accumulated_turn += std::abs(std::atan2(cross, dot));
          if (dot < -0.5)
            ++reversals;
        }
        previous_direction = direction;
        have_previous_direction = true;
      }

      const double bearing =
          std::atan2(sample.position.y() - goal.y(),
                     sample.position.x() - goal.x());
      goal_winding += std::remainder(
          bearing - previous_bearing, 2.0 * M_PI);
      previous_bearing = bearing;
    }

    centroid /= static_cast<double>(mission_pose_samples_.size());
    double radius = 0.0;
    for (const auto &sample : mission_pose_samples_)
      radius = std::max(radius, (sample.position - centroid).norm());

    const double path_scale = std::max(path_length, 1e-9);
    const double progress_ratio = progress / path_scale;
    const double displacement_ratio = net_displacement / path_scale;
    const double winding_turns = std::abs(goal_winding) / (2.0 * M_PI);

    const bool has_progress = progress > kLoopDetectionMaxProgressM ||
                              progress_ratio > kLoopDetectionMaxProgressRatio;
    const bool confined_or_loop =
        radius <= kLoopDetectionMaxRadiusM ||
        displacement_ratio <= kLoopDetectionMaxDisplacementRatio;
    const bool turning_or_oscillating =
        accumulated_turn >= kLoopDetectionMinTurnRad ||
        winding_turns >= kLoopDetectionMinWinding ||
        reversals >= kLoopDetectionMinReversals;
    const bool suspicious =
        path_length >= kLoopDetectionMinPathM &&
        !has_progress && confined_or_loop && turning_or_oscillating;

    if (!suspicious) {
      mission_loop_suspect_since_ = -1.0;
      return;
    }
    if (mission_loop_suspect_since_ < 0.0)
      mission_loop_suspect_since_ = now;
    if (now - mission_loop_suspect_since_ >= kLoopDetectionHoldSec)
      failMissionGoal("No progress while moving around goal");
  }

  std::string SCANReplanFSM::turnBlocked(double angle) const
  {
    const auto now = node_->now();
    if (!have_odom_ || (now - last_odom_at_).seconds() > 0.5 ||
        last_cloud_at_.nanoseconds() == 0 || (now - last_cloud_at_).seconds() > 0.5)
      return "SCAN odometry or LiDAR is stale";
    if (!odom_pos_.allFinite() || !odom_vel_.allFinite() ||
        odom_vel_.head<2>().norm() > 0.06 || !std::isfinite(getOdomYaw()))
      return "Robot pose is invalid or the robot is moving";
    const int samples = std::max(1, static_cast<int>(std::ceil(std::abs(angle) / (M_PI / 36.0))));
    const double yaw = getOdomYaw();
    for (int i = 0; i <= samples; ++i)
      if (planner_manager_->grid_map_->getRawFootprintOccupancy(
              odom_pos_, yaw + angle * i / samples) != 0)
        return "SCAN footprint intersects raw occupied voxels during turn";
    return {};
  }

  void SCANReplanFSM::setCautiousMode(bool enabled)
  {
    cautious_mode_ = enabled;
    planner_manager_->setCautiousMode(enabled);
    node_->set_parameter(rclcpp::Parameter("fsm.cautious_mode", enabled));
    std_msgs::msg::Bool state;
    state.data = enabled;
    cautious_mode_pub_->publish(state);
    RCLCPP_INFO(node_->get_logger(), "Cautious mode %s: speed %.2f m/s, acceleration %.2f m/s^2",
                enabled ? "on" : "off", planner_manager_->pp_.max_vel_, planner_manager_->pp_.max_acc_);
  }

  void SCANReplanFSM::navigationCommandCallback(
    const std_msgs::msg::String::ConstSharedPtr &msg)
  {
    std::istringstream input(msg->data);
    std::string command;
    input >> command;
    if (command == "cautious")
    {
      std::string mode;
      input >> mode;
      if (mode != "on" && mode != "off")
        return;
      setCautiousMode(mode == "on");
      next_replan_attempt_sec_ = 0.0;
      if (have_target_ && exec_state_ == EXEC_TRAJ)
        changeFSMExecState(REPLAN_TRAJ, "CAUTIOUS_MODE");
    }
    else if (command == "cancel")
    {
      std::string goal_id;
      input >> goal_id;
      if (!mission_goal_ || goal_id != navigation_goal_id_)
        return;
      cancelMissionGoal("Mission requested a stop");
    }
    else if (command == "turn")
    {
      std::string goal_id;
      double yaw;
      if (!(input >> goal_id >> yaw) || !std::isfinite(yaw))
        return;
      const auto previous_id = navigation_goal_id_;
      navigation_goal_id_ = goal_id;
      const auto blocked = mission_goal_ || have_target_ || (exec_state_ != INIT && exec_state_ != WAIT_TARGET)
          ? "SCAN is already executing a goal" : turnBlocked(std::remainder(yaw - getOdomYaw(), 2.0 * M_PI));
      if (!blocked.empty())
      {
        publishNavigationStatus("plan_rejected", blocked);
        navigation_goal_id_ = previous_id;
        return;
      }
      const auto now = node_->now();
      mission_yaw_ = std::remainder(yaw, 2.0 * M_PI);
      mission_turn_ = mission_goal_ = true;
      turn_deadline_ = now + rclcpp::Duration::from_seconds(20.0);
      turn_aligned_since_ = now;
      std_msgs::msg::Float64 target;
      target.data = mission_yaw_;
      execute_turn_pub_->publish(target);
      publishNavigationStatus("goal_accepted", "Executing requested heading");
    }
  }

  bool SCANReplanFSM::tryStartRecoveryBackup()
  {
    if (!have_odom_ || !planner_manager_ || !planner_manager_->grid_map_)
      return false;

    const double yaw = getOdomYaw();
    const Eigen::Vector3d backward(-std::cos(yaw), -std::sin(yaw), 0.0);
    constexpr double sample_step = 0.05;
    double chosen_distance = 0.0;

    for (double distance = recovery_backup_distance_;
         distance + 1e-9 >= recovery_min_distance_; distance -= sample_step)
    {
      bool clear = true;
      const int samples = std::max(1, static_cast<int>(std::ceil(distance / sample_step)));
      for (int i = 1; i <= samples; ++i)
      {
        const Eigen::Vector3d point =
            odom_pos_ + backward * (distance * static_cast<double>(i) / samples);
        if (planner_manager_->grid_map_->getInflateOccupancy(point, yaw) != 0)
        {
          clear = false;
          break;
        }
      }
      if (clear)
      {
        chosen_distance = distance;
        break;
      }
    }

    if (chosen_distance < recovery_min_distance_)
    {
      RCLCPP_WARN(node_->get_logger(),
                  "No safe space behind for recovery backup; retrying planning");
      return false;
    }

    recovery_attempts_++;
    recovery_done_ = false;
    recovery_deadline_ =
        node_->now() +
        rclcpp::Duration::from_seconds(chosen_distance / recovery_speed_ + recovery_timeout_sec_);

    std_msgs::msg::Float32 command;
    command.data = static_cast<float>(chosen_distance);
    recovery_backup_pub_->publish(command);
    publishNavigationStatus(
        "recovery_backup",
        "SCAN is backing up after repeated planning failures");
    RCLCPP_WARN(node_->get_logger(),
                "Planning stuck; backing up %.2f m at %.2f m/s (attempt %d)",
                chosen_distance, recovery_speed_, recovery_attempts_);
    changeFSMExecState(RECOVERY_BACKUP, "RECOVERY");
    return true;
  }

  bool SCANReplanFSM::planFromCurrentTraj()
  {
    LocalTrajData *info = &planner_manager_->local_data_;
    rclcpp::Time time_now = node_->now();
    double t_cur = (time_now - info->start_time_).seconds();
    t_cur = std::min(std::max(t_cur, 0.0), info->duration_);



    start_pt_ = odom_pos_;
    start_vel_ = info->velocity_traj_.evaluateDeBoorT(t_cur);
    start_acc_ = info->acceleration_traj_.evaluateDeBoorT(t_cur);

    const Eigen::Vector2d to_goal = end_pt_.head<2>() - odom_pos_.head<2>();
    if (to_goal.norm() > 1e-3 && start_vel_.head<2>().dot(to_goal) < 0.0)
    {
      start_vel_.setZero();
      start_acc_.setZero();
    }

    if (!planner_manager_->planGlobalTraj(
            start_pt_,
            start_vel_,
            start_acc_,
            end_pt_,
            Eigen::Vector3d::Zero(),
            Eigen::Vector3d::Zero()))
    {
      RCLCPP_ERROR(node_->get_logger(),
                   "[navi_mode=%d] Unable to refresh global trajectory from odom to current target", navi_mode_);
      return false;
    }

    if (!adjustGlobalTargetIfOccupied())
      return false;

    bool success = callReboundReplan(true, false);
    if (!success)
    {
      success = callReboundReplan(true, true);
      if (!success)
        return false;
    }

    return true;
  }

  void SCANReplanFSM::setStartStateFromOdomOrCurrentTraj()
  {
    start_pt_ = odom_pos_;
    start_vel_ = odom_vel_;
    start_acc_.setZero();

    LocalTrajData *info = &planner_manager_->local_data_;
    if (info->start_time_.seconds() < 1e-5 || info->duration_ <= 1e-5)
      return;

    const double raw_t_cur = (node_->now() - info->start_time_).seconds();
    if (raw_t_cur < -1e-3 || raw_t_cur > info->duration_ + 0.2)
      return;

    const double t_cur = std::min(std::max(raw_t_cur, 0.0), info->duration_);
    start_vel_ = info->velocity_traj_.evaluateDeBoorT(t_cur);
    start_acc_ = info->acceleration_traj_.evaluateDeBoorT(t_cur);

    const Eigen::Vector2d to_goal = end_pt_.head<2>() - odom_pos_.head<2>();
    if (to_goal.norm() > 1e-3 && start_vel_.head<2>().dot(to_goal) < 0.0)
    {
      start_vel_.setZero();
      start_acc_.setZero();
    }
  }

  void SCANReplanFSM::checkCollisionCallback()
  {
    if (!lio_healthy_ || lio_pose_reset_pending_)
      return;
    updateLocalTrajTimeFreeze();

    LocalTrajData *info = &planner_manager_->local_data_;
    auto map = planner_manager_->grid_map_;

    if (exec_state_ == WAIT_TARGET || exec_state_ == RECOVERY_BACKUP ||
        info->start_time_.seconds() < 1e-5)
      return;

    /* ---------- check trajectory ---------- */
    constexpr double time_step = 0.01;
    double t_cur = (node_->now() - info->start_time_).seconds();
    double t_2_3 = info->duration_ * 2 / 3;
    for (double t = t_cur; t < info->duration_; t += time_step)
    {
      if (t_cur < t_2_3 && t >= t_2_3) // If t_cur < t_2_3, only the first 2/3 partition of the trajectory is considered valid and will get checked.
        break;

      Eigen::Vector3d pos = info->position_traj_.evaluateDeBoorT(t);
      Eigen::Vector3d pos_next = info->position_traj_.evaluateDeBoorT(std::min(t + time_step, info->duration_));
      if (map->getInflateOccupancy(pos, estimateYawFromSegment(pos, pos_next)))
      {
        if (planFromCurrentTraj())
          changeFSMExecState(EXEC_TRAJ, "SAFETY");
        else if (t - t_cur < emergency_time_)
        {
          RCLCPP_WARN(node_->get_logger(), "Obstacle discovered; emergency stop in %.3fs", t - t_cur);
          changeFSMExecState(EMERGENCY_STOP, "SAFETY");
        }
        else
          changeFSMExecState(REPLAN_TRAJ, "SAFETY");
        return;
      }
    }
  }

  bool SCANReplanFSM::callReboundReplan(bool flag_use_poly_init, bool flag_randomPolyTraj)
  {

    getLocalTarget();

    bool plan_success =
        planner_manager_->reboundReplan(start_pt_, start_vel_, start_acc_, local_target_pt_, local_target_vel_, (have_new_target_ || flag_use_poly_init), flag_randomPolyTraj);
    have_new_target_ = false;

    cout << "final_plan_success=" << plan_success << endl;

    if (plan_success)
    {

      auto info = &planner_manager_->local_data_;

      /* publish traj */
      scan_planner_msgs::msg::Bspline bspline;
      bspline.order = 3;
      bspline.start_time = info->start_time_;
      bspline.traj_id = info->traj_id_;

      Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
      bspline.pos_pts.reserve(pos_pts.cols());
      for (int i = 0; i < pos_pts.cols(); ++i)
      {
        geometry_msgs::msg::Point pt;
        pt.x = pos_pts(0, i);
        pt.y = pos_pts(1, i);
        pt.z = pos_pts(2, i);
        bspline.pos_pts.push_back(pt);
      }

      Eigen::VectorXd knots = info->position_traj_.getKnot();
      bspline.knots.reserve(knots.rows());
      for (int i = 0; i < knots.rows(); ++i)
      {
        bspline.knots.push_back(knots(i));
      }

      bspline_pub_->publish(bspline);

      visualization_->displayOptimalTraj(info->position_traj_, 0);
    }

    return plan_success;
  }

  bool SCANReplanFSM::callEmergencyStop(Eigen::Vector3d stop_pos)
  {

    planner_manager_->EmergencyStop(stop_pos);

    auto info = &planner_manager_->local_data_;

    /* publish traj */
    scan_planner_msgs::msg::Bspline bspline;
    bspline.order = 3;
    bspline.start_time = info->start_time_;
    bspline.traj_id = info->traj_id_;

    Eigen::MatrixXd pos_pts = info->position_traj_.getControlPoint();
    bspline.pos_pts.reserve(pos_pts.cols());
    for (int i = 0; i < pos_pts.cols(); ++i)
    {
      geometry_msgs::msg::Point pt;
      pt.x = pos_pts(0, i);
      pt.y = pos_pts(1, i);
      pt.z = pos_pts(2, i);
      bspline.pos_pts.push_back(pt);
    }

    Eigen::VectorXd knots = info->position_traj_.getKnot();
    bspline.knots.reserve(knots.rows());
    for (int i = 0; i < knots.rows(); ++i)
    {
      bspline.knots.push_back(knots(i));
    }

    bspline_pub_->publish(bspline);

    return true;
  }

  void SCANReplanFSM::getLocalTarget()
  {
    double t;

    double t_step = planning_horizon_ / 20 / planner_manager_->pp_.max_vel_;
    double dist_min = 9999, dist_min_t = 0.0;
    double target_t = planner_manager_->global_data_.global_duration_;
    for (t = planner_manager_->global_data_.last_progress_time_; t < planner_manager_->global_data_.global_duration_; t += t_step)
    {
      Eigen::Vector3d pos_t = planner_manager_->global_data_.getPosition(t);
      double dist = (pos_t - start_pt_).norm();

      if (t < planner_manager_->global_data_.last_progress_time_ + 1e-5 && dist > planning_horizon_)
      {
        RCLCPP_ERROR(node_->get_logger(),
                     "Local target progress mismatch: distance=%.3f horizon=%.3f progress_time=%.3f",
                     dist, planning_horizon_, planner_manager_->global_data_.last_progress_time_);
        local_target_pt_ = pos_t;
        target_t = t;
        planner_manager_->global_data_.last_progress_time_ = t;
        break;
      }
      if (dist < dist_min)
      {
        dist_min = dist;
        dist_min_t = t;
      }
      if (dist >= planning_horizon_)
      {
        local_target_pt_ = pos_t;
        target_t = t;
        planner_manager_->global_data_.last_progress_time_ = dist_min_t;
        break;
      }
    }
    if (t > planner_manager_->global_data_.global_duration_) // Last global point
    {
      local_target_pt_ = end_pt_;
      target_t = planner_manager_->global_data_.global_duration_;
    }

    auto targetOccupancy = [&](const Eigen::Vector3d &pt) {
      return planner_manager_->grid_map_->getInflateOccupancy(pt, estimateYawFromSegment(odom_pos_, pt));
    };

    if (targetOccupancy(local_target_pt_) != 0)
    {
      bool found_free_target = false;
      double adjusted_t = target_t;

      for (double dt = 0.0; dt <= planner_manager_->global_data_.global_duration_; dt += t_step)
      {
        double t_forward = target_t + dt;
        if (t_forward <= planner_manager_->global_data_.global_duration_)
        {
          Eigen::Vector3d pt = planner_manager_->global_data_.getPosition(t_forward);
          if (targetOccupancy(pt) == 0)
          {
            local_target_pt_ = pt;
            adjusted_t = t_forward;
            found_free_target = true;
            break;
          }
        }

        double t_backward = target_t - dt;
        if (t_backward >= std::max(0.0, dist_min_t))
        {
          Eigen::Vector3d pt = planner_manager_->global_data_.getPosition(t_backward);
          if (targetOccupancy(pt) == 0)
          {
            local_target_pt_ = pt;
            adjusted_t = t_backward;
            found_free_target = true;
            break;
          }
        }
      }

      if (found_free_target)
      {
        RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
                             "Local target was adjusted to a nearby collision-free point");
        target_t = adjusted_t;
      }
      else
      {
        RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
                             "Local target is in collision and no nearby free target was found");
      }
    }

    if ((end_pt_ - local_target_pt_).norm() < (planner_manager_->pp_.max_vel_ * planner_manager_->pp_.max_vel_) / (2 * planner_manager_->pp_.max_acc_))
    {
      local_target_vel_ = Eigen::Vector3d::Zero();
    }
    else
    {
      local_target_vel_ = planner_manager_->global_data_.getVelocity(target_t);
    }
  }

} // namespace scan_planner
