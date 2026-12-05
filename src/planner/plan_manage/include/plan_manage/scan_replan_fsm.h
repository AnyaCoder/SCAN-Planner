#ifndef _SCAN_REPLAN_FSM_H_
#define _SCAN_REPLAN_FSM_H_

#include <Eigen/Eigen>
#include <algorithm>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <iostream>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/string.hpp>
#include <vector>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <plan_env/local_centerline.h>

#include <bspline_opt/bspline_optimizer.h>
#include <istream>
#include <plan_env/grid_map.h>
#include <scan_planner_msgs/msg/bspline.hpp>
#include <scan_planner_msgs/msg/data_disp.hpp>
#include <plan_manage/planner_manager.h>
#include <traj_utils/planning_visualization.h>

using std::vector;

namespace scan_planner
{

  class SCANReplanFSM
  {

  private:
    /* ---------- flag ---------- */
    enum FSM_EXEC_STATE
    {
      INIT,
      WAIT_TARGET,
      GEN_NEW_TRAJ,
      REPLAN_TRAJ,
      EXEC_TRAJ,
      EMERGENCY_STOP,
      RECOVERY_BACKUP
    };
    enum NAVI_MODE
    {
      MANUAL_TARGET = 1,
      PRESET_TARGET = 2,
      REFERENCE_PATH = 3,
    };

    /* planning utils */
    SCANPlannerManager::Ptr planner_manager_;
    PlanningVisualization::Ptr visualization_;
    scan_planner_msgs::msg::DataDisp data_disp_;

    /* parameters */
    int navi_mode_; // 1 manual select, 2 hard code
    double no_replan_thresh_, replan_thresh_;
    std::vector<Eigen::Vector3d> preset_waypoints_;
    int waypoint_num_;
    double planning_horizon_;
    double emergency_time_;
    double self_inflation_z_up_, self_inflation_z_down_;
    double self_double_cylinder_radius_, self_double_cylinder_offset_;
    double body_height_;
    std::string self_inflation_frame_id_;

    /* planning data */
    bool trigger_, have_target_, have_odom_, have_new_target_;
    bool preset_started_{false};
    bool cautious_mode_{true};
    void setCautiousMode(bool enabled);
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr cautious_mode_pub_;
    bool go2_execution_frozen_;
    bool enable_fail_safe_, need_hover_stop_;
    FSM_EXEC_STATE exec_state_;
    int continuously_called_times_{0};
    int replan_fail_count_{0};
    int max_replan_fail_count_{5};
    double replan_cooldown_sec_{0.2};
    double next_replan_attempt_sec_{0.0};
    bool recovery_enable_{true};
    int recovery_attempts_{0};
    double recovery_backup_distance_{0.35};
    double recovery_min_distance_{0.12};
    double recovery_speed_{0.15};
    double recovery_timeout_sec_{5.0};
    bool recovery_done_{false};
    rclcpp::Time recovery_deadline_;
    rclcpp::Time last_freeze_update_time_;

    Eigen::Vector3d odom_pos_, odom_vel_, odom_acc_; // odometry state
    Eigen::Quaterniond odom_orient_;

    Eigen::Vector3d init_pt_, start_pt_, start_vel_, start_acc_, start_yaw_; // start state
    Eigen::Vector3d end_pt_, end_vel_;                                       // goal state
    Eigen::Vector3d local_target_pt_, local_target_vel_;                     // local target state
    std::vector<Eigen::Vector3d> active_waypoints_;
    int current_wp_;

    bool flag_escape_emergency_;

    /* ROS utils */
    rclcpp::Node *node_{nullptr};
    rclcpp::TimerBase::SharedPtr exec_timer_, safety_timer_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr go2_execution_frozen_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr recovery_done_sub_;
    rclcpp::Publisher<scan_planner_msgs::msg::Bspline>::SharedPtr bspline_pub_;
    rclcpp::Publisher<scan_planner_msgs::msg::DataDisp>::SharedPtr data_disp_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr recovery_backup_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr navigation_status_pub_;
    std::string navigation_goal_id_;
    Eigen::Vector2d navigation_requested_xy_{Eigen::Vector2d::Zero()};
    bool mission_goal_{false};
    rclcpp::Time mission_lease_until_;
    rclcpp::Time last_odom_at_, last_cloud_at_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr mission_goal_sub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr navigation_command_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr turn_cloud_sub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr cancel_execution_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr turn_check_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr candidates_pub_;
    void initLocalCenterline();
    void updateLocalCenterline();
    CenterlineOptions centerline_options_;
    double centerline_stale_timeout_{0.5};
    std::vector<Eigen::Vector2d> previous_centerline_;
    rclcpp::TimerBase::SharedPtr centerline_timer_;
    rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr local_free_space_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr centerline_path_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr centerline_branches_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr centerline_status_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr execute_turn_pub_;
    bool mission_turn_{false};
    double mission_yaw_{0.0};
    rclcpp::Time turn_deadline_;
    rclcpp::Time turn_aligned_since_;
    std::string turnBlocked(double angle) const;
    void publishReachableNeighbors(uint64_t request_id, std::istream &input);
    void finishMissionTurn(const std::string &event, const std::string &detail);
    void acceptNavigationGoal(const geometry_msgs::msg::PoseStamped::ConstSharedPtr &msg, bool mission);
    void navigationCommandCallback(const std_msgs::msg::String::ConstSharedPtr &msg);
    void cancelMissionGoal(const std::string &reason);
    bool withinNavigationGoalTolerance() const;
    void finishNavigationGoal();
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr self_inflation_pub_;

    /* helper functions */
    bool callReboundReplan(bool flag_use_poly_init, bool flag_randomPolyTraj); // front-end and back-end method
    bool callEmergencyStop(Eigen::Vector3d stop_pos);                          // front-end and back-end method
    bool planFromCurrentTraj();
    void setStartStateFromOdomOrCurrentTraj();

    /* return value: std::pair< Times of the same state be continuously called, current continuously called state > */
    void changeFSMExecState(FSM_EXEC_STATE new_state, string pos_call);
    std::pair<int, SCANReplanFSM::FSM_EXEC_STATE> timesOfConsecutiveStateCalls();
    void printFSMExecState();

    void planGlobalTrajbyGivenWps();
    bool planGlobalTrajByWaypoints(const std::vector<Eigen::Vector3d> &waypoints);
    bool planNextWaypoint();
    bool isWaypointSequenceMode() const;
    bool adjustGlobalTargetIfOccupied();
    void getLocalTarget();
    void finishProcess();
    bool tryStartRecoveryBackup();
    void publishNavigationStatus(
      const std::string & event,
      const std::string & detail = "");
    void publishSelfInflationMarker();
    double getOdomYaw() const;
    double estimateYawFromSegment(const Eigen::Vector3d &from, const Eigen::Vector3d &to) const;
    void updateLocalTrajTimeFreeze();

    /* ROS functions */
    void execFSMCallback();
    void checkCollisionCallback();
    void rvizGoalCallback(geometry_msgs::msg::PoseStamped::ConstSharedPtr msg);
    void waypointCallback(nav_msgs::msg::Path::ConstSharedPtr msg);
    void pathCallback(nav_msgs::msg::Path::ConstSharedPtr msg);
    void odometryCallback(nav_msgs::msg::Odometry::ConstSharedPtr msg);
    void go2ExecutionFrozenCallback(std_msgs::msg::Bool::ConstSharedPtr msg);
    void recoveryDoneCallback(std_msgs::msg::Bool::ConstSharedPtr msg);

    bool checkCollision();

  public:
    SCANReplanFSM(/* args */)
    {
    }
    ~SCANReplanFSM()
    {
    }

    void init(rclcpp::Node *node);

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

} // namespace scan_planner

#endif
