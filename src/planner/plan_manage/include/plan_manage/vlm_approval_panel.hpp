#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>

#include <QByteArray>
#include <QCheckBox>
#include <QLabel>
#include <QLineEdit>
#include <QNetworkAccessManager>
#include <QPushButton>
#include <QString>
#include <QTextEdit>
#include <QTimer>
#include <QUrl>

#include <json/json.h>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/panel.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/bool.hpp>

namespace scan_planner
{

class VlmApprovalPanel : public rviz_common::Panel
{
  Q_OBJECT

public:
  explicit VlmApprovalPanel(QWidget * parent = nullptr);
  void onInitialize() override;

private Q_SLOTS:
  void approveGoal();
  void requestReselect();
  void clearMemory();
  void startMission();
  void stopMission();
  void restartMission();
  void refreshStatus();
  void streamCallback(
    const std_msgs::msg::String::ConstSharedPtr msg);
  void requestVisualJev();
  void executeVisualJevAction();
  void refreshVisualJevHealth();

private:
  void publishCommand(const std::string & command);
  void publishMissionCommand(const Json::Value & command);
  void refreshMedia();
  void refreshProFocus(const Json::Value & status);
  void refreshJevStatus(const Json::Value & status);
  void setVisualJevStatus(const QString & text, bool ready = false);
  void submitVisualJev(const QByteArray & image_jpeg, const Json::Value & snapshot);
  void overlayCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg);
  void visibleCandidatesCallback(
    const std_msgs::msg::String::ConstSharedPtr msg);
  void refreshVisibleCandidateOptions();
  void updateVisualJevAvailability();
  const QUrl visual_jev_decide_url_;
  QNetworkAccessManager * visual_jev_network_{nullptr};
  const bool profocus_;

  QLabel * status_label_{nullptr};
  QCheckBox * cautious_mode_checkbox_{nullptr};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr navigation_command_pub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr cautious_mode_sub_;
  bool cautious_mode_known_{false};
  bool cautious_mode_{true};
  QLabel * mission_label_{nullptr};
  QLabel * subtask_label_{nullptr};
  QLabel * completion_label_{nullptr};
  QLabel * decision_label_{nullptr};
  QLabel * slow_plan_label_{nullptr};
  QLabel * execution_label_{nullptr};
  QLabel * macro_label_{nullptr};
  QLabel * jev_local_recent_label_{nullptr};
  QTextEdit * jev_short_memory_edit_{nullptr};
  QPushButton * jev_clear_local_button_{nullptr};
  QTimer * jev_short_memory_timer_{nullptr};
  QString jev_applied_short_memory_;
  QString jev_local_recent_text_;
  QLabel * vlm_images_label_{nullptr};
  QTextEdit * vlm_context_view_{nullptr};
  QLineEdit * instruction_edit_{nullptr};
  QLabel * visual_jev_title_{nullptr};
  QLineEdit * visual_jev_question_edit_{nullptr};
  QTextEdit * visual_jev_options_edit_{nullptr};
  QString visual_jev_generated_options_;
  QString visual_jev_default_instruction_;
  QLabel * visual_jev_status_label_{nullptr};
  QTextEdit * visual_jev_result_view_{nullptr};
  QPushButton * visual_jev_request_button_{nullptr};
  QPushButton * visual_jev_execute_button_{nullptr};
  QString visual_jev_selected_action_;
  QTimer * visual_jev_health_timer_{nullptr};
  QString manual_action_pending_id_;
  int64_t visual_jev_decision_stamp_ns_{0};
  int visual_jev_revision_{0};
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr overlay_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr
    visible_candidates_sub_;
  std::mutex overlay_mutex_;
  QByteArray latest_overlay_jpeg_;
  int64_t latest_overlay_stamp_ns_{0};
  int64_t visible_candidates_stamp_ns_{0};
  std::string latest_visible_candidates_json_;
  std::string applied_visible_candidates_json_;
  int visible_candidate_count_{0};
  bool visible_candidates_match_overlay_{false};
  bool visual_jev_backend_ready_{false};
  bool visual_jev_motion_active_{false};
  bool visual_jev_request_active_{false};
  bool visual_jev_health_active_{false};
  QTextEdit * stream_view_{nullptr};
  QPushButton * approve_button_{nullptr};
  QPushButton * reselect_button_{nullptr};
  QPushButton * clear_memory_button_{nullptr};
  QPushButton * clear_log_button_{nullptr};
  QPushButton * start_mission_button_{nullptr};
  QPushButton * stop_mission_button_{nullptr};
  QPushButton * restart_mission_button_{nullptr};
  QTimer * status_timer_{nullptr};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr command_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr mission_command_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr mission_approval_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr mission_status_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr stream_sub_;
  std::mutex status_mutex_;
  std::string latest_status_;
  std::string latest_mission_status_;
  std::string applied_mission_status_;
  bool approve_mission_backtrack_{false};
  bool jev_pipeline_{false};
  int jev_task_epoch_{-1};
  int jev_stream_epoch_{-1};
  QString mission_instruction_;
  std::string mission_candidate_id_;
  std::mutex media_mutex_;
  bool clear_stream_{false};
  std::deque<QString> stream_chunks_;
};

}  // namespace scan_planner
