#include "plan_manage/vlm_approval_panel.hpp"

#include <sstream>

#include <QNetworkReply>
#include <QNetworkRequest>
#include <QDockWidget>
#include <QHBoxLayout>
#include <QLineEdit>
#include <QMainWindow>
#include <QSignalBlocker>
#include <QStringList>
#include <QTabWidget>
#include <QTextCursor>
#include <QTextDocument>
#include <QVBoxLayout>
#include <json/json.h>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>

namespace scan_planner
{

VlmApprovalPanel::VlmApprovalPanel(QWidget * parent)
: rviz_common::Panel(parent),
  visual_jev_decide_url_(qEnvironmentVariable(
      "VISUAL_JEV_URL",
      QString("http://%1:%2/decide")
        .arg(qEnvironmentVariable("VISUAL_JEV_HOST", "10.126.56.7"),
          qEnvironmentVariable("VISUAL_JEV_PORT", "8771")))),
  front_camera_url_(qEnvironmentVariable(
      "SCAN_CAMERA_URL",
      QString("http://%1:8765/frame.jpg")
        .arg(qEnvironmentVariable("GO2_WIFI_HOST", "192.168.76.1")))),
  profocus_(qEnvironmentVariableIntValue("SCAN_PROFOCUS") == 1)
{
  auto * layout = new QVBoxLayout(this);
  visual_jev_network_ = new QNetworkAccessManager(this);

  // Candidate details are shown once in the streaming view. Keep the status
  // widget for internal command feedback, but do not duplicate it in the UI.
  status_label_ = new QLabel(this);
  status_label_->hide();

  auto * mission_title = new QLabel(profocus_ ? "ProFocus" : "长程任务导航", this);
  QFont mission_title_font = mission_title->font();
  mission_title_font.setBold(true);
  mission_title->setFont(mission_title_font);
  layout->addWidget(mission_title);

  cautious_mode_checkbox_ = new QCheckBox("谨慎模式 · 0.4 m/s · 0.3 m/s²", this);
  cautious_mode_checkbox_->setChecked(true);
  cautious_mode_checkbox_->setEnabled(false);
  cautious_mode_checkbox_->setToolTip("关闭后恢复 0.75 m/s、0.5 m/s²；切换后自动重规划。");
  layout->addWidget(cautious_mode_checkbox_);
  connect(cautious_mode_checkbox_, &QCheckBox::clicked, this, [this](bool enabled) {
    if (navigation_command_pub_) {
      std_msgs::msg::String command;
      command.data = enabled ? "cautious on" : "cautious off";
      navigation_command_pub_->publish(command);
    }
  });

  instruction_edit_ = new QLineEdit(this);
  instruction_edit_->setPlaceholderText(
    "例如：找到办公室大门并出去");
  layout->addWidget(instruction_edit_);

  auto * mission_buttons = new QHBoxLayout();
  start_mission_button_ = new QPushButton("启动任务", this);
  stop_mission_button_ = new QPushButton("停止", this);
  restart_mission_button_ = new QPushButton("重新开始", this);
  mission_buttons->addWidget(start_mission_button_);
  mission_buttons->addWidget(stop_mission_button_);
  mission_buttons->addWidget(restart_mission_button_);
  layout->addLayout(mission_buttons);

  mission_label_ = new QLabel("任务空闲", this);
  mission_label_->setWordWrap(true);
  mission_label_->setStyleSheet(
    "QLabel { color: #d8e2d5; background-color: #182019; "
    "border: 1px solid #334433; padding: 5px; }");
  layout->addWidget(mission_label_);

  auto * operation_tabs = new QTabWidget(this);
  auto * auto_tab = new QWidget(operation_tabs);
  auto * auto_layout = new QVBoxLayout(auto_tab);
  auto_layout->setContentsMargins(0, 4, 0, 0);
  auto * manual_tab = new QWidget(operation_tabs);
  auto * manual_layout = new QVBoxLayout(manual_tab);
  manual_layout->setContentsMargins(0, 4, 0, 0);
  operation_tabs->addTab(auto_tab, "自动导航");
  operation_tabs->addTab(manual_tab, "手动 Jev");
  layout->addWidget(operation_tabs, 1);

  QFont section_font = font();
  section_font.setBold(true);
  auto * flow_title = new QLabel("当前导航流程", this);
  flow_title->setFont(section_font);
  auto_layout->addWidget(flow_title);

  const QString flow_style =
    "QLabel { color: #d8e2d5; background-color: #182019; "
    "border: 1px solid #334433; padding: 4px; }";
  subtask_label_ = new QLabel("当前子任务：等待任务", this);
  subtask_label_->setWordWrap(true);
  subtask_label_->setStyleSheet(flow_style);
  auto_layout->addWidget(subtask_label_);

  completion_label_ = new QLabel("完成条件：等待 VLM 更新", this);
  completion_label_->setWordWrap(true);
  completion_label_->setStyleSheet(flow_style);
  auto_layout->addWidget(completion_label_);

  decision_label_ = new QLabel("Jev 快决策：等待相机、定位和障碍点云", this);
  decision_label_->setWordWrap(true);
  decision_label_->setStyleSheet(flow_style);
  auto_layout->addWidget(decision_label_);

  slow_plan_label_ = new QLabel("VLM 慢思考：等待 Jev 请求", this);
  slow_plan_label_->setWordWrap(true);
  slow_plan_label_->setStyleSheet(flow_style);
  auto_layout->addWidget(slow_plan_label_);

  execution_label_ = new QLabel("SCAN 执行：无目标", this);
  execution_label_->setWordWrap(true);
  execution_label_->setStyleSheet(flow_style);
  auto_layout->addWidget(execution_label_);

  macro_label_ = new QLabel("任务候选：等待实时俯视图", this);
  macro_label_->setWordWrap(true);
  macro_label_->setStyleSheet(flow_style);
  auto_layout->addWidget(macro_label_);

  auto * vlm_context_title = new QLabel("本次 VLM 上下文", this);
  vlm_context_title->setFont(section_font);
  auto_layout->addWidget(vlm_context_title);

  vlm_images_label_ = new QLabel("图片：等待慢思考请求", this);
  vlm_images_label_->setWordWrap(true);
  vlm_images_label_->setStyleSheet(flow_style);
  auto_layout->addWidget(vlm_images_label_);

  vlm_context_view_ = new QTextEdit(this);
  vlm_context_view_->setReadOnly(true);
  vlm_context_view_->setMinimumHeight(150);
  vlm_context_view_->setMaximumHeight(260);
  vlm_context_view_->setPlaceholderText(
    "VLM 请求发出时，这里固定显示系统提示、完整用户上下文和图片编号。");
  auto_layout->addWidget(vlm_context_view_);

  visual_jev_title_ = new QLabel("Visual Jev 场景判断", this);
  visual_jev_title_->setFont(section_font);
  manual_layout->addWidget(visual_jev_title_);

  visual_jev_status_label_ = new QLabel("正在连接 A4000 上的 Visual Jev…", this);
  visual_jev_status_label_->setWordWrap(true);
  visual_jev_status_label_->setStyleSheet(
    "QLabel { color: #d8e2d5; background-color: #182019; "
    "border: 1px solid #334433; }");
  manual_layout->addWidget(visual_jev_status_label_);

  visual_jev_question_edit_ = new QLineEdit(this);
  visual_jev_question_edit_->setText("Which description best matches the scene ahead?");
  visual_jev_question_edit_->setPlaceholderText("输入要判断的问题");
  visual_jev_question_edit_->setToolTip(
    "点击判断时，从 Go2 前置相机抓取最新画面并提交给 A4000 上的 Visual Jev。");
  manual_layout->addWidget(visual_jev_question_edit_);

  visual_jev_options_edit_ = new QLineEdit(this);
  visual_jev_options_edit_->setText(
    "an office or workspace, a hallway or corridor, an outdoor area, another scene");
  visual_jev_options_edit_->setPlaceholderText("候选答案用英文逗号分隔（2–16 项）");
  manual_layout->addWidget(visual_jev_options_edit_);

  visual_jev_request_button_ = new QPushButton("判断当前前置相机画面", this);
  visual_jev_request_button_->setEnabled(false);
  visual_jev_request_button_->setStyleSheet(
    "QPushButton { background-color: #315a91; color: white; "
    "font-weight: bold; padding: 7px; }");
  manual_layout->addWidget(visual_jev_request_button_);
  connect(visual_jev_request_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::requestVisualJev);

  visual_jev_result_view_ = new QTextEdit(this);
  visual_jev_result_view_->setReadOnly(true);
  visual_jev_result_view_->setMinimumHeight(76);
  visual_jev_result_view_->setMaximumHeight(104);
  visual_jev_result_view_->setPlaceholderText("判断结果和各候选概率会显示在这里。");
  manual_layout->addWidget(visual_jev_result_view_);
  manual_layout->addStretch();

  auto * stream_title = new QLabel(
    profocus_ ? "感知与决策依据" : "事件记录", this);
  stream_title->setFont(section_font);
  auto_layout->addWidget(stream_title);

  stream_view_ = new QTextEdit(this);
  stream_view_->setReadOnly(true);
  stream_view_->setMinimumHeight(110);
  stream_view_->setMaximumHeight(200);
  stream_view_->document()->setMaximumBlockCount(300);
  stream_view_->setPlaceholderText("这里只记录快决策、慢思考和 SCAN 执行结果。");
  auto_layout->addWidget(stream_view_);

  clear_log_button_ = new QPushButton("清空事件记录", this);
  auto_layout->addWidget(clear_log_button_);
  connect(clear_log_button_, &QPushButton::clicked, this, [this]() {
    stream_view_->clear();
  });

  approve_button_ = new QPushButton("批准并发送到 SCAN", this);
  approve_button_->setStyleSheet(
    "QPushButton { background-color: #218c3a; color: white; "
    "font-weight: bold; padding: 8px; }");
  approve_button_->setEnabled(false);
  auto_layout->addWidget(approve_button_);

  reselect_button_ = new QPushButton("让 VLM 重选", this);
  reselect_button_->setStyleSheet(
    "QPushButton { background-color: #b35c00; color: white; "
    "font-weight: bold; padding: 8px; }");
  auto_layout->addWidget(reselect_button_);

  clear_memory_button_ = new QPushButton("清空 VLM 记忆", this);
  clear_memory_button_->setStyleSheet(
    "QPushButton { background-color: #4a4f52; color: white; "
    "font-weight: bold; padding: 8px; }");
  auto_layout->addWidget(clear_memory_button_);
  if (profocus_) {
    reselect_button_->hide();
    clear_memory_button_->hide();
    stop_mission_button_->setEnabled(false);
  }
  auto_layout->addStretch();

  connect(approve_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::approveGoal);
  connect(reselect_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::requestReselect);
  connect(clear_memory_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::clearMemory);
  connect(start_mission_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::startMission);
  connect(stop_mission_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::stopMission);
  connect(restart_mission_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::restartMission);

  status_timer_ = new QTimer(this);
  status_timer_->setInterval(150);
  connect(status_timer_, &QTimer::timeout,
    this, &VlmApprovalPanel::refreshStatus);
  status_timer_->start();

  visual_jev_health_timer_ = new QTimer(this);
  visual_jev_health_timer_->setInterval(10000);
  connect(visual_jev_health_timer_, &QTimer::timeout,
    this, &VlmApprovalPanel::refreshVisualJevHealth);
  visual_jev_health_timer_->start();
}

void VlmApprovalPanel::onInitialize()
{
  QWidget * ancestor = parentWidget();
  while (ancestor != nullptr) {
    auto * dock = qobject_cast<QDockWidget *>(ancestor);
    if (dock != nullptr) {
      auto * main_window =
        qobject_cast<QMainWindow *>(dock->window());
      if (main_window != nullptr) {
        main_window->addDockWidget(Qt::RightDockWidgetArea, dock);
      }
      break;
    }
    ancestor = ancestor->parentWidget();
  }

  auto ros_node = getDisplayContext()->getRosNodeAbstraction().lock();
  if (!ros_node) {
    status_label_->setText("错误：RViz ROS 节点不可用。");
    approve_button_->setEnabled(false);
    reselect_button_->setEnabled(false);
    clear_memory_button_->setEnabled(false);
    start_mission_button_->setEnabled(false);
    stop_mission_button_->setEnabled(false);
    restart_mission_button_->setEnabled(false);
    return;
  }

  auto node = ros_node->get_raw_node();
  refreshVisualJevHealth();
  navigation_command_pub_ = node->create_publisher<std_msgs::msg::String>(
    "/planning/navigation_command", 10);
  cautious_mode_sub_ = node->create_subscription<std_msgs::msg::Bool>(
    "/planning/cautious_mode", rclcpp::QoS(1).reliable().transient_local(),
    [this](std_msgs::msg::Bool::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(status_mutex_);
      cautious_mode_ = message->data;
      cautious_mode_known_ = true;
    });
  if (profocus_) {
    rclcpp::QoS latched(1);
    latched.transient_local().reliable();
    mission_command_pub_ = node->create_publisher<std_msgs::msg::String>("/profocus/control", 10);
    mission_status_sub_ = node->create_subscription<std_msgs::msg::String>(
      "/profocus/status", latched,
      [this](std_msgs::msg::String::ConstSharedPtr message) {
        std::lock_guard<std::mutex> guard(status_mutex_);
        latest_mission_status_ = message->data;
      });
    stream_sub_ = node->create_subscription<std_msgs::msg::String>(
      "/profocus/detail", 10,
      [this](std_msgs::msg::String::ConstSharedPtr message) {streamCallback(message);});
    return;
  }
  command_pub_ = node->create_publisher<std_msgs::msg::String>(
    "/go2/vlm_approval", 10);
  mission_command_pub_ = node->create_publisher<std_msgs::msg::String>(
    "/mission/control", 10);
  mission_approval_pub_ = node->create_publisher<std_msgs::msg::String>(
    "/go2/mission_approval", 10);
  rclcpp::QoS status_qos(1);
  status_qos.transient_local().reliable();
  status_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/vlm_pixel_shadow/status", status_qos,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(status_mutex_);
      latest_status_ = message->data;
    });
  mission_status_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/mission/status", status_qos,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(status_mutex_);
      latest_mission_status_ = message->data;
    });

  rclcpp::QoS stream_qos(500);
  stream_qos.transient_local().reliable();
  stream_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/vlm_pixel_shadow/stream", stream_qos,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      streamCallback(message);
    });
}

void VlmApprovalPanel::streamCallback(
  const std_msgs::msg::String::ConstSharedPtr msg)
{
  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(msg->data);
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    return;
  }
  const std::string type = root.get("type", "").asString();
  std::lock_guard<std::mutex> guard(media_mutex_);
  if (root.isMember("task_epoch")) {
    const int event_epoch = root.get("task_epoch", 0).asInt();
    if (jev_task_epoch_ >= 0 && event_epoch < jev_task_epoch_) {
      return;
    }
    if (jev_task_epoch_ >= 0 && event_epoch > jev_task_epoch_) {
      clear_stream_ = true;
      stream_chunks_.clear();
    }
    jev_task_epoch_ = event_epoch;
  }
  if (type == "reset") {
    clear_stream_ = true;
    stream_chunks_.clear();
  } else if (type == "delta") {
    const std::string text = root.get("text", "").asString();
    if (!text.empty()) {
      stream_chunks_.push_back(
        QString::fromUtf8(text.data(), static_cast<int>(text.size())));
    }
  } else if (type == "done") {
    stream_chunks_.push_back("\n\n[VLM 输出完成]\n");
  } else if (type == "coords") {
    const QString action = QString::fromStdString(
      root.get("action", "").asString());
    const bool has_turn = root.isMember("turn_delta_deg");
    QString message = has_turn ? "\n[转角已读出" : "\n[落点已读出";
    if (root.isMember("pixel") && root["pixel"].isArray()) {
      message += QString(" | pixel [%1, %2]")
        .arg(root["pixel"][0].asInt())
        .arg(root["pixel"][1].asInt());
    } else if (has_turn) {
      message += QString(" | 原地转向 %1 deg")
        .arg(root["turn_delta_deg"].asFloat(), 0, 'f', 0);
    } else if (!action.isEmpty()) {
      message += QString(" | %1").arg(action);
    }
    if (!has_turn && root.isMember("target_distance_m")) {
      message += QString(" | 距狗 %1 m")
        .arg(root["target_distance_m"].asFloat(), 0, 'f', 2);
    }
    stream_chunks_.push_back(message + "]\n");
  } else if (type == "turn_done") {
    stream_chunks_.push_back(
      QString("\n[原地转向完成 | %1 deg，正在重新观察相机]\n")
      .arg(root.get("turn_delta_deg", 0.0).asFloat(), 0, 'f', 0));
  } else if (type == "turn_failed") {
    stream_chunks_.push_back(
      QString("\n[原地转向失败 | %1 deg，已解除锁定并重新观察]\n")
      .arg(root.get("turn_delta_deg", 0.0).asFloat(), 0, 'f', 0));
  } else if (type == "error") {
    const QString source = QString::fromStdString(
      root.get("source", "").asString());
    const QString source_name = source == "fast_decision" ?
      "快决策失败" : source == "slow_plan" ? "慢思考失败" : "流程错误";
    stream_chunks_.push_back(
      QString("\n[%1] ").arg(source_name) +
      QString::fromStdString(root.get("text", "").asString()) + "\n");
  } else if (type == "memory_cleared") {
    clear_stream_ = true;
    stream_chunks_.clear();
    stream_chunks_.push_back("[VLM 记忆已清空]\n");
  } else if (type == "jev_decision") {
    const QString action = QString::fromStdString(
      root.get("action", "").asString());
    const QString reason = QString::fromStdString(
      root.get("reason", "").asString());
    const QString slow = root.get("request_vlm", false).asBool() ?
      "请求慢思考" : "继续快循环";
    QString message = QString("\n[快决策] Jev → %1 | %2").arg(action, slow);
    if (!reason.isEmpty()) {
      message += QString("\n%1").arg(reason);
    }
    stream_chunks_.push_back(message + "\n");
  } else if (type == "action_result") {
    const bool ok = root.get("ok", false).asBool();
    const QString reason = QString::fromStdString(
      root.get("reason", "").asString());
    stream_chunks_.push_back(
      QString("\n[SCAN 结果] %1 | %2\n")
      .arg(ok ? "成功" : "失败", reason));
  } else if (type == "vlm_plan") {
    const QString state = QString::fromStdString(
      root.get("status", "").asString());
    const QString subtask = QString::fromStdString(
      root.get("subtask", "").asString());
    const QString evidence = QString::fromStdString(
      root.get("evidence", "").asString());
    stream_chunks_.push_back(
      QString("\n[慢思考] %1 | %2\n%3\n")
      .arg(state, subtask, evidence));
  }
}

void VlmApprovalPanel::refreshMedia()
{
  std::lock_guard<std::mutex> guard(media_mutex_);
  if (clear_stream_) {
    stream_view_->clear();
    clear_stream_ = false;
  }
  while (!stream_chunks_.empty()) {
    stream_view_->moveCursor(QTextCursor::End);
    stream_view_->insertPlainText(stream_chunks_.front());
    stream_chunks_.pop_front();
  }

}

void VlmApprovalPanel::setVisualJevStatus(const QString & text, bool ready)
{
  visual_jev_status_label_->setText(text);
  visual_jev_request_button_->setEnabled(ready && !visual_jev_request_active_);
}

void VlmApprovalPanel::refreshVisualJevHealth()
{
  if (!visual_jev_network_ || visual_jev_health_active_) {
    return;
  }
  visual_jev_health_active_ = true;
  QUrl health_url = visual_jev_decide_url_;
  health_url.setPath("/health");
  health_url.setQuery(QString());
  auto * reply = visual_jev_network_->get(QNetworkRequest(health_url));
  QTimer::singleShot(5000, reply, &QNetworkReply::abort);
  connect(reply, &QNetworkReply::finished, this, [this, reply]() {
    visual_jev_health_active_ = false;
    const QByteArray payload = reply->readAll();
    const auto network_error = reply->error();
    const QString network_message = reply->errorString();
    reply->deleteLater();
    if (network_error != QNetworkReply::NoError) {
      setVisualJevStatus("Visual Jev 未连接：" + network_message);
      return;
    }

    Json::Value health;
    Json::CharReaderBuilder builder;
    std::string errors;
    std::istringstream stream(payload.toStdString());
    if (!Json::parseFromStream(builder, stream, &health, &errors)) {
      setVisualJevStatus("Visual Jev 返回了无法识别的状态。");
      return;
    }
    if (!health.get("ready", false).asBool()) {
      const std::string loading = health.get("loading", "模型尚未就绪").asString();
      setVisualJevStatus(QString("Visual Jev 启动中：%1")
        .arg(QString::fromStdString(loading)));
      return;
    }
    const QString backend = QString::fromStdString(
      health.get("backend", "unknown").asString());
    if (backend != "tensorrt-w4a16-full-graph") {
      setVisualJevStatus(QString("Visual Jev TensorRT 整图后端不可用，当前为 %1")
        .arg(backend));
      return;
    }
    setVisualJevStatus("Visual Jev 已就绪 · A4000 TensorRT 整图", true);
  });
}

void VlmApprovalPanel::requestVisualJev()
{
  if (!visual_jev_network_ || visual_jev_request_active_) {
    return;
  }
  const QString instruction = visual_jev_question_edit_->text().trimmed();
  if (instruction.isEmpty()) {
    visual_jev_status_label_->setText("请输入要判断的问题。");
    return;
  }

  QStringList options = visual_jev_options_edit_->text().split(",", QString::SkipEmptyParts);
  for (QString & option : options) {
    option = option.trimmed();
  }
  options.removeAll(QString());
  if (options.size() < 2 || options.size() > 16) {
    visual_jev_status_label_->setText("候选答案需要 2–16 项，用英文逗号分隔。");
    return;
  }

  visual_jev_request_active_ = true;
  visual_jev_request_button_->setEnabled(false);
  setVisualJevStatus("正在从 Go2 前置相机抓取画面…");
  auto * reply = visual_jev_network_->get(QNetworkRequest(front_camera_url_));
  QTimer::singleShot(10000, reply, &QNetworkReply::abort);
  connect(reply, &QNetworkReply::finished, this,
    [this, reply]() {
      const QByteArray image_jpeg = reply->readAll();
      const auto network_error = reply->error();
      const QString network_message = reply->errorString();
      reply->deleteLater();
      if (network_error != QNetworkReply::NoError || image_jpeg.isEmpty()) {
        visual_jev_request_active_ = false;
        visual_jev_result_view_->setPlainText(
          "读取 Go2 前置相机失败：" + network_message);
        refreshVisualJevHealth();
        return;
      }

      setVisualJevStatus("正在请求 A4000 TensorRT 整图判断…");
      submitVisualJev(image_jpeg);
    });
}

void VlmApprovalPanel::submitVisualJev(const QByteArray & image_jpeg)
{
  const QString instruction = visual_jev_question_edit_->text().trimmed();
  QStringList options = visual_jev_options_edit_->text().split(",", QString::SkipEmptyParts);
  for (QString & option : options) {
    option = option.trimmed();
  }
  options.removeAll(QString());

  Json::Value request;
  request["state"] = "The image is the current view from a Go2 robot's front camera.";
  Json::Value question(Json::objectValue);
  question["name"] = "visual_jev_scene";
  question["type"] = "choice";
  question["instructions"] = instruction.toStdString();
  for (const QString & option : options) {
    question["options"].append(option.toStdString());
  }
  request["questions"].append(question);
  request["image_base64"] = QString::fromLatin1(image_jpeg.toBase64()).toStdString();
  Json::StreamWriterBuilder writer;
  writer["indentation"] = "";
  const QByteArray payload = QByteArray::fromStdString(Json::writeString(writer, request));
  QNetworkRequest network_request(visual_jev_decide_url_);
  network_request.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
  auto * reply = visual_jev_network_->post(network_request, payload);
  QTimer::singleShot(120000, reply, &QNetworkReply::abort);
  connect(reply, &QNetworkReply::finished, this, [this, reply]() {
    visual_jev_request_active_ = false;
    const QByteArray response = reply->readAll();
    const auto network_error = reply->error();
    const QString network_message = reply->errorString();
    reply->deleteLater();
    if (network_error != QNetworkReply::NoError) {
      visual_jev_result_view_->setPlainText(
        "Visual Jev 请求失败：" + network_message);
      refreshVisualJevHealth();
      return;
    }

    Json::Value result;
    Json::CharReaderBuilder builder;
    std::string errors;
    std::istringstream stream(response.toStdString());
    if (!Json::parseFromStream(builder, stream, &result, &errors)) {
      visual_jev_result_view_->setPlainText("无法解析 Visual Jev 的判断结果。");
      refreshVisualJevHealth();
      return;
    }
    if (result.isMember("error")) {
      visual_jev_result_view_->setPlainText(
        QString("Visual Jev 请求失败：%1")
          .arg(QString::fromStdString(result["error"].asString())));
      refreshVisualJevHealth();
      return;
    }

    QStringList lines;
    const Json::Value answers = result["answers"];
    for (const Json::Value & answer : answers) {
      lines << QString("判断：%1")
        .arg(QString::fromStdString(answer.get("decision", "").asString()));
      const Json::Value options = answer["options"];
      const Json::Value probabilities = answer["probabilities"];
      for (Json::ArrayIndex index = 0; index < options.size(); ++index) {
        const double probability = index < probabilities.size() ?
          probabilities[index].asDouble() : 0.0;
        lines << QString("  %1  %2%")
          .arg(QString::fromStdString(options[index].asString()))
          .arg(probability * 100.0, 0, 'f', 1);
      }
    }
    const QString backend = QString::fromStdString(
      result.get("backend", "unknown").asString());
    const int elapsed_ms = result.get("end_to_end_ms", 0).asInt();
    lines << QString("后端：%1 · 耗时：%2 ms").arg(backend).arg(elapsed_ms);
    visual_jev_result_view_->setPlainText(lines.join("\n"));
    refreshVisualJevHealth();
  });
}

void VlmApprovalPanel::publishCommand(const std::string & command)
{
  if (!command_pub_) {
    status_label_->setText("错误：审批命令发布器未初始化。");
    return;
  }
  std_msgs::msg::String message;
  message.data = command;
  command_pub_->publish(message);
}

void VlmApprovalPanel::publishMissionCommand(const Json::Value & command)
{
  if (!mission_command_pub_) {
    status_label_->setText("错误：任务控制发布器未初始化。");
    return;
  }
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  std_msgs::msg::String message;
  message.data = Json::writeString(builder, command);
  mission_command_pub_->publish(message);
}

void VlmApprovalPanel::startMission()
{
  const QString instruction = instruction_edit_->text().trimmed();
  if (instruction.isEmpty()) {
    mission_label_->setText("请输入任务目标。");
    return;
  }
  stream_view_->clear();
  Json::Value command;
  command["command"] = "start";
  command["instruction"] = instruction.toStdString();
  publishMissionCommand(command);
}

void VlmApprovalPanel::stopMission()
{
  Json::Value command;
  command["command"] = "stop";
  command["reason"] = "操作员在 RViz 停止任务";
  publishMissionCommand(command);
}

void VlmApprovalPanel::restartMission()
{
  const QString instruction = instruction_edit_->text().trimmed();
  if (instruction.isEmpty()) {
    mission_label_->setText("请输入任务目标。");
    return;
  }
  stream_view_->clear();
  Json::Value command;
  command["command"] = "restart";
  command["instruction"] = instruction.toStdString();
  publishMissionCommand(command);
}

void VlmApprovalPanel::approveGoal()
{
  if (!approve_button_->isEnabled()) {
    status_label_->setText("当前没有待批准的 VLM 落点。");
    return;
  }
  if (profocus_) {
    Json::Value approval;
    approval["command"] = "approve";
    approval["candidate_id"] = mission_candidate_id_;
    publishMissionCommand(approval);
    approve_button_->setEnabled(false);
    return;
  }
  if (approve_mission_backtrack_) {
    if (!mission_approval_pub_) {
      return;
    }
    std_msgs::msg::String message;
    message.data = "approve";
    mission_approval_pub_->publish(message);
    status_label_->setText("已批准回退目标。");
    return;
  }
  if (mission_candidate_id_.empty()) {
    publishCommand("approve");
  } else {
    Json::Value approval;
    approval["command"] = "approve";
    approval["candidate_id"] = mission_candidate_id_;
    Json::StreamWriterBuilder builder;
    builder["indentation"] = "";
    publishCommand(Json::writeString(builder, approval));
  }
  status_label_->setText("已提交批准。");
}

void VlmApprovalPanel::requestReselect()
{
  publishCommand("reselect");
  status_label_->setText("已请求重选，正在等待新的 VLM 落点。");
}

void VlmApprovalPanel::clearMemory()
{
  publishCommand("clear_memory");
  status_label_->setText("已请求清空 VLM 记忆。");
}

void VlmApprovalPanel::refreshProFocus(const Json::Value & status)
{
  const auto phase = status.get("phase", "IDLE").asString();
  const bool active = phase != "IDLE" && phase != "TARGET_FOUND" &&
    phase != "ABORTED" && phase != "EXPLORATION_EXHAUSTED";
  mission_label_->setText(QString::fromStdString(status.get("reason", "等待 ProFocus").asString()));
  start_mission_button_->setEnabled(!active);
  restart_mission_button_->setEnabled(!active);
  stop_mission_button_->setEnabled(active && phase != "STOPPING");
  mission_candidate_id_ = status["candidate"].get("candidate_id", "").asString();
  const auto action = status["candidate"].get("control_mode", "").asString();
  approve_button_->setEnabled(status.get("approval_required", false).asBool());
  if (phase != "WAIT_APPROVAL") {
    approve_button_->setText("等待待批动作");
  } else if (action == "turn") {
    approve_button_->setText("批准 Go2 原地转向");
  } else if (action == "backtrack") {
    approve_button_->setText("批准回退一段");
  } else if (action == "confirm") {
    approve_button_->setText("确认任务终点");
  } else {
    approve_button_->setText("批准 SCAN 前往路点");
  }
}

void VlmApprovalPanel::refreshJevStatus(const Json::Value & status)
{
  jev_pipeline_ = true;
  approve_button_->hide();
  reselect_button_->hide();
  clear_memory_button_->hide();

  if (status.isMember("task_epoch")) {
    const int task_epoch = status.get("task_epoch", 0).asInt();
    std::lock_guard<std::mutex> guard(media_mutex_);
    if (task_epoch != jev_task_epoch_) {
      clear_stream_ = true;
      stream_chunks_.clear();
      jev_task_epoch_ = task_epoch;
    }
  }

  const std::string phase = status.get("phase", "IDLE").asString();
  std::string reason = status.get("reason", "等待任务").asString();
  if (!status.get("ok", true).asBool()) {
    reason = status.get("error", reason).asString();
  }
  const bool active = !(
    phase == "IDLE" || phase == "TARGET_FOUND" || phase == "ABORTED");
  start_mission_button_->setEnabled(!active);
  restart_mission_button_->setEnabled(!active);
  stop_mission_button_->setEnabled(active);

  QString phase_text = QString::fromStdString(phase);
  if (phase == "IDLE") {
    phase_text = "空闲";
  } else if (phase == "OBSERVE") {
    phase_text = "观察与快决策";
  } else if (phase == "MOVING") {
    phase_text = "SCAN 执行";
  } else if (phase == "TARGET_FOUND") {
    phase_text = "任务完成";
  }
  mission_label_->setText(
    QString("%1 | %2").arg(phase_text, QString::fromStdString(reason)));

  const QString instruction = QString::fromStdString(
    status.get("instruction", "").asString());
  if (!instruction.isEmpty() && instruction != mission_instruction_) {
    mission_instruction_ = instruction;
    stream_view_->clear();
  }

  QString subtask = QString::fromStdString(
    status.get("subtask", "").asString());
  if (subtask.isEmpty()) {
    subtask = "等待任务或 VLM 更新";
  }
  subtask_label_->setText("当前子任务：" + subtask);
  QString completion = QString::fromStdString(
    status.get("completion", "").asString());
  if (completion.isEmpty()) {
    completion = "等待 VLM 更新";
  }
  completion_label_->setText("完成条件：" + completion);

  const Json::Value decision = status["decision"];
  const QString action = QString::fromStdString(
    decision.get("action", "").asString());
  if (action.isEmpty()) {
    decision_label_->setText("Jev 快决策：等待可执行目标");
  } else {
    QString text = QString("Jev 快决策：%1").arg(action);
    if (decision.get("distance_m", 0.0).asDouble() > 0.0) {
      text += QString(" · %1 m")
        .arg(decision["distance_m"].asDouble(), 0, 'f', 2);
    }
    text += decision.get("request_vlm", false).asBool() ?
      " · 请求 VLM 慢思考" : " · 继续快循环";
    const QString decision_reason = QString::fromStdString(
      decision.get("reason", "").asString());
    if (!decision_reason.isEmpty()) {
      text += "\n" + decision_reason;
    }
    decision_label_->setText(text);
  }

  const Json::Value slow_plan = status["slow_plan"];
  const QString slow_state = QString::fromStdString(
    slow_plan.get("state", "idle").asString());
  const QString slow_detail = QString::fromStdString(
    slow_plan.get("detail", "").asString());
  QString slow_name = "等待 Jev 请求";
  if (slow_state == "running") {
    slow_name = "VLM 判断中";
  } else if (slow_state == "continue") {
    slow_name = "完成：继续当前子任务";
  } else if (slow_state == "advance") {
    slow_name = "完成：进入下一子任务";
  } else if (slow_state == "complete") {
    slow_name = "完成：原任务结束";
  } else if (slow_state == "error") {
    slow_name = "失败";
  }
  QString slow_text = slow_name;
  if (!slow_detail.isEmpty() && slow_detail != slow_name) {
    slow_text += "\n" + slow_detail;
  }
  slow_plan_label_->setText("VLM 慢思考：" + slow_text);

  const Json::Value context = status["vlm_context"];
  const QString system_prompt = QString::fromStdString(
    context.get("system_prompt", "").asString());
  const QString user_prompt = QString::fromStdString(
    context.get("prompt", "").asString());
  QStringList image_labels;
  const Json::Value images = context["images"];
  for (const Json::Value & image : images) {
    image_labels << QString::fromStdString(image.asString());
  }
  const QString captured_at = QString::fromStdString(
    context.get("captured_at", "").asString());
  const QString request_reason = QString::fromStdString(
    context.get("request_reason", "").asString());
  if (image_labels.isEmpty()) {
    vlm_images_label_->setText("图片：等待慢思考请求");
  } else {
    vlm_images_label_->setText(
      QString("图片：%1%2%3")
      .arg(
        image_labels.join(" · "),
        request_reason.isEmpty() ? QString() : " · " + request_reason,
        captured_at.isEmpty() ? QString() : " · " + captured_at));
  }
  const QString context_text = user_prompt.isEmpty() ? QString() :
    QString("系统提示\n%1\n\n用户上下文\n%2")
      .arg(system_prompt, user_prompt);
  if (vlm_context_view_->toPlainText() != context_text) {
    vlm_context_view_->setPlainText(context_text);
    vlm_context_view_->moveCursor(QTextCursor::Start);
  }

  const Json::Value scan = status["scan"];
  const QString scan_event = QString::fromStdString(
    scan.get("event", "idle").asString());
  const QString scan_detail = QString::fromStdString(
    scan.get("detail", "").asString());
  QString scan_name = "无目标";
  if (scan_event == "goal_sent") {
    scan_name = "目标已发送，等待 SCAN";
  } else if (scan_event == "goal_accepted") {
    scan_name = "SCAN 已接受目标";
  } else if (scan_event == "goal_running") {
    scan_name = "SCAN 正在执行";
  } else if (scan_event == "goal_reached") {
    scan_name = "目标已到达";
  } else if (scan_event == "plan_failed") {
    scan_name = "规划或执行失败";
  } else if (scan_event == "plan_rejected") {
    scan_name = "目标被 SCAN 拒绝";
  } else if (scan_event == "goal_cancelled") {
    scan_name = "目标已取消";
  }
  QString scan_text = scan_name;
  if (!scan_detail.isEmpty() && scan_detail != scan_name) {
    scan_text += "\n" + scan_detail;
  }
  execution_label_->setText("SCAN 执行：" + scan_text);

  QStringList macro_lines;
  const Json::Value macro_candidates = status["macro_candidates"];
  for (const Json::Value & candidate : macro_candidates) {
    const bool active_candidate =
      candidate.get("active", false).asBool();
    if (!active_candidate && !candidate.get("visited", false).asBool()) {
      continue;
    }
    QString state = active_candidate ? "可见" : "已离开";
    if (candidate.get("visited", false).asBool()) {
      state = "已通过";
    }
    if (!candidate.get("reachable", true).asBool()) {
      state = "不可达";
    }
    macro_lines << QString("%1 %2 m %3")
      .arg(
        QString::fromStdString(candidate.get("id", "").asString()),
        QString::number(
          candidate.get("distance_m", 0.0).asDouble(), 'f', 1),
        state);
    if (macro_lines.size() == 4) {
      break;
    }
  }
  const int route_count = status["route"].get("count", 0).asInt();
  QString pose_text = "位姿不可用";
  const Json::Value robot_pose = status["robot_pose"];
  if (robot_pose.isObject()) {
    pose_text = QString("位姿 (%1, %2) m, %3°")
      .arg(robot_pose.get("x", 0.0).asDouble(), 0, 'f', 2)
      .arg(robot_pose.get("y", 0.0).asDouble(), 0, 'f', 2)
      .arg(robot_pose.get("yaw_deg", 0.0).asDouble(), 0, 'f', 1);
  }
  macro_label_->setText(
    (macro_lines.isEmpty() ?
      QString("任务候选：等待实时俯视图") :
      QString("任务候选：%1").arg(macro_lines.join(" · "))) +
    QString("\n%1 | 实际路线：%2 个路点")
      .arg(pose_text)
      .arg(route_count));
}

void VlmApprovalPanel::refreshStatus()
{
  {
    std::lock_guard<std::mutex> guard(status_mutex_);
    const QSignalBlocker blocker(cautious_mode_checkbox_);
    cautious_mode_checkbox_->setEnabled(cautious_mode_known_);
    cautious_mode_checkbox_->setChecked(cautious_mode_);
  }
  refreshMedia();
  std::string mission_status;
  std::string status;
  {
    std::lock_guard<std::mutex> guard(status_mutex_);
    mission_status = latest_mission_status_;
    status = latest_status_;
  }

  Json::Value mission_root;
  Json::CharReaderBuilder mission_builder;
  std::string mission_errors;
  std::istringstream mission_stream(mission_status);
  const bool has_mission = !mission_status.empty() &&
    Json::parseFromStream(
      mission_builder, mission_stream, &mission_root, &mission_errors);
  if (profocus_) {
    if (has_mission) {
      refreshProFocus(mission_root);
    }
    return;
  }
  if (has_mission &&
    mission_root.get("pipeline", "").asString() == "jev")
  {
    refreshJevStatus(mission_root);
    return;
  }
  bool mission_approval = false;
  bool mission_has_instruction = false;
  std::string approval_owner;
  std::string mission_phase;
  std::string mission_reason;
  std::string mission_control_mode;
  mission_candidate_id_.clear();
  if (has_mission) {
    mission_phase = mission_root.get("phase", "").asString();
    mission_reason = mission_root.get("reason", "").asString();
    mission_has_instruction = !mission_root.get("instruction", "").asString().empty();
    if (!mission_root.get("ok", true).asBool()) {
      mission_reason = mission_root.get("error", mission_reason).asString();
    }
    approval_owner = mission_root.get("approval_owner", "").asString();
    mission_approval = mission_root.get("approval_required", false).asBool();
    if (mission_root.isMember("candidate") &&
      mission_root["candidate"].isObject())
    {
      mission_control_mode = mission_root["candidate"]
        .get("control_mode", "").asString();
      mission_candidate_id_ = mission_root["candidate"]
        .get("candidate_id", "").asString();
    }
    const int stop_count = mission_root.get("stop_count", 0).asInt();
    QString phase = QString::fromStdString(mission_phase);
    if (phase == "IDLE") {
      phase = "空闲";
    } else if (phase == "OBSERVE") {
      phase = "观察环境";
    } else if (phase == "WAIT_APPROVAL" ||
      phase == "INSPECT_APPROVAL" || phase == "BACKTRACK_APPROVAL")
    {
      phase = "等待审批";
    } else if (phase == "MOVING" || phase == "BACKTRACKING") {
      phase = "前往目标";
    } else if (phase == "TURNING" || phase == "INSPECTING") {
      phase = "原地转向";
    } else if (phase == "JUNCTION_DECISION") {
      phase = "路口判断";
    } else if (phase == "TARGET_PENDING") {
      phase = "目标待确认";
    } else if (phase == "TARGET_FOUND") {
      phase = "任务完成";
    } else if (phase == "EXPLORATION_EXHAUSTED") {
      phase = "探索结束";
    } else if (phase == "ABORTED") {
      phase = "已停止";
    } else if (phase == "STOPPING") {
      phase = "停止中";
    }
    mission_label_->setText(
      QString("%1 | 停靠 %2 次 | %3")
      .arg(phase)
      .arg(stop_count)
      .arg(QString::fromStdString(mission_reason)));

    const bool active = !(
      mission_phase == "IDLE" ||
      mission_phase == "TARGET_FOUND" ||
      mission_phase == "EXPLORATION_EXHAUSTED" ||
      mission_phase == "ABORTED");
    start_mission_button_->setEnabled(!active);
    stop_mission_button_->setEnabled(active);
    restart_mission_button_->setEnabled(!active);
    clear_memory_button_->setEnabled(!active);
    reselect_button_->setEnabled(
      !mission_has_instruction || (active && (
      mission_phase == "OBSERVE" || mission_phase == "WAIT_APPROVAL" ||
      mission_phase == "TARGET_PENDING" || mission_phase == "INSPECT_APPROVAL" ||
      mission_phase == "JUNCTION_DECISION")));
  }

  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(status);
  const bool has_vlm =
    !status.empty() &&
    Json::parseFromStream(builder, stream, &root, &errors);

  const bool vlm_approval =
    has_vlm && root.get("approval_required", false).asBool();
  const bool matching_vlm_candidate = vlm_approval && !mission_candidate_id_.empty() &&
    root.get("candidate_id", "").asString() == mission_candidate_id_;
  const bool approval_required = mission_has_instruction ?
    (mission_approval && (approval_owner == "mission" || matching_vlm_candidate)) :
    vlm_approval;
  const QString action = QString::fromStdString(
    has_vlm ? root.get("recommended_action", "").asString() : "");
  const float heading_delta_deg =
    has_vlm ? root.get("heading_delta_deg", 0.0).asFloat() : 0.0;
  const bool sport_turn =
    has_vlm && root.get("control_mode", "").asString() == "sport_turn";
  const bool turn_executing =
    has_vlm && root.get("turn_executing", false).asBool();
  approve_mission_backtrack_ =
    mission_approval && approval_owner == "mission";
  approve_button_->setEnabled(approval_required);
  if (mission_approval && mission_phase == "BACKTRACK_APPROVAL") {
    approve_button_->setText("批准回退到已记录路口");
  } else if (mission_approval && mission_phase == "TARGET_PENDING") {
    approve_button_->setText("确认这就是任务目标");
  } else if (mission_approval &&
    (mission_phase == "INSPECT_APPROVAL" ||
    mission_control_mode == "inspect_360"))
  {
    approve_button_->setText("批准 360 度环视");
  } else if (mission_approval &&
    mission_control_mode == "junction_branch")
  {
    approve_button_->setText("批准分支转向");
  } else if (turn_executing) {
    approve_button_->setText("正在原地转向...");
  } else if (sport_turn) {
    approve_button_->setText("批准原地转向并重新选路");
  } else if (approval_required) {
    approve_button_->setText("批准该落点并发送到 SCAN");
  } else {
    approve_button_->setText("等待 VLM 生成候选");
  }

  if (!has_vlm) {
    return;
  }

  std::ostringstream display;
  if (root.get("preliminary", false).asBool()) {
    display << "VLM 落点已读出并显示，后台正在完成校验。\n";
    if (!action.isEmpty()) {
      display << "动作: " << action.toStdString();
      if (action.startsWith("turn")) {
        display << " | 转角: " << heading_delta_deg << " deg";
      }
      display << "\n";
    }
    if (root.isMember("pixel") && root["pixel"].isArray()) {
      display << "像素: [";
      for (Json::ArrayIndex index = 0; index < root["pixel"].size(); ++index) {
        if (index > 0) {
          display << ", ";
        }
        display << root["pixel"][index].asInt();
      }
      display << "]";
    }
  } else if (vlm_approval) {
    display << "等待审批，狗保持停止。\n";
    if (!action.isEmpty()) {
      display << "动作: " << action.toStdString();
      if (action.startsWith("turn")) {
        display << " | 转角: " << heading_delta_deg << " deg";
      }
      display << "\n";
    }
    if (root.isMember("pixel") && root["pixel"].isArray()) {
      display << "像素: [";
      for (Json::ArrayIndex index = 0; index < root["pixel"].size(); ++index) {
        if (index > 0) {
          display << ", ";
        }
        display << root["pixel"][index].asInt();
      }
      display << "]\n";
    }
    if (root.isMember("target_xyz") && root["target_xyz"].isArray()) {
      display << "世界点: [";
      for (Json::ArrayIndex index = 0;
        index < root["target_xyz"].size() && index < 2; ++index)
      {
        if (index > 0) {
          display << ", ";
        }
        display << root["target_xyz"][index].asFloat();
      }
      display << "]\n";
    }
  } else if (turn_executing) {
    display << "狗正在通过原生 Sport 接口原地转向，SCAN 目标保持清空。";
  } else if (root.get("goal_publishing", false).asBool()) {
    display << "已批准，目标已发送给 SCAN。\n";
    if (root.isMember("target_xyz") && root["target_xyz"].isArray()) {
      display << "目标: [";
      for (Json::ArrayIndex index = 0;
        index < root["target_xyz"].size() && index < 2; ++index)
      {
        if (index > 0) {
          display << ", ";
        }
        display << root["target_xyz"][index].asFloat();
      }
      display << "]";
    }
  } else if (root.get("reselecting", false).asBool()) {
    display << "正在重采相机和 10 m 俯视图，等待 VLM 新落点。";
  } else if (!root.get("ok", true).asBool()) {
    display << "VLM 查询失败: "
            << root.get("error", "unknown error").asString();
  } else if (!root.get("walkable", true).asBool()) {
    display << "VLM 判定当前不可走，等待下次重试。";
  } else {
    display << "VLM 正在分析相机和俯视图并生成落点。";
  }
  status_label_->setText(QString::fromStdString(display.str()));
}

}  // namespace scan_planner

PLUGINLIB_EXPORT_CLASS(scan_planner::VlmApprovalPanel, rviz_common::Panel)
