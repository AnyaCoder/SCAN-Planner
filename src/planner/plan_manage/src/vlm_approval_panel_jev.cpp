#include "plan_manage/vlm_approval_panel.hpp"

#include <sstream>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QStringList>
#include <QUuid>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace scan_planner
{

void VlmApprovalPanel::updateVisualJevAvailability()
{
  visual_jev_request_button_->setEnabled(
    visual_jev_backend_ready_ &&
    visible_candidates_match_overlay_ &&
    visible_candidate_count_ >= 2 &&
    !visual_jev_motion_active_ && manual_action_pending_id_.isEmpty() &&
    !visual_jev_request_active_);
  visual_jev_execute_button_->setEnabled(
    !visual_jev_selected_action_.isEmpty() &&
    !visual_jev_motion_active_ &&
    manual_action_pending_id_.isEmpty() &&
    !visual_jev_request_active_);
}

void VlmApprovalPanel::refreshVisibleCandidateOptions()
{
  std::string payload;
  int64_t candidate_stamp = 0;
  int64_t overlay_stamp = 0;
  {
    std::lock_guard<std::mutex> guard(overlay_mutex_);
    payload = latest_visible_candidates_json_;
    candidate_stamp = visible_candidates_stamp_ns_;
    overlay_stamp = latest_overlay_stamp_ns_;
  }
  if (candidate_stamp == 0 || candidate_stamp != overlay_stamp)
  {
    visible_candidates_match_overlay_ = false;
    updateVisualJevAvailability();
    return;
  }
  if (payload == applied_visible_candidates_json_) {
    visible_candidates_match_overlay_ = true;
    updateVisualJevAvailability();
    return;
  }

  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(payload);
  QStringList options;
  if (Json::parseFromStream(builder, stream, &root, &errors)) {
    for (const Json::Value & candidate : root["candidates"]) {
      const QString candidate_id = QString::fromStdString(
        candidate.get("id", "").asString());
      if (!candidate_id.isEmpty()) {
        options << candidate_id;
      }
    }
  }
  options
    << "turn left 15 degrees"
    << "turn right 15 degrees";
  applied_visible_candidates_json_ = payload;
  visible_candidates_match_overlay_ = true;
  visible_candidate_count_ = options.size();
  const QString instruction = QString::fromStdString(
    root.get("action_instruction", "").asString());
  if (visual_jev_question_edit_->text().isEmpty() ||
    visual_jev_question_edit_->text() == visual_jev_default_instruction_)
  {
    visual_jev_question_edit_->setText(instruction);
  }
  visual_jev_default_instruction_ = instruction;
  const QString generated_options = options.join("\n");
  if (generated_options != visual_jev_generated_options_) {
    visual_jev_generated_options_ = generated_options;
    visual_jev_options_edit_->setPlainText(visual_jev_generated_options_);
  }
  updateVisualJevAvailability();
}

void VlmApprovalPanel::setVisualJevStatus(const QString & text, bool ready)
{
  visual_jev_backend_ready_ = ready;
  visual_jev_status_label_->setText(text);
  updateVisualJevAvailability();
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
  if (!visual_jev_network_ || visual_jev_request_active_ ||
    visual_jev_motion_active_ || !manual_action_pending_id_.isEmpty())
  {
    return;
  }
  QByteArray image_jpeg;
  Json::Value snapshot;
  {
    std::lock_guard<std::mutex> guard(overlay_mutex_);
    if (visible_candidates_stamp_ns_ == 0 ||
      visible_candidates_stamp_ns_ != latest_overlay_stamp_ns_)
    {
      visual_jev_status_label_->setText("等待同一帧的可见候选与叠加画面。");
      return;
    }
    Json::CharReaderBuilder builder;
    std::string errors;
    std::istringstream stream(latest_visible_candidates_json_);
    if (!Json::parseFromStream(builder, stream, &snapshot, &errors)) {
      return;
    }
    image_jpeg = latest_overlay_jpeg_;
  }
  if (image_jpeg.isEmpty() || visual_jev_question_edit_->text().trimmed().isEmpty()) {
    return;
  }
  visual_jev_selected_action_.clear();
  ++visual_jev_revision_;
  visual_jev_request_active_ = true;
  setVisualJevStatus("正在请求 A4000 TensorRT 整图判断…", true);
  submitVisualJev(image_jpeg, snapshot);
}

void VlmApprovalPanel::overlayCallback(
  const sensor_msgs::msg::Image::ConstSharedPtr message)
{
  if (message->width == 0 || message->height == 0 ||
    message->step < static_cast<uint64_t>(message->width) * 3 ||
    message->data.size() < static_cast<uint64_t>(message->step) * message->height ||
    (message->encoding != "rgb8" && message->encoding != "bgr8"))
  {
    return;
  }
  cv::Mat source(
    static_cast<int>(message->height),
    static_cast<int>(message->width),
    CV_8UC3,
    const_cast<unsigned char *>(message->data.data()),
    message->step);
  cv::Mat bgr;
  if (message->encoding == "rgb8") {
    cv::cvtColor(source, bgr, cv::COLOR_RGB2BGR);
  } else {
    bgr = source;
  }
  std::vector<unsigned char> encoded;
  if (!cv::imencode(".jpg", bgr, encoded, {cv::IMWRITE_JPEG_QUALITY, 88})) {
    return;
  }
  QByteArray jpeg(
    reinterpret_cast<const char *>(encoded.data()),
    static_cast<int>(encoded.size()));
  std::lock_guard<std::mutex> guard(overlay_mutex_);
  latest_overlay_jpeg_ = std::move(jpeg);
  latest_overlay_stamp_ns_ =
    static_cast<int64_t>(message->header.stamp.sec) * 1000000000LL +
    static_cast<int64_t>(message->header.stamp.nanosec);
}

void VlmApprovalPanel::visibleCandidatesCallback(
  const std_msgs::msg::String::ConstSharedPtr message)
{
  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(message->data);
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    return;
  }
  const int64_t stamp =
    static_cast<int64_t>(root.get("frame_stamp_ns", 0).asInt64());
  if (stamp <= 0) {
    return;
  }
  std::lock_guard<std::mutex> guard(overlay_mutex_);
  latest_visible_candidates_json_ = message->data;
  visible_candidates_stamp_ns_ = stamp;
}

void VlmApprovalPanel::submitVisualJev(
  const QByteArray & image_jpeg, const Json::Value & snapshot)
{
  const QString instruction = visual_jev_question_edit_->text().trimmed();
  QStringList options;
  for (const Json::Value & candidate : snapshot["candidates"]) {
    options << QString::fromStdString(candidate["id"].asString());
  }
  options << "turn left 15 degrees" << "turn right 15 degrees";

  Json::Value request;
  QString state = QString::fromStdString(snapshot.get("scene_description", "").asString());
  state += "\nShort-term memory:\n";
  state += jev_short_memory_edit_->toPlainText().trimmed();
  state += "\nRecent action history:\n";
  state += jev_local_recent_text_;
  request["state"] = state.toStdString();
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
  const int revision = visual_jev_revision_;
  const int task_epoch = jev_task_epoch_;
  connect(reply, &QNetworkReply::finished, this, [this, reply, snapshot, revision, task_epoch]() {
    visual_jev_request_active_ = false;
    updateVisualJevAvailability();
    const QByteArray response = reply->readAll();
    const auto network_error = reply->error();
    const QString network_message = reply->errorString();
    reply->deleteLater();
    if (revision != visual_jev_revision_ || task_epoch != jev_task_epoch_) {
      return;
    }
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
    QString selected_action;
    const Json::Value answers = result["answers"];
    for (const Json::Value & answer : answers) {
      const QString name = QString::fromStdString(
        answer.get("name", "").asString());
      const QString decision = QString::fromStdString(
        answer.get("decision", "").asString());
      if (name == "visual_jev_scene") {
        selected_action = decision;
      }
      lines << QString("判断：%1").arg(decision);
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
    QStringList allowed;
    for (const Json::Value & candidate : snapshot["candidates"]) {
      allowed << QString::fromStdString(candidate["id"].asString());
    }
    allowed << "turn left 15 degrees" << "turn right 15 degrees";
    if (allowed.contains(selected_action)) {
      visual_jev_selected_action_ = selected_action;
      visual_jev_decision_stamp_ns_ = snapshot["frame_stamp_ns"].asInt64();
    }
    updateVisualJevAvailability();
    refreshVisualJevHealth();
  });
}

void VlmApprovalPanel::executeVisualJevAction()
{
  if (visual_jev_selected_action_.isEmpty() || visual_jev_motion_active_ ||
    !manual_action_pending_id_.isEmpty() || visual_jev_request_active_)
  {
    return;
  }
  QString action = visual_jev_selected_action_;
  if (action == "turn left 15 degrees") {
    action = "TURN_LEFT";
  } else if (action == "turn right 15 degrees") {
    action = "TURN_RIGHT";
  }
  Json::Value command;
  command["command"] = "execute_manual_action";
  command["request_id"] = QUuid::createUuid().toString(QUuid::WithoutBraces).toStdString();
  command["action_id"] = action.toStdString();
  command["frame_stamp_ns"] = Json::Int64(visual_jev_decision_stamp_ns_);
  manual_action_pending_id_ = QString::fromStdString(command["request_id"].asString());
  visual_jev_selected_action_.clear();
  publishMissionCommand(command);
  visual_jev_status_label_->setText("正在提交动作…");
  updateVisualJevAvailability();
}

}  // namespace scan_planner
