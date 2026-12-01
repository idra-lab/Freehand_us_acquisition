#include "clarius_gui/clarius_imgui_viewer.hpp"

#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <future>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <limits>
#include <sstream>
#include <thread>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2/exceptions.h>
#include <yaml-cpp/yaml.h>

namespace {
std::string defaultAcquisitionsPath() {
  const char *home = std::getenv("HOME");
  if (!home || !*home) return "output";
  return std::string(home) + "/workspace/output";
}
} // namespace

ClariusImguiViewer::ClariusImguiViewer(const rclcpp::NodeOptions &options)
    : Node("clarius_imgui_viewer", options) {
  clarius_enabled_ = this->declare_parameter<bool>("start_clarius", true);
  recorder_.setClariusEnabled(clarius_enabled_);
  frame_topic_ =
      this->declare_parameter<std::string>("frame_topic", "/clarius/frame");
  force_sensor_topic_ = this->declare_parameter<std::string>(
      "force_sensor_topic", "/lbr/force_torque_broadcaster/wrench");
  force_sensor_enabled_ =
      this->declare_parameter<bool>("force_sensor_enabled", true);
  mocap_rigid_bodies_topic_ = this->declare_parameter<std::string>(
      "mocap_rigid_bodies_topic", "/rigid_bodies");
  probe_rigid_body_name_ =
      this->declare_parameter<std::string>("probe_rigid_body_name", "2");
  robot_base_rigid_body_name_ = this->declare_parameter<std::string>(
      "robot_base_rigid_body_name", "");
  phantom_rigid_body_name_ =
      this->declare_parameter<std::string>("phantom_rigid_body_name", "1");
  mocap_window_before_ms_ =
      this->declare_parameter<double>("mocap_window_before_ms", 16.666667);
  mocap_window_after_ms_ =
      this->declare_parameter<double>("mocap_window_after_ms", 16.666667);
  const double us_mocap_time_offset_ms =
      this->declare_parameter<double>("us_mocap_time_offset_ms", 0.0);
  const double clock_mapping_lower_quantile =
      this->declare_parameter<double>("clock_mapping_lower_quantile", 0.05);
  pause_recording_while_frozen_ = this->declare_parameter<bool>(
      "pause_recording_while_frozen", true);
  // Probe identity is operator configuration, not an SDK measurement.
  recorder_.setDeclaredProbeModel(
      this->declare_parameter<std::string>("declared_probe_model", "palhd3_linear"));
  recorder_.setDeclaredImagingParameters(
      "",
      this->declare_parameter<std::string>("declared_extended_fov", ""),
      this->declare_parameter<double>("declared_focus_depth_mm", -1.0),
      this->declare_parameter<double>("declared_overall_gain_percent", -1.0),
      this->declare_parameter<double>("declared_imaging_frequency_mhz", -1.0));
  output_root_ = this->declare_parameter<std::string>("dataset_output_root",
                                                      defaultAcquisitionsPath());
  operator_id_ = this->declare_parameter<int64_t>("operator_id", -1);
  if (operator_id_ < -1) {
    throw std::invalid_argument("operator_id must be a nonnegative integer or -1 for unknown");
  }
  transforms_config_path_ =
      this->declare_parameter<std::string>("transforms_config_path", "");
  offline_viewer_alignment_config_ =
      this->declare_parameter<std::string>(
          "offline_viewer_alignment_config", "");
  payload_mass_kg_ =
      this->declare_parameter<double>("payload_mass_kg", 0.5241267082);
  payload_com_m_ = this->declare_parameter<std::vector<double>>(
      "payload_com_in_force_sensor_frame_m",
      std::vector<double>{0.0005269181867, 0.000626105143, 0.08061243932});
  gravity_base_mps2_ = this->declare_parameter<std::vector<double>>(
      "gravity_in_gravity_frame_mps2",
      std::vector<double>{0.0, 0.0, -9.80665});
  force_bias_n_ = this->declare_parameter<std::vector<double>>(
      "force_bias_n", std::vector<double>{0.0, 0.0, 0.0});
  torque_bias_nm_ = this->declare_parameter<std::vector<double>>(
      "torque_bias_nm", std::vector<double>{0.0, 0.0, 0.0});
  probe_rigid_body_to_force_sensor_quaternion_xyzw_ =
      this->declare_parameter<std::vector<double>>(
          "probe_rigid_body_to_force_sensor_quaternion_xyzw",
          std::vector<double>{0.0, 0.0, 0.0, 1.0});
  probe_contact_normal_in_rigid_body_ =
      this->declare_parameter<std::vector<double>>(
          "probe_contact_normal_in_rigid_body",
          std::vector<double>{0.0, 1.0, 0.0});
  force_gravity_response_ = this->declare_parameter<std::vector<double>>(
      "force_gravity_response_n_per_mps2",
      std::vector<double>{payload_mass_kg_, 0.0, 0.0, 0.0, payload_mass_kg_, 0.0, 0.0, 0.0, payload_mass_kg_});
  force_startup_tare_ =
      this->declare_parameter<bool>("force_startup_tare", false);
  force_startup_tare_settle_s_ =
      this->declare_parameter<double>("force_startup_tare_settle_s", 2.0);
  force_startup_tare_samples_ =
      this->declare_parameter<int>("force_startup_tare_samples", 200);
  force_startup_tare_ready_ = !force_startup_tare_;
  if (force_startup_tare_ && (!force_sensor_enabled_ ||
      force_startup_tare_samples_ <= 0 || !std::isfinite(force_startup_tare_settle_s_) ||
      force_startup_tare_settle_s_ < 0)) {
    throw std::invalid_argument("Startup tare requires an enabled force sensor, positive sample count and nonnegative finite settling time");
  }
  if (force_startup_tare_) {
    reset_wrench_client_ = create_client<rokubimini_msgs::srv::ResetWrench>(
        "/bus0/ft_sensor0/reset_wrench");
    reset_wrench_timer_ = create_wall_timer(std::chrono::milliseconds(250), [this]() {
      if (!reset_wrench_future_.valid()) {
        if (std::chrono::steady_clock::now() < reset_wrench_retry_at_) return;
        if (!reset_wrench_client_->service_is_ready()) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
              "[STARTUP TARE] Waiting for /bus0/ft_sensor0/reset_wrench");
          return;
        }
        // Default-initialized Wrench has zero force and torque on every axis.
        auto request = std::make_shared<rokubimini_msgs::srv::ResetWrench::Request>();
        reset_wrench_future_ = reset_wrench_client_->async_send_request(request).future.share();
        reset_wrench_sent_at_ = std::chrono::steady_clock::now();
        ++reset_wrench_attempts_;
        RCLCPP_INFO(get_logger(), "[STARTUP TARE] Calling reset_wrench with zero desired wrench (attempt %d/3)", reset_wrench_attempts_);
        return;
      }
      if (reset_wrench_future_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        try {
          if (!reset_wrench_future_.get()->success) {
            if (reset_wrench_attempts_ < 3) {
              reset_wrench_future_ = {};
              reset_wrench_retry_at_ = std::chrono::steady_clock::now() + std::chrono::seconds(2);
              RCLCPP_WARN(get_logger(), "[STARTUP TARE] BOTA rejected reset; retrying in 2 s. Keep probe still and unloaded; inspect BOTA driver logs. Recording remains blocked.");
              return;
            }
            throw std::runtime_error("BOTA reset_wrench rejected all 3 attempts; check BOTA driver errors, sensor streaming and keep the probe still/unloaded");
          }
          reset_wrench_timer_->cancel();
          reset_wrench_complete_ = true;
          RCLCPP_INFO(get_logger(), "[STARTUP TARE] Sensor reset succeeded; settling and estimating post-reset gravity-aware bias");
        } catch (const std::exception &ex) {
          reset_wrench_timer_->cancel();
          force_startup_tare_failed_ = true;
          RCLCPP_ERROR(get_logger(), "[STARTUP TARE] %s; startup blocked", ex.what());
        }
      } else if (std::chrono::steady_clock::now() - reset_wrench_sent_at_ > std::chrono::seconds(60)) {
        reset_wrench_timer_->cancel();
        reset_wrench_client_->prune_pending_requests();
        force_startup_tare_failed_ = true;
        RCLCPP_ERROR(get_logger(), "[STARTUP TARE] reset_wrench response timed out after 60 s; startup blocked");
      }
    });
    RCLCPP_INFO(get_logger(), "[STARTUP TARE] Keep the probe still and unloaded. "
        "Waiting for BOTA and tracked probe orientation; the viewer opens only after tare is saved.");
  }
  depth_min_cm_ = this->declare_parameter<double>("depth_min_cm", 1.0);
  depth_max_cm_ = this->declare_parameter<double>("depth_max_cm", 40.0);
  depth_default_cm_ = this->declare_parameter<double>("depth_default_cm", 5.0);
  gain_min_percent_ = this->declare_parameter<double>("gain_min_percent", 0.0);
  gain_max_percent_ =
      this->declare_parameter<double>("gain_max_percent", 100.0);
  gain_default_percent_ =
      this->declare_parameter<double>("gain_default_percent", 50.0);

  // Ultrasound frames get their own group and a deeper history, for the same
  // reason mocap did.
  //
  // The wrapper published 2151 frames and the recorder saved 1498 of them
  // (output/session_20260807_114345_997): a 30% loss with reliable QoS, which
  // is not disk bound - the NVMe sustains 5 GB/s against the 61 MB/s written.
  // An rgba8 frame is 3.7 MB, so a ten-deep reliable history covers 0.4 s and
  // fragments across ~57 datagrams each; once the subscriber falls behind by
  // more than ten samples the older ones can no longer be retransmitted and are
  // lost for good.
  //
  // frameCallback only stores shared pointers and enqueues, so a dedicated
  // thread drains the history quickly, and 30 samples buffer ~1.8 s.
  frame_callback_group_ = this->create_callback_group(
      rclcpp::CallbackGroupType::MutuallyExclusive, false);
  rclcpp::SubscriptionOptions frame_options;
  frame_options.callback_group = frame_callback_group_;
  frame_subscription_ =
      this->create_subscription<clarius_ros2::msg::ClariusFrame>(
          frame_topic_, rclcpp::QoS(rclcpp::KeepLast(30)).reliable(),
          std::bind(&ClariusImguiViewer::frameCallback, this,
                    std::placeholders::_1),
          frame_options);
  imu_subscription_ =
      this->create_subscription<clarius_ros2::msg::ClariusImuData>(
          "/clarius/imu", rclcpp::QoS(rclcpp::KeepLast(100)).reliable(),
          std::bind(&ClariusImguiViewer::imuCallback, this,
                    std::placeholders::_1));
  if (force_sensor_enabled_) {
    force_subscription_ =
        this->create_subscription<geometry_msgs::msg::WrenchStamped>(
            force_sensor_topic_, rclcpp::SensorDataQoS(),
            std::bind(&ClariusImguiViewer::forceCallback, this,
                      std::placeholders::_1));
  }
  // Mocap is the highest-rate input and the one the calibration depends on, so
  // it gets its own callback group and a queue sized for its rate.
  //
  // With the default SensorDataQoS (best effort, keep last 5) on the shared
  // executor, a 120 Hz OptiTrack stream arrived at 16.4 Hz: measured on
  // output/session_20260807_111228_088, where the OptiTrack frame numbers
  // advanced by 7-8 between consecutive received samples while the recorder's
  // own queue dropped nothing. The messages never reached the callback,
  // because the executor was busy with multi-megabyte ultrasound frames and a
  // five-deep best-effort queue holds only 42 ms at that rate.
  //
  // Depth 512 buffers ~4 s, and the separate group lets a dedicated executor
  // thread drain it while frames are being written. enqueueMocap() and
  // recordingInputsPaused() both take their own locks, so running this
  // callback concurrently with the frame path is safe.
  mocap_callback_group_ = this->create_callback_group(
      rclcpp::CallbackGroupType::MutuallyExclusive, false);
  rclcpp::SubscriptionOptions mocap_options;
  mocap_options.callback_group = mocap_callback_group_;
  mocap_subscription_ =
      this->create_subscription<mocap4r2_msgs::msg::RigidBodies>(
          mocap_rigid_bodies_topic_, rclcpp::SensorDataQoS().keep_last(512),
          std::bind(&ClariusImguiViewer::mocapCallback, this,
                    std::placeholders::_1),
          mocap_options);
  freeze_state_subscription_ =
      this->create_subscription<std_msgs::msg::Bool>(
          "/clarius/freeze_state", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
          std::bind(&ClariusImguiViewer::freezeStateCallback, this,
                    std::placeholders::_1));
  clarius_status_subscription_ =
      this->create_subscription<std_msgs::msg::String>(
          "/clarius/status", rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
          std::bind(&ClariusImguiViewer::clariusStatusCallback, this,
                    std::placeholders::_1));

  freeze_client_ =
      this->create_client<std_srvs::srv::SetBool>("/enable_freeze");
  separate_overlays_client_ =
      this->create_client<std_srvs::srv::SetBool>(
          "/clarius/set_separate_overlays");
  bmode_client_ =
      this->create_client<std_srvs::srv::Trigger>("/clarius/set_bmode");
  strain_client_ =
      this->create_client<std_srvs::srv::Trigger>("/clarius/set_strain");
  depth_inc_client_ =
      this->create_client<std_srvs::srv::Trigger>("/clarius/depth_inc");
  depth_dec_client_ =
      this->create_client<std_srvs::srv::Trigger>("/clarius/depth_dec");
  gain_inc_client_ =
      this->create_client<std_srvs::srv::Trigger>("/clarius/gain_inc");
  gain_dec_client_ =
      this->create_client<std_srvs::srv::Trigger>("/clarius/gain_dec");
  auto_gain_client_ =
      this->create_client<std_srvs::srv::Trigger>("/clarius/auto_gain");
  reset_defaults_client_ =
      this->create_client<std_srvs::srv::Trigger>("/clarius/reset_defaults");
  set_depth_cm_client_ =
      this->create_client<clarius_ros2::srv::SetFloat64>(
          "/clarius/set_depth_cm");
  set_gain_percent_client_ =
      this->create_client<clarius_ros2::srv::SetFloat64>(
          "/clarius/set_gain_percent");
  request_raw_data_client_ =
      this->create_client<clarius_ros2::srv::RequestRawData>(
          "/clarius/request_raw_data");
  start_recording_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/start_recording",
      std::bind(&ClariusImguiViewer::startRecordingService, this,
                std::placeholders::_1, std::placeholders::_2));
  stop_recording_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/stop_recording",
      std::bind(&ClariusImguiViewer::stopRecordingService, this,
                std::placeholders::_1, std::placeholders::_2));
  recording_session_publisher_ = this->create_publisher<std_msgs::msg::String>(
      "/clarius/recording_session",
      rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local());
  std_msgs::msg::String idle_session;
  recording_session_publisher_->publish(idle_session);
  camera_capture_required_ = this->declare_parameter<bool>("camera_capture_required", false);
  const auto capture_status_topic = this->declare_parameter<std::string>(
      "camera_capture_status_topic", "/realsense/capture_status");
  if (camera_capture_required_) {
    camera_capture_subscription_ = this->create_subscription<std_msgs::msg::String>(
        capture_status_topic, rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(camera_capture_mutex_);
          camera_capture_status_ = msg->data;
          camera_capture_received_ = std::chrono::steady_clock::now();
        });
    camera_capture_watchdog_ = this->create_wall_timer(std::chrono::milliseconds(500), [this]() {
      const auto problem = cameraCaptureProblem();
      if (!problem.empty() && recorder_.status() == DatasetRecorder::Status::Recording) {
        const auto folder = recorder_.outputFolder();
        std::ofstream(folder + "/CAMERA_CAPTURE_FAILED") << problem << '\n';
        std::string message;
        stopRecording(message);
        RCLCPP_ERROR(get_logger(), "Acquisition stopped: %s", problem.c_str());
      }
    });
  }
  recorder_.setRawClient(request_raw_data_client_);
  recorder_.setMocapOptions(probe_rigid_body_name_,
                            robot_base_rigid_body_name_,
                            phantom_rigid_body_name_,
                            mocap_window_before_ms_,
                            mocap_window_after_ms_);
  recorder_.setTemporalSynchronizationOptions(
      us_mocap_time_offset_ms, clock_mapping_lower_quantile);
  recorder_.setFixedFpsEnabled(this->declare_parameter<bool>("fixed_fps", false));
  recorder_.setCalibrationSnapshotSources(offline_viewer_alignment_config_,
                                          transforms_config_path_);
  loadProbeTipCalibration();
  loadProbeCadGeometryCalibration();

  RCLCPP_INFO(this->get_logger(),
              "ImGui viewer and dataset recorder listening on atomic frame "
              "topic: %s",
              frame_topic_.c_str());
  RCLCPP_INFO(this->get_logger(), "Dataset force logger listening on topic: %s",
              force_sensor_topic_.c_str());
  RCLCPP_INFO(this->get_logger(), "Dataset mocap logger listening on topic: %s",
              mocap_rigid_bodies_topic_.c_str());
  if (probe_tip_offset_valid_) {
    RCLCPP_INFO(this->get_logger(),
                "Probe tip offset enabled in probe rigid body frame: "
                "[%.6f, %.6f, %.6f] m",
                probe_tip_offset_x_m_, probe_tip_offset_y_m_,
                probe_tip_offset_z_m_);
  }
  RCLCPP_INFO(this->get_logger(),
              "Recording services ready: /clarius/start_recording and "
              "/clarius/stop_recording");
}

void ClariusImguiViewer::clariusStatusCallback(
    const std_msgs::msg::String::ConstSharedPtr msg) {
  std::map<std::string, std::string> values;
  std::stringstream stream(msg->data);
  std::string field;
  while (std::getline(stream, field, ';')) {
    const auto begin = field.find_first_not_of(' ');
    if (begin == std::string::npos) continue;
    const auto equals = field.find('=', begin);
    if (equals == std::string::npos) continue;
    values[field.substr(begin, equals - begin)] = field.substr(equals + 1);
  }
  const auto number = [&values](const char *key) -> uint64_t {
    const auto found = values.find(key);
    if (found == values.end()) return 0;
    try { return std::stoull(found->second); }
    catch (...) { return 0; }
  };
  const auto mode = values.find("frame_buffer_mode");
  recorder_.setWrapperFrameStatus(
      mode == values.end() ? "unknown" : mode->second,
      number("frame_queue_size"), number("received_frame_count"),
      number("published_frame_count"), number("dropped_frames"),
      number("frozen_ignored_frame_count"));
}

void ClariusImguiViewer::loadProbeTipCalibration() {
  // The active Digital Traj fit is the sole source of RB-local tip geometry.
  std::ifstream input(offline_viewer_alignment_config_);
  if (!input) throw std::runtime_error("Cannot read active probe calibration: " + offline_viewer_alignment_config_);
  loaded_alignment_text_ = std::string(std::istreambuf_iterator<char>(input), {});
  const auto root = YAML::Load(loaded_alignment_text_);
  const auto tip = root["probe_tracking_point"]["point_in_probe_rigid_body_m"];
  const auto rpy = root["probe_stl_reference"]["rpy_rad"];
  if (!tip || !tip.IsSequence() || tip.size()!=3 || !rpy || !rpy.IsSequence() || rpy.size()!=3)
    throw std::runtime_error("Active calibration needs probe tip and CAD-to-RB rotation: " + offline_viewer_alignment_config_);
  for (size_t i=0;i<3;++i)
    if (!std::isfinite(tip[i].as<double>()) || !std::isfinite(rpy[i].as<double>()))
      throw std::runtime_error("Nonfinite active probe calibration");
  probe_tip_offset_x_m_=tip[0].as<double>();
  probe_tip_offset_y_m_=tip[1].as<double>();
  probe_tip_offset_z_m_=tip[2].as<double>();
  probe_tip_offset_valid_=true;
  recorder_.setProbeTipOffset(true,probe_tip_offset_x_m_,probe_tip_offset_y_m_,
                             probe_tip_offset_z_m_,offline_viewer_alignment_config_);
  RCLCPP_INFO(get_logger(),"Active saved fit: %s; tip RB [%.6f, %.6f, %.6f] m",
              offline_viewer_alignment_config_.c_str(),probe_tip_offset_x_m_,
              probe_tip_offset_y_m_,probe_tip_offset_z_m_);
}

void ClariusImguiViewer::loadProbeCadGeometryCalibration() {
  if (transforms_config_path_.empty()) {
    return;
  }
  try {
    const YAML::Node root = YAML::LoadFile(transforms_config_path_);
    const YAML::Node geometry = root["bota_mocap_orientation"];
    const YAML::Node alignment = YAML::Load(loaded_alignment_text_);
    const YAML::Node rpy = alignment["probe_stl_reference"]["rpy_rad"];
    const YAML::Node cad_normal = geometry["probe_contact_normal_in_cad"];
    const YAML::Node cad_sensor =
        geometry["probe_cad_to_force_sensor_quaternion_xyzw"];
    if (!rpy || !rpy.IsSequence() || rpy.size() != 3 || !cad_normal ||
        !cad_normal.IsSequence() || cad_normal.size() != 3 || !cad_sensor ||
        !cad_sensor.IsSequence() || cad_sensor.size() != 4) {
      RCLCPP_WARN(this->get_logger(),
                  "Incomplete CAD probe/BOTA geometry in %s; retaining "
                  "configured rigid-body values",
                  transforms_config_path_.c_str());
      return;
    }
    tf2::Matrix3x3 cad_to_rigid_body;
    cad_to_rigid_body.setRPY(rpy[0].as<double>(), rpy[1].as<double>(),
                             rpy[2].as<double>());
    tf2::Vector3 normal_cad(cad_normal[0].as<double>(),
                            cad_normal[1].as<double>(),
                            cad_normal[2].as<double>());
    if (normal_cad.length2() < 1e-12) {
      throw std::runtime_error("probe CAD contact normal cannot be zero");
    }
    const tf2::Vector3 normal_rb =
        (cad_to_rigid_body * normal_cad).normalized();
    probe_contact_normal_in_rigid_body_ =
        {normal_rb.x(), normal_rb.y(), normal_rb.z()};

    // Both stored rotations are geometry-local and reusable.  If the marker
    // rigid body is recreated, only CAD->RB changes; BOTA remains fixed to CAD.
    tf2::Quaternion q_cad_sensor(cad_sensor[0].as<double>(),
                                 cad_sensor[1].as<double>(),
                                 cad_sensor[2].as<double>(),
                                 cad_sensor[3].as<double>());
    if (q_cad_sensor.length2() < 1e-12) {
      throw std::runtime_error("probe CAD-to-force-sensor quaternion is zero");
    }
    q_cad_sensor.normalize();
    tf2::Quaternion q_rigid_body_cad;
    cad_to_rigid_body.getRotation(q_rigid_body_cad);
    q_rigid_body_cad.normalize();
    const tf2::Quaternion q_rigid_body_sensor =
        q_rigid_body_cad * q_cad_sensor;
    probe_rigid_body_to_force_sensor_quaternion_xyzw_ = {
        q_rigid_body_sensor.x(), q_rigid_body_sensor.y(),
        q_rigid_body_sensor.z(), q_rigid_body_sensor.w()};
    RCLCPP_INFO(this->get_logger(),
                "Probe geometry composed from CAD calibration: normal RB "
                "[%.6f, %.6f, %.6f], RB->BOTA q [%.6f, %.6f, %.6f, %.6f]",
                normal_rb.x(), normal_rb.y(), normal_rb.z(),
                q_rigid_body_sensor.x(), q_rigid_body_sensor.y(),
                q_rigid_body_sensor.z(), q_rigid_body_sensor.w());
  } catch (const std::exception &exc) {
    RCLCPP_WARN(this->get_logger(),
                "Could not compose probe/BOTA CAD calibration in %s: %s; "
                "retaining configured rigid-body values",
                transforms_config_path_.c_str(), exc.what());
  }
}

bool ClariusImguiViewer::consumeBmodeFrame(ViewerFrame &frame) {
  std::lock_guard<std::mutex> lock(frame_mutex_);
  if (!new_bmode_frame_) {
    return false;
  }

  frame = latest_bmode_frame_;
  new_bmode_frame_ = false;
  return true;
}

bool ClariusImguiViewer::consumeOverlayFrame(ViewerFrame &frame) {
  std::lock_guard<std::mutex> lock(frame_mutex_);
  if (!new_overlay_frame_) {
    return false;
  }

  frame = latest_overlay_frame_;
  new_overlay_frame_ = false;
  return true;
}

uint64_t ClariusImguiViewer::frameCount() const { return frame_count_.load(); }

std::vector<ClariusImguiViewer::ForcePlotSample>
ClariusImguiViewer::forcePlotSamples(bool compensated) const {
  std::lock_guard<std::mutex> lock(force_mutex_);
  const auto &samples = compensated ? compensated_force_plot_samples_ : force_plot_samples_;
  return {samples.begin(), samples.end()};
}

ClariusImguiViewer::ForceState ClariusImguiViewer::forceState(bool compensated) const {
  std::lock_guard<std::mutex> lock(force_mutex_);
  ForceState state;
  state.topic = force_sensor_topic_;
  state.has_data = has_force_data_;
  state.sample_count = force_sample_count_;
  if (!has_force_data_) {
    return state;
  }

  const auto now = this->now();
  const double total_elapsed = (last_force_receive_time_ -
                                first_force_receive_time_)
                                   .seconds();
  state.age_seconds = (now - last_force_receive_time_).seconds();
  state.fresh = state.age_seconds < 1.0;
  if (total_elapsed > 0.0 && force_sample_count_ > 1) {
    state.hz = static_cast<double>(force_sample_count_ - 1) / total_elapsed;
  }
  const auto &display_force = compensated ? latest_compensated_force_ : latest_force_;
  state.compensation_status = latest_compensation_status_;
  state.frame_id = display_force.header.frame_id;
  state.force_x = display_force.wrench.force.x;
  state.force_y = display_force.wrench.force.y;
  state.force_z = display_force.wrench.force.z;
  state.force_norm =
      std::sqrt(state.force_x * state.force_x +
                state.force_y * state.force_y +
                state.force_z * state.force_z);
  state.torque_x = display_force.wrench.torque.x;
  state.torque_y = display_force.wrench.torque.y;
  state.torque_z = display_force.wrench.torque.z;
  return state;
}

void ClariusImguiViewer::sendTrigger(
    const rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr &client,
    const char *label) {
  if (!client->service_is_ready()) {
    RCLCPP_WARN(this->get_logger(), "Service not ready: %s", label);
    return;
  }

  client->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
}

void ClariusImguiViewer::sendSetBool(
    const rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr &client,
    bool value, const char *label) {
  if (!client->service_is_ready()) {
    RCLCPP_WARN(this->get_logger(), "Service not ready: %s", label);
    return;
  }

  auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
  request->data = value;
  client->async_send_request(request);
}

void ClariusImguiViewer::sendSetFloat64(
    const rclcpp::Client<clarius_ros2::srv::SetFloat64>::SharedPtr &client,
    double value, const char *label) {
  if (!client->service_is_ready()) {
    RCLCPP_WARN(this->get_logger(), "Service not ready: %s", label);
    return;
  }

  auto request = std::make_shared<clarius_ros2::srv::SetFloat64::Request>();
  request->value = value;
  client->async_send_request(request);
}

void ClariusImguiViewer::setBMode() { sendTrigger(bmode_client_, "BMode"); }
void ClariusImguiViewer::setStrain() {
  sendTrigger(strain_client_, "Strain");
}
void ClariusImguiViewer::depthInc() {
  sendTrigger(depth_inc_client_, "DepthInc");
}
void ClariusImguiViewer::depthDec() {
  sendTrigger(depth_dec_client_, "DepthDec");
}
void ClariusImguiViewer::gainInc() { sendTrigger(gain_inc_client_, "GainInc"); }
void ClariusImguiViewer::gainDec() { sendTrigger(gain_dec_client_, "GainDec"); }
void ClariusImguiViewer::autoGain() {
  sendTrigger(auto_gain_client_, "AutoGain");
}
void ClariusImguiViewer::resetDefaults() {
  sendTrigger(reset_defaults_client_, "ResetDefaults");
}
void ClariusImguiViewer::setDepthCm(double value) {
  sendSetFloat64(set_depth_cm_client_, value, "SetDepth");
}
void ClariusImguiViewer::setGainPercent(double value) {
  sendSetFloat64(set_gain_percent_client_, value, "SetGain");
}
void ClariusImguiViewer::freeze() {
  sendSetBool(freeze_client_, true, "Freeze");
}
void ClariusImguiViewer::unfreeze() {
  sendSetBool(freeze_client_, false, "Unfreeze");
}
void ClariusImguiViewer::setSeparateOverlays(bool enabled) {
  sendSetBool(separate_overlays_client_, enabled, "SeparateOverlays");
}

void ClariusImguiViewer::setAcquisitionOptions(
    const std::string &requested_raw_mode, bool hardware_sync_requested) {
  recorder_.setAcquisitionOptions(requested_raw_mode, hardware_sync_requested);
}

void ClariusImguiViewer::toggleRecording() {
  std::string message;
  if (recorder_.status() == DatasetRecorder::Status::Recording) {
    stopRecording(message);
  } else if (recorder_.status() != DatasetRecorder::Status::Saving) {
    startRecording(message);
  }
}

std::string ClariusImguiViewer::cameraCaptureProblem() {
  if (!camera_capture_required_) return {};
  std::lock_guard<std::mutex> lock(camera_capture_mutex_);
  if (std::chrono::steady_clock::now()-camera_capture_received_ > std::chrono::seconds(3))
    return "Camera capture verification is missing or stale; recording blocked.";
  return camera_capture_status_ == "ready" ? std::string{} : camera_capture_status_;
}

bool ClariusImguiViewer::startRecording(std::string &message) {
  if (recorder_.status() == DatasetRecorder::Status::Recording) {
    message = "Dataset recording is already active.";
    return true;
  }
  if (recorder_.status() == DatasetRecorder::Status::Saving) {
    message = "Dataset recorder is still saving the previous session.";
    return false;
  }
  message = cameraCaptureProblem();
  if (!message.empty()) return false;
  if (!startupTareReady()) {
    message = "Startup force tare has not been saved; recording is blocked.";
    return false;
  }
  std::ifstream calibration(offline_viewer_alignment_config_);
  const std::string current(std::istreambuf_iterator<char>(calibration), {});
  if (!calibration || current != loaded_alignment_text_) {
    message = "Active calibration changed after launch. Restart acquisition to load the saved fit before recording.";
    return false;
  }
  session_tare_saved_ = false;
  const bool ok = recorder_.start(output_root_, operator_id_);
  if (ok && force_startup_tare_) {
    std::string path;
    if (!recorder_.saveForceTare(
            {force_bias_n_[0], force_bias_n_[1], force_bias_n_[2]},
            {torque_bias_nm_[0], torque_bias_nm_[1], torque_bias_nm_[2]},
            force_startup_tare_count_, path)) {
      recorder_.stopAndSave();
      message = "Could not save startup tare into session; recording is blocked.";
      RCLCPP_ERROR(get_logger(), "%s", message.c_str());
      return false;
    }
  }
  session_tare_saved_ = ok;
  if (ok) {
    std_msgs::msg::String session;
    session.data = recorder_.outputFolder();
    recording_session_publisher_->publish(session);
  }
  message = ok ? "Started dataset recording." : "Could not start recording.";
  return ok;
}

bool ClariusImguiViewer::stopRecording(std::string &message) {
  if (recorder_.status() != DatasetRecorder::Status::Recording) {
    message = "Dataset recorder is not currently recording.";
    return false;
  }
  recorder_.stopAndSave();
  std_msgs::msg::String idle_session;
  recording_session_publisher_->publish(idle_session);
  message = "Stopped dataset recording and started saving.";
  return true;
}

void ClariusImguiViewer::startRecordingService(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  response->success = startRecording(response->message);
}

void ClariusImguiViewer::stopRecordingService(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  response->success = stopRecording(response->message);
}

DatasetRecorder &ClariusImguiViewer::recorder() { return recorder_; }
double ClariusImguiViewer::depthMinCm() const { return depth_min_cm_; }
double ClariusImguiViewer::depthMaxCm() const { return depth_max_cm_; }
double ClariusImguiViewer::depthDefaultCm() const { return depth_default_cm_; }
double ClariusImguiViewer::gainMinPercent() const { return gain_min_percent_; }
double ClariusImguiViewer::gainMaxPercent() const { return gain_max_percent_; }
double ClariusImguiViewer::gainDefaultPercent() const {
  return gain_default_percent_;
}

void ClariusImguiViewer::frameCallback(
    const clarius_ros2::msg::ClariusFrame::ConstSharedPtr msg) {
  if (!clarius_enabled_) return;
  const auto image = std::shared_ptr<const sensor_msgs::msg::Image>(
      msg, &msg->image);
  const auto metadata =
      std::shared_ptr<const clarius_ros2::msg::ClariusFrameMetadata>(
          msg, &msg->metadata);
  if (image->width == 0 || image->height == 0 || image->data.empty()) {
    return;
  }

  if (!isSupportedImage(*image)) {
    RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "Unsupported image encoding for ImGui viewer: %s",
        image->encoding.c_str());
    return;
  }

  std::lock_guard<std::mutex> lock(frame_mutex_);
  if (image->header.stamp != metadata->header.stamp) {
    RCLCPP_ERROR_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "Rejected atomic Clarius frame with mismatched image/metadata stamp");
    return;
  }
  if (image->width != metadata->width || image->height != metadata->height ||
      image->encoding != metadata->encoding) {
    RCLCPP_ERROR_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "Rejected atomic Clarius frame with inconsistent image metadata");
    return;
  }

  ViewerFrame frame;
  frame.image = image;
  frame.metadata = metadata;
  frame.frame_count = ++frame_count_;

  if (recorder_.isRecording()) {
    if (!recordingInputsPaused() && recordingDatasetReady()) {
      recorder_.enqueue(makeFramePacket(frame.image, frame.metadata));
    }
  }

  if (metadata->overlay != 0) {
    latest_overlay_frame_ = frame;
    new_overlay_frame_ = true;
  } else {
    latest_bmode_frame_ = frame;
    new_bmode_frame_ = true;
  }
}

void ClariusImguiViewer::imuCallback(
    const clarius_ros2::msg::ClariusImuData::ConstSharedPtr msg) {
  if (!clarius_enabled_) return;
  if (recordingInputsPaused() || !recordingDatasetReady()) {
    return;
  }
  recorder_.enqueueImu(msg);
}

void ClariusImguiViewer::mocapCallback(
    const mocap4r2_msgs::msg::RigidBodies::ConstSharedPtr msg) {
  for (const auto &rigid_body : msg->rigidbodies) {
    if (rigid_body.rigid_body_name == probe_rigid_body_name_) {
      std::lock_guard<std::mutex> lock(mocap_orientation_mutex_);
      probe_rigid_body_qx_ = rigid_body.pose.orientation.x;
      probe_rigid_body_qy_ = rigid_body.pose.orientation.y;
      probe_rigid_body_qz_ = rigid_body.pose.orientation.z;
      probe_rigid_body_qw_ = rigid_body.pose.orientation.w;
      probe_rigid_body_receive_time_ = this->now();
      has_probe_rigid_body_orientation_ = true;
      break;
    }
  }
  if (recordingInputsPaused() || !recordingDatasetReady()) {
    return;
  }
  recorder_.enqueueMocap(msg, this->now());
}

void ClariusImguiViewer::freezeStateCallback(
    const std_msgs::msg::Bool::ConstSharedPtr msg) {
  const bool current_state = msg->data;
  {
    std::lock_guard<std::mutex> lock(freeze_state_mutex_);
    last_freeze_state_known_ = true;
    last_freeze_state_ = current_state;
  }

  if (recorder_.isRecording() && pause_recording_while_frozen_) {
    RCLCPP_INFO(this->get_logger(), current_state
                                      ? "Freeze detected; pausing dataset input."
                                      : "Unfreeze detected; resuming dataset input.");
  }
}

void ClariusImguiViewer::finishStartupTare() {
  // Called only from the force callback, before publishing readiness.
  const double inv_count = 1.0 / force_startup_tare_count_;
  force_bias_n_ = {force_startup_tare_sum_[0] * inv_count,
                   force_startup_tare_sum_[1] * inv_count,
                   force_startup_tare_sum_[2] * inv_count};
  torque_bias_nm_ = {force_startup_tare_sum_[3] * inv_count,
                     force_startup_tare_sum_[4] * inv_count,
                     force_startup_tare_sum_[5] * inv_count};
  try {
    const auto directory = std::filesystem::path(output_root_) / "force_tares";
    std::filesystem::create_directories(directory);
    const auto path = directory / ("startup_tare_" +
        std::to_string(this->now().nanoseconds()) + ".yaml");
    const auto temporary = path.string() + ".tmp";
    std::ofstream out(temporary);
    out << std::setprecision(17)
        << "schema_version: 1\nmethod: gravity_aware_before_viewer\n"
        << "sample_count: " << force_startup_tare_count_ << "\n"
        << "force_bias_n: [" << force_bias_n_[0] << ", " << force_bias_n_[1]
        << ", " << force_bias_n_[2] << "]\n"
        << "torque_bias_nm: [" << torque_bias_nm_[0] << ", "
        << torque_bias_nm_[1] << ", " << torque_bias_nm_[2] << "]\n";
    out.close();
    if (!out) throw std::runtime_error("could not write " + temporary);
    std::filesystem::rename(temporary, path);
    startup_tare_path_ = path.string();
    force_startup_tare_ready_ = true;
    RCLCPP_INFO(get_logger(), "[TARE READY] Saved %d samples to %s. "
        "%s "
        "This tare is reused until the application is restarted.",
        force_startup_tare_count_, startup_tare_path_.c_str(),
        clarius_enabled_ ? "Viewer ready: freeze, press Space, then unfreeze to record."
                         : "Clarius disabled: press Space or Start Recording to record sensors.");
  } catch (const std::exception &ex) {
    force_startup_tare_failed_ = true;
    RCLCPP_ERROR(get_logger(), "Startup tare could not be saved: %s. Restart after fixing the output path.", ex.what());
  }
}

bool ClariusImguiViewer::recordingInputsPaused() const {
  if (!clarius_enabled_) return false;
  if (!pause_recording_while_frozen_ && !force_startup_tare_) {
    return false;
  }
  std::lock_guard<std::mutex> lock(freeze_state_mutex_);
  return (force_startup_tare_ && !last_freeze_state_known_) ||
         (last_freeze_state_known_ && last_freeze_state_);
}

bool ClariusImguiViewer::recordingDatasetReady() {
  if (!force_startup_tare_) {
    return true;
  }
  {
    std::lock_guard<std::mutex> lock(force_startup_tare_mutex_);
    if (!force_startup_tare_ready_ || !session_tare_saved_) {
      return false;
    }
  }
  if (!clarius_enabled_) return true;
  // Startup calibration is separate; dataset input still requires unfreeze.
  std::lock_guard<std::mutex> lock(freeze_state_mutex_);
  return last_freeze_state_known_ && !last_freeze_state_;
}

DatasetRecorder::FramePacket ClariusImguiViewer::makeFramePacket(
    const sensor_msgs::msg::Image::ConstSharedPtr &image,
    const clarius_ros2::msg::ClariusFrameMetadata::ConstSharedPtr &metadata) {
  DatasetRecorder::FramePacket packet;
  packet.image = image;
  packet.metadata = metadata;
  if (force_startup_tare_) {
    std::lock_guard<std::mutex> lock(force_startup_tare_mutex_);
    packet.dataset_valid = force_startup_tare_ready_;
  }
  if (!image) {
    return packet;
  }

  return packet;
}

DatasetRecorder::ForcePacket ClariusImguiViewer::makeForcePacket(
    const geometry_msgs::msg::WrenchStamped::ConstSharedPtr &msg,
    const rclcpp::Time &received_time) {
  DatasetRecorder::ForcePacket packet;
  packet.wrench = msg;
  packet.received_time = received_time;
  packet.payload_mass_kg = payload_mass_kg_;
  packet.compensation_status = "ok";

  const auto value_or_zero = [](const std::vector<double> &values,
                                const size_t index) -> double {
    return index < values.size() ? values[index] : 0.0;
  };

  packet.com_x_m = value_or_zero(payload_com_m_, 0);
  packet.com_y_m = value_or_zero(payload_com_m_, 1);
  packet.com_z_m = value_or_zero(payload_com_m_, 2);
  packet.bias_force_x_n = value_or_zero(force_bias_n_, 0);
  packet.bias_force_y_n = value_or_zero(force_bias_n_, 1);
  packet.bias_force_z_n = value_or_zero(force_bias_n_, 2);
  packet.bias_torque_x_nm = value_or_zero(torque_bias_nm_, 0);
  packet.bias_torque_y_nm = value_or_zero(torque_bias_nm_, 1);
  packet.bias_torque_z_nm = value_or_zero(torque_bias_nm_, 2);
  packet.probe_sensor_qx =
      value_or_zero(probe_rigid_body_to_force_sensor_quaternion_xyzw_, 0);
  packet.probe_sensor_qy =
      value_or_zero(probe_rigid_body_to_force_sensor_quaternion_xyzw_, 1);
  packet.probe_sensor_qz =
      value_or_zero(probe_rigid_body_to_force_sensor_quaternion_xyzw_, 2);
  packet.probe_sensor_qw =
      value_or_zero(probe_rigid_body_to_force_sensor_quaternion_xyzw_, 3);
  packet.probe_normal_x =
      value_or_zero(probe_contact_normal_in_rigid_body_, 0);
  packet.probe_normal_y =
      value_or_zero(probe_contact_normal_in_rigid_body_, 1);
  packet.probe_normal_z =
      value_or_zero(probe_contact_normal_in_rigid_body_, 2);

  try {
    if (msg->header.frame_id != "ft_sensor0_wrench") {
      throw tf2::TransformException("expected wrench frame ft_sensor0_wrench");
    }
    const tf2::Vector3 gravity_in_base(
        value_or_zero(gravity_base_mps2_, 0),
        value_or_zero(gravity_base_mps2_, 1),
        value_or_zero(gravity_base_mps2_, 2));
    tf2::Quaternion q_world_probe;
    rclcpp::Time orientation_receive_time;
    {
      std::lock_guard<std::mutex> lock(mocap_orientation_mutex_);
      if (!has_probe_rigid_body_orientation_) {
        throw tf2::TransformException(
            "no pose received for probe rigid body " + probe_rigid_body_name_);
      }
      q_world_probe = tf2::Quaternion(
          probe_rigid_body_qx_, probe_rigid_body_qy_,
          probe_rigid_body_qz_, probe_rigid_body_qw_);
      orientation_receive_time = probe_rigid_body_receive_time_;
    }
    const double pose_age = (received_time - orientation_receive_time).seconds();
    if (pose_age > 0.1 || pose_age < -0.1) {
      throw tf2::TransformException("probe rigid-body pose is stale");
    }
    if (probe_rigid_body_to_force_sensor_quaternion_xyzw_.size() != 4) {
      throw tf2::TransformException(
          "probe-to-force-sensor quaternion must contain four values");
    }
    tf2::Quaternion q_probe_sensor_gravity(
        probe_rigid_body_to_force_sensor_quaternion_xyzw_[0],
        probe_rigid_body_to_force_sensor_quaternion_xyzw_[1],
        probe_rigid_body_to_force_sensor_quaternion_xyzw_[2],
        probe_rigid_body_to_force_sensor_quaternion_xyzw_[3]);
    if (!std::isfinite(q_world_probe.length2()) || q_world_probe.length2() < 1e-12 ||
        !std::isfinite(q_probe_sensor_gravity.length2()) || q_probe_sensor_gravity.length2() < 1e-12) {
      throw tf2::TransformException("invalid probe or sensor orientation");
    }
    q_world_probe.normalize();
    q_probe_sensor_gravity.normalize();
    const tf2::Quaternion q_world_sensor =
        q_world_probe * q_probe_sensor_gravity;
    const tf2::Vector3 gravity_in_sensor =
        tf2::Matrix3x3(q_world_sensor).transpose() * gravity_in_base;
    packet.compensation_status = "ok:mocap_rb=" + probe_rigid_body_name_;

    packet.gravity_x_mps2 = gravity_in_sensor.x();
    packet.gravity_y_mps2 = gravity_in_sensor.y();
    packet.gravity_z_mps2 = gravity_in_sensor.z();
    if (force_gravity_response_.size() != 9) {
      throw tf2::TransformException(
          "force gravity response matrix must contain nine values");
    }
    packet.gravity_force_x_n =
        force_gravity_response_[0] * packet.gravity_x_mps2 +
        force_gravity_response_[1] * packet.gravity_y_mps2 +
        force_gravity_response_[2] * packet.gravity_z_mps2;
    packet.gravity_force_y_n =
        force_gravity_response_[3] * packet.gravity_x_mps2 +
        force_gravity_response_[4] * packet.gravity_y_mps2 +
        force_gravity_response_[5] * packet.gravity_z_mps2;
    packet.gravity_force_z_n =
        force_gravity_response_[6] * packet.gravity_x_mps2 +
        force_gravity_response_[7] * packet.gravity_y_mps2 +
        force_gravity_response_[8] * packet.gravity_z_mps2;

    const tf2::Vector3 r_com(packet.com_x_m, packet.com_y_m, packet.com_z_m);
    // Torque remains the physical r x (m*g). The fitted response matrix only
    // models the sensor's measured force response.
    const tf2::Vector3 force_g(payload_mass_kg_ * packet.gravity_x_mps2,
                               payload_mass_kg_ * packet.gravity_y_mps2,
                               payload_mass_kg_ * packet.gravity_z_mps2);
    const tf2::Vector3 torque_g = r_com.cross(force_g);
    packet.gravity_torque_x_nm = torque_g.x();
    packet.gravity_torque_y_nm = torque_g.y();
    packet.gravity_torque_z_nm = torque_g.z();

    packet.contact_force_x_n = msg->wrench.force.x - packet.bias_force_x_n -
                               packet.gravity_force_x_n;
    packet.contact_force_y_n = msg->wrench.force.y - packet.bias_force_y_n -
                               packet.gravity_force_y_n;
    packet.contact_force_z_n = msg->wrench.force.z - packet.bias_force_z_n -
                               packet.gravity_force_z_n;
    packet.contact_torque_x_nm = msg->wrench.torque.x -
                                 packet.bias_torque_x_nm -
                                 packet.gravity_torque_x_nm;
    packet.contact_torque_y_nm = msg->wrench.torque.y -
                                 packet.bias_torque_y_nm -
                                 packet.gravity_torque_y_nm;
    packet.contact_torque_z_nm = msg->wrench.torque.z -
                                 packet.bias_torque_z_nm -
                                 packet.gravity_torque_z_nm;

    // q_probe_sensor is the orientation of the BOTA sensor frame expressed
    // in the OptiTrack probe rigid-body frame. It therefore rotates vector
    // components from sensor coordinates into probe coordinates. Rotation
    // preserves the wrench origin; no torque translation is applied here.
    if (probe_rigid_body_to_force_sensor_quaternion_xyzw_.size() != 4) {
      throw tf2::TransformException(
          "probe-to-force-sensor quaternion must contain four values");
    }
    tf2::Quaternion q_probe_sensor(
        probe_rigid_body_to_force_sensor_quaternion_xyzw_[0],
        probe_rigid_body_to_force_sensor_quaternion_xyzw_[1],
        probe_rigid_body_to_force_sensor_quaternion_xyzw_[2],
        probe_rigid_body_to_force_sensor_quaternion_xyzw_[3]);
    q_probe_sensor.normalize();
    const tf2::Matrix3x3 rotation_probe_sensor(q_probe_sensor);
    const tf2::Vector3 force_probe = rotation_probe_sensor * tf2::Vector3(
        packet.contact_force_x_n, packet.contact_force_y_n,
        packet.contact_force_z_n);
    const tf2::Vector3 torque_probe = rotation_probe_sensor * tf2::Vector3(
        packet.contact_torque_x_nm, packet.contact_torque_y_nm,
        packet.contact_torque_z_nm);
    packet.probe_contact_force_x_n = force_probe.x();
    packet.probe_contact_force_y_n = force_probe.y();
    packet.probe_contact_force_z_n = force_probe.z();
    packet.probe_contact_torque_x_nm = torque_probe.x();
    packet.probe_contact_torque_y_nm = torque_probe.y();
    packet.probe_contact_torque_z_nm = torque_probe.z();

    if (probe_contact_normal_in_rigid_body_.size() != 3) {
      throw tf2::TransformException(
          "probe contact normal must contain three values");
    }
    tf2::Vector3 probe_normal(
        probe_contact_normal_in_rigid_body_[0],
        probe_contact_normal_in_rigid_body_[1],
        probe_contact_normal_in_rigid_body_[2]);
    if (probe_normal.length2() < 1e-12) {
      throw tf2::TransformException("probe contact normal cannot be zero");
    }
    probe_normal.normalize();
    packet.probe_normal_force_n = force_probe.dot(probe_normal);
    packet.probe_tangential_force_n =
        (force_probe - packet.probe_normal_force_n * probe_normal).length();
    packet.compensation_valid = true;
  } catch (const tf2::TransformException &ex) {
    packet.compensation_valid = false;
    packet.compensation_status = ex.what();
    packet.contact_force_x_n = msg->wrench.force.x - packet.bias_force_x_n;
    packet.contact_force_y_n = msg->wrench.force.y - packet.bias_force_y_n;
    packet.contact_force_z_n = msg->wrench.force.z - packet.bias_force_z_n;
    packet.contact_torque_x_nm =
        msg->wrench.torque.x - packet.bias_torque_x_nm;
    packet.contact_torque_y_nm =
        msg->wrench.torque.y - packet.bias_torque_y_nm;
    packet.contact_torque_z_nm =
        msg->wrench.torque.z - packet.bias_torque_z_nm;
  }

  return packet;
}

void ClariusImguiViewer::forceCallback(
    const geometry_msgs::msg::WrenchStamped::ConstSharedPtr msg) {
  const auto now = this->now();
  const auto packet = makeForcePacket(msg, now);
  const bool ready = !force_startup_tare_ || startupTareReady();
  const bool valid = ready && packet.compensation_valid;
  const double missing = std::numeric_limits<double>::quiet_NaN();
  {
    std::lock_guard<std::mutex> lock(force_mutex_);
    latest_force_ = *msg;
    latest_compensated_force_ = *msg;
    latest_compensated_force_.wrench.force.x = valid ? packet.contact_force_x_n : missing;
    latest_compensated_force_.wrench.force.y = valid ? packet.contact_force_y_n : missing;
    latest_compensated_force_.wrench.force.z = valid ? packet.contact_force_z_n : missing;
    latest_compensated_force_.wrench.torque.x = valid ? packet.contact_torque_x_nm : missing;
    latest_compensated_force_.wrench.torque.y = valid ? packet.contact_torque_y_nm : missing;
    latest_compensated_force_.wrench.torque.z = valid ? packet.contact_torque_z_nm : missing;
    latest_compensation_status_ = ready ? packet.compensation_status : "Waiting for startup tare";
    const double plot_time = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    force_plot_samples_.push_back({plot_time,
        {msg->wrench.force.x, msg->wrench.force.y, msg->wrench.force.z}});
    compensated_force_plot_samples_.push_back({plot_time,
        {latest_compensated_force_.wrench.force.x, latest_compensated_force_.wrench.force.y,
         latest_compensated_force_.wrench.force.z}});
    // Bound memory even if the sensor publishes faster than expected.
    while (!force_plot_samples_.empty() &&
           (force_plot_samples_.front().time < plot_time - 30.0 ||
            force_plot_samples_.size() > 60000)) {
      force_plot_samples_.pop_front();
      compensated_force_plot_samples_.pop_front();
    }
    if (!has_force_data_) {
      first_force_receive_time_ = now;
      has_force_data_ = true;
    }
    last_force_receive_time_ = now;
    ++force_sample_count_;
  }
  if (force_startup_tare_ && !startupTareReady()) {
    if (startupTareFailed() || !reset_wrench_complete_) return;
    const std::array<double, 6> residual{
        msg->wrench.force.x - packet.gravity_force_x_n,
        msg->wrench.force.y - packet.gravity_force_y_n,
        msg->wrench.force.z - packet.gravity_force_z_n,
        msg->wrench.torque.x - packet.gravity_torque_x_nm,
        msg->wrench.torque.y - packet.gravity_torque_y_nm,
        msg->wrench.torque.z - packet.gravity_torque_z_nm};
    const bool finite = std::all_of(residual.begin(), residual.end(),
                                   [](double v) { return std::isfinite(v); });
    if (!packet.compensation_valid || !finite) {
      force_startup_tare_started_ = false;
      force_startup_tare_count_ = 0;
      force_startup_tare_sum_ = {};
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "[STARTUP TARE] Waiting for valid force and pose: %s",
          finite ? packet.compensation_status.c_str() : "nonfinite wrench");
      return;
    }
    if (force_startup_tare_started_ &&
        ((now - last_tare_sample_time_).seconds() > 0.1 ||
         (now - last_tare_sample_time_).seconds() < 0)) {
      force_startup_tare_started_ = false;
    }
    last_tare_sample_time_ = now;
    if (!force_startup_tare_started_) {
      force_startup_tare_started_ = true;
      force_startup_tare_start_time_ = now;
      force_startup_tare_count_ = 0;
      force_startup_tare_sum_ = {};
    }
    if ((now - force_startup_tare_start_time_).seconds() < force_startup_tare_settle_s_)
      return;
    for (size_t i = 0; i < residual.size(); ++i)
      force_startup_tare_sum_[i] += residual[i];
    if (++force_startup_tare_count_ >= force_startup_tare_samples_)
      finishStartupTare();
    return;
  }
  if (recordingInputsPaused() || !recordingDatasetReady()) return;
  recorder_.enqueueForce(packet);
}

bool ClariusImguiViewer::isSupportedImage(
    const sensor_msgs::msg::Image &msg) const {
  if (msg.data.size() < static_cast<size_t>(msg.step) * msg.height) {
    return false;
  }

  return msg.encoding == "mono8" || msg.encoding == "rgba8";
}
