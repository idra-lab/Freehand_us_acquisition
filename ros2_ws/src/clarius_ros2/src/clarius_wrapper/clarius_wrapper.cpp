#include "clarius_wrapper/clarius_wrapper.hpp"
#include "clarius_wrapper/clarius_wrapper_state.hpp"
#include "clarius_wrapper/cast_app.h"

#include <fstream>
#include <sstream>

namespace {
double requested_max_frame_rate_hz = 30.0;
double requested_speed_of_sound_m_s = 0.0;

std::string jsonEscape(const std::string &value) {
  std::string escaped;
  escaped.reserve(value.size());
  for (const char c : value) {
    switch (c) {
    case '"':
      escaped += "\\\"";
      break;
    case '\\':
      escaped += "\\\\";
      break;
    case '\n':
      escaped += "\\n";
      break;
    case '\r':
      escaped += "\\r";
      break;
    case '\t':
      escaped += "\\t";
      break;
    default:
      escaped += c;
      break;
    }
  }
  return escaped;
}

std::string readTextFile(const std::string &path) {
  std::ifstream file(path);
  if (!file) {
    return "";
  }

  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

// castProbeInfo is the only probe state the Cast API can read back: the symbol
// table exports castSetParameter but no getter, so focus, overall gain, preset
// and extended FOV cannot be obtained at all, and depth has to come from the
// frame geometry.
//
// It is not called here directly. The probe is not ready to describe itself at
// connect time, and a failing castProbeInfo blocks for about five seconds, so
// retrying happens on a detached thread that cannot stall image delivery.
void logObservedProbeInfo() { startProbeInfoCapture(); }

void ConnectCallbackFn(int imagePort, int imuPort, int swRevMatch) {
  if (imagePort == CUS_FAILURE) {
    RCLCPP_ERROR(rclcpp::get_logger("rclcpp"),
                 "Could not connect to scanner");
  } else {
    RCLCPP_INFO_STREAM(rclcpp::get_logger("rclcpp"),
                       "Connected: image port = "
                           << imagePort << ", imu port = " << imuPort
                           << ", software revision match = " << swRevMatch);
    if (imuPort > 0) {
      RCLCPP_INFO(rclcpp::get_logger("clarius_wrapper"),
                  "IMU endpoint available on port %d. Waiting for IMU samples.",
                  imuPort);
    } else {
      RCLCPP_WARN(rclcpp::get_logger("clarius_wrapper"),
                  "IMU endpoint is not active. Enable IMU in the Clarius "
                  "Research/app menu if this sweep needs inertial data.");
    }
    logObservedProbeInfo();
    if (requested_max_frame_rate_hz <= 0.0) {
      RCLCPP_INFO(rclcpp::get_logger("clarius_wrapper"),
                  "Leaving Clarius frame rate unchanged (official caster "
                  "behavior)");
    } else {
      const int request_result = castSetParameter(
          "maxFrameRate", requested_max_frame_rate_hz, [](int result) {
          if (result == CUS_SUCCESS) {
            RCLCPP_INFO(rclcpp::get_logger("clarius_wrapper"),
                        "Clarius maxFrameRate accepted by SDK");
          } else {
            RCLCPP_ERROR(rclcpp::get_logger("clarius_wrapper"),
                         "Clarius rejected maxFrameRate");
          }
          });
      if (request_result == CUS_SUCCESS) {
        RCLCPP_INFO(rclcpp::get_logger("clarius_wrapper"),
                    "Requested Clarius maxFrameRate=%.1f Hz",
                    requested_max_frame_rate_hz);
      } else {
        RCLCPP_ERROR(rclcpp::get_logger("clarius_wrapper"),
                     "Failed to send Clarius maxFrameRate=%.1f Hz",
                     requested_max_frame_rate_hz);
      }
    }

    if (requested_speed_of_sound_m_s > 0.0) {
      const int request_result = castSetParameter(
          "speedOfSound", requested_speed_of_sound_m_s, [](int result) {
            if (result == CUS_SUCCESS) {
              RCLCPP_INFO(rclcpp::get_logger("clarius_wrapper"),
                          "Clarius speedOfSound accepted by SDK");
            } else {
              RCLCPP_ERROR(rclcpp::get_logger("clarius_wrapper"),
                           "Clarius rejected speedOfSound; check the Research license");
            }
          });
      if (request_result == CUS_SUCCESS) {
        RCLCPP_WARN(rclcpp::get_logger("clarius_wrapper"),
                    "Requested research speedOfSound=%.1f m/s",
                    requested_speed_of_sound_m_s);
      } else {
        RCLCPP_ERROR(rclcpp::get_logger("clarius_wrapper"),
                     "Failed to send research speedOfSound=%.1f m/s",
                     requested_speed_of_sound_m_s);
      }
    }
  }
}
} // namespace

// Constructor
ImagePublisher::ImagePublisher(const std::string &node_name,
                               const rclcpp::NodeOptions &options)
    : Node(node_name, "", options) {
  const std::string default_config_path =
      ConfigLoader::defaultProbeConfigPath("clarius_ros2");
  if (this->has_parameter("probe_config_path")) {
    probe_config_path_ = this->get_parameter("probe_config_path").as_string();
  } else {
    probe_config_path_ =
        this->declare_parameter<std::string>("probe_config_path",
                                             default_config_path);
  }
  if (this->has_parameter("annotation_json_path")) {
    annotation_json_path_ =
        this->get_parameter("annotation_json_path").as_string();
  } else {
    annotation_json_path_ = this->declare_parameter<std::string>(
        "annotation_json_path", "/tmp/clarius_annotations.json");
  }

  std::string config_error;
  probe_config_loaded_ =
      config_loader_.loadProbeConfig(probe_config_path_, &config_error);
  if (!probe_config_loaded_) {
    RCLCPP_ERROR(this->get_logger(),
                 "Could not load required probe_config.yaml from '%s': %s. "
                 "The wrapper will not initialize the Clarius stream.",
                 probe_config_path_.c_str(), config_error.c_str());
  }
  startup_profile_ = config_loader_.startupProfile();
  image_format_ = startup_profile_.image_format;
  ros_encoding_ = startup_profile_.ros_encoding;
  const bool mono_output =
      this->has_parameter("mono_output")
          ? this->get_parameter("mono_output").as_bool()
          : this->declare_parameter<bool>("mono_output", false);
  if (mono_output) {
    image_format_ = "Uncompressed8Bit";
    ros_encoding_ = "mono8";
    RCLCPP_INFO(this->get_logger(),
                "Mono acquisition enabled: requesting "
                "Uncompressed8Bit + mono8 from the Clarius SDK");
  }
  separate_overlays_ = startup_profile_.separate_overlays;
  default_depth_cm_ = startup_profile_.default_depth_cm;
  default_gain_percent_ = startup_profile_.default_gain_percent;

  if (image_format_ == "Uncompressed8Bit" && ros_encoding_ == "mono8") {
    expected_bits_per_pixel.store(8);
  } else if (image_format_ == "Uncompressed" && ros_encoding_ == "rgba8") {
    expected_bits_per_pixel.store(32);
  } else {
    RCLCPP_ERROR(this->get_logger(),
                 "Unsupported startup image configuration: image_format='%s', "
                 "ros_encoding='%s'. Supported pairs are "
                 "Uncompressed8Bit+mono8 and Uncompressed+rgba8.",
                 image_format_.c_str(), ros_encoding_.c_str());
    expected_bits_per_pixel.store(-1);
  }
  configured_ros_encoding = ros_encoding_;

  us_image_topic_name_ = this->get_parameter("us_image_topic_name").as_string();
  frame_id_ = this->get_parameter("frame_id").as_string();
  ipAddr_ = this->get_parameter("ip_address").as_string();
  port_ = static_cast<uint>(this->get_parameter("port").as_int());
  caster_pure_mode_ =
      this->has_parameter("caster_pure")
          ? this->get_parameter("caster_pure").as_bool()
          : this->declare_parameter<bool>("caster_pure", false);

  max_frame_rate_hz_ =
      this->has_parameter("max_frame_rate_hz")
          ? this->get_parameter("max_frame_rate_hz").as_double()
          : this->declare_parameter<double>("max_frame_rate_hz", 30.0);
  if (max_frame_rate_hz_ < 0.0 || max_frame_rate_hz_ > 100.0) {
    RCLCPP_WARN(this->get_logger(),
                "max_frame_rate_hz must be in [0, 100], using 30 Hz");
    max_frame_rate_hz_ = 30.0;
  }
  requested_max_frame_rate_hz = max_frame_rate_hz_;

  speed_of_sound_m_s_ =
      this->has_parameter("speed_of_sound_m_s")
          ? this->get_parameter("speed_of_sound_m_s").as_double()
          : this->declare_parameter<double>("speed_of_sound_m_s", 0.0);
  if (speed_of_sound_m_s_ != 0.0 &&
      (speed_of_sound_m_s_ < 1300.0 || speed_of_sound_m_s_ > 1800.0)) {
    RCLCPP_WARN(this->get_logger(),
                "speed_of_sound_m_s must be 0 or in [1300, 1800], leaving preset unchanged");
    speed_of_sound_m_s_ = 0.0;
  }
  requested_speed_of_sound_m_s = speed_of_sound_m_s_;
  configured_speed_of_sound_m_s.store(speed_of_sound_m_s_);

  if (this->has_parameter("publish_rate_hz")) {
    publish_rate_hz_ = this->get_parameter("publish_rate_hz").as_double();
  } else {
    publish_rate_hz_ = this->declare_parameter<double>("publish_rate_hz", 60.0);
  }

  fps_status_rate_hz_ =
      this->has_parameter("fps_status_rate_hz")
          ? this->get_parameter("fps_status_rate_hz").as_double()
          : this->declare_parameter<double>("fps_status_rate_hz", 2.0);
  freeze_state_rate_hz_ =
      this->has_parameter("freeze_state_rate_hz")
          ? this->get_parameter("freeze_state_rate_hz").as_double()
          : this->declare_parameter<double>("freeze_state_rate_hz", 2.0);
  status_rate_hz_ =
      this->has_parameter("status_rate_hz")
          ? this->get_parameter("status_rate_hz").as_double()
          : this->declare_parameter<double>("status_rate_hz", 10.0);

  if (this->has_parameter("frame_buffer_mode")) {
    frame_buffer_mode_ =
        this->get_parameter("frame_buffer_mode").as_string();
  } else {
    frame_buffer_mode_ =
        this->declare_parameter<std::string>("frame_buffer_mode", "latest");
  }

  int frame_queue_size_param = 300;
  if (this->has_parameter("frame_queue_size")) {
    frame_queue_size_param =
        static_cast<int>(this->get_parameter("frame_queue_size").as_int());
  } else {
    frame_queue_size_param = this->declare_parameter<int>("frame_queue_size", 300);
  }

  if (publish_rate_hz_ <= 0.0) {
    RCLCPP_WARN(this->get_logger(),
                "publish_rate_hz must be positive, using 60.0 Hz");
    publish_rate_hz_ = 60.0;
  }
  if (fps_status_rate_hz_ <= 0.0) {
    RCLCPP_WARN(this->get_logger(),
                "fps_status_rate_hz must be positive, using 2.0 Hz");
    fps_status_rate_hz_ = 2.0;
  }
  if (freeze_state_rate_hz_ <= 0.0) {
    RCLCPP_WARN(this->get_logger(),
                "freeze_state_rate_hz must be positive, using 2.0 Hz");
    freeze_state_rate_hz_ = 2.0;
  }
  if (status_rate_hz_ <= 0.0) {
    RCLCPP_WARN(this->get_logger(),
                "status_rate_hz must be positive, using 10.0 Hz");
    status_rate_hz_ = 10.0;
  }
  if (frame_buffer_mode_ != "latest" && frame_buffer_mode_ != "queue") {
    RCLCPP_WARN(this->get_logger(),
                "Unknown frame_buffer_mode '%s', using 'latest'",
                frame_buffer_mode_.c_str());
    frame_buffer_mode_ = "latest";
  }
  if (frame_queue_size_param < 1) {
    RCLCPP_WARN(this->get_logger(),
                "frame_queue_size must be positive, using 300");
    frame_queue_size_param = 300;
  }
  frame_queue_size_ = static_cast<size_t>(frame_queue_size_param);

  //define them for clarius
  queue_frames.store(frame_buffer_mode_ == "queue");
  max_frame_queue_size.store(frame_queue_size_);

  RCLCPP_INFO(this->get_logger(), "Publishing US image to topic: %s",
              us_image_topic_name_.c_str());
  RCLCPP_INFO(this->get_logger(), "Connecting to Clarius at %s:%u",
              ipAddr_.c_str(), port_);
  RCLCPP_INFO(this->get_logger(),
              "Publishing at %.1f Hz with frame_buffer_mode=%s",
              publish_rate_hz_, frame_buffer_mode_.c_str());
  RCLCPP_INFO(this->get_logger(), "Loaded probe config: %s",
              probe_config_path_.c_str());
  RCLCPP_INFO(this->get_logger(),
              "Clarius max frame-rate limit: %.1f Hz (0 means unlimited)",
              max_frame_rate_hz_);
  if (speed_of_sound_m_s_ > 0.0) {
    RCLCPP_WARN(this->get_logger(),
                "Research speed-of-sound override enabled: %.1f m/s",
                speed_of_sound_m_s_);
  } else {
    RCLCPP_INFO(this->get_logger(),
                "Clarius speed of sound left to the active preset");
  }

  if (caster_pure_mode_) {
    RCLCPP_WARN(this->get_logger(),
                "PURE CASTER mode enabled: no image copy, ROS image/frame "
                "publication, IMU processing, services, annotations or "
                "recording. Only Cast processed-image callbacks are counted.");
    return;
  }

  writeInitialAnnotationJson();

  enable_freeze_service_ = this->create_service<std_srvs::srv::SetBool>(
      "enable_freeze", std::bind(&ImagePublisher::enableFreeze, this,
                                 std::placeholders::_1, std::placeholders::_2));
  set_separate_overlays_service_ =
      this->create_service<std_srvs::srv::SetBool>(
          "/clarius/set_separate_overlays",
          std::bind(&ImagePublisher::setSeparateOverlays, this,
                    std::placeholders::_1, std::placeholders::_2));
  set_bmode_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/set_bmode",
      std::bind(&ImagePublisher::setBMode, this, std::placeholders::_1,
                std::placeholders::_2));
  set_strain_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/set_strain",
      std::bind(&ImagePublisher::setStrain, this, std::placeholders::_1,
                std::placeholders::_2));
  depth_inc_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/depth_inc",
      std::bind(&ImagePublisher::depthInc, this, std::placeholders::_1,
                std::placeholders::_2));
  depth_dec_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/depth_dec",
      std::bind(&ImagePublisher::depthDec, this, std::placeholders::_1,
                std::placeholders::_2));
  gain_inc_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/gain_inc",
      std::bind(&ImagePublisher::gainInc, this, std::placeholders::_1,
                std::placeholders::_2));
  gain_dec_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/gain_dec",
      std::bind(&ImagePublisher::gainDec, this, std::placeholders::_1,
                std::placeholders::_2));
  auto_gain_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/auto_gain",
      std::bind(&ImagePublisher::autoGain, this, std::placeholders::_1,
                std::placeholders::_2));
  reset_defaults_service_ = this->create_service<std_srvs::srv::Trigger>(
      "/clarius/reset_defaults",
      std::bind(&ImagePublisher::resetDefaults, this, std::placeholders::_1,
                std::placeholders::_2));
  set_depth_cm_service_ =
      this->create_service<clarius_ros2::srv::SetFloat64>(
          "/clarius/set_depth_cm",
          std::bind(&ImagePublisher::setDepthCm, this, std::placeholders::_1,
                    std::placeholders::_2));
  set_gain_percent_service_ =
      this->create_service<clarius_ros2::srv::SetFloat64>(
          "/clarius/set_gain_percent",
          std::bind(&ImagePublisher::setGainPercent, this,
                    std::placeholders::_1, std::placeholders::_2));
  request_raw_data_service_ =
      this->create_service<clarius_ros2::srv::RequestRawData>(
          "/clarius/request_raw_data",
          std::bind(&ImagePublisher::requestRawData, this,
                    std::placeholders::_1, std::placeholders::_2));
  fps_publisher_ =
      this->create_publisher<std_msgs::msg::Float32>("/clarius/fps", 10);
  freeze_state_publisher_ =
      this->create_publisher<std_msgs::msg::Bool>("/clarius/freeze_state", 10);
  freeze_state_known_publisher_ = this->create_publisher<std_msgs::msg::Bool>(
      "/clarius/freeze_state_known", 10);
  status_publisher_ =
      this->create_publisher<std_msgs::msg::String>("/clarius/status", 10);
}

void ImagePublisher::init() {
  if (caster_pure_mode_) {
    pure_caster_stats_timer_ = this->create_wall_timer(
        std::chrono::seconds(2),
        std::bind(&ImagePublisher::reportPureCasterStats, this));
    return;
  }
  image_transport_ = std::make_shared<image_transport::ImageTransport>(
      this->shared_from_this());
  us_image_publisher_ = image_transport_->advertise(us_image_topic_name_, 10);
  frame_publisher_ =
      this->create_publisher<clarius_ros2::msg::ClariusFrame>(
          "/clarius/frame", rclcpp::QoS(rclcpp::KeepLast(30)).reliable());
  frame_metadata_publisher_ =
      this->create_publisher<clarius_ros2::msg::ClariusFrameMetadata>(
          "/clarius/frame_metadata", 10);
  imu_publisher_ =
      this->create_publisher<clarius_ros2::msg::ClariusImuData>(
          "/clarius/imu", 100);
  last_fps_log_time_ = this->now();
  last_fps_status_time_ = last_fps_log_time_;

  image_publisher_timer_ =
      this->create_wall_timer(
          std::chrono::duration<double>(1.0 / publish_rate_hz_),
          std::bind(&ImagePublisher::publishUSImage, this));
  fps_status_timer_ =
      this->create_wall_timer(
          std::chrono::duration<double>(1.0 / fps_status_rate_hz_),
          std::bind(&ImagePublisher::publishFpsStatus, this));
  freeze_state_timer_ =
      this->create_wall_timer(
          std::chrono::duration<double>(1.0 / freeze_state_rate_hz_),
          std::bind(&ImagePublisher::publishFreezeState, this));
  status_timer_ =
      this->create_wall_timer(
          std::chrono::duration<double>(1.0 / status_rate_hz_),
          std::bind(&ImagePublisher::publishStatus, this));
  imu_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(10),
      std::bind(&ImagePublisher::publishImuData, this));
}

void ImagePublisher::writeInitialAnnotationJson() {
  std::ofstream annotation_file(annotation_json_path_,
                                std::ios::out | std::ios::trunc);
  if (!annotation_file) {
    RCLCPP_WARN(this->get_logger(),
                "Could not create annotation JSON file: %s",
                annotation_json_path_.c_str());
    return;
  }

  const std::string probe_config_snapshot = readTextFile(probe_config_path_);

  annotation_file
      << "{\n"
      << "  \"schema_version\": 1,\n"
      << "  \"recording_started\": false,\n"
      << "  \"probe_config_loaded\": "
      << (probe_config_loaded_ ? "true" : "false") << ",\n"
      << "  \"probe_config_path\": \"" << jsonEscape(probe_config_path_)
      << "\",\n"
      << "  \"probe_config_yaml_snapshot\": \""
      << jsonEscape(probe_config_snapshot) << "\",\n"
      << "  \"annotation_json_path\": \"" << jsonEscape(annotation_json_path_)
      << "\",\n"
      << "  \"startup_write_to_sdk\": {\n"
      << "    \"image_format\": \"" << jsonEscape(image_format_) << "\",\n"
      << "    \"ros_encoding\": \"" << jsonEscape(ros_encoding_) << "\",\n"
      << "    \"output_width_px\": " << startup_profile_.output_width_px
      << ",\n"
      << "    \"output_height_px\": " << startup_profile_.output_height_px
      << ",\n"
      << "    \"separate_overlays\": "
      << (separate_overlays_ ? "true" : "false") << ",\n"
      << "    \"default_depth_cm\": " << default_depth_cm_ << ",\n"
      << "    \"default_gain_percent\": " << default_gain_percent_ << "\n"
      << "  },\n"
      << "  \"ros_runtime_parameters\": {\n"
      << "    \"us_image_topic_name\": \""
      << jsonEscape(us_image_topic_name_) << "\",\n"
      << "    \"frame_id\": \"" << jsonEscape(frame_id_) << "\",\n"
      << "    \"ip_address\": \"" << jsonEscape(ipAddr_) << "\",\n"
      << "    \"port\": " << port_ << ",\n"
      << "    \"publish_rate_hz\": " << publish_rate_hz_ << ",\n"
      << "    \"fps_status_rate_hz\": " << fps_status_rate_hz_ << ",\n"
      << "    \"freeze_state_rate_hz\": " << freeze_state_rate_hz_ << ",\n"
      << "    \"status_rate_hz\": " << status_rate_hz_ << ",\n"
      << "    \"max_frame_rate_hz\": " << max_frame_rate_hz_ << ",\n"
      << "    \"speed_of_sound_m_s\": " << speed_of_sound_m_s_ << ",\n"
      << "    \"frame_buffer_mode\": \"" << jsonEscape(frame_buffer_mode_)
      << "\",\n"
      << "    \"frame_queue_size\": " << frame_queue_size_ << "\n"
      << "  },\n"
      << "  \"runtime_observed_from_sdk_at_init\": {\n"
      << "    \"probe_info\": null,\n"
      << "    \"freeze_state\": " << (freeze_state.load() ? "true" : "false")
      << ",\n"
      << "    \"low_level_parameters_source\": "
      << "\"raw_metadata_yml_when_raw_capture_available\"\n"
      << "  },\n"
      << "  \"frames\": []\n"
      << "}\n";

  RCLCPP_DEBUG(this->get_logger(),
               "Created annotation JSON with initial config snapshot: %s",
               annotation_json_path_.c_str());
}

int ImagePublisher::initializeParameters() {
  RCLCPP_INFO(this->get_logger(), "Initializing Clarius parameters...");

  if (!probe_config_loaded_) {
    RCLCPP_ERROR(this->get_logger(),
                 "Refusing to initialize without a loaded probe config");
    return -1;
  }

  initParams_ = castDefaultInitParams();
  initParams_.args.argc = 0;
  initParams_.args.argv = nullptr;
  initParams_.storeDir = KEYDIR;

  initParams_.newProcessedImageFn =
      caster_pure_mode_ ? PureCasterImageFn : StoreImageFn;
  initParams_.newRawImageFn =
      caster_pure_mode_ ? nullptr : cast_app::newRawImageFn;
  initParams_.newSpectralImageFn =
      caster_pure_mode_ ? nullptr : cast_app::newSpectralImageFn;
  initParams_.newImuDataFn = caster_pure_mode_ ? nullptr : ImuDataCallbackFn;
  initParams_.freezeFn = FreezeCallbackFn;
  initParams_.buttonFn = cast_app::buttonFn;
  initParams_.progressFn = cast_app::progressFn;
  initParams_.errorFn = cast_app::errorFn;

  initParams_.width = startup_profile_.output_width_px;
  initParams_.height = startup_profile_.output_height_px;

  if (!((image_format_ == "Uncompressed8Bit" && ros_encoding_ == "mono8") ||
        (image_format_ == "Uncompressed" && ros_encoding_ == "rgba8"))) {
    RCLCPP_ERROR(this->get_logger(),
                 "Refusing to initialize Clarius stream with unsupported "
                 "image configuration: image_format='%s', ros_encoding='%s'",
                 image_format_.c_str(), ros_encoding_.c_str());
    return -1;
  }

  if (castInit(&initParams_) < 0) {
    RCLCPP_ERROR(this->get_logger(), "Failed to initialize Clarius caster");
    return -1;
  }

  if (castSeparateOverlays(separate_overlays_ ? 1 : 0) < 0) {
    RCLCPP_ERROR(this->get_logger(), "Failed to set separate overlays");
    return -1;
  }

  if (image_format_ == "Uncompressed8Bit") {
    if (castSetFormat(Uncompressed8Bit) < 0) {
      RCLCPP_ERROR(this->get_logger(), "Failed to set Clarius image format");
      return -1;
    }
  } else if (image_format_ == "Uncompressed") {
    if (castSetFormat(Uncompressed) < 0) {
      RCLCPP_ERROR(this->get_logger(), "Failed to set Clarius image format");
      return -1;
    }
  } else {
    RCLCPP_ERROR(this->get_logger(),
                 "Unsupported image_format '%s'. Supported values are "
                 "Uncompressed8Bit and Uncompressed.",
                 image_format_.c_str());
    return -1;
  }

  return 0;
}

int ImagePublisher::createConnection() {
  RCLCPP_INFO(this->get_logger(), "Creating Clarius connection...");

  return castConnect(ipAddr_.c_str(), port_, "research",
                     ConnectCallbackFn);
}

int ImagePublisher::destroyConnection() { return castDestroy(); }

#ifndef CLARIUS_WRAPPER_NO_MAIN
int main(int argc, char *argv[]) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<ImagePublisher>("image_publisher");
  int success = node->initializeParameters();
  if (success < 0) {
    RCLCPP_ERROR(node->get_logger(), "Failed to init params");
    return CUS_FAILURE;
  }
  node->createConnection();
  node->init();

  RCLCPP_INFO(node->get_logger(), "Spinning node");
  rclcpp::spin(node);
  node->destroyConnection();
  return 0;
}
#endif
