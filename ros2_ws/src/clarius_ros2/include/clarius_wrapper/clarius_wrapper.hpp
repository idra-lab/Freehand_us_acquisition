#ifndef CLARIUS_WRAPPER_HPP
#define CLARIUS_WRAPPER_HPP

#define KEYDIR "/tmp/clarius"

// Standard & OpenCV
#include <cstdint>
#include <deque>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>

// ROS2
#include "image_transport/image_transport.hpp"
#include "clarius_wrapper/config_loader.hpp"
#include "clarius_ros2/msg/clarius_frame.hpp"
#include "clarius_ros2/msg/clarius_frame_metadata.hpp"
#include "clarius_ros2/msg/clarius_imu_data.hpp"
#include "clarius_ros2/srv/request_raw_data.hpp"
#include "clarius_ros2/srv/set_float64.hpp"
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>

// CvBridge
#include <cv_bridge/cv_bridge.hpp>

// Clarius SDK
#include "cast/cast.h"

struct ImageFrame {
  cv::Mat us_image;
  rclcpp::Time ros_timestamp;
  long long clarius_timestamp_ns = 0;
  double clarius_fps = 0.0;
  int width = 0;
  int height = 0;
  int channels = 0;
  int bits_per_pixel = 0;
  int image_size = 0;
  int format = 0;
  int overlay = 0;
  double microns_per_pixel = 0.0;
  double origin_x_microns = 0.0;
  double origin_y_microns = 0.0;
  double angle = 0.0;
  double tgc_depth_mm[10] = {};
  double tgc_gain_db[10] = {};
  std::string encoding = "mono8";
  bool convert_bgra_to_rgba_before_publish = false;
};

// ProcessedImageFn cannot be a member function of ImagePublisher, so the
// Clarius callback writes into this shared context.
struct ImgContext {
  ImageFrame latest_frame;
  std::deque<ImageFrame> frame_queue;
  bool new_image_received = false;
};

struct ImuSample {
  rclcpp::Time ros_timestamp;
  long long clarius_timestamp_ns = 0;
  double gx = 0.0;
  double gy = 0.0;
  double gz = 0.0;
  double ax = 0.0;
  double ay = 0.0;
  double az = 0.0;
  double mx = 0.0;
  double my = 0.0;
  double mz = 0.0;
  double qw = 1.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
};

struct ImuContext {
  std::deque<ImuSample> sample_queue;
};

// Global image context for callback usage
extern ImgContext imgContext;
extern ImuContext imuContext;

// Callback function for receiving images from Clarius
void StoreImageFn(const void *newImage, const CusProcessedImageInfo *nfo,
                  int npos, const CusPosInfo *pos);
// Diagnostic callback matching the official caster example as closely as
// possible: inspect metadata and count callbacks, but never copy/process the
// image or hand it to ROS.
void PureCasterImageFn(const void *newImage, const CusProcessedImageInfo *nfo,
                       int npos, const CusPosInfo *pos);
void FreezeCallbackFn(int val);
void ImuDataCallbackFn(const CusPosInfo *pos);

class ImagePublisher : public rclcpp::Node {
public:
  ImagePublisher(
      const std::string &node_name,
      const rclcpp::NodeOptions &options =
          rclcpp::NodeOptions()
              .allow_undeclared_parameters(true)
              .automatically_declare_parameters_from_overrides(true));
  void init();
  int initializeParameters();
  int createConnection();
  int destroyConnection();

private:
  void publishUSImage();
  void logFps(const ImageFrame &frame);
  void publishFpsStatus();
  void publishFreezeState();
  void publishStatus();
  void publishImuData();
  void reportPureCasterStats();
  void writeInitialAnnotationJson();
  bool sendUserFunction(CusUserFunction command, double value,
                        const std::string &label);
  void triggerUserFunction(
      CusUserFunction command, const std::string &label,
      const std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void
  enableFreeze(const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
               std::shared_ptr<std_srvs::srv::SetBool::Response> response);
  void setSeparateOverlays(
      const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
      std::shared_ptr<std_srvs::srv::SetBool::Response> response);
  void setBMode(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void setStrain(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                 std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void depthInc(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void depthDec(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void gainInc(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
               std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void gainDec(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
               std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void autoGain(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void resetDefaults(
      const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
      std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void setDepthCm(
      const std::shared_ptr<clarius_ros2::srv::SetFloat64::Request> request,
      std::shared_ptr<clarius_ros2::srv::SetFloat64::Response> response);
  void setGainPercent(
      const std::shared_ptr<clarius_ros2::srv::SetFloat64::Request> request,
      std::shared_ptr<clarius_ros2::srv::SetFloat64::Response> response);
  void requestRawData(
      const std::shared_ptr<clarius_ros2::srv::RequestRawData::Request> request,
      std::shared_ptr<clarius_ros2::srv::RequestRawData::Response> response);

  // ROS2 entities
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr enable_freeze_service_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr
      set_separate_overlays_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr set_bmode_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr set_strain_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr depth_inc_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr depth_dec_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr gain_inc_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr gain_dec_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr auto_gain_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_defaults_service_;
  rclcpp::Service<clarius_ros2::srv::SetFloat64>::SharedPtr
      set_depth_cm_service_;
  rclcpp::Service<clarius_ros2::srv::SetFloat64>::SharedPtr
      set_gain_percent_service_;
  rclcpp::Service<clarius_ros2::srv::RequestRawData>::SharedPtr
      request_raw_data_service_;
  rclcpp::TimerBase::SharedPtr image_publisher_timer_;
  rclcpp::TimerBase::SharedPtr fps_status_timer_;
  rclcpp::TimerBase::SharedPtr freeze_state_timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  rclcpp::TimerBase::SharedPtr imu_timer_;
  rclcpp::TimerBase::SharedPtr pure_caster_stats_timer_;
  std::shared_ptr<image_transport::ImageTransport> image_transport_;
  image_transport::Publisher us_image_publisher_;
  rclcpp::Publisher<clarius_ros2::msg::ClariusFrame>::SharedPtr
      frame_publisher_;
  rclcpp::Publisher<clarius_ros2::msg::ClariusFrameMetadata>::SharedPtr
      frame_metadata_publisher_;
  rclcpp::Publisher<clarius_ros2::msg::ClariusImuData>::SharedPtr
      imu_publisher_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr fps_publisher_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr freeze_state_publisher_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr
      freeze_state_known_publisher_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_publisher_;

  // Parameters
  std::string frame_id_;
  std::string ipAddr_;
  std::string us_image_topic_name_;
  std::string probe_config_path_;
  std::string annotation_json_path_;
  std::string frame_buffer_mode_;
  std::string image_format_;
  std::string ros_encoding_;
  bool separate_overlays_ = true;
  bool caster_pure_mode_ = false;
  double default_depth_cm_ = 5.0;
  double default_gain_percent_ = 50.0;
  double max_frame_rate_hz_ = 30.0;
  // 0 keeps the active Clarius preset value. A positive value is sent through
  // the official research parameter speedOfSound (m/s) after connection.
  double speed_of_sound_m_s_ = 0.0;
  double publish_rate_hz_ = 60.0;
  double fps_status_rate_hz_ = 2.0;
  double freeze_state_rate_hz_ = 2.0;
  double status_rate_hz_ = 10.0;
  size_t frame_queue_size_ = 300;
  unsigned int port_ = 0;

  // FPS counters
  rclcpp::Time last_fps_log_time_;
  rclcpp::Time last_fps_status_time_;
  double last_received_fps_ = 0.0;
  double last_published_fps_ = 0.0;
  double last_clarius_reported_fps_ = 0.0;
  int last_frame_width_ = 0;
  int last_frame_height_ = 0;
  long long last_clarius_timestamp_ns_ = 0;
  uint64_t published_frame_count_ = 0;
  uint64_t last_received_frame_count_ = 0;
  uint64_t last_published_frame_count_ = 0;
  uint64_t last_status_received_frame_count_ = 0;
  uint64_t last_status_published_frame_count_ = 0;

  // Configuration
  ConfigLoader config_loader_;
  StartupProfile startup_profile_;
  bool probe_config_loaded_ = false;

  // Clarius SDK initialization parameters
  CusInitParams initParams_;
};

#endif // CLARIUS_WRAPPER_HPP
