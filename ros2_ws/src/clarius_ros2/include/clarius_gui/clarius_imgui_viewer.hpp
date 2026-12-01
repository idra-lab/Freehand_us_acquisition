#ifndef CLARIUS_GUI_CLARIUS_IMGUI_VIEWER_HPP
#define CLARIUS_GUI_CLARIUS_IMGUI_VIEWER_HPP

#include "clarius_gui/dataset_recorder.hpp"
#include "clarius_ros2/msg/clarius_frame.hpp"
#include "clarius_ros2/msg/clarius_frame_metadata.hpp"
#include "clarius_ros2/msg/clarius_imu_data.hpp"
#include "clarius_ros2/srv/request_raw_data.hpp"
#include "clarius_ros2/srv/set_float64.hpp"

#include <atomic>
#include <chrono>
#include <deque>
#include <array>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <memory>
#include <mocap4r2_msgs/msg/rigid_bodies.hpp>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <rokubimini_msgs/srv/reset_wrench.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <string>
#include <vector>

//define ROS node
class ClariusImguiViewer : public rclcpp::Node {
public:
  bool clariusEnabled() const { return clarius_enabled_; }
//iamge + metadata + frame counter 
  struct ViewerFrame {
    sensor_msgs::msg::Image::ConstSharedPtr image;
    clarius_ros2::msg::ClariusFrameMetadata::ConstSharedPtr metadata;
    uint64_t frame_count = 0;
  };

  struct ForcePlotSample {
    double time; // Monotonic receive time, seconds.
    double components[3];
  };
  std::vector<ForcePlotSample> forcePlotSamples(bool compensated = false) const;

  struct ForceState {
    bool has_data = false; // receive some bota data ? 
    bool fresh = false;
    std::string topic; //WrenchStamped
    std::string frame_id;
    std::string compensation_status;
    double hz = 0.0;
    double age_seconds = 0.0;
    double force_x = 0.0;
    double force_y = 0.0;
    double force_z = 0.0;
    double force_norm = 0.0;
    double torque_x = 0.0;
    double torque_y = 0.0;
    double torque_z = 0.0;
    uint64_t sample_count = 0;
  };

  explicit ClariusImguiViewer(
      const rclcpp::NodeOptions &options = rclcpp::NodeOptions());

  bool consumeBmodeFrame(ViewerFrame &frame);
  bool consumeOverlayFrame(ViewerFrame &frame);
  uint64_t frameCount() const;
  ForceState forceState(bool compensated = false) const;
  bool startupTareReady() const { return force_startup_tare_ready_.load(); }
  bool startupTareFailed() const { return force_startup_tare_failed_.load(); }


  // cmmand toward clarius wrapper
  void setBMode();
  void setStrain();
  void depthInc();
  void depthDec();
  void gainInc();
  void gainDec();
  void autoGain();
  void resetDefaults();
  void setDepthCm(double value);
  void setGainPercent(double value);
  void freeze();
  void unfreeze();
  void setSeparateOverlays(bool enabled);
  void setAcquisitionOptions(const std::string &requested_raw_mode,
                             bool hardware_sync_requested);
  bool startRecording(std::string &message);
  bool stopRecording(std::string &message);
  void toggleRecording();

  DatasetRecorder &recorder();
  double depthMinCm() const;
  double depthMaxCm() const;
  // Created unassigned to any executor, so whoever spins this node must give it
  // a thread of its own; otherwise mocap callbacks never run at all.
  rclcpp::CallbackGroup::SharedPtr mocapCallbackGroup() const {
    return mocap_callback_group_;
  }
  rclcpp::CallbackGroup::SharedPtr frameCallbackGroup() const {
    return frame_callback_group_;
  }
  //different threads for mocap and frame callbacks
  double depthDefaultCm() const;
  double gainMinPercent() const;
  double gainMaxPercent() const;
  double gainDefaultPercent() const;

private:
  bool clarius_enabled_ = true;
  bool camera_capture_required_ = false;
  std::mutex camera_capture_mutex_;
  std::string camera_capture_status_ = "Waiting for camera capture verification";
  std::chrono::steady_clock::time_point camera_capture_received_{};
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr camera_capture_subscription_;
  rclcpp::TimerBase::SharedPtr camera_capture_watchdog_;
  std::string cameraCaptureProblem();
  void sendTrigger(
      const rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr &client,
      const char *label);
  void sendSetBool(
      const rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr &client,
      bool value, const char *label);
  void sendSetFloat64(
      const rclcpp::Client<clarius_ros2::srv::SetFloat64>::SharedPtr &client,
      double value, const char *label);
  //clarius wrappers
  void frameCallback(const clarius_ros2::msg::ClariusFrame::ConstSharedPtr msg);
  void imuCallback(const clarius_ros2::msg::ClariusImuData::ConstSharedPtr msg);
  //bota 
  void forceCallback(
      const geometry_msgs::msg::WrenchStamped::ConstSharedPtr msg);
  //optitrack 
  void mocapCallback(
      const mocap4r2_msgs::msg::RigidBodies::ConstSharedPtr msg);
  void freezeStateCallback(const std_msgs::msg::Bool::ConstSharedPtr msg);
  void clariusStatusCallback(const std_msgs::msg::String::ConstSharedPtr msg);
  bool recordingInputsPaused() const;
  bool recordingDatasetReady();
  void loadProbeTipCalibration();
  void loadProbeCadGeometryCalibration();
  void finishStartupTare();
  void startRecordingService(
      const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
      std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  void stopRecordingService(
      const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
      std::shared_ptr<std_srvs::srv::Trigger::Response> response);
  
  DatasetRecorder::FramePacket makeFramePacket(
      const sensor_msgs::msg::Image::ConstSharedPtr &image,
      const clarius_ros2::msg::ClariusFrameMetadata::ConstSharedPtr &metadata);
  DatasetRecorder::ForcePacket makeForcePacket(
      const geometry_msgs::msg::WrenchStamped::ConstSharedPtr &msg,
      const rclcpp::Time &received_time);
  bool isSupportedImage(const sensor_msgs::msg::Image &msg) const;
  
  //connection to topics
  rclcpp::Subscription<clarius_ros2::msg::ClariusFrame>::SharedPtr
      frame_subscription_;
  rclcpp::Subscription<clarius_ros2::msg::ClariusImuData>::SharedPtr
      imu_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::WrenchStamped>::SharedPtr
      force_subscription_;
  rclcpp::Subscription<mocap4r2_msgs::msg::RigidBodies>::SharedPtr
      mocap_subscription_;
  // Mocap runs on its own group so ultrasound frame handling cannot starve it.
  rclcpp::CallbackGroup::SharedPtr mocap_callback_group_;
  // Frames likewise, so a deep reliable history is drained promptly.
  rclcpp::CallbackGroup::SharedPtr frame_callback_group_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr
      freeze_state_subscription_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr
      clarius_status_subscription_;
  rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr freeze_client_;
  rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr separate_overlays_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr bmode_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr strain_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr depth_inc_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr depth_dec_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr gain_inc_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr gain_dec_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr auto_gain_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr reset_defaults_client_;
  rclcpp::Client<clarius_ros2::srv::SetFloat64>::SharedPtr
      set_depth_cm_client_;
  rclcpp::Client<clarius_ros2::srv::SetFloat64>::SharedPtr
      set_gain_percent_client_;
  rclcpp::Client<clarius_ros2::srv::RequestRawData>::SharedPtr
      request_raw_data_client_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr
      start_recording_service_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr
      stop_recording_service_;
  // Latched session path used by optional, out-of-process sensor recorders.
  // An empty string means that no dataset session is currently recording.
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr
      recording_session_publisher_;
  
  //defualt values, can be overwrite during launch
  std::string frame_topic_;
  std::string force_sensor_topic_;
  bool force_sensor_enabled_ = true;
  std::string mocap_rigid_bodies_topic_;
  std::string probe_rigid_body_name_ = "2";
  std::string robot_base_rigid_body_name_ = "";
  std::string phantom_rigid_body_name_ = "1";
  std::string output_root_; //output folder
  std::string offline_viewer_alignment_config_;
  std::string loaded_alignment_text_;
  std::string transforms_config_path_; // transforms.yaml
  double payload_mass_kg_ = 0.5241267082;
  std::vector<double> payload_com_m_{0.0, 0.0, 0.0925};
  std::vector<double> gravity_base_mps2_{0.0, 0.0, -9.80665};
  std::vector<double> force_bias_n_{0.0, 0.0, 0.0};
  std::vector<double> torque_bias_nm_{0.0, 0.0, 0.0};
  std::vector<double> probe_rigid_body_to_force_sensor_quaternion_xyzw_{
      0.0, 0.0, 0.0, 1.0};
  std::vector<double> probe_contact_normal_in_rigid_body_{0.0, 1.0, 0.0};
  std::vector<double> force_gravity_response_{1.0, 0.0, 0.0,
                                               0.0, 1.0, 0.0,
                                               0.0, 0.0, 1.0};
  rclcpp::Client<rokubimini_msgs::srv::ResetWrench>::SharedPtr reset_wrench_client_;
  rclcpp::TimerBase::SharedPtr reset_wrench_timer_;
  rclcpp::Client<rokubimini_msgs::srv::ResetWrench>::SharedFuture reset_wrench_future_;
  std::chrono::steady_clock::time_point reset_wrench_sent_at_;
  std::chrono::steady_clock::time_point reset_wrench_retry_at_{};
  int reset_wrench_attempts_ = 0;
  bool reset_wrench_complete_ = false;
  bool force_startup_tare_ = false;
  int64_t operator_id_ = -1;
  double force_startup_tare_settle_s_ = 2.0;
  int force_startup_tare_samples_ = 200;
  bool force_startup_tare_started_ = false;
  std::atomic<bool> force_startup_tare_ready_{true};
  std::atomic<bool> force_startup_tare_failed_{false};
  std::atomic<bool> session_tare_saved_{false};
  std::string startup_tare_path_;
  rclcpp::Time last_tare_sample_time_;
  std::mutex force_startup_tare_mutex_;
  rclcpp::Time force_startup_tare_start_time_;
  std::array<double, 6> force_startup_tare_sum_{};
  int force_startup_tare_count_ = 0;
  double depth_min_cm_ = 1.0;
  double depth_max_cm_ = 40.0;
  double depth_default_cm_ = 5.0;
  double gain_min_percent_ = 0.0;
  double gain_max_percent_ = 100.0;
  double gain_default_percent_ = 50.0;
  double mocap_window_before_ms_ = 16.666667; //temporal window for mocap data to be considered valid for a given frame
  double mocap_window_after_ms_ = 16.666667;
  bool probe_tip_offset_valid_ = false;
  double probe_tip_offset_x_m_ = 0.0;
  double probe_tip_offset_y_m_ = 0.0;
  double probe_tip_offset_z_m_ = 0.0;
  
  //more callbcks i nparalllel threads: force and frmae
  mutable std::mutex frame_mutex_;
  mutable std::mutex force_mutex_;
  std::deque<ForcePlotSample> force_plot_samples_;
  std::deque<ForcePlotSample> compensated_force_plot_samples_;
  geometry_msgs::msg::WrenchStamped latest_compensated_force_;
  std::string latest_compensation_status_;
  mutable std::mutex mocap_orientation_mutex_;
  mutable std::mutex freeze_state_mutex_;
  ViewerFrame latest_bmode_frame_;
  ViewerFrame latest_overlay_frame_;
  bool new_bmode_frame_ = false;
  bool new_overlay_frame_ = false;
  geometry_msgs::msg::WrenchStamped latest_force_;
  rclcpp::Time first_force_receive_time_;
  rclcpp::Time last_force_receive_time_;
  bool has_force_data_ = false;
  bool last_freeze_state_known_ = false;
  bool last_freeze_state_ = false;
  bool pause_recording_while_frozen_ = true;
  uint64_t force_sample_count_ = 0;
  bool has_probe_rigid_body_orientation_ = false;
  double probe_rigid_body_qx_ = 0.0;
  double probe_rigid_body_qy_ = 0.0;
  double probe_rigid_body_qz_ = 0.0;
  double probe_rigid_body_qw_ = 1.0;
  rclcpp::Time probe_rigid_body_receive_time_;
  DatasetRecorder recorder_;
  std::atomic<uint64_t> frame_count_{0};
};

#endif // CLARIUS_GUI_CLARIUS_IMGUI_VIEWER_HPP
