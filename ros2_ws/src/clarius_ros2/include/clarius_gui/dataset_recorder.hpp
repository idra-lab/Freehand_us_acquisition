#ifndef CLARIUS_GUI_DATASET_RECORDER_HPP
#define CLARIUS_GUI_DATASET_RECORDER_HPP

#include "clarius_ros2/msg/clarius_frame_metadata.hpp"
#include "clarius_ros2/msg/clarius_imu_data.hpp"
#include "clarius_gui/imu_interpolation.hpp"
#include "clarius_ros2/srv/request_raw_data.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <mocap4r2_msgs/msg/rigid_bodies.hpp>
#include <mocap4r2_msgs/msg/rigid_body.hpp>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <string>
#include <thread>
#include <vector>
//strucutre for dataset recording
//class of imguiviewer
class DatasetRecorder {
public:
//recorder status
  enum class Status { Idle, Recording, Saving, Saved, Error };

  //single frmae msg
  struct FramePacket {
    sensor_msgs::msg::Image::ConstSharedPtr image;
    clarius_ros2::msg::ClariusFrameMetadata::ConstSharedPtr metadata;
    uint64_t index = 0;
    bool dataset_valid = true;
  };
  //single force sample 1khz
  struct ForcePacket {
    geometry_msgs::msg::WrenchStamped::ConstSharedPtr wrench;
    rclcpp::Time received_time; //ros time receive from bota
    uint64_t index = 0;
    bool compensation_valid = false;
    std::string compensation_status;
    double payload_mass_kg = 0.0;
    double com_x_m = 0.0;
    double com_y_m = 0.0;
    double com_z_m = 0.0;
    double gravity_x_mps2 = 0.0;
    double gravity_y_mps2 = 0.0;
    double gravity_z_mps2 = 0.0;
    double bias_force_x_n = 0.0;
    double bias_force_y_n = 0.0;
    double bias_force_z_n = 0.0;
    double bias_torque_x_nm = 0.0;
    double bias_torque_y_nm = 0.0;
    double bias_torque_z_nm = 0.0;
    double gravity_force_x_n = 0.0;
    double gravity_force_y_n = 0.0;
    double gravity_force_z_n = 0.0;
    double gravity_torque_x_nm = 0.0;
    double gravity_torque_y_nm = 0.0;
    double gravity_torque_z_nm = 0.0;
    double contact_force_x_n = 0.0;
    double contact_force_y_n = 0.0;
    double contact_force_z_n = 0.0;
    double contact_torque_x_nm = 0.0;
    double contact_torque_y_nm = 0.0;
    double contact_torque_z_nm = 0.0;
    double probe_contact_force_x_n = 0.0;
    double probe_contact_force_y_n = 0.0;
    double probe_contact_force_z_n = 0.0;
    double probe_contact_torque_x_nm = 0.0;
    double probe_contact_torque_y_nm = 0.0;
    double probe_contact_torque_z_nm = 0.0;
    double probe_normal_force_n = 0.0;
    double probe_tangential_force_n = 0.0;
    double probe_sensor_qx = 0.0;
    double probe_sensor_qy = 0.0;
    double probe_sensor_qz = 0.0;
    double probe_sensor_qw = 1.0;
    double probe_normal_x = 0.0;
    double probe_normal_y = 1.0;
    double probe_normal_z = 0.0;
  };

  struct MocapPacket {
    mocap4r2_msgs::msg::RigidBodies::ConstSharedPtr rigid_bodies;
    rclcpp::Time received_time;
    uint64_t index = 0;
  };

  //compact version of forcepacket
  struct ForceSample {
    int64_t timestamp_ns = 0;
    std::string frame_id;
    double force_x = 0.0;
    double force_y = 0.0;
    double force_z = 0.0;
    double torque_x = 0.0;
    double torque_y = 0.0;
    double torque_z = 0.0;
    bool compensation_valid = false;
    double contact_force_x = 0.0;
    double contact_force_y = 0.0;
    double contact_force_z = 0.0;
    double contact_torque_x = 0.0;
    double contact_torque_y = 0.0;
    double contact_torque_z = 0.0;
    double probe_contact_force_x = 0.0;
    double probe_contact_force_y = 0.0;
    double probe_contact_force_z = 0.0;
    double probe_normal_force = 0.0;
    double probe_tangential_force = 0.0;
  };

  //for frame US search in force hysotry all bota samples in time window
  struct FrameForceRecord {
    uint64_t frame_index = 0;
    int64_t frame_timestamp_ns = 0;
    std::string image_frame_id;
    bool dataset_valid = true;
  };

  //associate mocap frmae to us frmae
  struct FrameMocapRecord {
    uint64_t frame_index = 0;
    int64_t frame_timestamp_ns = 0; // Time used for mocap association.
    int64_t callback_timestamp_ns = 0; // time of ros receinving from motive
    int64_t clarius_timestamp_ns = 0;
    int64_t synchronized_timestamp_ns = 0;
    double clock_mapping_residual_ms = 0.0;
    bool clock_mapping_valid = false;
    bool dataset_valid = true;
    std::string image_frame_id;
  };

  //seprate all rgidid body
  struct MocapRigidBodySample {
    uint64_t sample_index = 0;
    int64_t timestamp_ns = 0;
    uint32_t frame_number = 0;
    std::string rigid_body_name;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double qx = 0.0;
    double qy = 0.0;
    double qz = 0.0;
    double qw = 1.0;
    int marker_count = 0;
    double marker_centroid_x = 0.0;
    double marker_centroid_y = 0.0;
    double marker_centroid_z = 0.0;
  };

  ~DatasetRecorder();

  void setRawClient(
      const rclcpp::Client<clarius_ros2::srv::RequestRawData>::SharedPtr
          &client);

  bool start(const std::string &root_dir, int64_t operator_id = -1);
  void stopAndSave();
  void enqueue(const sensor_msgs::msg::Image::ConstSharedPtr &image,
               const clarius_ros2::msg::ClariusFrameMetadata::ConstSharedPtr
                   &metadata);
  void enqueue(const FramePacket &packet);
  void enqueueImu(const clarius_ros2::msg::ClariusImuData::ConstSharedPtr &msg);
  void enqueueForce(
      const geometry_msgs::msg::WrenchStamped::ConstSharedPtr &msg,
      const rclcpp::Time &received_time);
  void enqueueForce(const ForcePacket &packet);
  void enqueueMocap(
      const mocap4r2_msgs::msg::RigidBodies::ConstSharedPtr &msg,
      const rclcpp::Time &received_time);
  void setMocapOptions(const std::string &probe_rigid_body_name,
                       const std::string &robot_base_rigid_body_name,
                       const std::string &phantom_rigid_body_name,
                       double window_before_ms, double window_after_ms);
  void setTemporalSynchronizationOptions(double us_mocap_time_offset_ms,
                                         double lower_quantile);
  void setClariusEnabled(bool enabled) { clarius_enabled_ = enabled; }
  void setForceReportEnabled(bool enabled);
  void setFixedFpsEnabled(bool enabled);
  void setCalibrationSnapshotSources(const std::string &alignment_config,
                                     const std::string &transforms_config);
  void setProbeTipOffset(bool valid, double x_m, double y_m, double z_m,
                         const std::string &source);
  void setAcquisitionOptions(const std::string &requested_raw_mode,
                             bool hardware_sync_requested);
  void setWrapperFrameStatus(const std::string &buffer_mode,
                             uint64_t queue_size, uint64_t received,
                             uint64_t published, uint64_t dropped,
                             uint64_t frozen_ignored);
  void requestRawChunkAsync();
  bool saveForceTare(const std::array<double, 3> &force_bias_n,
                     const std::array<double, 3> &torque_bias_nm,
                     int sample_count, std::string &path);

  bool isRecording() const;
  Status status() const;
  std::string statusString() const;
  std::string rawStatus() const;
  std::string sessionId() const;
  std::string sweepId() const;
  std::string outputFolder() const;
  uint64_t savedFrames() const;
  uint64_t droppedFrames() const;
  uint64_t savedForceSamples() const;
  uint64_t droppedForceSamples() const;
  double elapsedSeconds() const;

private:
  void shutdown();
  void joinRawChunkWorkers();
  void stopWorkerIfDone();
  void workerLoop();
  void writeFrame(const FramePacket &packet);
  void writeElastographyRoi(const FramePacket &packet);
  void writeForceSample(const ForcePacket &packet);
  void writeMocapSample(const MocapPacket &packet);
  void writeForceFrameSummariesLocked();
  void writeForceFrameSummaryLocked(const FrameForceRecord &record);
  void writeMocapFrameSummariesLocked();
  void writeMocapFrameSummaryLocked(const FrameMocapRecord &record);
  void finalizeFrameClockMappingLocked();
  void writeFrameClockMappingLocked();
  void writeImuSynchronizationLocked();
  std::vector<clarius_imu::Sample> imu_history_;
  std::string relativePathLocked(const std::string &path) const;
  void requestRawDataFromWrapper(bool current_buffer_only = false);
  void setError(const std::string &message);
  std::string
  timeToString(const std::chrono::system_clock::time_point &time) const;
  void writeSessionJsonLocked();
  std::string imagingParametersJson() const;

public:
  void setDeclaredProbeModel(const std::string &model);
  void setDeclaredImagingParameters(const std::string &preset,
                                    const std::string &extended_fov,
                                    double focus_depth_mm,
                                    double overall_gain_percent,
                                    double imaging_frequency_mhz);

private:

  mutable std::mutex mutex_;
  std::mutex raw_request_mutex_;
  std::mutex raw_chunk_workers_mutex_;
  std::condition_variable cv_;
  std::deque<FramePacket> queue_;
  std::deque<ForcePacket> force_queue_;
  std::deque<MocapPacket> mocap_queue_;
  const size_t max_queue_size_ = 300;
  const size_t max_force_queue_size_ = 10000;
  const size_t max_mocap_queue_size_ = 30000;
  std::thread worker_;
  std::vector<std::thread> raw_chunk_workers_;
  std::ofstream frame_csv_;
  std::ofstream elastography_roi_csv_;
  std::ofstream imu_csv_;
  std::ofstream force_csv_;
  std::ofstream force_by_frame_csv_;
  std::ofstream mocap_raw_csv_;
  std::ofstream mocap_markers_raw_csv_;
  std::ofstream mocap_by_frame_csv_;
  std::ofstream frame_time_mapping_csv_;
  rclcpp::Client<clarius_ros2::srv::RequestRawData>::SharedPtr raw_client_;
  bool recording_ = false;
  bool finish_requested_ = false;
  Status status_ = Status::Idle;
  std::string session_id_;
  int64_t operator_id_ = -1;
  std::string sweep_id_;
  std::string output_folder_;
  std::string processed_dir_;
  std::string elastography_roi_dir_;
  std::string raw_dir_;
  std::string imu_dir_;
  std::string force_dir_;
  std::string mocap_dir_;
  std::string synchronization_dir_;
  std::string raw_status_ = "Not available";
  std::string raw_availability_status_ = "not_requested";
  std::string raw_message_;
  std::string raw_package_path_;
  std::vector<std::string> raw_package_paths_;
  std::string raw_extension_;
  std::string error_message_;
  std::string requested_raw_mode_ = "RF";
  bool hardware_sync_requested_ = false;
  bool clarius_enabled_ = true;
  bool force_report_enabled_ = false;
  bool fixed_fps_enabled_ = false;
  std::string alignment_snapshot_source_;
  std::string transforms_snapshot_source_;
  uint64_t next_frame_index_ = 0;
  uint64_t next_force_index_ = 0;
  uint64_t saved_frames_ = 0;
  uint64_t dropped_frames_ = 0;
  uint64_t saved_force_samples_ = 0;
  uint64_t dropped_force_samples_ = 0;
  uint64_t next_mocap_index_ = 0;
  uint64_t saved_mocap_messages_ = 0;
  uint64_t saved_mocap_rigid_body_samples_ = 0;
  uint64_t dropped_mocap_messages_ = 0;
  std::string wrapper_frame_buffer_mode_ = "unknown";
  uint64_t wrapper_frame_queue_size_ = 0;
  uint64_t wrapper_received_current_ = 0;
  uint64_t wrapper_published_current_ = 0;
  uint64_t wrapper_dropped_current_ = 0;
  uint64_t wrapper_frozen_ignored_current_ = 0;
  uint64_t wrapper_received_at_start_ = 0;
  uint64_t wrapper_published_at_start_ = 0;
  uint64_t wrapper_dropped_at_start_ = 0;
  uint64_t wrapper_frozen_ignored_at_start_ = 0;
  uint64_t wrapper_received_at_stop_ = 0;
  uint64_t wrapper_published_at_stop_ = 0;
  uint64_t wrapper_dropped_at_stop_ = 0;
  uint64_t wrapper_frozen_ignored_at_stop_ = 0;
  int64_t previous_processed_clarius_timestamp_ns_ = 0;
  uint64_t clarius_timestamp_gap_count_ = 0;
  uint64_t clarius_estimated_missing_frame_count_ = 0;
  double clarius_max_timestamp_gap_ms_ = 0.0;

  struct ObservedRange {
    bool seen = false;
    double first = 0.0;
    double min = 0.0;
    double max = 0.0;
    void add(double value) {
      if (!seen) { seen = true; first = min = max = value; return; }
      min = std::min(min, value);
      max = std::max(max, value);
    }
    bool varied() const { return seen && (max - min) > 1e-9; }
  };
  ObservedRange observed_depth_mm_;
  ObservedRange observed_pixel_spacing_mm_;
  ObservedRange observed_microns_per_pixel_;
  ObservedRange observed_width_px_;
  ObservedRange observed_height_px_;
  ObservedRange observed_origin_x_microns_;
  ObservedRange observed_origin_y_microns_;
  ObservedRange observed_streamed_fps_;
  ObservedRange requested_speed_of_sound_m_s_;
  uint64_t imaging_frames_observed_ = 0;
  bool observed_tgc_populated_ = false;
  ObservedRange probe_version_;
  ObservedRange probe_elements_;
  ObservedRange probe_pitch_um_;
  ObservedRange probe_radius_mm_;
  ObservedRange probe_center_frequency_raw_;
  std::string declared_probe_model_ = "palhd3_linear";
  std::string declared_imaging_preset_;
  std::string declared_extended_fov_;
  double declared_focus_depth_mm_ = -1.0;
  double declared_overall_gain_percent_ = -1.0;
  double declared_imaging_frequency_mhz_ = -1.0;
  int64_t force_frame_window_before_ns_ = 10000000;
  int64_t force_frame_window_after_ns_ = 10000000;
  int64_t mocap_frame_window_before_ns_ = 16666667;
  int64_t mocap_frame_window_after_ns_ = 16666667;
  double us_mocap_time_offset_ms_ = 0.0;
  double clock_mapping_lower_quantile_ = 0.05;
  bool clock_mapping_valid_ = false;
  int64_t clock_mapping_clarius_origin_ns_ = 0;
  double clock_mapping_slope_ = 1.0;
  double clock_mapping_intercept_ns_ = 0.0;
  double clock_mapping_residual_p05_ms_ = 0.0;
  double clock_mapping_residual_median_ms_ = 0.0;
  double clock_mapping_residual_p95_ms_ = 0.0;
  std::string probe_rigid_body_name_ = "2";
  std::string robot_base_rigid_body_name_ = "";
  std::string phantom_rigid_body_name_ = "1";
  bool probe_tip_offset_valid_ = false;
  double probe_tip_offset_x_m_ = 0.0;
  double probe_tip_offset_y_m_ = 0.0;
  double probe_tip_offset_z_m_ = 0.0;
  std::string probe_tip_offset_source_;
  std::vector<ForceSample> force_history_;
  std::vector<FrameForceRecord> frame_force_records_;
  std::vector<MocapRigidBodySample> mocap_history_;
  std::vector<FrameMocapRecord> frame_mocap_records_;
  int64_t first_clarius_timestamp_ns_ = 0;
  int64_t last_clarius_timestamp_ns_ = 0;
  int64_t raw_package_size_bytes_ = 0;
  std::vector<int64_t> raw_package_size_bytes_by_path_;
  int32_t raw_b_timestamp_count_ = 0;
  int32_t raw_iqrf_timestamp_count_ = 0;
  bool raw_available_ = false;
  bool raw_request_attempted_ = false;
  std::chrono::system_clock::time_point start_time_;
  std::chrono::system_clock::time_point end_time_;
};

#endif // CLARIUS_GUI_DATASET_RECORDER_HPP
