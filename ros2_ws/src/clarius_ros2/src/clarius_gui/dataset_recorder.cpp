#include "clarius_gui/dataset_recorder.hpp"

#include <ament_index_cpp/get_package_prefix.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <future>
#include <iomanip>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>

namespace {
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

std::string nowStamp() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t time = std::chrono::system_clock::to_time_t(now);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      now.time_since_epoch()) %
                  1000;
  std::tm tm{};
  localtime_r(&time, &tm);
  std::ostringstream out;
  out << std::put_time(&tm, "%Y%m%d_%H%M%S") << "_" << std::setw(3)
      << std::setfill('0') << ms.count();
  return out.str();
}

bool makeDir(const std::string &path) {
  if (path.empty()) {
    return false;
  }
  return mkdir(path.c_str(), 0775) == 0 || errno == EEXIST;
}

bool makeDirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current += c;
    if (c == '/' && current.size() > 1 && !makeDir(current)) {
      return false;
    }
  }
  return makeDir(path);
}

std::string shellQuote(const std::string &value) {
  std::string quoted = "'";
  for (const char c : value) {
    if (c == '\'') quoted += "'\\''";
    else quoted += c;
  }
  return quoted + "'";
}

int64_t stampToNs(const builtin_interfaces::msg::Time &stamp) {
  return static_cast<int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;
}

void markerCentroid(const mocap4r2_msgs::msg::RigidBody &rigid_body,
                    int &count, double &x, double &y, double &z) {
  count = static_cast<int>(rigid_body.markers.size());
  if (count == 0) {
    x = y = z = std::numeric_limits<double>::quiet_NaN();
    return;
  }
  x = y = z = 0.0;
  for (const auto &marker : rigid_body.markers) {
    x += marker.translation.x;
    y += marker.translation.y;
    z += marker.translation.z;
  }
  const double inv_count = 1.0 / static_cast<double>(count);
  x *= inv_count;
  y *= inv_count;
  z *= inv_count;
}

void rotatePointByQuaternion(double qx, double qy, double qz, double qw,
                             double px, double py, double pz, double &rx,
                             double &ry, double &rz) {
  const double norm =
      std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  if (norm > 0.0) {
    qx /= norm;
    qy /= norm;
    qz /= norm;
    qw /= norm;
  }

  const double tx = 2.0 * (qy * pz - qz * py);
  const double ty = 2.0 * (qz * px - qx * pz);
  const double tz = 2.0 * (qx * py - qy * px);
  rx = px + qw * tx + (qy * tz - qz * ty);
  ry = py + qw * ty + (qz * tx - qx * tz);
  rz = pz + qw * tz + (qx * ty - qy * tx);
}

double sortedQuantile(const std::vector<double> &sorted, double q) {
  if (sorted.empty()) return 0.0;
  q = std::max(0.0, std::min(1.0, q));
  const double index = q * static_cast<double>(sorted.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(index));
  const size_t upper = static_cast<size_t>(std::ceil(index));
  const double alpha = index - static_cast<double>(lower);
  return sorted[lower] + alpha * (sorted[upper] - sorted[lower]);
}
} // namespace

DatasetRecorder::~DatasetRecorder() { shutdown(); }

void DatasetRecorder::setRawClient(
    const rclcpp::Client<clarius_ros2::srv::RequestRawData>::SharedPtr
        &client) {
  std::lock_guard<std::mutex> lock(mutex_);
  raw_client_ = client;
}

bool DatasetRecorder::start(const std::string &root_dir, int64_t operator_id) {
  stopWorkerIfDone();
  std::lock_guard<std::mutex> lock(mutex_);
  if (status_ == Status::Recording || status_ == Status::Saving) {
    return false;
  }

  session_id_ = nowStamp();
  operator_id_ = operator_id;
  sweep_id_ = "sweep_000";
  wrapper_received_at_start_ = wrapper_received_current_;
  wrapper_published_at_start_ = wrapper_published_current_;
  wrapper_dropped_at_start_ = wrapper_dropped_current_;
  wrapper_frozen_ignored_at_start_ = wrapper_frozen_ignored_current_;
  wrapper_received_at_stop_ = wrapper_received_at_start_;
  wrapper_published_at_stop_ = wrapper_published_at_start_;
  wrapper_dropped_at_stop_ = wrapper_dropped_at_start_;
  wrapper_frozen_ignored_at_stop_ = wrapper_frozen_ignored_at_start_;
  previous_processed_clarius_timestamp_ns_ = 0;
  clarius_timestamp_gap_count_ = 0;
  clarius_estimated_missing_frame_count_ = 0;
  clarius_max_timestamp_gap_ms_ = 0.0;
  imu_history_.clear();
  clock_mapping_valid_ = false;
  clock_mapping_clarius_origin_ns_ = 0;
  clock_mapping_slope_ = 1.0;
  clock_mapping_intercept_ns_ = 0.0;
  clock_mapping_residual_p05_ms_ = 0.0;
  clock_mapping_residual_median_ms_ = 0.0;
  clock_mapping_residual_p95_ms_ = 0.0;
  std::ostringstream folder_name;
  folder_name << "session_" << session_id_;
  if (operator_id_ >= 0) {
    folder_name << "_operator_" << std::setfill('0') << std::setw(3) << operator_id_;
  }
  output_folder_ = root_dir + "/" + folder_name.str();
  processed_dir_ = output_folder_ + "/clarius/processed";
  // This dataset records processed ultrasound only: no RAW or elastography.
  elastography_roi_dir_.clear();
  raw_dir_.clear();
  imu_dir_ = output_folder_ + "/imu";
  force_dir_ = output_folder_ + "/force_sensor";
  mocap_dir_ = output_folder_ + "/mocap";
  synchronization_dir_ = output_folder_ + "/synchronization";

  if (!makeDirs(processed_dir_) || !makeDirs(imu_dir_) || !makeDirs(force_dir_) ||
      !makeDirs(mocap_dir_) ||
      !makeDirs(synchronization_dir_)) {
    status_ = Status::Error;
    error_message_ = "Could not create dataset directories";
    return false;
  }

  if (!alignment_snapshot_source_.empty()) {
    const std::string snapshot_script =
        ament_index_cpp::get_package_prefix("clarius_ros2") +
        "/lib/clarius_ros2/snapshot_session_calibration.py";
    std::string command = "python3 " + shellQuote(snapshot_script) +
        " --session " + shellQuote(output_folder_) + " --alignment " +
        shellQuote(alignment_snapshot_source_);
    if (!transforms_snapshot_source_.empty()) {
      command += " --transforms " + shellQuote(transforms_snapshot_source_);
    }
    const int snapshot_result = std::system(command.c_str());
    if (snapshot_result != 0) {
      status_ = Status::Error;
      error_message_ =
          "Could not create immutable acquisition calibration snapshot";
      return false;
    }
  }

  frame_csv_.open(processed_dir_ + "/frame_metadata.csv",
                  std::ios::out | std::ios::trunc);
  if (!frame_csv_) {
    status_ = Status::Error;
    error_message_ = "Could not create frame_metadata.csv";
    return false;
  }

  frame_csv_ << "frame_index,path,ros_stamp_sec,ros_stamp_nanosec,"
                "image_frame_id,dataset_valid,acquisition_phase,"
                "clarius_timestamp_ns,fps,width,height,encoding,"
                "bits_per_pixel,image_size,microns_per_pixel,"
                "pixel_spacing_mm,speed_of_sound_m_s,origin_x_microns,origin_y_microns,"
                "angle,overlay,format,tgc_depth_mm,tgc_gain_db,active_array,active_array_source\n";
  imu_csv_.open(imu_dir_ + "/imu.csv", std::ios::out | std::ios::trunc);
  if (!imu_csv_) {
    status_ = Status::Error;
    error_message_ = "Could not create imu/imu.csv";
    frame_csv_.close();
    elastography_roi_csv_.close();
    return false;
  }
  imu_csv_ << std::setprecision(17);
  imu_csv_ << "timestamp_ns,gx,gy,gz,ax,ay,az,mx,my,mz,qw,qx,qy,qz,ros_receive_timestamp_ns,imu_frame_id\n";

  force_csv_.open(force_dir_ + "/wrench.csv", std::ios::out | std::ios::trunc);
  if (!force_csv_) {
    status_ = Status::Error;
    error_message_ = "Could not create force_sensor/wrench.csv";
    frame_csv_.close();
    elastography_roi_csv_.close();
    imu_csv_.close();
    return false;
  }
  force_csv_ << "sample_index,msg_stamp_sec,msg_stamp_nanosec,"
                "ros_receive_sec,ros_receive_nanosec,frame_id,"
                "force_x_n,force_y_n,force_z_n,"
                "torque_x_nm,torque_y_nm,torque_z_nm,"
                "gravity_compensation_valid,gravity_compensation_status,"
                "payload_mass_kg,"
                "com_x_m,com_y_m,com_z_m,"
                "gravity_x_mps2,gravity_y_mps2,gravity_z_mps2,"
                "bias_force_x_n,bias_force_y_n,bias_force_z_n,"
                "bias_torque_x_nm,bias_torque_y_nm,bias_torque_z_nm,"
                "gravity_force_x_n,gravity_force_y_n,gravity_force_z_n,"
                "gravity_torque_x_nm,gravity_torque_y_nm,"
                "gravity_torque_z_nm,"
                "contact_force_x_n,contact_force_y_n,contact_force_z_n,"
                "contact_torque_x_nm,contact_torque_y_nm,"
                "contact_torque_z_nm,"
                "probe_contact_force_x_n,probe_contact_force_y_n,"
                "probe_contact_force_z_n,"
                "probe_contact_torque_x_nm,probe_contact_torque_y_nm,"
                "probe_contact_torque_z_nm,"
                "probe_normal_force_signed_n,probe_tangential_force_n,"
                "probe_sensor_qx,probe_sensor_qy,probe_sensor_qz,"
                "probe_sensor_qw,probe_normal_x,probe_normal_y,"
                "probe_normal_z\n";

  force_by_frame_csv_.open(force_dir_ + "/force_by_frame.csv",
                           std::ios::out | std::ios::trunc);
  if (!force_by_frame_csv_) {
    status_ = Status::Error;
    error_message_ = "Could not create force_sensor/force_by_frame.csv";
    frame_csv_.close();
    elastography_roi_csv_.close();
    imu_csv_.close();
    force_csv_.close();
    return false;
  }
  force_by_frame_csv_
      << "frame_index,frame_ros_timestamp_ns,window_start_ns,window_end_ns,"
         "dataset_valid,acquisition_phase,"
         "image_frame_id,force_frame_id,sample_count,"
         "force_x_mean_n,force_y_mean_n,force_z_mean_n,force_norm_mean_n,"
         "force_x_min_n,force_y_min_n,force_z_min_n,force_norm_min_n,"
         "force_x_max_n,force_y_max_n,force_z_max_n,force_norm_max_n,"
         "force_x_std_n,force_y_std_n,force_z_std_n,force_norm_std_n,"
         "torque_x_mean_nm,torque_y_mean_nm,torque_z_mean_nm,"
         "torque_x_min_nm,torque_y_min_nm,torque_z_min_nm,"
         "torque_x_max_nm,torque_y_max_nm,torque_z_max_nm,"
         "torque_x_std_nm,torque_y_std_nm,torque_z_std_nm,"
         "contact_sample_count,"
         "contact_force_x_mean_n,contact_force_y_mean_n,"
         "contact_force_z_mean_n,contact_force_norm_mean_n,"
         "contact_torque_x_mean_nm,contact_torque_y_mean_nm,"
         "contact_torque_z_mean_nm,"
         "probe_contact_force_x_mean_n,probe_contact_force_y_mean_n,"
         "probe_contact_force_z_mean_n,probe_normal_force_signed_mean_n,"
         "probe_normal_force_signed_std_n,"
         "probe_tangential_force_mean_n\n";

  mocap_raw_csv_.open(mocap_dir_ + "/rigid_bodies_raw.csv",
                      std::ios::out | std::ios::trunc);
  if (!mocap_raw_csv_) {
    status_ = Status::Error;
    error_message_ = "Could not create mocap/rigid_bodies_raw.csv";
    frame_csv_.close();
    elastography_roi_csv_.close();
    imu_csv_.close();
    force_csv_.close();
    force_by_frame_csv_.close();
    return false;
  }
  mocap_raw_csv_
      << "sample_index,msg_stamp_sec,msg_stamp_nanosec,"
         "ros_receive_sec,ros_receive_nanosec,mocap_frame_number,"
         "rigid_body_name,x,y,z,qx,qy,qz,qw,marker_count,"
         "marker_centroid_x,marker_centroid_y,marker_centroid_z\n";

  mocap_markers_raw_csv_.open(mocap_dir_ + "/rigid_body_markers_raw.csv",
                              std::ios::out | std::ios::trunc);
  if (!mocap_markers_raw_csv_) {
    status_ = Status::Error;
    error_message_ = "Could not create mocap/rigid_body_markers_raw.csv";
    frame_csv_.close();
    elastography_roi_csv_.close();
    imu_csv_.close();
    force_csv_.close();
    force_by_frame_csv_.close();
    mocap_raw_csv_.close();
    return false;
  }
  mocap_markers_raw_csv_
      << "sample_index,msg_stamp_sec,msg_stamp_nanosec,"
         "ros_receive_sec,ros_receive_nanosec,mocap_frame_number,"
         "rigid_body_name,marker_ordinal,marker_index,marker_name,id_type,"
         "x,y,z\n";

  mocap_by_frame_csv_.open(mocap_dir_ + "/rigid_bodies_by_frame.csv",
                           std::ios::out | std::ios::trunc);
  if (!mocap_by_frame_csv_) {
    status_ = Status::Error;
    error_message_ = "Could not create mocap/rigid_bodies_by_frame.csv";
    frame_csv_.close();
    elastography_roi_csv_.close();
    imu_csv_.close();
    force_csv_.close();
    force_by_frame_csv_.close();
    mocap_raw_csv_.close();
    mocap_markers_raw_csv_.close();
    return false;
  }
  mocap_by_frame_csv_
      << "frame_index,frame_synchronized_timestamp_ns,window_start_ns,window_end_ns,"
         "image_frame_id,role,rigid_body_name,method,sample_count,"
         "nearest_time_offset_ms,pose_valid,x,y,z,qx,qy,qz,qw,"
         "position_std_x_m,position_std_y_m,position_std_z_m\n";

  queue_.clear();
  force_queue_.clear();
  mocap_queue_.clear();
  force_history_.clear();
  frame_force_records_.clear();
  mocap_history_.clear();
  frame_mocap_records_.clear();
  next_frame_index_ = 0;
  next_force_index_ = 0;
  saved_frames_ = 0;
  dropped_frames_ = 0;
  saved_force_samples_ = 0;
  dropped_force_samples_ = 0;
  next_mocap_index_ = 0;
  saved_mocap_messages_ = 0;
  saved_mocap_rigid_body_samples_ = 0;
  dropped_mocap_messages_ = 0;
  observed_depth_mm_ = {};
  observed_pixel_spacing_mm_ = {};
  observed_microns_per_pixel_ = {};
  observed_width_px_ = {};
  observed_height_px_ = {};
  observed_origin_x_microns_ = {};
  observed_origin_y_microns_ = {};
  observed_streamed_fps_ = {};
  requested_speed_of_sound_m_s_ = {};
  imaging_frames_observed_ = 0;
  observed_tgc_populated_ = false;
  probe_version_ = {};
  probe_elements_ = {};
  probe_pitch_um_ = {};
  probe_radius_mm_ = {};
  probe_center_frequency_raw_ = {};
  first_clarius_timestamp_ns_ = 0;
  last_clarius_timestamp_ns_ = 0;
  raw_package_path_.clear();
  raw_package_paths_.clear();
  raw_extension_.clear();
  raw_message_.clear();
  raw_package_size_bytes_ = 0;
  raw_package_size_bytes_by_path_.clear();
  raw_b_timestamp_count_ = 0;
  raw_iqrf_timestamp_count_ = 0;
  raw_available_ = false;
  raw_request_attempted_ = false;
  raw_availability_status_ = "not_requested";
  recording_ = true;
  finish_requested_ = false;
  raw_status_ = "Disabled";
  error_message_.clear();
  start_time_ = std::chrono::system_clock::now();
  end_time_ = start_time_;
  status_ = Status::Recording;

  worker_ = std::thread(&DatasetRecorder::workerLoop, this);
  return true;
}

void DatasetRecorder::stopAndSave() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (status_ != Status::Recording) {
    return;
  }
  recording_ = false;
  finish_requested_ = true;
  // Snapshot the wrapper counters at the recording boundary. The wrapper keeps
  // publishing while the recorder drains and writes the session to disk.
  wrapper_received_at_stop_ = wrapper_received_current_;
  wrapper_published_at_stop_ = wrapper_published_current_;
  wrapper_dropped_at_stop_ = wrapper_dropped_current_;
  wrapper_frozen_ignored_at_stop_ = wrapper_frozen_ignored_current_;
  end_time_ = std::chrono::system_clock::now();
  status_ = Status::Saving;
  raw_status_ = "Not available";
  cv_.notify_all();
}

void DatasetRecorder::enqueue(
    const sensor_msgs::msg::Image::ConstSharedPtr &image,
    const clarius_ros2::msg::ClariusFrameMetadata::ConstSharedPtr &metadata) {
  FramePacket packet;
  packet.image = image;
  packet.metadata = metadata;
  enqueue(packet);
}

void DatasetRecorder::enqueue(const FramePacket &packet_in) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (status_ != Status::Recording || !packet_in.image) {
    return;
  }

  // Discard the startup frame once per recording. Keep acquisition indices
  // stable: the first saved image is frame 1, not a renumbered frame 0.
  if (next_frame_index_ == 0) {
    ++next_frame_index_;
    return;
  }

  if (queue_.size() >= max_queue_size_) {
    queue_.pop_front();
    ++dropped_frames_;
  }
  FramePacket packet = packet_in;
  packet.index = next_frame_index_++;
  queue_.push_back(packet);
  cv_.notify_one();
}

void DatasetRecorder::enqueueImu(
    const clarius_ros2::msg::ClariusImuData::ConstSharedPtr &msg) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (status_ != Status::Recording || !msg || !imu_csv_) {
    return;
  }

  imu_csv_ << msg->clarius_timestamp_ns << "," << msg->gx << "," << msg->gy
           << "," << msg->gz << "," << msg->ax << "," << msg->ay << ","
           << msg->az << "," << msg->mx << "," << msg->my << "," << msg->mz
           << "," << msg->qw << "," << msg->qx << "," << msg->qy << ","
           << msg->qz << "," << rclcpp::Time(msg->header.stamp).nanoseconds()
           << "," << msg->header.frame_id << "\n";
  clarius_imu::Sample sample;
  sample.native_ns = msg->clarius_timestamp_ns;
  sample.received_ros_ns = rclcpp::Time(msg->header.stamp).nanoseconds();
  sample.vectors = {{msg->gx, msg->gy, msg->gz, msg->ax, msg->ay, msg->az,
                     msg->mx, msg->my, msg->mz}};
  sample.quaternion = {{msg->qw, msg->qx, msg->qy, msg->qz}};
  imu_history_.push_back(sample);
}

void DatasetRecorder::enqueueForce(
    const geometry_msgs::msg::WrenchStamped::ConstSharedPtr &msg,
    const rclcpp::Time &received_time) {
  ForcePacket packet;
  packet.wrench = msg;
  packet.received_time = received_time;
  enqueueForce(packet);
}

void DatasetRecorder::enqueueForce(const ForcePacket &packet_in) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (status_ != Status::Recording || !packet_in.wrench) {
    return;
  }

  if (force_queue_.size() >= max_force_queue_size_) {
    force_queue_.pop_front();
    ++dropped_force_samples_;
  }
  ForcePacket packet = packet_in;
  packet.index = next_force_index_++;
  force_queue_.push_back(packet);
  cv_.notify_one();
}

void DatasetRecorder::enqueueMocap(
    const mocap4r2_msgs::msg::RigidBodies::ConstSharedPtr &msg,
    const rclcpp::Time &received_time) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (status_ != Status::Recording || !msg) {
    return;
  }

  if (mocap_queue_.size() >= max_mocap_queue_size_) {
    mocap_queue_.pop_front();
    ++dropped_mocap_messages_;
  }
  MocapPacket packet;
  packet.rigid_bodies = msg;
  packet.received_time = received_time;
  packet.index = next_mocap_index_++;
  mocap_queue_.push_back(packet);
  cv_.notify_one();
}

void DatasetRecorder::setMocapOptions(
    const std::string &probe_rigid_body_name,
    const std::string &robot_base_rigid_body_name,
    const std::string &phantom_rigid_body_name, double window_before_ms,
    double window_after_ms) {
  std::lock_guard<std::mutex> lock(mutex_);
  probe_rigid_body_name_ = probe_rigid_body_name;
  robot_base_rigid_body_name_ = robot_base_rigid_body_name;
  phantom_rigid_body_name_ = phantom_rigid_body_name;
  if (window_before_ms > 0.0) {
    mocap_frame_window_before_ns_ =
        static_cast<int64_t>(window_before_ms * 1000000.0);
  }
  if (window_after_ms > 0.0) {
    mocap_frame_window_after_ns_ =
        static_cast<int64_t>(window_after_ms * 1000000.0);
  }
}

void DatasetRecorder::setTemporalSynchronizationOptions(
    double us_mocap_time_offset_ms, double lower_quantile) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (std::isfinite(us_mocap_time_offset_ms) &&
      std::abs(us_mocap_time_offset_ms) <= 1000.0) {
    us_mocap_time_offset_ms_ = us_mocap_time_offset_ms;
  }
  if (std::isfinite(lower_quantile) && lower_quantile >= 0.0 &&
      lower_quantile <= 0.5) {
    clock_mapping_lower_quantile_ = lower_quantile;
  }
}

void DatasetRecorder::setFixedFpsEnabled(bool enabled) {
  std::lock_guard<std::mutex> lock(mutex_);
  fixed_fps_enabled_ = enabled;
}

void DatasetRecorder::setForceReportEnabled(bool enabled) {
  std::lock_guard<std::mutex> lock(mutex_);
  force_report_enabled_ = enabled;
}

void DatasetRecorder::setCalibrationSnapshotSources(
    const std::string &alignment_config,
    const std::string &transforms_config) {
  std::lock_guard<std::mutex> lock(mutex_);
  alignment_snapshot_source_ = alignment_config;
  transforms_snapshot_source_ = transforms_config;
}

void DatasetRecorder::setProbeTipOffset(bool valid, double x_m, double y_m,
                                        double z_m,
                                        const std::string &source) {
  std::lock_guard<std::mutex> lock(mutex_);
  probe_tip_offset_valid_ = valid;
  probe_tip_offset_x_m_ = x_m;
  probe_tip_offset_y_m_ = y_m;
  probe_tip_offset_z_m_ = z_m;
  probe_tip_offset_source_ = source;
}

void DatasetRecorder::setAcquisitionOptions(
    const std::string &requested_raw_mode, bool hardware_sync_requested) {
  std::lock_guard<std::mutex> lock(mutex_);
  requested_raw_mode_ = requested_raw_mode == "IQ" ? "IQ" : "RF";
  hardware_sync_requested_ = hardware_sync_requested;
}

void DatasetRecorder::setWrapperFrameStatus(
    const std::string &buffer_mode, uint64_t queue_size, uint64_t received,
    uint64_t published, uint64_t dropped, uint64_t frozen_ignored) {
  std::lock_guard<std::mutex> lock(mutex_);
  wrapper_frame_buffer_mode_ = buffer_mode;
  wrapper_frame_queue_size_ = queue_size;
  wrapper_received_current_ = received;
  wrapper_published_current_ = published;
  wrapper_dropped_current_ = dropped;
  wrapper_frozen_ignored_current_ = frozen_ignored;
}

void DatasetRecorder::requestRawChunkAsync() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (status_ != Status::Recording || raw_dir_.empty()) {
      return;
    }
    raw_status_ = "Waiting for frozen buffer";
  }

  std::lock_guard<std::mutex> workers_lock(raw_chunk_workers_mutex_);
  raw_chunk_workers_.emplace_back([this]() {
    std::this_thread::sleep_for(std::chrono::seconds(6));
    requestRawDataFromWrapper(true);
  });
}

bool DatasetRecorder::isRecording() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return status_ == Status::Recording;
}

bool DatasetRecorder::saveForceTare(
    const std::array<double, 3> &force_bias_n,
    const std::array<double, 3> &torque_bias_nm, int sample_count,
    std::string &path) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (status_ != Status::Recording || force_dir_.empty()) {
    return false;
  }
  path = force_dir_ + "/recording_tare.yaml";
  std::ofstream out(path, std::ios::out | std::ios::trunc);
  if (!out) {
    return false;
  }
  out << std::setprecision(12)
      << "schema_version: 1\n"
      << "method: gravity_aware_before_viewer\n"
      << "sample_count: " << sample_count << "\n"
      << "force_bias_n: [" << force_bias_n[0] << ", " << force_bias_n[1]
      << ", " << force_bias_n[2] << "]\n"
      << "torque_bias_nm: [" << torque_bias_nm[0] << ", "
      << torque_bias_nm[1] << ", " << torque_bias_nm[2] << "]\n";
  out.close();
  return static_cast<bool>(out);
}

DatasetRecorder::Status DatasetRecorder::status() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return status_;
}

std::string DatasetRecorder::statusString() const {
  switch (status()) {
  case Status::Idle:
    return "Idle";
  case Status::Recording:
    return "Recording";
  case Status::Saving:
    return "Saving";
  case Status::Saved:
    return "Saved";
  case Status::Error:
    return "Error";
  }
  return "Error";
}

std::string DatasetRecorder::rawStatus() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return raw_status_;
}

std::string DatasetRecorder::sessionId() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return session_id_;
}

std::string DatasetRecorder::sweepId() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return sweep_id_;
}

std::string DatasetRecorder::outputFolder() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return output_folder_;
}

uint64_t DatasetRecorder::savedFrames() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return saved_frames_;
}

uint64_t DatasetRecorder::droppedFrames() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dropped_frames_;
}

uint64_t DatasetRecorder::savedForceSamples() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return saved_force_samples_;
}

uint64_t DatasetRecorder::droppedForceSamples() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dropped_force_samples_;
}

double DatasetRecorder::elapsedSeconds() const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto end =
      status_ == Status::Recording ? std::chrono::system_clock::now()
                                   : end_time_;
  return std::chrono::duration<double>(end - start_time_).count();
}

void DatasetRecorder::shutdown() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    recording_ = false;
    finish_requested_ = true;
    cv_.notify_all();
  }
  if (worker_.joinable()) {
    worker_.join();
  }
  joinRawChunkWorkers();
}

void DatasetRecorder::joinRawChunkWorkers() {
  std::vector<std::thread> workers;
  {
    std::lock_guard<std::mutex> lock(raw_chunk_workers_mutex_);
    workers.swap(raw_chunk_workers_);
  }
  for (auto &worker : workers) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

void DatasetRecorder::stopWorkerIfDone() {
  if (worker_.joinable() &&
      (status_ == Status::Saved || status_ == Status::Error ||
       status_ == Status::Idle)) {
    worker_.join();
  }
}

void DatasetRecorder::workerLoop() {
  while (true) {
    FramePacket packet;
    ForcePacket force_packet;
    MocapPacket mocap_packet;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this]() {
        return !queue_.empty() || !force_queue_.empty() ||
               !mocap_queue_.empty() || finish_requested_;
      });
      if (!queue_.empty()) {
        packet = queue_.front();
        queue_.pop_front();
      } else if (!force_queue_.empty()) {
        force_packet = force_queue_.front();
        force_queue_.pop_front();
      } else if (!mocap_queue_.empty()) {
        mocap_packet = mocap_queue_.front();
        mocap_queue_.pop_front();
      } else if (finish_requested_) {
        break;
      }
    }

    if (packet.image) {
      writeFrame(packet);
      // Elastography ROI export is disabled for this dataset.
    }
    if (force_packet.wrench) {
      writeForceSample(force_packet);
    }
    if (mocap_packet.rigid_bodies) {
      writeMocapSample(mocap_packet);
    }
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (frame_csv_) {
      frame_csv_.close();
    }
    if (elastography_roi_csv_) {
      elastography_roi_csv_.close();
    }
    if (imu_csv_) {
      imu_csv_.close();
    }
    if (force_csv_) {
      force_csv_.close();
    }
    if (mocap_raw_csv_) {
      mocap_raw_csv_.close();
    }
    if (mocap_markers_raw_csv_) {
      mocap_markers_raw_csv_.close();
    }
    finalizeFrameClockMappingLocked();
    writeFrameClockMappingLocked();
    writeImuSynchronizationLocked();
    writeForceFrameSummariesLocked();
    if (force_by_frame_csv_) {
      force_by_frame_csv_.close();
    }
    writeMocapFrameSummariesLocked();
    if (mocap_by_frame_csv_) {
      mocap_by_frame_csv_.close();
    }
    raw_status_ = "Disabled";
  }

  joinRawChunkWorkers();
  std::string completed_session;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    writeSessionJsonLocked();
    completed_session = output_folder_;
  }
  if (!completed_session.empty() && clarius_enabled_) {
    // Adapt the session snapshot before any replay/export post-processing.
    // Failure must not prevent the original sensor data from being retained.
    try {
      const std::string adapt_script =
          ament_index_cpp::get_package_prefix("clarius_ros2") +
          "/lib/clarius_ros2/adapt_session_image_plane.py";
      const int result = std::system(("python3 " + shellQuote(adapt_script) +
                                     " " + shellQuote(completed_session)).c_str());
      if (result != 0) throw std::runtime_error("image-plane adaptation failed");
    } catch (const std::exception &exception) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_message_ = std::string("Session calibration: ") + exception.what();
      writeSessionJsonLocked();
    }
    try {
      const std::string script =
          ament_index_cpp::get_package_prefix("clarius_ros2") +
          "/lib/clarius_ros2/postprocess_frame_quality.py";
      const std::string video_script =
          ament_index_cpp::get_package_prefix("clarius_ros2") +
          "/lib/clarius_ros2/make_probe_video.py";
      const std::string force_report_script =
          ament_index_cpp::get_package_prefix("clarius_ros2") +
          "/lib/clarius_ros2/report_force_calibration.py";
      const std::string processed = completed_session + "/clarius/processed";
      const std::string clean_manifest =
          completed_session + "/quality_control/frame_metadata_clean.csv";
      std::string command;
      command = "python3 " + shellQuote(script) + " --session " +
          shellQuote(completed_session) +
          " --margin-s 0.5 --max-speed-m-s 0.10 && python3 " +
          shellQuote(video_script) + " " + shellQuote(processed) + " -o " +
          shellQuote(completed_session + "/probe_video_full.mp4") +
          " --preset veryfast && python3 " + shellQuote(video_script) + " " +
          shellQuote(processed) + " --metadata-csv " +
          shellQuote(clean_manifest) + " -o " +
          shellQuote(completed_session + "/probe_video_clean.mp4") +
          " --preset veryfast";
      if (force_report_enabled_) {
        command += " && python3 " + shellQuote(force_report_script) +
                   " --session " + shellQuote(completed_session);
      }
      if (fixed_fps_enabled_) {
        const std::string fixed_script=ament_index_cpp::get_package_prefix("clarius_ros2")+
            "/lib/clarius_ros2/make_fixed_fps.py";
        // Generate the retained-frame delivery view independently of quality/video checks.
        const std::string fixed_command="python3 "+shellQuote(fixed_script)+" "+shellQuote(completed_session)+" --fixed-fps";
        if(std::system(fixed_command.c_str())!=0)
          throw std::runtime_error("Could not create fixed 20 fps timeline; originals preserved");
        command += " && python3 "+shellQuote(video_script)+" "+shellQuote(processed)+
            " --metadata-csv "+shellQuote(completed_session+"/clarius/fixed_fps_20/frame_metadata.csv")+
            " --fps 20 -o "+shellQuote(completed_session+"/probe_video_20fps.mp4")+" --preset veryfast";
      }
      const int result = std::system(command.c_str());
      if (result != 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_message_ =
            "Automatic post-processing/video generation failed with exit code " +
            std::to_string(result) + ". Original frames were preserved.";
        writeSessionJsonLocked();
      }
    } catch (const std::exception &exception) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_message_ =
          std::string("Automatic frame-quality post-processing failed: ") +
          exception.what();
      writeSessionJsonLocked();
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (status_ != Status::Error) status_ = Status::Saved;
  }
}

void DatasetRecorder::writeFrame(const FramePacket &packet) {
  const auto &image = *packet.image;
  std::ostringstream filename;
  filename << "frame_" << std::setw(8) << std::setfill('0') << packet.index;

  const std::string stream_dir = "clarius/processed";
  std::string relative_path;
  std::string full_path;
  if (image.encoding == "mono8") {
    relative_path = stream_dir + "/" + filename.str() + ".pgm";
    full_path = output_folder_ + "/" + relative_path;
    std::ofstream out(full_path, std::ios::binary);
    if (!out) {
      setError("Could not write processed frame");
      return;
    }
    out << "P5\n" << image.width << " " << image.height << "\n255\n";
    out.write(reinterpret_cast<const char *>(image.data.data()),
              static_cast<std::streamsize>(image.data.size()));
  } else {
    relative_path = stream_dir + "/" + filename.str() + ".rgba";
    full_path = output_folder_ + "/" + relative_path;
    std::ofstream out(full_path, std::ios::binary);
    if (!out) {
      setError("Could not write processed frame");
      return;
    }
    out.write(reinterpret_cast<const char *>(image.data.data()),
              static_cast<std::streamsize>(image.data.size()));
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (!frame_csv_) {
    return;
  }

  const auto stamp = image.header.stamp;
  const int64_t frame_time_ns =
      static_cast<int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;

  frame_csv_ << packet.index << "," << relative_path << "," << stamp.sec
             << "," << stamp.nanosec << ",\""
             << jsonEscape(image.header.frame_id) << "\"," 
             << (packet.dataset_valid ? 1 : 0) << ",\""
             << (packet.dataset_valid ? "dataset" : "tare") << "\",";
  if (packet.metadata) {
    const auto &m = *packet.metadata;
    if (previous_processed_clarius_timestamp_ns_ > 0 &&
        m.clarius_timestamp_ns > previous_processed_clarius_timestamp_ns_ &&
        m.fps > 0.0) {
      const int64_t delta_ns = m.clarius_timestamp_ns -
                               previous_processed_clarius_timestamp_ns_;
      const double expected_ns = 1.0e9 / m.fps;
      clarius_max_timestamp_gap_ms_ = std::max(
          clarius_max_timestamp_gap_ms_,
          static_cast<double>(delta_ns) / 1.0e6);
      if (static_cast<double>(delta_ns) > 1.5 * expected_ns) {
        ++clarius_timestamp_gap_count_;
        const auto periods = static_cast<uint64_t>(std::llround(
            static_cast<double>(delta_ns) / expected_ns));
        if (periods > 1) {
          clarius_estimated_missing_frame_count_ += periods - 1;
        }
      }
    }
    // Imaging geometry actually in force, taken from the frame itself. The
    // scanner reports microns per pixel with a 1:1 axial/lateral aspect, so the
    // imaged depth is simply the image height in millimetres.
    ++imaging_frames_observed_;
    if (m.microns_per_pixel > 0.0 && m.height > 0) {
      observed_depth_mm_.add(static_cast<double>(m.height) *
                             m.microns_per_pixel / 1000.0);
    }
    observed_microns_per_pixel_.add(m.microns_per_pixel);
    observed_pixel_spacing_mm_.add(m.pixel_spacing_mm);
    observed_width_px_.add(static_cast<double>(m.width));
    observed_height_px_.add(static_cast<double>(m.height));
    observed_origin_x_microns_.add(m.origin_x_microns);
    observed_origin_y_microns_.add(m.origin_y_microns);
    if (m.fps > 0.0) observed_streamed_fps_.add(m.fps);
    requested_speed_of_sound_m_s_.add(m.speed_of_sound_m_s);
    for (size_t i = 0; i < m.tgc_gain_db.size(); ++i)
      if (m.tgc_gain_db[i] != 0.0 || m.tgc_depth_mm[i] != 0.0)
        observed_tgc_populated_ = true;
    // castProbeInfo, forwarded on every frame. -1 means the probe had not
    // answered yet, which is not a reading and must not be averaged in.
    if (m.probe_elements >= 0) {
      probe_version_.add(m.probe_version);
      probe_elements_.add(m.probe_elements);
      probe_pitch_um_.add(m.probe_pitch_um);
      probe_radius_mm_.add(m.probe_radius_mm);
      probe_center_frequency_raw_.add(m.probe_center_frequency_raw);
    }

    previous_processed_clarius_timestamp_ns_ = m.clarius_timestamp_ns;
    if (m.clarius_timestamp_ns > 0) {
      if (first_clarius_timestamp_ns_ == 0) {
        first_clarius_timestamp_ns_ = m.clarius_timestamp_ns;
      }
      last_clarius_timestamp_ns_ = m.clarius_timestamp_ns;
    }
    frame_csv_ << m.clarius_timestamp_ns << "," << m.fps << "," << m.width
               << "," << m.height << "," << m.encoding << ","
               << m.bits_per_pixel << "," << m.image_size << ","
               << m.microns_per_pixel << "," << m.pixel_spacing_mm << ","
               << m.speed_of_sound_m_s << ","
               << m.origin_x_microns << "," << m.origin_y_microns << ","
               << m.angle << "," << m.overlay << "," << m.format << ",\"";
    for (size_t i = 0; i < m.tgc_depth_mm.size(); ++i) {
      frame_csv_ << (i ? ";" : "") << m.tgc_depth_mm[i];
    }
    frame_csv_ << "\",\"";
    for (size_t i = 0; i < m.tgc_gain_db.size(); ++i) {
      frame_csv_ << (i ? ";" : "") << m.tgc_gain_db[i];
    }
    frame_csv_ << "\"," << m.active_array << "," << m.active_array_source << "\n";
  } else {
    frame_csv_ << ",," << image.width << "," << image.height << ","
               << image.encoding << ",,,,,,,,,,,\"\",\"\",unknown,missing_frame_metadata\n";
  }
  FrameForceRecord force_record;
  force_record.frame_index = packet.index;
  force_record.frame_timestamp_ns = frame_time_ns;
  force_record.image_frame_id = image.header.frame_id;
  force_record.dataset_valid = packet.dataset_valid;
  frame_force_records_.push_back(force_record);
  FrameMocapRecord mocap_record;
  mocap_record.frame_index = packet.index;
  mocap_record.frame_timestamp_ns = frame_time_ns;
  mocap_record.callback_timestamp_ns = frame_time_ns;
  mocap_record.clarius_timestamp_ns =
      packet.metadata ? packet.metadata->clarius_timestamp_ns : 0;
  mocap_record.image_frame_id = image.header.frame_id;
  mocap_record.dataset_valid = packet.dataset_valid;
  frame_mocap_records_.push_back(mocap_record);
  ++saved_frames_;
}

void DatasetRecorder::writeElastographyRoi(const FramePacket &packet) {
  const auto &image = *packet.image;
  if (image.encoding != "rgba8" || image.width == 0 || image.height == 0 ||
      image.step < image.width * 4 ||
      image.data.size() < static_cast<size_t>(image.step) * image.height) {
    return;
  }

  int min_x = static_cast<int>(image.width);
  int min_y = static_cast<int>(image.height);
  int max_x = -1;
  int max_y = -1;
  uint64_t colored_pixels = 0;

  for (uint32_t y = 0; y < image.height; ++y) {
    const uint8_t *row = image.data.data() + static_cast<size_t>(y) * image.step;
    for (uint32_t x = 0; x < image.width; ++x) {
      const uint8_t r = row[x * 4 + 0];
      const uint8_t g = row[x * 4 + 1];
      const uint8_t b = row[x * 4 + 2];
      const uint8_t max_c = r > g ? (r > b ? r : b) : (g > b ? g : b);
      const uint8_t min_c = r < g ? (r < b ? r : b) : (g < b ? g : b);
      if (max_c > 40 && max_c - min_c > 25) {
        if (static_cast<int>(x) < min_x) {
          min_x = static_cast<int>(x);
        }
        if (static_cast<int>(y) < min_y) {
          min_y = static_cast<int>(y);
        }
        if (static_cast<int>(x) > max_x) {
          max_x = static_cast<int>(x);
        }
        if (static_cast<int>(y) > max_y) {
          max_y = static_cast<int>(y);
        }
        ++colored_pixels;
      }
    }
  }

  if (colored_pixels < 100 || max_x < min_x || max_y < min_y) {
    return;
  }

  const int roi_width = max_x - min_x + 1;
  const int roi_height = max_y - min_y + 1;
  std::ostringstream filename;
  filename << "roi_frame_" << std::setw(8) << std::setfill('0')
           << packet.index << ".rgba";
  const std::string relative_path =
      "clarius/elastography_roi/" + filename.str();
  const std::string full_path = output_folder_ + "/" + relative_path;

  std::ofstream out(full_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    setError("Could not write elastography ROI frame");
    return;
  }

  for (int y = min_y; y <= max_y; ++y) {
    const uint8_t *row =
        image.data.data() + static_cast<size_t>(y) * image.step + min_x * 4;
    out.write(reinterpret_cast<const char *>(row),
              static_cast<std::streamsize>(roi_width * 4));
  }
  if (!out) {
    setError("Could not write elastography ROI frame");
    return;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (!elastography_roi_csv_) {
    return;
  }

  int64_t clarius_timestamp_ns = 0;
  double pixel_spacing_mm = 0.0;
  if (packet.metadata) {
    clarius_timestamp_ns = packet.metadata->clarius_timestamp_ns;
    pixel_spacing_mm = packet.metadata->pixel_spacing_mm;
  }

  elastography_roi_csv_ << packet.index << "," << relative_path << ","
                        << min_x << "," << min_y << "," << roi_width << ","
                        << roi_height << "," << image.width << ","
                        << image.height << "," << clarius_timestamp_ns << ","
                        << pixel_spacing_mm << "\n";
}

void DatasetRecorder::writeForceSample(const ForcePacket &packet) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!force_csv_ || !packet.wrench) {
    return;
  }

  const auto &msg = *packet.wrench;
  force_csv_ << packet.index << "," << msg.header.stamp.sec << ","
             << msg.header.stamp.nanosec << ","
             << packet.received_time.nanoseconds() / 1000000000 << ","
             << packet.received_time.nanoseconds() % 1000000000 << ","
             << jsonEscape(msg.header.frame_id) << ","
             << msg.wrench.force.x << "," << msg.wrench.force.y << ","
             << msg.wrench.force.z << "," << msg.wrench.torque.x << ","
             << msg.wrench.torque.y << "," << msg.wrench.torque.z << ","
             << (packet.compensation_valid ? 1 : 0) << ",\""
             << jsonEscape(packet.compensation_status) << "\","
             << packet.payload_mass_kg << "," << packet.com_x_m << ","
             << packet.com_y_m << "," << packet.com_z_m << ","
             << packet.gravity_x_mps2 << "," << packet.gravity_y_mps2 << ","
             << packet.gravity_z_mps2 << "," << packet.bias_force_x_n << ","
             << packet.bias_force_y_n << "," << packet.bias_force_z_n << ","
             << packet.bias_torque_x_nm << "," << packet.bias_torque_y_nm
             << "," << packet.bias_torque_z_nm << ","
             << packet.gravity_force_x_n << "," << packet.gravity_force_y_n
             << "," << packet.gravity_force_z_n << ","
             << packet.gravity_torque_x_nm << ","
             << packet.gravity_torque_y_nm << ","
             << packet.gravity_torque_z_nm << ","
             << packet.contact_force_x_n << "," << packet.contact_force_y_n
             << "," << packet.contact_force_z_n << ","
             << packet.contact_torque_x_nm << ","
             << packet.contact_torque_y_nm << ","
             << packet.contact_torque_z_nm << ","
             << packet.probe_contact_force_x_n << ","
             << packet.probe_contact_force_y_n << ","
             << packet.probe_contact_force_z_n << ","
             << packet.probe_contact_torque_x_nm << ","
             << packet.probe_contact_torque_y_nm << ","
             << packet.probe_contact_torque_z_nm << ","
             << packet.probe_normal_force_n << ","
             << packet.probe_tangential_force_n << ","
             << packet.probe_sensor_qx << "," << packet.probe_sensor_qy << ","
             << packet.probe_sensor_qz << "," << packet.probe_sensor_qw << ","
             << packet.probe_normal_x << "," << packet.probe_normal_y << ","
             << packet.probe_normal_z << "\n";
  int64_t timestamp_ns =
      static_cast<int64_t>(msg.header.stamp.sec) * 1000000000LL +
      msg.header.stamp.nanosec;
  if (timestamp_ns <= 0) {
    timestamp_ns = packet.received_time.nanoseconds();
  }

  ForceSample sample;
  sample.timestamp_ns = timestamp_ns;
  sample.frame_id = msg.header.frame_id;
  sample.force_x = msg.wrench.force.x;
  sample.force_y = msg.wrench.force.y;
  sample.force_z = msg.wrench.force.z;
  sample.torque_x = msg.wrench.torque.x;
  sample.torque_y = msg.wrench.torque.y;
  sample.torque_z = msg.wrench.torque.z;
  sample.compensation_valid = packet.compensation_valid;
  sample.contact_force_x = packet.contact_force_x_n;
  sample.contact_force_y = packet.contact_force_y_n;
  sample.contact_force_z = packet.contact_force_z_n;
  sample.contact_torque_x = packet.contact_torque_x_nm;
  sample.contact_torque_y = packet.contact_torque_y_nm;
  sample.contact_torque_z = packet.contact_torque_z_nm;
  sample.probe_contact_force_x = packet.probe_contact_force_x_n;
  sample.probe_contact_force_y = packet.probe_contact_force_y_n;
  sample.probe_contact_force_z = packet.probe_contact_force_z_n;
  sample.probe_normal_force = packet.probe_normal_force_n;
  sample.probe_tangential_force = packet.probe_tangential_force_n;
  force_history_.push_back(sample);

  ++saved_force_samples_;
}

void DatasetRecorder::writeMocapSample(const MocapPacket &packet) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!mocap_raw_csv_ || !packet.rigid_bodies) {
    return;
  }

  const auto &msg = *packet.rigid_bodies;
  int64_t timestamp_ns = stampToNs(msg.header.stamp);
  if (timestamp_ns <= 0) {
    timestamp_ns = packet.received_time.nanoseconds();
  }

  for (const auto &rigid_body : msg.rigidbodies) {
    if (rigid_body.rigid_body_name != probe_rigid_body_name_ &&
        rigid_body.rigid_body_name != phantom_rigid_body_name_ &&
        (robot_base_rigid_body_name_.empty() || rigid_body.rigid_body_name != robot_base_rigid_body_name_)) continue;
    int marker_count = 0;
    double centroid_x = 0.0;
    double centroid_y = 0.0;
    double centroid_z = 0.0;
    markerCentroid(rigid_body, marker_count, centroid_x, centroid_y,
                   centroid_z);

    mocap_raw_csv_ << packet.index << "," << msg.header.stamp.sec << ","
                   << msg.header.stamp.nanosec << ","
                   << packet.received_time.nanoseconds() / 1000000000 << ","
                   << packet.received_time.nanoseconds() % 1000000000 << ","
                   << msg.frame_number << ",\""
                   << jsonEscape(rigid_body.rigid_body_name) << "\","
                   << rigid_body.pose.position.x << ","
                   << rigid_body.pose.position.y << ","
                   << rigid_body.pose.position.z << ","
                   << rigid_body.pose.orientation.x << ","
                   << rigid_body.pose.orientation.y << ","
                   << rigid_body.pose.orientation.z << ","
                   << rigid_body.pose.orientation.w << "," << marker_count
                   << "," << centroid_x << "," << centroid_y << ","
                   << centroid_z << "\n";

    if (mocap_markers_raw_csv_) {
      for (size_t marker_i = 0; marker_i < rigid_body.markers.size();
           ++marker_i) {
        const auto &marker = rigid_body.markers[marker_i];
        mocap_markers_raw_csv_
            << packet.index << "," << msg.header.stamp.sec << ","
            << msg.header.stamp.nanosec << ","
            << packet.received_time.nanoseconds() / 1000000000 << ","
            << packet.received_time.nanoseconds() % 1000000000 << ","
            << msg.frame_number << ",\"" << jsonEscape(rigid_body.rigid_body_name)
            << "\"," << marker_i << "," << marker.marker_index << ",\""
            << jsonEscape(marker.marker_name) << "\"," << int(marker.id_type)
            << "," << marker.translation.x << "," << marker.translation.y
            << "," << marker.translation.z << "\n";
      }
    }

    MocapRigidBodySample sample;
    sample.sample_index = packet.index;
    sample.timestamp_ns = timestamp_ns;
    sample.frame_number = msg.frame_number;
    sample.rigid_body_name = rigid_body.rigid_body_name;
    sample.x = rigid_body.pose.position.x;
    sample.y = rigid_body.pose.position.y;
    sample.z = rigid_body.pose.position.z;
    sample.qx = rigid_body.pose.orientation.x;
    sample.qy = rigid_body.pose.orientation.y;
    sample.qz = rigid_body.pose.orientation.z;
    sample.qw = rigid_body.pose.orientation.w;
    sample.marker_count = marker_count;
    sample.marker_centroid_x = centroid_x;
    sample.marker_centroid_y = centroid_y;
    sample.marker_centroid_z = centroid_z;
    mocap_history_.push_back(sample);
    ++saved_mocap_rigid_body_samples_;
  }

  ++saved_mocap_messages_;
}
//sincronization clarius ros and bota ros 
void DatasetRecorder::finalizeFrameClockMappingLocked() {
  std::vector<const FrameMocapRecord *> valid;
  valid.reserve(frame_mocap_records_.size());
  for (const auto &record : frame_mocap_records_) {
    if (record.clarius_timestamp_ns > 0 && record.callback_timestamp_ns > 0)
      valid.push_back(&record);
  }

  clock_mapping_valid_ = valid.size() >= 10;
  if (valid.empty()) {
    for (auto &record : frame_mocap_records_) {
      record.synchronized_timestamp_ns =
          record.callback_timestamp_ns + static_cast<int64_t>(
              std::llround(us_mocap_time_offset_ms_ * 1.0e6));
      record.frame_timestamp_ns = record.synchronized_timestamp_ns;
    }
    return;
  }

  clock_mapping_clarius_origin_ns_ = valid.front()->clarius_timestamp_ns;
  long double mean_x = 0.0L, mean_y = 0.0L;
  for (const auto *record : valid) {
    mean_x += static_cast<long double>(record->clarius_timestamp_ns -
                                       clock_mapping_clarius_origin_ns_);
    mean_y += static_cast<long double>(record->callback_timestamp_ns);
  }
  mean_x /= static_cast<long double>(valid.size());
  mean_y /= static_cast<long double>(valid.size());

  long double covariance = 0.0L, variance = 0.0L;
  for (const auto *record : valid) {
    const long double x = static_cast<long double>(
        record->clarius_timestamp_ns - clock_mapping_clarius_origin_ns_);
    const long double y =
        static_cast<long double>(record->callback_timestamp_ns);
    covariance += (x - mean_x) * (y - mean_y);
    variance += (x - mean_x) * (x - mean_x);
  }
  const int64_t span_ns = valid.back()->clarius_timestamp_ns -
                          valid.front()->clarius_timestamp_ns;
  double fitted_slope =
      variance > 0.0L ? static_cast<double>(covariance / variance) : 1.0;
  // Drift is only identifiable over a sufficiently long sweep. Reject an
  // implausible fit rather than converting network stalls into clock drift.
  if (span_ns < 2000000000LL || !std::isfinite(fitted_slope) ||
      fitted_slope < 0.999 || fitted_slope > 1.001) {
    fitted_slope = 1.0;
  }
  clock_mapping_slope_ = fitted_slope;

  std::vector<double> intercept_candidates;
  intercept_candidates.reserve(valid.size());
  for (const auto *record : valid) {
    const double x = static_cast<double>(record->clarius_timestamp_ns -
                                         clock_mapping_clarius_origin_ns_);
    intercept_candidates.push_back(
        static_cast<double>(record->callback_timestamp_ns) -
        clock_mapping_slope_ * x);
  }
  std::sort(intercept_candidates.begin(), intercept_candidates.end());
  // A lower-envelope estimator removes variable Wi-Fi/callback delay without
  // pretending to know the remaining fixed transport latency.
  clock_mapping_intercept_ns_ = sortedQuantile(
      intercept_candidates, clock_mapping_lower_quantile_);

  std::vector<double> residual_ms;
  residual_ms.reserve(valid.size());
  for (const auto *record : valid) {
    const double x = static_cast<double>(record->clarius_timestamp_ns -
                                         clock_mapping_clarius_origin_ns_);
    const double predicted =
        clock_mapping_intercept_ns_ + clock_mapping_slope_ * x;
    residual_ms.push_back(
        (static_cast<double>(record->callback_timestamp_ns) - predicted) /
        1.0e6);
  }
  std::sort(residual_ms.begin(), residual_ms.end());
  clock_mapping_residual_p05_ms_ = sortedQuantile(residual_ms, 0.05);
  clock_mapping_residual_median_ms_ = sortedQuantile(residual_ms, 0.50);
  clock_mapping_residual_p95_ms_ = sortedQuantile(residual_ms, 0.95);

  const int64_t manual_offset_ns = static_cast<int64_t>(
      std::llround(us_mocap_time_offset_ms_ * 1.0e6));
  for (auto &record : frame_mocap_records_) {
    if (clock_mapping_valid_ && record.clarius_timestamp_ns > 0) {
      const double x = static_cast<double>(record.clarius_timestamp_ns -
                                           clock_mapping_clarius_origin_ns_);
      const double estimated =
          clock_mapping_intercept_ns_ + clock_mapping_slope_ * x;
      record.synchronized_timestamp_ns =
          static_cast<int64_t>(std::llround(estimated)) + manual_offset_ns;
      record.clock_mapping_residual_ms =
          (static_cast<double>(record.callback_timestamp_ns) - estimated) /
          1.0e6;
      record.clock_mapping_valid = true;
    } else {
      record.synchronized_timestamp_ns =
          record.callback_timestamp_ns + manual_offset_ns;
      record.clock_mapping_residual_ms = 0.0;
      record.clock_mapping_valid = false;
    }
    record.frame_timestamp_ns = record.synchronized_timestamp_ns;
  }

  // Force and mocap summaries must use exactly the same acquisition-time
  // estimate for each ultrasound frame. FrameForceRecord is initially stamped
  // at callback entry, then replaced here after the Clarius->ROS clock mapping
  // has been fitted over the complete recording.
  for (auto &force_record : frame_force_records_) {
    const auto mapped = std::find_if(
        frame_mocap_records_.begin(), frame_mocap_records_.end(),
        [&force_record](const FrameMocapRecord &record) {
          return record.frame_index == force_record.frame_index;
        });
    if (mapped != frame_mocap_records_.end()) {
      force_record.frame_timestamp_ns = mapped->synchronized_timestamp_ns;
    }
  }
}

void DatasetRecorder::writeFrameClockMappingLocked() {
  frame_time_mapping_csv_.open(
      synchronization_dir_ + "/frame_time_mapping.csv",
      std::ios::out | std::ios::trunc);
  if (!frame_time_mapping_csv_) {
    status_ = Status::Error;
    error_message_ = "Could not create synchronization/frame_time_mapping.csv";
    return;
  }
  frame_time_mapping_csv_
      << "frame_index,clarius_timestamp_ns,callback_entry_ros_timestamp_ns,"
         "estimated_acquisition_ros_timestamp_ns,manual_us_mocap_offset_ms,"
         "association_timestamp_ns,clock_mapping_valid,"
         "callback_minus_estimate_ms,dataset_valid,acquisition_phase\n";
  for (const auto &record : frame_mocap_records_) {
    const int64_t estimated_without_manual =
        record.synchronized_timestamp_ns - static_cast<int64_t>(
            std::llround(us_mocap_time_offset_ms_ * 1.0e6));
    frame_time_mapping_csv_
        << record.frame_index << "," << record.clarius_timestamp_ns << ","
        << record.callback_timestamp_ns << ","
        << estimated_without_manual << "," << us_mocap_time_offset_ms_ << ","
        << record.synchronized_timestamp_ns << ","
        << (record.clock_mapping_valid ? 1 : 0) << ","
        << record.clock_mapping_residual_ms << ","
        << (record.dataset_valid ? 1 : 0) << ",\""
        << (record.dataset_valid ? "dataset" : "tare") << "\"\n";
  }
  frame_time_mapping_csv_.close();
}

void DatasetRecorder::writeImuSynchronizationLocked() {
  std::ofstream mapping(synchronization_dir_ + "/imu_time_mapping.csv");
  std::ofstream aligned(imu_dir_ + "/imu_by_frame.csv");
  if (!mapping || !aligned) {
    status_ = Status::Error;
    error_message_ = "Could not create IMU synchronization outputs";
    return;
  }
  mapping << std::setprecision(17)
          << "sample_index,clarius_timestamp_ns,ros_receive_timestamp_ns,"
             "estimated_acquisition_ros_timestamp_ns,clock_mapping_valid,"
             "receive_minus_estimate_ms\n";
  aligned << std::setprecision(17)
          << "frame_index,clarius_timestamp_ns,association_timestamp_ns,"
             "clock_mapping_valid,imu_valid,left_clarius_timestamp_ns,"
             "right_clarius_timestamp_ns,gx,gy,gz,ax,ay,az,mx,my,mz,"
             "qw,qx,qy,qz\n";
  bool monotonic = true;
  for (size_t i = 1; i < imu_history_.size(); ++i) {
    if (imu_history_[i].native_ns < imu_history_[i-1].native_ns)
      monotonic = false;
  }
  // Do not silently blend separate clock epochs after a reconnect/reset.
  const bool mapping_valid = clock_mapping_valid_ && monotonic;
  for (size_t i = 0; i < imu_history_.size(); ++i) {
    const auto &sample = imu_history_[i];
    mapping << i << ',' << sample.native_ns << ',' << sample.received_ros_ns << ',';
    if (mapping_valid) {
      const long double estimated = clock_mapping_intercept_ns_ +
          static_cast<long double>(clock_mapping_slope_) *
          (sample.native_ns - clock_mapping_clarius_origin_ns_);
      mapping << std::llround(estimated) << ",1,"
              << (sample.received_ros_ns - estimated) / 1.0e6L;
    } else {
      mapping << ",0,";
    }
    mapping << '\n';
  }
  // Duplicate timestamps can arrive without a new measurement. Keep the first
  // for interpolation, while retaining every received row in the raw CSV.
  std::vector<clarius_imu::Sample> unique;
  if (monotonic) {
    for (const auto &sample : imu_history_) {
      if (unique.empty() || unique.back().native_ns != sample.native_ns)
        unique.push_back(sample);
    }
  }
  for (const auto &frame : frame_mocap_records_) {
    clarius_imu::Sample interpolated;
    int64_t left = 0, right = 0;
    const bool valid = monotonic && clarius_imu::interpolate(
        unique, frame.clarius_timestamp_ns, interpolated, left, right);
    aligned << frame.frame_index << ',' << frame.clarius_timestamp_ns << ','
            << frame.synchronized_timestamp_ns << ','
            << (mapping_valid && frame.clock_mapping_valid ? 1 : 0) << ','
            << (valid ? 1 : 0);
    if (valid) {
      aligned << ',' << left << ',' << right;
      for (double v : interpolated.vectors) aligned << ',' << v;
      for (double v : interpolated.quaternion) aligned << ',' << v;
    } else {
      for (int column = 0; column < 15; ++column) aligned << ',';
    }
    aligned << '\n';
  }
  mapping.flush();
  aligned.flush();
  if (!mapping || !aligned) {
    status_ = Status::Error;
    error_message_ = "Failed writing IMU synchronization outputs";
  }
}

void DatasetRecorder::writeMocapFrameSummariesLocked() {
  if (!mocap_by_frame_csv_) {
    return;
  }

  for (const auto &record : frame_mocap_records_) {
    writeMocapFrameSummaryLocked(record);
  }
}

void DatasetRecorder::writeMocapFrameSummaryLocked(
    const FrameMocapRecord &record) {
  if (!mocap_by_frame_csv_ || record.frame_timestamp_ns <= 0) {
    return;
  }

  const int64_t window_start =
      record.frame_timestamp_ns - mocap_frame_window_before_ns_;
  const int64_t window_end =
      record.frame_timestamp_ns + mocap_frame_window_after_ns_;

  // Interpolate the pose at the actual ultrasound timestamp.  Selecting the
  // nearest mocap packet leaves periodic holes whenever the two asynchronous
  // streams fall just outside the matching window.  We only interpolate when
  // the target is bracketed, so this never extrapolates through missing data.
  const auto interpolate_pose =
      [this, &record, window_start, window_end](const std::string &name,
                                                MocapRigidBodySample &out,
                                                int64_t &before_dt_ns,
                                                int64_t &after_dt_ns) {
        const MocapRigidBodySample *before = nullptr;
        const MocapRigidBodySample *after = nullptr;
        for (const auto &sample : mocap_history_) {
          if (sample.rigid_body_name != name ||
              sample.timestamp_ns < window_start ||
              sample.timestamp_ns > window_end) {
            continue;
          }
          if (sample.timestamp_ns <= record.frame_timestamp_ns &&
              (!before || sample.timestamp_ns > before->timestamp_ns)) {
            before = &sample;
          }
          if (sample.timestamp_ns >= record.frame_timestamp_ns &&
              (!after || sample.timestamp_ns < after->timestamp_ns)) {
            after = &sample;
          }
        }
        if (!before || !after) {
          return false;
        }

        before_dt_ns = record.frame_timestamp_ns - before->timestamp_ns;
        after_dt_ns = after->timestamp_ns - record.frame_timestamp_ns;
        const int64_t span_ns = after->timestamp_ns - before->timestamp_ns;
        const double alpha = span_ns > 0
                                 ? static_cast<double>(before_dt_ns) /
                                       static_cast<double>(span_ns)
                                 : 0.0;
        out = *before;
        out.timestamp_ns = record.frame_timestamp_ns;
        out.x = before->x + alpha * (after->x - before->x);
        out.y = before->y + alpha * (after->y - before->y);
        out.z = before->z + alpha * (after->z - before->z);

        // Quaternion SLERP, including antipodal correction and a normalized
        // linear fallback for almost identical orientations.
        double ax = before->qx, ay = before->qy, az = before->qz,
               aw = before->qw;
        double bx = after->qx, by = after->qy, bz = after->qz, bw = after->qw;
        double dot = ax * bx + ay * by + az * bz + aw * bw;
        if (dot < 0.0) {
          bx = -bx; by = -by; bz = -bz; bw = -bw; dot = -dot;
        }
        dot = std::max(-1.0, std::min(1.0, dot));
        double wa = 1.0 - alpha, wb = alpha;
        if (dot < 0.9995) {
          const double theta = std::acos(dot);
          const double sin_theta = std::sin(theta);
          wa = std::sin((1.0 - alpha) * theta) / sin_theta;
          wb = std::sin(alpha * theta) / sin_theta;
        }
        out.qx = wa * ax + wb * bx;
        out.qy = wa * ay + wb * by;
        out.qz = wa * az + wb * bz;
        out.qw = wa * aw + wb * bw;
        const double norm = std::sqrt(out.qx * out.qx + out.qy * out.qy +
                                      out.qz * out.qz + out.qw * out.qw);
        if (norm <= 0.0) {
          return false;
        }
        out.qx /= norm; out.qy /= norm; out.qz /= norm; out.qw /= norm;
        return true;
      };

  const auto write_interpolated =
      [this, &record, window_start, window_end,
       &interpolate_pose](const std::string &role, const std::string &name,
                          bool apply_tip_offset) {
        MocapRigidBodySample pose;
        int64_t before_dt_ns = 0, after_dt_ns = 0;
        if (!interpolate_pose(name, pose, before_dt_ns, after_dt_ns)) {
          mocap_by_frame_csv_ << record.frame_index << ","
                              << record.frame_timestamp_ns << ","
                              << window_start << "," << window_end << ",\""
                              << jsonEscape(record.image_frame_id) << "\",\""
                              << jsonEscape(role) << "\",\"" << jsonEscape(name)
                              << "\",interpolated,0,,0,,,,,,,,,,\n";
          return;
        }
        if (apply_tip_offset) {
          double dx = 0.0, dy = 0.0, dz = 0.0;
          rotatePointByQuaternion(pose.qx, pose.qy, pose.qz, pose.qw,
                                  probe_tip_offset_x_m_, probe_tip_offset_y_m_,
                                  probe_tip_offset_z_m_, dx, dy, dz);
          pose.x += dx; pose.y += dy; pose.z += dz;
        }
        const double max_side_ms = static_cast<double>(
            std::max(before_dt_ns, after_dt_ns)) / 1000000.0;
        mocap_by_frame_csv_
            << record.frame_index << "," << record.frame_timestamp_ns << ","
            << window_start << "," << window_end << ",\""
            << jsonEscape(record.image_frame_id) << "\",\""
            << jsonEscape(role) << "\",\"" << jsonEscape(name)
            << "\",interpolated,2," << max_side_ms << ",1," << pose.x << ","
            << pose.y << "," << pose.z << "," << pose.qx << "," << pose.qy
            << "," << pose.qz << "," << pose.qw << ",,,\n";
      };

  const auto write_nearest = [this, &record, window_start,
                              window_end](const std::string &role,
                                          const std::string &name) {
    const MocapRigidBodySample *nearest = nullptr;
    int64_t nearest_abs_dt = std::numeric_limits<int64_t>::max();
    size_t count = 0;
    for (const auto &sample : mocap_history_) {
      if (sample.rigid_body_name != name || sample.timestamp_ns < window_start ||
          sample.timestamp_ns > window_end) {
        continue;
      }
      ++count;
      const int64_t abs_dt =
          std::llabs(sample.timestamp_ns - record.frame_timestamp_ns);
      if (abs_dt < nearest_abs_dt) {
        nearest_abs_dt = abs_dt;
        nearest = &sample;
      }
    }
    if (!nearest) {
      mocap_by_frame_csv_ << record.frame_index << ","
                          << record.frame_timestamp_ns << "," << window_start
                          << "," << window_end << ",\""
                          << jsonEscape(record.image_frame_id) << "\",\""
                          << jsonEscape(role) << "\",\"" << jsonEscape(name)
                          << "\",nearest,0,,0,,,,,,,,,,\n";
      return;
    }
    const double offset_ms =
        static_cast<double>(nearest->timestamp_ns - record.frame_timestamp_ns) /
        1000000.0;
    mocap_by_frame_csv_
        << record.frame_index << "," << record.frame_timestamp_ns << ","
        << window_start << "," << window_end << ",\""
        << jsonEscape(record.image_frame_id) << "\",\"" << jsonEscape(role)
        << "\",\"" << jsonEscape(name) << "\",nearest," << count << ","
        << offset_ms << ",1," << nearest->x << "," << nearest->y << ","
        << nearest->z << "," << nearest->qx << "," << nearest->qy << ","
        << nearest->qz << "," << nearest->qw << ",,,\n";
  };

  const auto write_mean = [this, &record, window_start,
                           window_end](const std::string &role,
                                       const std::string &name) {
    size_t count = 0;
    double x_sum = 0.0;
    double y_sum = 0.0;
    double z_sum = 0.0;
    double qx_sum = 0.0;
    double qy_sum = 0.0;
    double qz_sum = 0.0;
    double qw_sum = 0.0;
    double reference_qx = 0.0;
    double reference_qy = 0.0;
    double reference_qz = 0.0;
    double reference_qw = 1.0;
    int64_t nearest_abs_dt = std::numeric_limits<int64_t>::max();
    int64_t nearest_dt = 0;

    for (const auto &sample : mocap_history_) {
      if (sample.rigid_body_name != name || sample.timestamp_ns < window_start ||
          sample.timestamp_ns > window_end) {
        continue;
      }
      const int64_t dt = sample.timestamp_ns - record.frame_timestamp_ns;
      const int64_t abs_dt = std::llabs(dt);
      if (abs_dt < nearest_abs_dt) {
        nearest_abs_dt = abs_dt;
        nearest_dt = dt;
      }
      x_sum += sample.x;
      y_sum += sample.y;
      z_sum += sample.z;

      double qx = sample.qx;
      double qy = sample.qy;
      double qz = sample.qz;
      double qw = sample.qw;
      if (count == 0) {
        reference_qx = qx;
        reference_qy = qy;
        reference_qz = qz;
        reference_qw = qw;
      } else {
        const double dot = qx * reference_qx + qy * reference_qy +
                           qz * reference_qz + qw * reference_qw;
        if (dot < 0.0) {
          qx = -qx;
          qy = -qy;
          qz = -qz;
          qw = -qw;
        }
      }
      qx_sum += qx;
      qy_sum += qy;
      qz_sum += qz;
      qw_sum += qw;
      ++count;
    }

    if (count == 0) {
      mocap_by_frame_csv_ << record.frame_index << ","
                          << record.frame_timestamp_ns << "," << window_start
                          << "," << window_end << ",\""
                          << jsonEscape(record.image_frame_id) << "\",\""
                          << jsonEscape(role) << "\",\"" << jsonEscape(name)
                          << "\",mean_window,0,,0,,,,,,,,,,\n";
      return;
    }

    const double inv_count = 1.0 / static_cast<double>(count);
    const double x_mean = x_sum * inv_count;
    const double y_mean = y_sum * inv_count;
    const double z_mean = z_sum * inv_count;
    double qx_mean = qx_sum * inv_count;
    double qy_mean = qy_sum * inv_count;
    double qz_mean = qz_sum * inv_count;
    double qw_mean = qw_sum * inv_count;
    const double q_norm = std::sqrt(qx_mean * qx_mean + qy_mean * qy_mean +
                                    qz_mean * qz_mean + qw_mean * qw_mean);
    if (q_norm > 0.0) {
      qx_mean /= q_norm;
      qy_mean /= q_norm;
      qz_mean /= q_norm;
      qw_mean /= q_norm;
    }

    double x_var = 0.0;
    double y_var = 0.0;
    double z_var = 0.0;
    for (const auto &sample : mocap_history_) {
      if (sample.rigid_body_name != name || sample.timestamp_ns < window_start ||
          sample.timestamp_ns > window_end) {
        continue;
      }
      x_var += (sample.x - x_mean) * (sample.x - x_mean);
      y_var += (sample.y - y_mean) * (sample.y - y_mean);
      z_var += (sample.z - z_mean) * (sample.z - z_mean);
    }

    const double offset_ms = static_cast<double>(nearest_dt) / 1000000.0;
    mocap_by_frame_csv_
        << record.frame_index << "," << record.frame_timestamp_ns << ","
        << window_start << "," << window_end << ",\""
        << jsonEscape(record.image_frame_id) << "\",\"" << jsonEscape(role)
        << "\",\"" << jsonEscape(name) << "\",mean_window," << count << ","
        << offset_ms << ",1," << x_mean << "," << y_mean << "," << z_mean
        << "," << qx_mean << "," << qy_mean << "," << qz_mean << ","
        << qw_mean << "," << std::sqrt(x_var * inv_count) << ","
        << std::sqrt(y_var * inv_count) << ","
        << std::sqrt(z_var * inv_count) << "\n";
  };

  const auto write_probe_tip = [this, &record, window_start, window_end]() {
    const MocapRigidBodySample *nearest = nullptr;
    int64_t nearest_abs_dt = std::numeric_limits<int64_t>::max();
    size_t count = 0;
    for (const auto &sample : mocap_history_) {
      if (sample.rigid_body_name != probe_rigid_body_name_ ||
          sample.timestamp_ns < window_start ||
          sample.timestamp_ns > window_end) {
        continue;
      }
      ++count;
      const int64_t abs_dt =
          std::llabs(sample.timestamp_ns - record.frame_timestamp_ns);
      if (abs_dt < nearest_abs_dt) {
        nearest_abs_dt = abs_dt;
        nearest = &sample;
      }
    }

    if (!nearest) {
      mocap_by_frame_csv_ << record.frame_index << ","
                          << record.frame_timestamp_ns << "," << window_start
                          << "," << window_end << ",\""
                          << jsonEscape(record.image_frame_id)
                          << "\",\"probe_tip\",\""
                          << jsonEscape(probe_rigid_body_name_)
                          << "\",derived_from_probe_nearest,0,,0,,,,,,,,,,\n";
      return;
    }

    double dx = 0.0;
    double dy = 0.0;
    double dz = 0.0;
    rotatePointByQuaternion(nearest->qx, nearest->qy, nearest->qz,
                            nearest->qw, probe_tip_offset_x_m_,
                            probe_tip_offset_y_m_, probe_tip_offset_z_m_, dx,
                            dy, dz);
    const double tip_x = nearest->x + dx;
    const double tip_y = nearest->y + dy;
    const double tip_z = nearest->z + dz;
    const double offset_ms =
        static_cast<double>(nearest->timestamp_ns - record.frame_timestamp_ns) /
        1000000.0;

    mocap_by_frame_csv_
        << record.frame_index << "," << record.frame_timestamp_ns << ","
        << window_start << "," << window_end << ",\""
        << jsonEscape(record.image_frame_id)
        << "\",\"probe_tip\",\"" << jsonEscape(probe_rigid_body_name_)
        << "\",derived_from_probe_nearest," << count << "," << offset_ms
        << ",1," << tip_x << "," << tip_y << "," << tip_z << ","
        << nearest->qx << "," << nearest->qy << "," << nearest->qz << ","
        << nearest->qw << ",,,\n";
  };

  write_interpolated("probe", probe_rigid_body_name_, false);
  if (probe_tip_offset_valid_) {
    write_interpolated("probe_tip", probe_rigid_body_name_, true);
  }
  if (!robot_base_rigid_body_name_.empty())
    write_interpolated("robot_base", robot_base_rigid_body_name_, false);
  write_interpolated("phantom", phantom_rigid_body_name_, false);
}

void DatasetRecorder::writeForceFrameSummariesLocked() {
  if (!force_by_frame_csv_) {
    return;
  }

  for (const auto &record : frame_force_records_) {
    writeForceFrameSummaryLocked(record);
  }
}

void DatasetRecorder::writeForceFrameSummaryLocked(
    const FrameForceRecord &record) {
  if (!force_by_frame_csv_ || record.frame_timestamp_ns <= 0) {
    return;
  }

  const int64_t window_start =
      record.frame_timestamp_ns - force_frame_window_before_ns_;
  const int64_t window_end =
      record.frame_timestamp_ns + force_frame_window_after_ns_;
  std::string force_frame_id;

  size_t count = 0;
  double fx_sum = 0.0;
  double fy_sum = 0.0;
  double fz_sum = 0.0;
  double fn_sum = 0.0;
  double tx_sum = 0.0;
  double ty_sum = 0.0;
  double tz_sum = 0.0;
  double fx_min = 0.0;
  double fy_min = 0.0;
  double fz_min = 0.0;
  double fn_min = 0.0;
  double tx_min = 0.0;
  double ty_min = 0.0;
  double tz_min = 0.0;
  double fx_max = 0.0;
  double fy_max = 0.0;
  double fz_max = 0.0;
  double fn_max = 0.0;
  double tx_max = 0.0;
  double ty_max = 0.0;
  double tz_max = 0.0;
  size_t contact_count = 0;
  double cfx_sum = 0.0;
  double cfy_sum = 0.0;
  double cfz_sum = 0.0;
  double cfn_sum = 0.0;
  double ctx_sum = 0.0;
  double cty_sum = 0.0;
  double ctz_sum = 0.0;
  double pcfx_sum = 0.0;
  double pcfy_sum = 0.0;
  double pcfz_sum = 0.0;
  double pnormal_sum = 0.0;
  double ptangential_sum = 0.0;

  for (const auto &sample : force_history_) {
    if (sample.timestamp_ns < window_start || sample.timestamp_ns > window_end) {
      continue;
    }
    if (force_frame_id.empty()) {
      force_frame_id = sample.frame_id;
    } else if (!sample.frame_id.empty() && force_frame_id != sample.frame_id) {
      force_frame_id = "mixed";
    }
    const double force_norm =
        std::sqrt(sample.force_x * sample.force_x +
                  sample.force_y * sample.force_y +
                  sample.force_z * sample.force_z);
    if (count == 0) {
      fx_min = fx_max = sample.force_x;
      fy_min = fy_max = sample.force_y;
      fz_min = fz_max = sample.force_z;
      fn_min = fn_max = force_norm;
      tx_min = tx_max = sample.torque_x;
      ty_min = ty_max = sample.torque_y;
      tz_min = tz_max = sample.torque_z;
    } else {
      fx_min = std::min(fx_min, sample.force_x);
      fy_min = std::min(fy_min, sample.force_y);
      fz_min = std::min(fz_min, sample.force_z);
      fn_min = std::min(fn_min, force_norm);
      tx_min = std::min(tx_min, sample.torque_x);
      ty_min = std::min(ty_min, sample.torque_y);
      tz_min = std::min(tz_min, sample.torque_z);
      fx_max = std::max(fx_max, sample.force_x);
      fy_max = std::max(fy_max, sample.force_y);
      fz_max = std::max(fz_max, sample.force_z);
      fn_max = std::max(fn_max, force_norm);
      tx_max = std::max(tx_max, sample.torque_x);
      ty_max = std::max(ty_max, sample.torque_y);
      tz_max = std::max(tz_max, sample.torque_z);
    }
    fx_sum += sample.force_x;
    fy_sum += sample.force_y;
    fz_sum += sample.force_z;
    fn_sum += force_norm;
    tx_sum += sample.torque_x;
    ty_sum += sample.torque_y;
    tz_sum += sample.torque_z;
    if (sample.compensation_valid) {
      const double contact_norm =
          std::sqrt(sample.contact_force_x * sample.contact_force_x +
                    sample.contact_force_y * sample.contact_force_y +
                    sample.contact_force_z * sample.contact_force_z);
      cfx_sum += sample.contact_force_x;
      cfy_sum += sample.contact_force_y;
      cfz_sum += sample.contact_force_z;
      cfn_sum += contact_norm;
      ctx_sum += sample.contact_torque_x;
      cty_sum += sample.contact_torque_y;
      ctz_sum += sample.contact_torque_z;
      pcfx_sum += sample.probe_contact_force_x;
      pcfy_sum += sample.probe_contact_force_y;
      pcfz_sum += sample.probe_contact_force_z;
      pnormal_sum += sample.probe_normal_force;
      ptangential_sum += sample.probe_tangential_force;
      ++contact_count;
    }
    ++count;
  }

  if (count == 0) {
    force_by_frame_csv_ << record.frame_index << ","
                        << record.frame_timestamp_ns << ","
                        << window_start << "," << window_end
                        << "," << (record.dataset_valid ? 1 : 0) << ",\""
                        << (record.dataset_valid ? "dataset" : "tare") << "\""
                        << ",\"" << jsonEscape(record.image_frame_id)
                        << "\",,0";
    for (size_t column = 9; column < 51; ++column) {
      force_by_frame_csv_ << ",";
    }
    force_by_frame_csv_ << "\n";
    return;
  }

  const double inv_count = 1.0 / static_cast<double>(count);
  const double fx_mean = fx_sum * inv_count;
  const double fy_mean = fy_sum * inv_count;
  const double fz_mean = fz_sum * inv_count;
  const double fn_mean = fn_sum * inv_count;
  const double tx_mean = tx_sum * inv_count;
  const double ty_mean = ty_sum * inv_count;
  const double tz_mean = tz_sum * inv_count;
  const double inv_contact_count =
      contact_count > 0 ? 1.0 / static_cast<double>(contact_count) : 0.0;
  const double cfx_mean = cfx_sum * inv_contact_count;
  const double cfy_mean = cfy_sum * inv_contact_count;
  const double cfz_mean = cfz_sum * inv_contact_count;
  const double cfn_mean = cfn_sum * inv_contact_count;
  const double ctx_mean = ctx_sum * inv_contact_count;
  const double cty_mean = cty_sum * inv_contact_count;
  const double ctz_mean = ctz_sum * inv_contact_count;
  const double pcfx_mean = pcfx_sum * inv_contact_count;
  const double pcfy_mean = pcfy_sum * inv_contact_count;
  const double pcfz_mean = pcfz_sum * inv_contact_count;
  const double pnormal_mean = pnormal_sum * inv_contact_count;
  const double ptangential_mean = ptangential_sum * inv_contact_count;
  double fx_var = 0.0;
  double fy_var = 0.0;
  double fz_var = 0.0;
  double fn_var = 0.0;
  double tx_var = 0.0;
  double ty_var = 0.0;
  double tz_var = 0.0;
  double pnormal_var = 0.0;

  for (const auto &sample : force_history_) {
    if (sample.timestamp_ns < window_start || sample.timestamp_ns > window_end) {
      continue;
    }
    const double force_norm =
        std::sqrt(sample.force_x * sample.force_x +
                  sample.force_y * sample.force_y +
                  sample.force_z * sample.force_z);
    fx_var += (sample.force_x - fx_mean) * (sample.force_x - fx_mean);
    fy_var += (sample.force_y - fy_mean) * (sample.force_y - fy_mean);
    fz_var += (sample.force_z - fz_mean) * (sample.force_z - fz_mean);
    fn_var += (force_norm - fn_mean) * (force_norm - fn_mean);
    tx_var += (sample.torque_x - tx_mean) * (sample.torque_x - tx_mean);
    ty_var += (sample.torque_y - ty_mean) * (sample.torque_y - ty_mean);
    tz_var += (sample.torque_z - tz_mean) * (sample.torque_z - tz_mean);
    if (sample.compensation_valid) {
      pnormal_var += (sample.probe_normal_force - pnormal_mean) *
                     (sample.probe_normal_force - pnormal_mean);
    }
  }

  force_by_frame_csv_
      << record.frame_index << "," << record.frame_timestamp_ns << ","
      << window_start << "," << window_end << ","
      << (record.dataset_valid ? 1 : 0) << ",\""
      << (record.dataset_valid ? "dataset" : "tare") << "\",\""
      << jsonEscape(record.image_frame_id) << "\",\""
      << jsonEscape(force_frame_id) << "\"," << count << "," << fx_mean
      << "," << fy_mean << ","
      << fz_mean << "," << fn_mean << "," << fx_min << "," << fy_min << ","
      << fz_min << "," << fn_min << "," << fx_max << "," << fy_max << ","
      << fz_max << "," << fn_max << "," << std::sqrt(fx_var * inv_count)
      << "," << std::sqrt(fy_var * inv_count) << ","
      << std::sqrt(fz_var * inv_count) << ","
      << std::sqrt(fn_var * inv_count) << "," << tx_mean << "," << ty_mean
      << "," << tz_mean << "," << tx_min << "," << ty_min << "," << tz_min
      << "," << tx_max << "," << ty_max << "," << tz_max << ","
      << std::sqrt(tx_var * inv_count) << ","
      << std::sqrt(ty_var * inv_count) << ","
      << std::sqrt(tz_var * inv_count) << "," << contact_count << ","
      << cfx_mean << "," << cfy_mean << "," << cfz_mean << "," << cfn_mean
      << "," << ctx_mean << "," << cty_mean << "," << ctz_mean << ","
      << pcfx_mean << "," << pcfy_mean << "," << pcfz_mean << ","
      << pnormal_mean << ","
      << (contact_count > 0
              ? std::sqrt(pnormal_var * inv_contact_count)
              : 0.0)
      << "," << ptangential_mean << "\n";
}

std::string DatasetRecorder::relativePathLocked(const std::string &path) const {
  const std::string prefix = output_folder_ + "/";
  if (path.find(prefix) == 0) {
    return path.substr(prefix.size());
  }
  return path;
}

void DatasetRecorder::requestRawDataFromWrapper(bool current_buffer_only) {
  std::lock_guard<std::mutex> raw_lock(raw_request_mutex_);
  rclcpp::Client<clarius_ros2::srv::RequestRawData>::SharedPtr client;
  std::string raw_dir;
  int64_t start_ns = 0;
  int64_t end_ns = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    client = raw_client_;
    raw_dir = raw_dir_;
    if (raw_dir.empty()) return;  // RAW acquisition is disabled.
    if (!current_buffer_only) {
      start_ns = first_clarius_timestamp_ns_;
      end_ns = last_clarius_timestamp_ns_;
    }
  }

  if (!client) {
    std::lock_guard<std::mutex> lock(mutex_);
    raw_status_ = "Not available";
    raw_availability_status_ = "service_not_configured";
    raw_message_ = "Raw data service client is not configured.";
    return;
  }
  if (!client->wait_for_service(std::chrono::seconds(2))) {
    std::lock_guard<std::mutex> lock(mutex_);
    raw_status_ = "Not available";
    raw_availability_status_ = "service_not_ready";
    raw_message_ = "Raw data service is not ready.";
    return;
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    raw_status_ = "Downloading";
    raw_request_attempted_ = true;
  }

  auto request =
      std::make_shared<clarius_ros2::srv::RequestRawData::Request>();
  request->start_timestamp_ns = start_ns;
  request->end_timestamp_ns = end_ns;
  request->output_folder = raw_dir;
  request->lzo = true;
  request->freeze_before_request = false;

  auto future = client->async_send_request(request);
  if (future.wait_for(std::chrono::seconds(240)) !=
      std::future_status::ready) {
    std::lock_guard<std::mutex> lock(mutex_);
    raw_status_ = "Error";
    raw_availability_status_ = "timeout";
    raw_message_ = "Timed out waiting for raw data service response.";
    return;
  }

  const auto response = future.get();
  std::lock_guard<std::mutex> lock(mutex_);
  raw_available_ = raw_available_ || response->raw_available;
  raw_message_ = response->message;
  raw_b_timestamp_count_ += response->b_timestamp_count;
  raw_iqrf_timestamp_count_ += response->iqrf_timestamp_count;
  raw_package_size_bytes_ += response->package_size_bytes;
  raw_extension_ = response->extension;
  for (const auto &path : response->package_paths) {
    const auto relative_path = relativePathLocked(path);
    raw_package_paths_.push_back(relative_path);
    raw_package_path_ = relative_path;
  }
  for (const auto size_bytes : response->package_size_bytes_by_path) {
    raw_package_size_bytes_by_path_.push_back(size_bytes);
  }
  if (response->package_paths.empty() && !response->package_path.empty()) {
    const auto relative_path = relativePathLocked(response->package_path);
    raw_package_paths_.push_back(relative_path);
    raw_package_path_ = relative_path;
    raw_package_size_bytes_by_path_.push_back(response->package_size_bytes);
  }

  if (raw_available_) {
    raw_status_ = "Saved";
    raw_availability_status_ = "saved";
  } else if (!response->success) {
    raw_status_ = "Not available";
    raw_availability_status_ = "unavailable";
  } else if (!response->raw_available) {
    raw_status_ = "Not available";
    raw_availability_status_ = "unavailable";
  }
}

void DatasetRecorder::setError(const std::string &message) {
  std::lock_guard<std::mutex> lock(mutex_);
  status_ = Status::Error;
  error_message_ = message;
}

std::string DatasetRecorder::timeToString(
    const std::chrono::system_clock::time_point &time) const {
  const std::time_t tt = std::chrono::system_clock::to_time_t(time);
  std::tm tm{};
  localtime_r(&tt, &tm);
  std::ostringstream out;
  out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S%z");
  return out.str();
}

void DatasetRecorder::setDeclaredProbeModel(const std::string &model) {
  std::lock_guard<std::mutex> lock(mutex_);
  declared_probe_model_ = model;
}

void DatasetRecorder::setDeclaredImagingParameters(
    const std::string &preset, const std::string &extended_fov,
    double focus_depth_mm, double overall_gain_percent,
    double imaging_frequency_mhz) {
  std::lock_guard<std::mutex> lock(mutex_);
  declared_imaging_preset_ = preset;
  declared_extended_fov_ = extended_fov;
  declared_focus_depth_mm_ = focus_depth_mm;
  declared_overall_gain_percent_ = overall_gain_percent;
  declared_imaging_frequency_mhz_ = imaging_frequency_mhz;
}

// Imaging parameters, separated by how much each one can be trusted.
//
// "observed_from_stream" is measured: every value is carried by the frames
// themselves, and `*_varied_during_sweep` says whether it stayed constant. A
// parameter changed mid-sweep makes that sweep unusable for calibration, so the
// flag matters more than the value.
//
// "requested_by_recorder" is what this node asked the SDK for. It is not proof
// the probe complied: castSetParameter reports acceptance asynchronously, and
// `speedOfSound` in particular is not in the parameter table of the installed
// libcast, so the request may be silently ignored. The frames carry no
// independent speed-of-sound reading to check it against.
//
std::string DatasetRecorder::imagingParametersJson() const {
  std::ostringstream out;
  out << std::setprecision(10);
  const auto emit = [&out](const char *name, const ObservedRange &range,
                           bool comma = true) {
    out << "      \"" << name << "\": ";
    if (!range.seen) out << "null";
    else out << range.first;
    out << ",\n      \"" << name << "_varied_during_sweep\": "
        << (range.varied() ? "true" : "false");
    if (range.varied())
      out << ",\n      \"" << name << "_min\": " << range.min
          << ",\n      \"" << name << "_max\": " << range.max;
    if (comma) out << ",";
    out << "\n";
  };

  out << "{\n    \"observed_from_stream\": {\n"
      << "      \"note\": \"measured per frame; imaging depth is image height "
         "times microns per pixel, which the scanner reports at a 1:1 "
         "axial/lateral aspect\",\n"
      << "      \"frames_observed\": " << imaging_frames_observed_ << ",\n";
  emit("depth_mm", observed_depth_mm_);
  emit("pixel_spacing_mm", observed_pixel_spacing_mm_);
  emit("microns_per_pixel", observed_microns_per_pixel_);
  emit("image_width_px", observed_width_px_);
  emit("image_height_px", observed_height_px_);
  emit("origin_x_microns", observed_origin_x_microns_);
  emit("origin_y_microns", observed_origin_y_microns_);
  emit("streamed_fps", observed_streamed_fps_);
  out << "      \"tgc_populated_by_sdk\": "
      << (observed_tgc_populated_ ? "true" : "false") << "\n";
  out << "    },\n    \"probe_info_from_sdk\": {\n"
      << "      \"note\": \"castProbeInfo, the only probe state the Cast API "
         "can read back; captured on connect and carried by every frame. center_frequency_raw is castProbeInfo's frequency field verbatim: the SDK header calls it hertz but an HD3 linear probe reports 10, so the unit is unconfirmed and no conversion is applied.\",\n";
  emit("version", probe_version_);
  emit("elements", probe_elements_);
  emit("pitch_um", probe_pitch_um_);
  emit("radius_mm", probe_radius_mm_);
  emit("center_frequency_raw", probe_center_frequency_raw_, false);
  out << "    },\n    \"requested_by_recorder\": {\n"
      << "      \"note\": \"sent with castSetParameter\",\n";
  emit("speed_of_sound_m_s", requested_speed_of_sound_m_s_, false);
  out << "    }\n  }";
  return out.str();
}

void DatasetRecorder::writeSessionJsonLocked() {
  std::ofstream out(output_folder_ + "/session.json",
                    std::ios::out | std::ios::trunc);
  // Affine clock coefficients must survive JSON round-tripping. Default
  // stream precision rounds epoch-scale intercepts by seconds or more.
  out << std::setprecision(17);
  if (!out) {
    status_ = Status::Error;
    error_message_ = "Could not write session.json";
    return;
  }

  const double duration =
      std::chrono::duration<double>(end_time_ - start_time_).count();
  const auto counterDelta = [](uint64_t end, uint64_t begin) {
    return end >= begin ? end - begin : uint64_t{0};
  };
  out << "{\n"
      << "  \"clarius_enabled\": " << (clarius_enabled_ ? "true" : "false") << ",\n"
      << "  \"session_id\": \"" << jsonEscape(session_id_) << "\",\n"
      << "  \"operator_id\": " << (operator_id_ < 0 ? "null" : std::to_string(operator_id_)) << ",\n"
      << "  \"probe_type\": \"" << jsonEscape(declared_probe_model_) << "\",\n"
      << "  \"probe\": {\n"
      << "    \"commercial_name\": \"" << jsonEscape(declared_probe_model_) << "\"\n"
      << "  },\n"
      << "  \"start_timestamp\": \"" << timeToString(start_time_) << "\",\n"
      << "  \"end_timestamp\": \"" << timeToString(end_time_) << "\",\n"
      << "  \"duration_seconds\": " << duration << ",\n"
      << "  \"imaging_parameters\": " << imagingParametersJson() << ",\n"
      << "  \"low_level_overrides_commanded_by_gui\": {},\n"
      << "  \"processed_frame_log_path\": "
      << "\"clarius/processed/frame_metadata.csv\",\n"
      << "  \"processed_frame_transport\": "
      << "\"atomic /clarius/frame (image + metadata)\",\n"
      << "  \"clarius_log_paths\": {\n"
      << "    \"processed_frames\": \"clarius/processed\",\n"
      << "    \"frame_metadata\": \"clarius/processed/frame_metadata.csv\"\n"
      << "  },\n"
      << "  \"force_sensor_log_paths\": {\n"
      << "    \"wrench_raw\": \"force_sensor/wrench.csv\",\n"
      << "    \"wrench_by_frame\": \"force_sensor/force_by_frame.csv\"\n"
      << "  },\n"
      << "  \"mocap_log_paths\": {\n"
      << "    \"rigid_bodies_raw\": \"mocap/rigid_bodies_raw.csv\",\n"
      << "    \"rigid_body_markers_raw\": "
      << "\"mocap/rigid_body_markers_raw.csv\",\n"
      << "    \"rigid_bodies_by_frame\": "
      << "\"mocap/rigid_bodies_by_frame.csv\"\n"
      << "  },\n"
      << "  \"imu_recording\": {\n"
      << "    \"raw_path\": \"imu/imu.csv\",\n"
      << "    \"mapped_path\": \"synchronization/imu_time_mapping.csv\",\n"
      << "    \"by_frame_path\": \"imu/imu_by_frame.csv\",\n"
      << "    \"sample_count\": " << imu_history_.size() << ",\n"
      << "    \"clock_map\": \"shared_with_US\",\n"
      << "    \"interpolation\": \"quaternion_shortest_arc_slerp_vectors_linear\",\n"
      << "    \"maximum_interpolation_gap_ns\": 100000000,\n"
      << "    \"quaternion_order\": \"wxyz\",\n"
      << "    \"acceleration_units\": \"g_including_gravity\",\n"
      << "    \"magnetometer_units\": \"native_unconfirmed\"\n"
      << "  },\n"
      << "  \"temporal_synchronization\": {\n"
      << "    \"method\": \"clarius_native_clock_lower_envelope_to_ros_then_shared_force_window_and_mocap_interpolation\",\n"
      << "    \"note\": \"Force and mocap use the same estimated US acquisition timestamp. The mapping removes variable Cast arrival jitter; without the physical Clarius Sync pulse it cannot identify the remaining fixed transport latency. Raw timestamps are preserved.\",\n"
      << "    \"frame_mapping_path\": \"synchronization/frame_time_mapping.csv\",\n"
      << "    \"clock_mapping_valid\": "
      << (clock_mapping_valid_ ? "true" : "false") << ",\n"
      << "    \"sample_count\": " << frame_mocap_records_.size() << ",\n"
      << "    \"clarius_origin_timestamp_ns\": "
      << clock_mapping_clarius_origin_ns_ << ",\n"
      << "    \"ros_ns_per_clarius_ns\": " << clock_mapping_slope_ << ",\n"
      << "    \"ros_intercept_at_clarius_origin_ns\": "
      << clock_mapping_intercept_ns_ << ",\n"
      << "    \"lower_envelope_quantile\": "
      << clock_mapping_lower_quantile_ << ",\n"
      << "    \"callback_residual_p05_ms\": "
      << clock_mapping_residual_p05_ms_ << ",\n"
      << "    \"callback_residual_median_ms\": "
      << clock_mapping_residual_median_ms_ << ",\n"
      << "    \"callback_residual_p95_ms\": "
      << clock_mapping_residual_p95_ms_ << ",\n"
      << "    \"manual_us_mocap_time_offset_ms\": "
      << us_mocap_time_offset_ms_ << ",\n"
      << "    \"offset_sign_convention\": \"association_time = estimated_US_acquisition_ROS_time + manual_offset; positive queries a later mocap pose\"\n"
      << "  },\n"
      << "  \"force_frame_window_before_ms\": "
      << force_frame_window_before_ns_ / 1000000.0 << ",\n"
      << "  \"force_frame_window_after_ms\": "
      << force_frame_window_after_ns_ / 1000000.0 << ",\n"
      << "  \"mocap_frame_window_before_ms\": "
      << mocap_frame_window_before_ns_ / 1000000.0 << ",\n"
      << "  \"mocap_frame_window_after_ms\": "
      << mocap_frame_window_after_ns_ / 1000000.0 << ",\n"
      << "  \"mocap_rigid_body_names\": {\n"
      << "    \"probe\": \"" << jsonEscape(probe_rigid_body_name_) << "\",\n"
      << "    \"robot_base\": \"" << jsonEscape(robot_base_rigid_body_name_)
      << "\",\n"
      << "    \"phantom\": \"" << jsonEscape(phantom_rigid_body_name_)
      << "\"\n"
      << "  },\n"
      << "  \"probe_tip_offset_in_probe_rigid_body_m\": {\n"
      << "    \"valid\": " << (probe_tip_offset_valid_ ? "true" : "false")
      << ",\n"
      << "    \"x\": " << probe_tip_offset_x_m_ << ",\n"
      << "    \"y\": " << probe_tip_offset_y_m_ << ",\n"
      << "    \"z\": " << probe_tip_offset_z_m_ << "\n"
      << "  },\n"
      << "  \"frame_conventions\": {\n"
      << "    \"image_frame_id\": \"us_image\",\n"
      << "    \"force_sensor_frame_id\": "
      << "\"from each WrenchStamped header\",\n"
      << "    \"mocap_frame\": \"OptiTrack world\",\n"
      << "    \"force_compensation_orientation\": "
      << "\"OptiTrack probe rigid body composed with the calibrated "
         "probe-to-Bota rotation\"\n"
      << "  },\n"
      << "  \"number_of_frames_saved\": " << saved_frames_ << ",\n"
      << "  \"dropped_frame_count\": " << dropped_frames_ << ",\n"
      << "  \"clarius_wrapper_frame_pipeline\": {\n"
      << "    \"frame_buffer_mode\": \""
      << jsonEscape(wrapper_frame_buffer_mode_) << "\",\n"
      << "    \"frame_queue_size\": " << wrapper_frame_queue_size_ << ",\n"
      << "    \"received_frame_count\": "
      << counterDelta(wrapper_received_at_stop_, wrapper_received_at_start_)
      << ",\n"
      << "    \"published_frame_count\": "
      << counterDelta(wrapper_published_at_stop_, wrapper_published_at_start_)
      << ",\n"
      << "    \"dropped_frame_count\": "
      << counterDelta(wrapper_dropped_at_stop_, wrapper_dropped_at_start_)
      << ",\n"
      << "    \"frozen_ignored_frame_count\": "
      << counterDelta(wrapper_frozen_ignored_at_stop_,
                      wrapper_frozen_ignored_at_start_) << ",\n"
      << "    \"clarius_timestamp_gap_count\": "
      << clarius_timestamp_gap_count_ << ",\n"
      << "    \"estimated_missing_frame_count\": "
      << clarius_estimated_missing_frame_count_ << ",\n"
      << "    \"max_clarius_timestamp_gap_ms\": "
      << clarius_max_timestamp_gap_ms_ << "\n"
      << "  },\n"
      << "  \"number_of_force_samples_saved\": " << saved_force_samples_
      << ",\n"
      << "  \"dropped_force_sample_count\": " << dropped_force_samples_
      << ",\n"
      << "  \"number_of_mocap_messages_saved\": " << saved_mocap_messages_
      << ",\n"
      << "  \"number_of_mocap_rigid_body_samples_saved\": "
      << saved_mocap_rigid_body_samples_ << ",\n"
      << "  \"dropped_mocap_message_count\": " << dropped_mocap_messages_;
  if (!error_message_.empty()) {
    out << ",\n  \"error_messages\": [\"" << jsonEscape(error_message_) << "\"]";
  }
  out << "\n}\n";
}
