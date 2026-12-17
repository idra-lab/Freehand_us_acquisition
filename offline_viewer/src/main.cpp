#include "../../calibration/probe_image_plane/image_geometry.h"
#include <Eigen/Dense>
#include <png.h>
#include <yaml-cpp/yaml.h>
#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"
#include "imgui.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "pointcloud_npz.hpp"

namespace {

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct Quat {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 1.0f;
};

struct Pose {
  bool valid = false;
  Vec3 p;
  Quat q;
};

struct TrackedMarker {
  int index = 0;
  Vec3 world;
  Vec3 phantom_local;
};

struct CameraObservation {
  std::string rigid_body_name;
  Pose world;
  std::vector<TrackedMarker> markers;
};

struct Frame {
  int frame_index = 0;
  bool fixed_fps_view = false, copied_frame = false;
  float source_age_ms = 0;
  int64_t clarius_timestamp_ns = 0;
  int64_t host_timestamp_ns = 0;
  bool has_association_time = false;
  bool has_imu = false;
  Quat imu_native_q;
  Vec3 imu_accel_g;
  bool has_imu_position = false;
  Vec3 imu_position_world;
  int64_t timestamp_ns = 0;
  std::string image_path;
  int width = 0;
  int height = 0;
  float pixel_spacing_mm = 0.0f;
  std::optional<std::pair<double,double>> image_pixel_zero_origin_mm;
  std::string encoding;
  Pose probe_tip_world;
  Pose probe_tip_world_csv;
  Pose probe_world;
  Pose probe_rigid_body_world; // Native RB pose, before probe/CAD/tip corrections.
  Pose phantom_world;
  Pose phantom_world_csv;
  Pose probe_pose_in_phantom;
  Pose probe_marker_pose_in_phantom;
  Vec3 probe_marker_centroid_world;
  Vec3 probe_marker_centroid_in_phantom;
  bool has_probe_marker_centroid = false;
  Vec3 tip_in_phantom;
  Vec3 csv_tip_in_phantom;
  bool has_tip_in_phantom = false;
  bool has_csv_tip_in_phantom = false;
  std::vector<TrackedMarker> probe_markers;
  std::vector<TrackedMarker> robot_base_markers;
  std::vector<TrackedMarker> phantom_markers;
  std::array<CameraObservation, 2> cameras;
  bool has_bota_force = false;
  bool has_bota_contact = false;
  int bota_sample_count = 0;
  Vec3 bota_force_sensor_n{};
  Vec3 bota_contact_force_sensor_n{};
  Vec3 bota_contact_force_probe_n{};
  float bota_normal_force_n = 0.0f;
  float bota_tangential_force_n = 0.0f;
};

struct RawMocapPoint {
  int64_t timestamp_ns = 0;
  Vec3 world;
  Vec3 phantom_local;
  bool valid = false;
};

struct RawPoseSample {
  int64_t timestamp_ns = 0;
  Pose pose;
  Vec3 marker_centroid;
  bool has_marker_centroid = false;
};

struct RawMarkerSample {
  int64_t timestamp_ns = 0;
  std::vector<TrackedMarker> markers;
};

struct RawMocapSeries {
  std::vector<RawPoseSample> probe;
  std::vector<RawPoseSample> phantom;
};

struct DigitalMarker {
  int index = 0;
  Vec3 stl_m;
};

struct RegistrationDebugMarkers {
  std::vector<DigitalMarker> digital_markers;
  Vec3 digital_centroid{};
  Vec3 digital_axis_x{1.0f, 0.0f, 0.0f};
  Vec3 digital_axis_y{0.0f, 1.0f, 0.0f};
  Vec3 digital_axis_z{0.0f, 0.0f, 1.0f};
  bool has_digital_centroid = false;
  bool has_digital_plane = false;
  Vec3 mocap_centroid_world{};
  Vec3 mocap_centroid_phantom{};
  Pose mocap_reference_world;
  bool has_mocap_centroid = false;
};

struct MarkerErrorAccumulator {
  int stl_index = 0;
  size_t count = 0;
  double sum_m = 0.0;
  double sum_sq_m = 0.0;
  double max_m = 0.0;
  Vec3 sum_delta{};
  std::map<int, size_t> mocap_index_counts;
};

struct MarkerErrorReport {
  std::vector<MarkerErrorAccumulator> per_marker;
  size_t frames_with_matches = 0;
  size_t total_matches = 0;
  double sum_m = 0.0;
  double sum_sq_m = 0.0;
  double max_m = 0.0;
  float fitted_yaw_rad = 0.0f;
  Vec3 fitted_rpy_rad{};
};

struct ProbeTipErrorReport {
  size_t samples = 0;
  double sum_m = 0.0;
  double sum_sq_m = 0.0;
  double max_m = 0.0;
};

struct ProbeSurfaceFitReport {
  bool valid = false;
  size_t markers = 0;
  size_t sampled_triangles = 0;
  double mean_surface_error_m = 0.0;
  double rmse_surface_error_m = 0.0;
  double max_surface_error_m = 0.0;
  double mean_marker_distance_m = 0.0;
  double tip_error_m = 0.0;
  double center_error_m = 0.0;
};

struct MarkerMatch {
  int stl_index = 0;
  int mocap_index = 0;
  Vec3 digital_local{};
  Vec3 mocap_local{};
  double error_m = 0.0;
};

struct MarkerYawFit {
  bool valid = false;
  float yaw_rad = 0.0f;
  Vec3 rpy_rad{};
  double rmse_m = 0.0;
  size_t match_count = 0;
};

struct ProbeMarkerFit {
  bool valid = false;
  Vec3 rpy_rad{};
  Vec3 translation_m{};
  double signature_rmse_m = 0.0;
  double fit_rmse_m = 0.0;
  std::vector<std::pair<int, int>> mapping;
};

struct PhantomMarkerMapping {
  bool valid = false;
  bool ambiguous = false;
  double pair_distance_rmse_m = 0.0;
  double runner_up_rmse_m = 0.0;
  int cad_origin_anchor_index = 0;
  int mocap_origin_anchor_index = 0;
  std::vector<int> mocap_indices;
};

struct Mesh {
  std::vector<Vec3> vertices;
  Vec3 min;
  Vec3 max;
  bool valid = false;
};

struct GlScene {
  GLuint program = 0;
  GLuint vao = 0;
  GLuint vbo = 0;
  GLuint fbo = 0;
  GLuint color = 0;
  GLuint depth = 0;
  GLsizei vertex_count = 0;
  int width = 0;
  int height = 0;
  std::vector<float> depth_pixels;
  bool valid = false;
};

struct CameraCad {
  Pose calibrated_optical;
  Pose calibrated_ir;
  bool nominal_optical = false;
  bool ir_in_world = true;
  std::string ir_calibration_status;
  bool optical_in_world = false;
  bool require_live_tracking = false;
  std::string optical_frame;
  std::string name, error;
  bool present = false;
  Mesh mesh;
  GlScene gl;
  std::vector<Vec3> markers;
  std::vector<std::string> marker_names;
  ProbeMarkerFit fit;
  size_t used = 0, rejected = 0, duplicates = 0;
  double observation_rmse = std::numeric_limits<double>::quiet_NaN();
  std::set<std::string> ids;
};
std::array<CameraCad, 2> camera_cads;
bool first_camera_is_d405 = false;
std::string physicalCameraKey(size_t index) {
  if (index == 1) return "d435";
  return first_camera_is_d405 ? "d405" : "d415";
}
bool show_camera_cads = true;
// Display controls only; never transform calibration coordinates.
bool view_z_up = true;
Vec3 view_pan{};

struct Texture {
  GLuint id = 0;
  int width = 0;
  int height = 0;
  std::string path;
};

struct Args {
  std::string session_dir;
  std::string multi_session_dir;
  std::string mocap_only_csv;
  bool mocap_only_requested = false;
  bool l7 = false;
  std::string alignment_config;
  bool probe_only = false;
  bool phantom_only = false;
  std::vector<int> phantom_marker_order;
  bool save_alignment = false;
  std::string camera_extrinsics_config;
  bool correct_marker_offsets = false;
  std::string camera_only;
  bool draw_bota = false;
};

Vec3 inverseTransformPoint(const Pose &pose, const Vec3 &world);
Vec3 rotateEuler(const Vec3 &v, const Vec3 &rpy);
Quat quatFromRpy(const Vec3 &rpy);
Vec3 rpyFromRzRyRx(const float r[3][3]);

struct SceneOptions {
  std::string probe_model = "palhd3";
  float stl_scale = 0.001f;
  Vec3 stl_axis_sign{1.0f, 1.0f, 1.0f};
  Vec3 stl_offset{0.0f, 0.0f, 0.0f};
  Vec3 stl_rpy{0.0f, 0.0f, 0.0f};
  Vec3 phantom_mesh_rpy_correction{0.0f, 0.0f, 0.0f};
  Vec3 phantom_mesh_correction_pivot_m{0.0f, 0.0f, 0.0f};
  std::optional<Vec3> uncorrected_stl_offset;
  std::optional<Vec3> uncorrected_stl_rpy;
  bool derive_stl_frame_from_markers = false;
  bool align_marker_centroids_to_mocap = true;
  bool align_marker_yaw_to_mocap = true;
  bool fit_marker_rpy_to_mocap = true;
  bool match_marker_indices = true;
  bool use_marker_position_corrections = true;
  int marker_anchor_index = 4;
  int marker_origin_anchor_mocap_index = 0;
  std::vector<int> marker_mocap_indices;
  std::map<int, Vec3> marker_position_corrections_m;
  std::string markers_csv_path;
  std::string uncorrected_markers_csv_path;
  float mesh_opacity = 1.0f;
  bool draw_mesh_edges = false;
  bool draw_mesh = true;
  bool draw_trail = true;
  bool draw_tip_trajectory = false;
  bool draw_probe_centroid_trajectory = false;
  bool draw_imu = false; // One visibility control for IMU frame and future path.
  bool imu_world_alignment_valid = false;
  Quat imu_world_from_magnetic;
  Quat imu_rb_from_sensor;
  Quat imu_cad_from_sensor;
  bool imu_to_cad_valid = false;
  std::string imu_to_cad_yaml_path;
  bool imu_geometry_valid = false;
  Vec3 imu_accel_cad_m{};
  Vec3 imu_magnetometer_cad_m{};
  std::string imu_frames_json_path;
  std::string imu_status = "No IMU data";
  bool prefer_configured_probe_tip = false;
  bool draw_raw_mocap_trail = true;
  bool draw_csv_probe_tip_trail = false;
  bool draw_csv_phantom_rigid_body = true;
  bool draw_bmode_trail = false;
  bool smooth_trail = false;
  int smooth_trail_window = 7;
  bool draw_image_plane = false;
  bool draw_calibration_frame = false;
  bool use_image_calibration = true;
  bool image_calibration_available = false;
  bool draw_transducer_footprint = true;
  bool draw_probe_mesh = false;
  bool probe_mesh_attach_to_rigid_body = false;
  bool focus_probe = false;
  int focus_camera = -1; // -1: phantom/probe; 0: D415; 1: D435.
  bool draw_probe_centers = false;
  bool draw_registration_markers = true;
  bool draw_marker_error_vectors = true;
  float marker_error_vector_scale = 1.0f;
  bool draw_mocap_world_frame = true;
  bool mocap_global_frame = false;
  Vec3 mocap_world_upright_rpy{0.0f, 0.0f, 0.0f};
  bool draw_current_orientation = true;
  bool draw_bota = false;
  Quat bota_probe_sensor_orientation{};
  bool bota_probe_sensor_orientation_valid = false;
  Quat bota_mesh_orientation_in_probe{};
  Vec3 bota_sensor_origin_in_probe_m{};
  Vec3 bota_mesh_centroid_in_probe_m{};
  bool draw_orientation_history = false;
  int orientation_stride = 25;
  float orientation_axis_length_m = 0.025f;
  float trail_break_distance_m = 0.035f;
  int static_phantom_reference_samples = 240;
  float static_phantom_orientation_dot_min = 0.95f;
  bool use_fixed_phantom_world_pose = false;
  Pose fixed_phantom_world_pose{};
  float transducer_width_m = 0.032f;
  float transducer_short_m = 0.0225f;
  Vec3 transducer_offset_probe_m{0.0f, 0.0f, 0.0f};
  // The PAL HD3 CAD frame is registered directly to the OptiTrack rigid-body
  // origin.  Do not bake the retired 2026-07-09 robot tip calibration into
  // mocap playback.
  Vec3 probe_tip_in_probe_marker{0.0f, 0.0f, 0.0f};
  Vec3 probe_rigid_body_rpy_correction{0.0f, 0.0f, 0.0f};
  Vec3 probe_marker_world_rpy_correction{0.0f, 0.0f, 0.0f};
  Vec3 probe_tip_in_probe_rpy_correction{0.0f, 0.0f, 0.0f};
  Vec3 probe_tip_frame_world_rpy_correction{0.0f, 0.0f, 0.0f};
  std::array<int, 3> probe_tip_axis_remap{{1, 2, 3}};
  float probe_stl_scale = 0.001f;
  std::string probe_marker_frames_csv_path;
  std::vector<Vec3> probe_marker_frames;
  std::vector<int> probe_marker_mocap_indices{2, 9, 5, 10, 11, 8,
                                               1, 3, 4, 6, 7};
  // Center of the PAL HD3 active transducer face in CAD coordinates (meters).
  Quat linear_array_orientation_cad{};
  Vec3 probe_active_surface_center_cad_m{0.0f, 0.195f, 0.0f};
  Vec3 probe_stl_offset_probe_m{0.0f, -0.1025f, -0.000005232f};
  Vec3 probe_stl_rpy_probe{0.0f, 0.0f, 0.0f};
  bool probe_stl_auto_fit_to_tip = false;
  bool probe_stl_preserve_saved_center = false;
  bool probe_stl_fit_marker_surface_offset = false;
  float probe_stl_marker_surface_offset_m = 0.0094f;
  int probe_stl_marker_surface_iterations = 5;
  int probe_stl_marker_surface_max_triangles = 12000;
  float probe_stl_marker_surface_weight = 1.0f;
  float probe_stl_marker_surface_tip_weight = 80.0f;
  float probe_stl_marker_surface_center_weight = 80.0f;
  bool probe_stl_marker_surface_yaw_y_only = false;
  bool probe_stl_marker_surface_rotate_about_centroid = false;
  bool probe_stl_marker_surface_shift_after_rotation = false;
  Vec3 probe_stl_manual_tip_pivot_rpy_deg{0.0f, 0.0f, 0.0f};
  Vec3 probe_stl_manual_centroid_shift_m{0.0f, 0.0f, 0.0f};
  Vec3 probe_stl_preferred_rpy_probe{1.57079632679f, 0.0f, 0.0f};
  std::optional<Vec3> probe_rb_origin_to_cad_center_m;
  std::optional<Vec3> probe_marker_centroid_to_cad_center_m;
  bool auto_plane_size = true;
  float plane_width_m = 0.045f;
  float plane_height_m = 0.035f;
  std::string plane_reference_frame = "probe_tip"; // Legacy configs retain their original meaning.
  std::string plane_calibration_file;
  std::string plane_original_calibration_file;
  bool use_image_geometry_correction = true;
  double plane_recovered_temporal_offset_s = 0.0; // Provenance only; not applied.
  std::optional<Vec3> plane_reference_image_center_m;
  Vec3 plane_offset_probe_m{0.0f, 0.0f, 0.0f};
  Vec3 plane_rpy_probe{0.0f, 0.0f, 0.0f};
  bool flip_lr = false;
  bool flip_ud = false;
  bool swap_axes = false;
};

struct MultiSessionLayer {
  std::string name;
  std::string session_dir;
  std::string probe_id;
  std::vector<Frame> frames;
  SceneOptions options;
  Mesh probe_mesh;
  ImVec4 color{0.2f, 0.8f, 1.0f, 1.0f};
  bool enabled = true;
  bool show_tip = true;
  bool show_centroid = true;
  bool show_markers = false;
  bool show_probe = true;
  bool smooth = false;
};

std::vector<std::string> splitCsvLine(const std::string &line) {
  std::vector<std::string> fields;
  std::string field;
  bool quoted = false;
  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    // std::getline removes LF but leaves CR from Python/ROS CSV writers.
    if (c == '\r' && i + 1 == line.size() && !quoted) continue;
    if (c == '"') {
      if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
        field.push_back('"');
        ++i;
      } else {
        quoted = !quoted;
      }
    } else if (c == ',' && !quoted) {
      fields.push_back(field);
      field.clear();
    } else {
      field.push_back(c);
    }
  }
  fields.push_back(field);
  return fields;
}

std::string trim(const std::string &s);

std::unordered_map<std::string, int>
headerMap(const std::vector<std::string> &header) {
  std::unordered_map<std::string, int> map;
  for (size_t i = 0; i < header.size(); ++i) {
    map[trim(header[i])] = static_cast<int>(i);
  }
  return map;
}

std::string getField(const std::vector<std::string> &row,
                     const std::unordered_map<std::string, int> &header,
                     const std::string &name) {
  const auto it = header.find(name);
  if (it == header.end() || it->second < 0 ||
      static_cast<size_t>(it->second) >= row.size()) {
    return "";
  }
  return row[static_cast<size_t>(it->second)];
}

int toInt(const std::string &s, int fallback = 0) {
  try {
    return std::stoi(s);
  } catch (...) {
    return fallback;
  }
}

int64_t toInt64(const std::string &s, int64_t fallback = 0) {
  try {
    return std::stoll(s);
  } catch (...) {
    return fallback;
  }
}

float toFloat(const std::string &s, float fallback = 0.0f) {
  try {
    return std::stof(s);
  } catch (...) {
    return fallback;
  }
}

bool extractJsonNumber(const std::string &object, const std::string &key,
                       float &out) {
  const std::string pattern = "\"" + key + "\":";
  const size_t begin = object.find(pattern);
  if (begin == std::string::npos) {
    return false;
  }
  size_t value_begin = begin + pattern.size();
  while (value_begin < object.size() &&
         std::isspace(static_cast<unsigned char>(object[value_begin]))) {
    ++value_begin;
  }
  size_t value_end = value_begin;
  while (value_end < object.size()) {
    const char c = object[value_end];
    if (!(std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' ||
          c == '.' || c == 'e' || c == 'E')) {
      break;
    }
    ++value_end;
  }
  if (value_end == value_begin) {
    return false;
  }
  out = toFloat(object.substr(value_begin, value_end - value_begin));
  return true;
}

std::vector<TrackedMarker> parseMarkersJson(const std::string &json,
                                            const Pose &phantom_pose) {
  std::vector<TrackedMarker> markers;
  size_t cursor = 0;
  while (true) {
    const size_t begin = json.find('{', cursor);
    if (begin == std::string::npos) {
      break;
    }
    const size_t end = json.find('}', begin + 1);
    if (end == std::string::npos) {
      break;
    }
    const std::string object = json.substr(begin, end - begin + 1);
    float marker_index = 0.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    if (extractJsonNumber(object, "marker_index", marker_index) &&
        extractJsonNumber(object, "x", x) &&
        extractJsonNumber(object, "y", y) &&
        extractJsonNumber(object, "z", z)) {
      TrackedMarker marker;
      marker.index = static_cast<int>(marker_index);
      marker.world = {x, y, z};
      marker.phantom_local =
          phantom_pose.valid ? inverseTransformPoint(phantom_pose, marker.world)
                             : marker.world;
      markers.push_back(marker);
    }
    cursor = end + 1;
  }
  return markers;
}

std::string trim(const std::string &s) {
  size_t begin = 0;
  while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) {
    ++begin;
  }
  size_t end = s.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
    --end;
  }
  return s.substr(begin, end - begin);
}

std::string stripComment(const std::string &s) {
  bool quoted = false;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '"') {
      quoted = !quoted;
    }
    if (!quoted && s[i] == '#') {
      return s.substr(0, i);
    }
  }
  return s;
}

std::string unquote(std::string s) {
  s = trim(s);
  if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                        (s.front() == '\'' && s.back() == '\''))) {
    return s.substr(1, s.size() - 2);
  }
  return s;
}

bool parseBoolValue(const std::string &s, bool fallback) {
  std::string v = trim(s);
  std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (v == "true" || v == "1" || v == "yes") {
    return true;
  }
  if (v == "false" || v == "0" || v == "no") {
    return false;
  }
  return fallback;
}

bool parseVec3Value(const std::string &value, Vec3 &out) {
  const size_t begin = value.find('[');
  const size_t end = value.find(']');
  if (begin == std::string::npos || end == std::string::npos || end <= begin) {
    return false;
  }
  const std::string body = value.substr(begin + 1, end - begin - 1);
  const auto parts = splitCsvLine(body);
  if (parts.size() != 3) {
    return false;
  }
  out = {toFloat(parts[0]), toFloat(parts[1]), toFloat(parts[2])};
  return true;
}

Quat normalize(const Quat &q);
Quat multiply(const Quat &a, const Quat &b);

bool loadImuFramesJson(const std::string &path, SceneOptions &options,
                       std::string &error) {
  std::ifstream in(path);
  if (!in) {
    error = "Could not open IMU frames JSON: " + path;
    return false;
  }
  std::string json((std::istreambuf_iterator<char>(in)), {});
  std::array<float, 16> cad_from_probe_local{{
      1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, 0.0f, 1.0f}};
  const size_t export_transform =
      json.find("\"blender_object_transform_at_export\"");
  const size_t matrix_key = json.find("\"matrix_world\"", export_transform);
  const size_t matrix_begin = json.find('[', matrix_key);
  if (export_transform != std::string::npos && matrix_key != std::string::npos &&
      matrix_begin != std::string::npos) {
    size_t matrix_end = matrix_begin;
    int depth = 0;
    for (; matrix_end < json.size(); ++matrix_end) {
      if (json[matrix_end] == '[') ++depth;
      if (json[matrix_end] == ']' && --depth == 0) break;
    }
    std::vector<float> values;
    const char *cursor = json.c_str() + matrix_begin;
    const char *end = json.c_str() + std::min(matrix_end + 1, json.size());
    while (cursor < end) {
      char *number_end = nullptr;
      const float value = std::strtof(cursor, &number_end);
      if (number_end != cursor) {
        values.push_back(value);
        cursor = number_end;
      } else {
        ++cursor;
      }
    }
    if (values.size() == cad_from_probe_local.size())
      std::copy(values.begin(), values.end(), cad_from_probe_local.begin());
  }
  auto translation = [&](const std::string &frame, Vec3 &out) {
    const size_t frame_begin = json.find("\"" + frame + "\"");
    if (frame_begin == std::string::npos) return false;
    const size_t key = json.find("\"translation_mm\"", frame_begin);
    if (key == std::string::npos) return false;
    const size_t begin = json.find('[', key);
    const size_t end = json.find(']', begin);
    if (begin == std::string::npos || end == std::string::npos) return false;
    if (!parseVec3Value(json.substr(begin, end - begin + 1), out)) return false;
    const Vec3 local_mm = out;
    out = {
        (cad_from_probe_local[0] * local_mm.x +
         cad_from_probe_local[1] * local_mm.y +
         cad_from_probe_local[2] * local_mm.z +
         cad_from_probe_local[3]) * 0.001f,
        (cad_from_probe_local[4] * local_mm.x +
         cad_from_probe_local[5] * local_mm.y +
         cad_from_probe_local[6] * local_mm.z +
         cad_from_probe_local[7]) * 0.001f,
        (cad_from_probe_local[8] * local_mm.x +
         cad_from_probe_local[9] * local_mm.y +
         cad_from_probe_local[10] * local_mm.z +
         cad_from_probe_local[11]) * 0.001f};
    return true;
  };
  Vec3 linear_array;
  if (!translation("linear_array", linear_array) ||
      !translation("imu_accel_gyro", options.imu_accel_cad_m) ||
      !translation("magnetometer", options.imu_magnetometer_cad_m)) {
    error = "Missing reference-frame translation in " + path;
    return false;
  }
  // Read only the local frame object, never its nested global quaternion.
  const size_t linear_key = json.find("\"linear_array\"");
  const size_t linear_start = json.find('{', linear_key);
  size_t linear_end = linear_start;
  int nesting = 0;
  for (; linear_end < json.size(); ++linear_end) {
    if (json[linear_end] == '{') ++nesting;
    if (json[linear_end] == '}' && --nesting == 0) break;
  }
  const std::string linear_json = json.substr(linear_start, linear_end-linear_start+1);
  const size_t qkey = linear_json.find("\"quaternion_xyzw\"");
  const size_t global_key = linear_json.find("\"global\"");
  Quat local_orientation{};
  if (qkey != std::string::npos && qkey < global_key) {
    const size_t begin = linear_json.find('[', qkey), end = linear_json.find(']', begin);
    const auto values = splitCsvLine(linear_json.substr(begin+1,end-begin-1));
    if (values.size() != 4) { error="Invalid linear_array quaternion in " + path; return false; }
    local_orientation = normalize({toFloat(values[0]),toFloat(values[1]),toFloat(values[2]),toFloat(values[3])});
  }
  const float export_rotation[3][3] = {
      {cad_from_probe_local[0],cad_from_probe_local[1],cad_from_probe_local[2]},
      {cad_from_probe_local[4],cad_from_probe_local[5],cad_from_probe_local[6]},
      {cad_from_probe_local[8],cad_from_probe_local[9],cad_from_probe_local[10]}};
  options.linear_array_orientation_cad = multiply(
      quatFromRpy(rpyFromRzRyRx(export_rotation)), local_orientation);
  options.probe_active_surface_center_cad_m = linear_array;
  options.imu_geometry_valid = true;
  options.imu_frames_json_path = path;
  return true;
}

bool loadImuToCadYaml(const std::string &path, SceneOptions &options,
                      std::string &error) {
  std::ifstream in(path);
  if (!in) {
    error = "Could not open IMU-to-CAD YAML: " + path;
    return false;
  }
  std::string line;
  bool in_matrix = false;
  std::vector<Vec3> rows;
  while (std::getline(in, line)) {
    const std::string clean = trim(stripComment(line));
    if (!in_matrix) {
      if (clean == "rotation_matrix_imu_cad:") in_matrix = true;
      continue;
    }
    if (clean.empty()) continue;
    if (clean.front() != '-') break;
    Vec3 row;
    if (!parseVec3Value(clean, row)) break;
    rows.push_back(row);
    if (rows.size() == 3) break;
  }
  if (rows.size() != 3) {
    error = "Missing 3x3 rotation_matrix_imu_cad in " + path;
    return false;
  }
  const float matrix[3][3] = {
      {rows[0].x, rows[0].y, rows[0].z},
      {rows[1].x, rows[1].y, rows[1].z},
      {rows[2].x, rows[2].y, rows[2].z}};
  options.imu_cad_from_sensor = quatFromRpy(rpyFromRzRyRx(matrix));
  options.imu_to_cad_valid = true;
  options.imu_to_cad_yaml_path = path;
  return true;
}

std::vector<int> parseIntListValue(const std::string &value) {
  std::vector<int> out;
  const size_t begin = value.find('[');
  const size_t end = value.find(']');
  if (begin == std::string::npos || end == std::string::npos || end <= begin) {
    return out;
  }
  const std::string body = value.substr(begin + 1, end - begin - 1);
  for (const std::string &part : splitCsvLine(body)) {
    const std::string trimmed = trim(part);
    if (!trimmed.empty()) {
      out.push_back(toInt(trimmed));
    }
  }
  return out;
}

std::string executableRoot(const char *argv0) {
  std::filesystem::path exe = std::filesystem::absolute(argv0);
  if (exe.parent_path().filename() == "build") {
    return exe.parent_path().parent_path().string();
  }
  return exe.parent_path().string();
}

std::optional<std::string>
loadSessionRigidBodyName(const std::string &session_dir,
                         const std::string &role, std::string &error) {
  const std::filesystem::path path =
      std::filesystem::path(session_dir) / "session.json";
  std::ifstream in(path);
  if (!in) {
    error = "Could not open session manifest: " + path.string();
    return std::nullopt;
  }

  const std::string json((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  const size_t roles_begin = json.find("\"mocap_rigid_body_names\"");
  if (roles_begin == std::string::npos) {
    error = "Session manifest has no mocap_rigid_body_names section: " +
            path.string();
    return std::nullopt;
  }
  const size_t roles_end = json.find('}', roles_begin);
  const size_t probe_key = json.find("\"" + role + "\"", roles_begin);
  if (probe_key == std::string::npos ||
      (roles_end != std::string::npos && probe_key > roles_end)) {
    error = "Session manifest has no mocap_rigid_body_names." + role +
            " value: " +
            path.string();
    return std::nullopt;
  }
  const size_t colon = json.find(':', probe_key);
  const size_t quote_begin = json.find('"', colon + 1);
  const size_t quote_end = json.find('"', quote_begin + 1);
  if (colon == std::string::npos || quote_begin == std::string::npos ||
      quote_end == std::string::npos) {
    error = "Invalid mocap_rigid_body_names." + role + " value in: " +
            path.string();
    return std::nullopt;
  }
  return json.substr(quote_begin + 1, quote_end - quote_begin - 1);
}

std::optional<std::string>
loadSessionProbeRigidBodyName(const std::string &session_dir,
                              std::string &error) {
  return loadSessionRigidBodyName(session_dir, "probe", error);
}

std::filesystem::path probeDirectory(const std::string &root, const std::string &model) {
  return std::filesystem::path(root) / "assets" / "probe" / (model + "_export");
}

void selectProbeAssetByRigidBodyName(const std::string &probe_id, const std::string &model,
                                     const std::string &asset_root,
                                     SceneOptions &options,
                                     std::string &probe_stl_path) {
  if (probe_id != "2") {
    throw std::runtime_error("Only probe rigid body 2 is supported; got " + probe_id);
  }
  options.probe_model = model;
  const auto directory = probeDirectory(asset_root, model);
  probe_stl_path = (directory / (model + "_assembly.stl")).string();
  options.probe_marker_frames_csv_path = (directory / (model + "_frames.csv")).string();
  const auto corrected = directory / (model + "_frames_corrected.csv");
  const auto baseline = directory / "mounting_baseline" / "palhd3_frames.csv";
  if (std::filesystem::exists(baseline)) options.probe_marker_frames_csv_path = baseline.string();
  if (std::filesystem::exists(corrected)) options.probe_marker_frames_csv_path = corrected.string();

  options.probe_stl_scale = 0.001f;
  std::string error;
  if (!loadImuFramesJson((directory / (model + "_frames.json")).string(), options, error))
    throw std::runtime_error(error);
  const auto footprint_path = directory / "linear_array_footprint.json";
  std::ifstream footprint_file(footprint_path);
  const std::string footprint_json((std::istreambuf_iterator<char>(footprint_file)), {});
  float width_mm=0, short_mm=0;
  if (!extractJsonNumber(footprint_json,"width_mm",width_mm) ||
      !extractJsonNumber(footprint_json,"short_side_mm",short_mm) ||
      !std::isfinite(width_mm) || !std::isfinite(short_mm) || width_mm<=0 || short_mm<=0)
    throw std::runtime_error("Missing/invalid CAD tip dimensions: " + footprint_path.string());
  options.transducer_width_m = static_cast<float>(width_mm*.001);
  options.transducer_short_m = static_cast<float>(short_mm*.001);
  const auto imu_to_cad = std::filesystem::weakly_canonical(asset_root).parent_path() /
      "calibration" / "clarius_imu" / "imu_to_cad.yaml";
  if (model == "palhd3" && !loadImuToCadYaml(imu_to_cad.string(), options, error))
    std::cerr << "IMU-to-CAD: " << error << "\n";
  std::cout << "Probe rigid body 2: local-mm assembly from " << directory << "\n";

}

void selectProbeAssetForSession(const std::string &session_dir,
                                const std::string &asset_root,
                                SceneOptions &options,
                                std::string &probe_stl_path) {
  std::string error;
  const auto probe_id = loadSessionProbeRigidBodyName(session_dir, error);
  if (!probe_id) {
    throw std::runtime_error("Probe asset selection: " + error);
  }
  if (loadSessionRigidBodyName(session_dir, "phantom", error).value_or("") != "1")
    throw std::runtime_error("Probe tracking requires phantom rigid body 1 in session metadata");
  const auto calibration = std::filesystem::path(session_dir) / "calibration";
  const auto manifest_path = calibration / "calibration_manifest.json";
  std::string model = std::filesystem::path(probe_stl_path).filename() == "l7hd3_assembly.stl"
      ? "l7hd3" : "palhd3";
  if (std::filesystem::exists(manifest_path)) {
    const auto recorded = YAML::LoadFile(manifest_path.string())["probe_asset_model"];
    if (recorded) model = recorded.as<std::string>();
  }
  if (model != "l7hd3" && model != "palhd3")
    throw std::runtime_error("Unknown session probe asset model: " + model);
  selectProbeAssetByRigidBodyName(*probe_id, model, asset_root, options,
                                  probe_stl_path);
  const auto frames = calibration / "imu_frames.json";
  if (std::filesystem::exists(frames) && !loadImuFramesJson(frames.string(), options, error))
    throw std::runtime_error(error);
  const std::filesystem::path snapshot =
      std::filesystem::path(session_dir) / "calibration" / "imu_to_cad.yaml";
  if (std::filesystem::exists(snapshot)) {
    std::string imu_to_cad_error;
    if (!loadImuToCadYaml(snapshot.string(), options, imu_to_cad_error))
      std::cerr << "IMU-to-CAD session snapshot: " << imu_to_cad_error << "\n";
  }
}

std::optional<std::string>
loadMocapCsvProbeRigidBodyName(const std::string &path, std::string &error) {
  std::ifstream in(path);
  if (!in) {
    error = "Could not open mocap CSV: " + path;
    return std::nullopt;
  }
  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty mocap CSV: " + path;
    return std::nullopt;
  }
  const auto header = headerMap(splitCsvLine(line));
  if (!header.count("probe_rigid_body_name")) {
    error = "Mocap CSV has no probe_rigid_body_name column: " + path;
    return std::nullopt;
  }
  bool has_samples = false;
  while (std::getline(in, line)) {
    if (trim(line).empty()) continue;
    const auto row = splitCsvLine(line);
    if (getField(row, header, "probe_rigid_body_name") != "2" ||
        (header.count("phantom_rigid_body_name") &&
         getField(row, header, "phantom_rigid_body_name") != "1")) {
      error = "Probe tracking requires phantom=1, probe=2 (no base) in every sample: " + path;
      return std::nullopt;
    }
    has_samples = true;
  }
  if (has_samples) return std::string("2");
  error = "Mocap CSV contains no samples: " + path;
  return std::nullopt;
}

void selectProbeAssetForMocapCsv(const std::string &path, const std::string &model,
                                 const std::string &asset_root,
                                 SceneOptions &options,
                                 std::string &probe_stl_path) {
  std::string error;
  const auto probe_id = loadMocapCsvProbeRigidBodyName(path, error);
  if (!probe_id) {
    throw std::runtime_error("Probe asset selection: " + error);
  }
  options.probe_marker_mocap_indices = {1, 2, 3, 4, 5, 6};
  selectProbeAssetByRigidBodyName(*probe_id, model, asset_root, options,
                                  probe_stl_path);
}

std::string resolvePathRelativeTo(const std::string &base_file,
                                  const std::string &path) {
  std::filesystem::path p(path);
  if (p.is_absolute()) {
    return p.string();
  }
  return (std::filesystem::path(base_file).parent_path() / p).lexically_normal()
      .string();
}

Vec3 operator+(const Vec3 &a, const Vec3 &b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 operator-(const Vec3 &a, const Vec3 &b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 operator*(const Vec3 &a, float s) { return {a.x * s, a.y * s, a.z * s}; }

Vec3 operator/(const Vec3 &a, float s) { return {a.x / s, a.y / s, a.z / s}; }

Vec3 hadamard(const Vec3 &a, const Vec3 &b) {
  return {a.x * b.x, a.y * b.y, a.z * b.z};
}

float dot(const Vec3 &a, const Vec3 &b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
          a.x * b.y - a.y * b.x};
}

float length(const Vec3 &v) { return std::sqrt(dot(v, v)); }

Vec3 normalize(const Vec3 &v) {
  const float n = length(v);
  if (n <= 1e-8f) {
    return {0.0f, 0.0f, 0.0f};
  }
  return v * (1.0f / n);
}

Quat normalize(const Quat &q) {
  const float n =
      std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (n <= 1e-8f) {
    return {};
  }
  return {q.x / n, q.y / n, q.z / n, q.w / n};
}

Quat slerp(Quat a, Quat b, float t) {
  a = normalize(a);
  b = normalize(b);
  float cos_theta = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  if (cos_theta < 0.0f) {
    b = {-b.x, -b.y, -b.z, -b.w};
    cos_theta = -cos_theta;
  }
  if (cos_theta > 0.9995f) {
    return normalize({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
                      a.z + t * (b.z - a.z), a.w + t * (b.w - a.w)});
  }
  const float theta = std::acos(std::max(-1.0f, std::min(1.0f, cos_theta)));
  const float sin_theta = std::sin(theta);
  if (std::abs(sin_theta) <= 1e-8f) {
    return a;
  }
  const float wa = std::sin((1.0f - t) * theta) / sin_theta;
  const float wb = std::sin(t * theta) / sin_theta;
  return normalize({a.x * wa + b.x * wb, a.y * wa + b.y * wb,
                    a.z * wa + b.z * wb, a.w * wa + b.w * wb});
}

Quat multiply(const Quat &a, const Quat &b) {
  return normalize({a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z});
}

Quat quatFromRpy(const Vec3 &rpy) {
  const float hr = rpy.x * 0.5f;
  const float hp = rpy.y * 0.5f;
  const float hy = rpy.z * 0.5f;
  const Quat qx{std::sin(hr), 0.0f, 0.0f, std::cos(hr)};
  const Quat qy{0.0f, std::sin(hp), 0.0f, std::cos(hp)};
  const Quat qz{0.0f, 0.0f, std::sin(hy), std::cos(hy)};
  return multiply(multiply(qz, qy), qx);
}

Vec3 rpyFromQuat(const Quat &qin) {
  const Quat q = normalize(qin);
  const float sinr_cosp = 2.0f * (q.w * q.x + q.y * q.z);
  const float cosr_cosp = 1.0f - 2.0f * (q.x * q.x + q.y * q.y);
  const float roll = std::atan2(sinr_cosp, cosr_cosp);

  const float sinp = 2.0f * (q.w * q.y - q.z * q.x);
  const float pitch =
      std::abs(sinp) >= 1.0f
          ? std::copysign(1.57079632679f, sinp)
          : std::asin(sinp);

  const float siny_cosp = 2.0f * (q.w * q.z + q.x * q.y);
  const float cosy_cosp = 1.0f - 2.0f * (q.y * q.y + q.z * q.z);
  const float yaw = std::atan2(siny_cosp, cosy_cosp);
  return {roll, pitch, yaw};
}

Quat inverse(const Quat &qin) {
  const Quat q = normalize(qin);
  return {-q.x, -q.y, -q.z, q.w};
}

Vec3 rotate(const Quat &qin, const Vec3 &v) {
  const Quat q = normalize(qin);
  const Vec3 u{q.x, q.y, q.z};
  const Vec3 uv{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z,
                u.x * v.y - u.y * v.x};
  const Vec3 uuv{u.y * uv.z - u.z * uv.y, u.z * uv.x - u.x * uv.z,
                 u.x * uv.y - u.y * uv.x};
  return v + uv * (2.0f * q.w) + uuv * 2.0f;
}

Vec3 inverseTransformPoint(const Pose &pose, const Vec3 &world) {
  return rotate(inverse(pose.q), world - pose.p);
}

Pose inverseTransformPose(const Pose &parent, const Pose &child_world) {
  Pose out;
  out.valid = parent.valid && child_world.valid;
  out.p = inverseTransformPoint(parent, child_world.p);
  out.q = multiply(inverse(parent.q), child_world.q);
  return out;
}

Vec3 transformPoint(const Pose &pose, const Vec3 &local) {
  return pose.p + rotate(pose.q, local);
}

Vec3 remapAxes(const Vec3 &v, const std::array<int, 3> &remap) {
  const std::array<float, 3> src{{v.x, v.y, v.z}};
  Vec3 out{};
  float *dst[3] = {&out.x, &out.y, &out.z};
  for (int i = 0; i < 3; ++i) {
    const int axis = remap[static_cast<size_t>(i)];
    const int abs_axis = std::abs(axis);
    if (abs_axis < 1 || abs_axis > 3) {
      *dst[i] = src[static_cast<size_t>(i)];
      continue;
    }
    const float sign = axis < 0 ? -1.0f : 1.0f;
    *dst[i] = sign * src[static_cast<size_t>(abs_axis - 1)];
  }
  return out;
}

bool imageCalibrationEnabled(const SceneOptions &options) {
  return options.use_image_calibration && options.image_calibration_available;
}

// Identity is always relative to the native rigid body, never the tip.
// Keep the ultrasound calibration independent of CAD and probe-tip corrections.
Pose imagePlaneBasePose(const Frame &frame, const SceneOptions &options, bool global) {
  if (imageCalibrationEnabled(options) && options.use_image_geometry_correction && options.plane_reference_image_center_m &&
      (frame.width <= 0 || frame.height <= 0 || !std::isfinite(frame.pixel_spacing_mm) || frame.pixel_spacing_mm <= 0)) return Pose{};
  if (!imageCalibrationEnabled(options) || options.plane_reference_frame == "rigid_body") {
    if (!frame.probe_rigid_body_world.valid || (!global && !frame.phantom_world.valid)) return Pose{};
    return global ? frame.probe_rigid_body_world
                  : inverseTransformPose(frame.phantom_world, frame.probe_rigid_body_world);
  }
  return global ? frame.probe_tip_world : frame.probe_pose_in_phantom;
}

Vec3 imageCalibrationPoint(const Pose &base, const SceneOptions &options, Vec3 point,
                           const Frame *frame = nullptr) {
  if (!imageCalibrationEnabled(options)) return transformPoint(base, point);
  if (options.use_image_geometry_correction && options.plane_reference_image_center_m) {
    if (!frame) throw std::runtime_error("Image geometry is required for depth-aware calibration");
    const auto centre = ProbeImageGeometry::centerFromProbeOriginMm(
        frame->width, frame->height, frame->pixel_spacing_mm, frame->image_pixel_zero_origin_mm);
    point = point + Vec3{static_cast<float>(centre.x()*0.001),
                         static_cast<float>(centre.y()*0.001), 0} - *options.plane_reference_image_center_m;
  }
  const float sx = options.flip_lr ? -1.0f : 1.0f;
  const float sy = options.flip_ud ? -1.0f : 1.0f;
  const Vec3 local = options.swap_axes ? Vec3{sy * point.y, sx * point.x, point.z}
                                     : Vec3{sx * point.x, sy * point.y, point.z};
  return transformPoint(base, rotateEuler(local, options.plane_rpy_probe) +
                              options.plane_offset_probe_m);
}

Pose makeProbeTipPose(const Pose &probe_pose, const Vec3 &tip_in_probe,
                      const std::array<int, 3> &tip_axis_remap,
                      const Quat &probe_tip_in_probe_correction,
                      const Quat &probe_tip_frame_correction) {
  Pose tip;
  tip.valid = probe_pose.valid;
  const Vec3 remapped_tip_in_probe = remapAxes(tip_in_probe, tip_axis_remap);
  const Vec3 corrected_tip_in_probe =
      rotate(probe_tip_in_probe_correction, remapped_tip_in_probe);
  const Vec3 corrected_tip_local =
      rotate(probe_tip_frame_correction, corrected_tip_in_probe);
  tip.p = transformPoint(probe_pose, corrected_tip_local);
  tip.q = multiply(probe_pose.q, probe_tip_frame_correction);
  return tip;
}

Pose applyLocalRotationCorrection(const Pose &pose, const Quat &correction) {
  Pose out = pose;
  if (out.valid) {
    out.q = multiply(out.q, correction);
  }
  return out;
}

Pose applyWorldRotationCorrection(const Pose &pose, const Quat &correction) {
  Pose out = pose;
  if (out.valid) {
    out.q = multiply(correction, out.q);
  }
  return out;
}

void reexpressPoseInRotatedWorld(Pose &pose, const Quat &world_rotation) {
  if (!pose.valid) return;
  pose.p = rotate(world_rotation, pose.p);
  pose.q = multiply(world_rotation, pose.q);
}

void applyMocapWorldUprightCorrection(std::vector<Frame> &frames,
                                      RawMocapSeries &series,
                                      Pose &fixed_phantom_pose,
                                      const Vec3 &upright_rpy) {
  if (length(upright_rpy) <= 1e-8f) return;
  const Quat correction = quatFromRpy(upright_rpy);
  for (Frame &frame : frames) {
    reexpressPoseInRotatedWorld(frame.probe_tip_world, correction);
    reexpressPoseInRotatedWorld(frame.probe_tip_world_csv, correction);
    reexpressPoseInRotatedWorld(frame.probe_world, correction);
    reexpressPoseInRotatedWorld(frame.probe_rigid_body_world, correction);
    reexpressPoseInRotatedWorld(frame.phantom_world, correction);
    if (frame.has_probe_marker_centroid)
      frame.probe_marker_centroid_world =
          rotate(correction, frame.probe_marker_centroid_world);
    for (TrackedMarker &marker : frame.probe_markers)
      marker.world = rotate(correction, marker.world);
    for (TrackedMarker &marker : frame.robot_base_markers)
      marker.world = rotate(correction, marker.world);
    for (TrackedMarker &marker : frame.phantom_markers)
      marker.world = rotate(correction, marker.world);
    for (auto &camera : frame.cameras) {
      reexpressPoseInRotatedWorld(camera.world, correction);
      for (auto &marker : camera.markers) marker.world = rotate(correction, marker.world);
    }
  }
  for (RawPoseSample &sample : series.probe) {
    reexpressPoseInRotatedWorld(sample.pose, correction);
    if (sample.has_marker_centroid)
      sample.marker_centroid = rotate(correction, sample.marker_centroid);
  }
  for (RawPoseSample &sample : series.phantom) {
    reexpressPoseInRotatedWorld(sample.pose, correction);
    if (sample.has_marker_centroid)
      sample.marker_centroid = rotate(correction, sample.marker_centroid);
  }
  reexpressPoseInRotatedWorld(fixed_phantom_pose, correction);
}

Vec3 transformBetweenProbeFrames(const Pose &raw_probe_pose,
                                 const Pose &corrected_probe_pose,
                                 const Vec3 &raw_world_point) {
  const Vec3 local = inverseTransformPoint(raw_probe_pose, raw_world_point);
  return transformPoint(corrected_probe_pose, local);
}

Vec3 rotateWorldPointAround(const Vec3 &point, const Vec3 &origin,
                            const Quat &correction) {
  return origin + rotate(correction, point - origin);
}

void refreshProbeTipInPhantom(Frame &frame) {
  if (frame.probe_tip_world.valid && frame.phantom_world.valid) {
    frame.tip_in_phantom =
        inverseTransformPoint(frame.phantom_world, frame.probe_tip_world.p);
    frame.probe_pose_in_phantom =
        inverseTransformPose(frame.phantom_world, frame.probe_tip_world);
    frame.has_tip_in_phantom = true;
  }
}

void setProbeTipFromLinearArray(std::vector<Frame> &frames,
                                const SceneOptions &options) {
  if (!options.imu_geometry_valid) return;
  // imu_frames.json expresses the linear-array origin in CAD coordinates.
  // Convert it once to RB2 coordinates, then apply only each tracked
  // world<-RB2 pose.  No legacy probe-tip offset participates in this path.
  const Vec3 linear_array_in_rb =
      rotateEuler(options.probe_active_surface_center_cad_m,
                  options.probe_stl_rpy_probe) +
      options.probe_stl_offset_probe_m;
  const Quat rb_from_cad = quatFromRpy(options.probe_stl_rpy_probe);
  for (Frame &frame : frames) {
    if (!frame.probe_world.valid) continue;
    frame.probe_tip_world.valid = true;
    frame.probe_tip_world.p =
        transformPoint(frame.probe_world, linear_array_in_rb);
    frame.probe_tip_world.q = multiply(frame.probe_world.q, rb_from_cad);
    refreshProbeTipInPhantom(frame);
  }
}

void applyProbeCsvPointWorldCorrection(Frame &frame,
                                       const Quat &marker_correction) {
  if (!frame.probe_world.valid) {
    return;
  }
  const Vec3 origin = frame.probe_world.p;
  for (TrackedMarker &marker : frame.probe_markers) {
    marker.world =
        rotateWorldPointAround(marker.world, origin, marker_correction);
    marker.phantom_local =
        frame.phantom_world.valid ? inverseTransformPoint(frame.phantom_world,
                                                          marker.world)
                                  : marker.world;
  }
  if (frame.has_probe_marker_centroid) {
    frame.probe_marker_centroid_world =
        rotateWorldPointAround(frame.probe_marker_centroid_world, origin,
                               marker_correction);
    frame.probe_marker_centroid_in_phantom =
        frame.phantom_world.valid
            ? inverseTransformPoint(frame.phantom_world,
                                    frame.probe_marker_centroid_world)
            : frame.probe_marker_centroid_world;
  }
}

Quat sceneOrientation(const Frame &frame, bool use_global) {
  if (use_global) {
    return frame.probe_tip_world.q;
  }
  return frame.probe_pose_in_phantom.q;
}

Vec3 rotateEuler(const Vec3 &v, const Vec3 &rpy) {
  const float cr = std::cos(rpy.x);
  const float sr = std::sin(rpy.x);
  const float cp = std::cos(rpy.y);
  const float sp = std::sin(rpy.y);
  const float cy = std::cos(rpy.z);
  const float sy = std::sin(rpy.z);

  const Vec3 roll{v.x, cr * v.y - sr * v.z, sr * v.y + cr * v.z};
  const Vec3 pitch{cp * roll.x + sp * roll.z, roll.y,
                   -sp * roll.x + cp * roll.z};
  return {cy * pitch.x - sy * pitch.y, sy * pitch.x + cy * pitch.y, pitch.z};
}

Vec3 transformModelPoint(const Vec3 &p, const SceneOptions &options) {
  return rotateEuler(hadamard(p * options.stl_scale, options.stl_axis_sign),
                     options.stl_rpy) +
         options.stl_offset;
}

Vec3 transformStlMetersPoint(const Vec3 &p_m, const SceneOptions &options) {
  return rotateEuler(hadamard(p_m, options.stl_axis_sign), options.stl_rpy) +
         options.stl_offset;
}

Vec3 matVec(const float r[3][3], const Vec3 &v) {
  return {r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
          r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
          r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z};
}

Vec3 rpyFromRzRyRx(const float r[3][3]) {
  Vec3 out;
  out.y = std::asin(std::max(-1.0f, std::min(1.0f, -r[2][0])));
  const float cy = std::cos(out.y);
  if (std::abs(cy) > 1e-6f) {
    out.x = std::atan2(r[2][1], r[2][2]);
    out.z = std::atan2(r[1][0], r[0][0]);
  } else {
    out.x = 0.0f;
    out.z = std::atan2(-r[0][1], r[1][1]);
  }
  return out;
}

#include "camera_session_timeline.hpp"

bool loadFrameMetadata(const std::string &session,
                       std::map<int, Frame> &frames,
                       std::string &error) {
  if (sessionWithoutClarius(session)) return loadCameraSessionFrames(session,frames,error);
  const std::string path = session + "/clarius/processed/frame_metadata.csv";
  std::ifstream in(path);
  if (!in) {
    error = "Could not open " + path;
    return false;
  }

  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty frame metadata CSV";
    return false;
  }
  const auto header = headerMap(splitCsvLine(line));
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    Frame frame;
    frame.frame_index = toInt(getField(row, header, "frame_index"));
    frame.clarius_timestamp_ns = toInt64(getField(row, header, "clarius_timestamp_ns"));
    const int64_t sec = toInt64(getField(row, header, "ros_stamp_sec"));
    const int64_t nsec = toInt64(getField(row, header, "ros_stamp_nanosec"));
    frame.timestamp_ns = sec * 1000000000LL + nsec;
    frame.host_timestamp_ns = frame.timestamp_ns;
    frame.image_path = getField(row, header, "path");
    frame.width = toInt(getField(row, header, "width"));
    frame.height = toInt(getField(row, header, "height"));
    frame.pixel_spacing_mm = toFloat(getField(row, header, "pixel_spacing_mm"));
    const auto ox = getField(row, header, "origin_x_microns");
    const auto oy = getField(row, header, "origin_y_microns");
    if (!ox.empty() && !oy.empty()) {
      try {
        const double x = std::stod(ox)*0.001, y = std::stod(oy)*0.001;
        if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("non-finite origin");
        frame.image_pixel_zero_origin_mm = std::make_pair(x,y);
      } catch (const std::exception &) { error = "Invalid image origin metadata"; return false; }
    }
    frame.encoding = getField(row, header, "encoding");
    frames[frame.frame_index] = frame;
  }
  // Use the saved common timeline, not Cast/ROS arrival jitter, for playback.
  std::ifstream mapping(session + "/synchronization/frame_time_mapping.csv");
  if (mapping) {
    if (!std::getline(mapping, line)) { error = "Empty association timeline"; return false; }
    const auto fields = headerMap(splitCsvLine(line));
    std::map<int, int64_t> stamps;
    while (std::getline(mapping, line)) {
      const auto row = splitCsvLine(line);
      if (getField(row, fields, "clock_mapping_valid") != "1" ||
          getField(row, fields, "dataset_valid") != "1") continue;
      const auto stamp = toInt64(getField(row, fields, "association_timestamp_ns"));
      if (stamp > 0) stamps[toInt(getField(row, fields, "frame_index"))] = stamp;
    }
    int64_t previous = 0, previous_clarius = 0;
    int previous_frame = -1;
    for (auto it = frames.begin(); it != frames.end();) {
      const auto match = stamps.find(it->first);
      if (match == stamps.end()) { it = frames.erase(it); continue; }
      if (match->second == previous && previous_clarius > 0 &&
          it->second.clarius_timestamp_ns == previous_clarius) {
        std::cerr << "Repeated Clarius timestamp: skipping playback frame " << it->first
                  << " (same acquisition timestamp as frame " << previous_frame
                  << "); recorded files preserved\n";
        it = frames.erase(it);
        continue;
      }
      if (match->second <= previous) {
        error = "Non-increasing association timeline at frame " + std::to_string(it->first)
            + " after frame " + std::to_string(previous_frame);
        return false;
      }
      it->second.timestamp_ns = match->second;
      it->second.has_association_time = true;
      previous = match->second;
      previous_clarius = it->second.clarius_timestamp_ns;
      previous_frame = it->first;
      ++it;
    }
  } else {
    std::cerr << "Legacy session: no saved association timeline; using ROS arrival timestamps\n";
  }
  return true;
}

// Load native IMU samples, compose IMU->CAD->RB2, and express the resulting
// orientation at the already-associated OptiTrack RB2 origin.
size_t loadImuForViewer(const std::string &session, std::vector<Frame> &frames,
                       SceneOptions &options) {
  options.imu_world_alignment_valid = false;
  options.imu_status = "No IMU data";
  for (Frame &frame : frames) {
    frame.has_imu = false;
    frame.has_imu_position = false;
  }
  size_t matched = 0;
  std::ifstream associated(session + "/imu/imu_by_frame.csv");
  if (associated) {
    std::string line;
    if (!std::getline(associated, line)) return 0;
    const auto header = headerMap(splitCsvLine(line));
    std::map<int, Frame*> by_index;
    for (Frame &frame : frames) by_index[frame.frame_index] = &frame;
    while (std::getline(associated, line)) {
      const auto row = splitCsvLine(line);
      auto found = by_index.find(toInt(getField(row, header, "frame_index")));
      if (found == by_index.end() || getField(row,header,"imu_valid") != "1" ||
          getField(row,header,"clock_mapping_valid") != "1") continue;
      Frame &frame = *found->second;
      if (frame.has_association_time && toInt64(getField(row,header,"association_timestamp_ns")) != frame.timestamp_ns)
        continue;
      const float missing = std::numeric_limits<float>::quiet_NaN();
      Quat q{toFloat(getField(row,header,"qx"),missing), toFloat(getField(row,header,"qy"),missing),
             toFloat(getField(row,header,"qz"),missing), toFloat(getField(row,header,"qw"),missing)};
      Vec3 accel{toFloat(getField(row,header,"ax"),missing), toFloat(getField(row,header,"ay"),missing),
                 toFloat(getField(row,header,"az"),missing)};
      const float norm2 = q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w;
      if (!std::isfinite(norm2) || norm2 < 1e-12f || !std::isfinite(accel.x) ||
          !std::isfinite(accel.y) || !std::isfinite(accel.z)) continue;
      frame.imu_native_q = normalize(q);
      frame.imu_accel_g = accel;
      frame.has_imu = true;
      ++matched;
    }
  } else {
    // Legacy sessions only: raw native clocks share the Clarius time domain.
  struct Sample { int64_t t; Quat q; Vec3 accel_g; };
  std::vector<Sample> samples;
  std::ifstream input(session + "/imu/imu.csv");
  std::string line;
  if (!std::getline(input, line)) return 0;
  const auto header = headerMap(splitCsvLine(line));
  while (std::getline(input, line)) {
    const auto row = splitCsvLine(line);
    const int64_t t = toInt64(getField(row, header, "timestamp_ns"));
    const float missing = std::numeric_limits<float>::quiet_NaN();
    Quat q{toFloat(getField(row, header, "qx"), missing),
           toFloat(getField(row, header, "qy"), missing),
           toFloat(getField(row, header, "qz"), missing),
           toFloat(getField(row, header, "qw"), missing)};
    Vec3 accel{toFloat(getField(row, header, "ax")),
               toFloat(getField(row, header, "ay")),
               toFloat(getField(row, header, "az"))};
    const float norm2 = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
    if (t <= 0 || !std::isfinite(norm2) || norm2 < 1e-12f) continue;
    if (!samples.empty() && t < samples.back().t) {
      options.imu_status = "IMU clock reset: separate recording epochs";
      return 0;
    }
    if (samples.empty() || t != samples.back().t)
      samples.push_back({t, normalize(q), accel});
  }
  for (Frame &frame : frames) {
    const int64_t t = frame.clarius_timestamp_ns;
    if (t <= 0) continue;
    const auto hi = std::lower_bound(samples.begin(), samples.end(), t,
        [](const Sample &sample, int64_t target) { return sample.t < target; });
    if (hi == samples.end()) continue;
    auto lo = hi;
    if (hi->t != t) {
      if (hi == samples.begin()) continue;
      lo = hi - 1;
      if (hi->t - lo->t > 100000000LL) continue;
    }
    const float fraction = hi == lo ? 0.0f :
        static_cast<float>(double(t-lo->t)/double(hi->t-lo->t));
    frame.imu_native_q = slerp(lo->q, hi->q, fraction);
    frame.imu_accel_g = lo->accel_g * (1.0f - fraction) +
                        hi->accel_g * fraction;
    frame.has_imu = true;
    ++matched;
  }
  }
  if (!matched) {
    options.imu_status = "No IMU samples at these image timestamps";
    return 0;
  }
  options.imu_status = "Native orientation; OptiTrack alignment unavailable";
  std::string role_error;
  if (loadSessionProbeRigidBodyName(session, role_error).value_or("") != "2")
    return matched;
  const Quat rb_from_sensor_from_cad = multiply(
      quatFromRpy(options.probe_stl_rpy_probe),
      options.imu_to_cad_valid ? options.imu_cad_from_sensor : Quat{});
  // Explicit offline calibration, never inferred from the first pose. Accept
  // old comparison reports too, without depending on their trajectory.csv.
  for (const std::string &path : {
           session + "/calibration/imu_orientation_alignment.json",
           session + "/imu/common_frame/alignment.json"}) {
    std::ifstream file(path);
    if (!file) continue;
    std::string json((std::istreambuf_iterator<char>(file)), {});
    // Strip whitespace outside strings (the fields used here contain none).
    std::string compact;
    bool quoted = false;
    for (char c : json) {
      if (c == '"') quoted = !quoted;
      if (quoted || !std::isspace(static_cast<unsigned char>(c))) compact += c;
    }
    if (compact.find("\"status\":\"valid\"") == std::string::npos ||
        compact.find("\"common_origin\":\"optitrack_rigid_body_2_origin\"") == std::string::npos)
      continue;
    const std::string key = "\"q_world_magnetic_xyzw\":[";
    const size_t begin = compact.find(key);
    if (begin == std::string::npos) continue;
    const size_t end = compact.find(']', begin + key.size());
    if (end == std::string::npos) continue;
    const auto values = splitCsvLine(compact.substr(begin + key.size(), end-begin-key.size()));
    if (values.size() != 4) continue;
    const float missing = std::numeric_limits<float>::quiet_NaN();
    Quat q{toFloat(values[0], missing), toFloat(values[1], missing),
           toFloat(values[2], missing), toFloat(values[3], missing)};
    const float norm2 = q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w;
    if (!std::isfinite(norm2) || norm2 < 1e-12f) continue;
    options.imu_world_from_magnetic = multiply(
        quatFromRpy(options.mocap_world_upright_rpy), normalize(q));
    const std::string rb_key = "\"q_rb2_imu_xyzw\":[";
    const size_t rb_begin = compact.find(rb_key);
    if (rb_begin != std::string::npos) {
      const size_t rb_end = compact.find(']', rb_begin + rb_key.size());
      if (rb_end != std::string::npos) {
        const auto rb_values = splitCsvLine(compact.substr(
            rb_begin + rb_key.size(), rb_end-rb_begin-rb_key.size()));
        if (rb_values.size() == 4) {
          Quat rb_q{toFloat(rb_values[0], missing),
                    toFloat(rb_values[1], missing),
                    toFloat(rb_values[2], missing),
                    toFloat(rb_values[3], missing)};
          const float rb_norm2 = rb_q.x*rb_q.x + rb_q.y*rb_q.y +
                                 rb_q.z*rb_q.z + rb_q.w*rb_q.w;
          if (std::isfinite(rb_norm2) && rb_norm2 > 1e-12f)
            options.imu_rb_from_sensor = normalize(rb_q);
        }
      }
    } else {
      options.imu_rb_from_sensor = quatFromRpy(options.probe_stl_rpy_probe);
    }
    // The mechanical IMU->CAD calibration is authoritative.  An orientation
    // alignment report supplies the magnetic-world alignment, not a competing
    // sensor mounting transform.
    if (options.imu_to_cad_valid)
      options.imu_rb_from_sensor = rb_from_sensor_from_cad;
    options.imu_world_alignment_valid = true;
    options.imu_status =
        "IMU orientation aligned; dead reckoning starts at RB2 origin";
    break;
  }
  // IMU->CAD and CAD->RB2 fix the mechanical rotation.  Estimate only the
  // remaining constant magnetic-world->OptiTrack-world rotation, averaging
  // all already-associated frame poses instead of anchoring it to one frame.
  if (!options.imu_world_alignment_valid && options.imu_to_cad_valid) {
    options.imu_rb_from_sensor = rb_from_sensor_from_cad;
    Quat reference{};
    Vec3 vector_sum{};
    float scalar_sum = 0.0f;
    size_t alignment_count = 0;
    for (const Frame &frame : frames) {
      if (!frame.has_imu || !frame.probe_world.valid) continue;
      Quat candidate = multiply(
          multiply(frame.probe_world.q, options.imu_rb_from_sensor),
          inverse(frame.imu_native_q));
      if (alignment_count == 0) reference = candidate;
      const float dot = candidate.x * reference.x +
                        candidate.y * reference.y +
                        candidate.z * reference.z +
                        candidate.w * reference.w;
      if (dot < 0.0f) {
        candidate = {-candidate.x, -candidate.y, -candidate.z, -candidate.w};
      }
      vector_sum = vector_sum + Vec3{candidate.x, candidate.y, candidate.z};
      scalar_sum += candidate.w;
      ++alignment_count;
    }
    if (alignment_count > 0) {
      options.imu_world_from_magnetic = normalize(
          {vector_sum.x, vector_sum.y, vector_sum.z, scalar_sum});
      options.imu_world_alignment_valid = true;
      options.imu_status =
          "IMU->CAD->RB2 aligned; dead reckoning starts at RB2 origin";
    }
  }
  // Anchor position once at the first associated RB2 pose.  From that sample
  // onward, propagate only with gravity-compensated IMU acceleration: mocap
  // positions do not correct or reset the trajectory, so drift remains visible.
  if (options.imu_world_alignment_valid) {
    constexpr float gravity_mps2 = 9.80665f;
    Vec3 gravity_sum{};
    size_t gravity_count = 0;
    for (const Frame &frame : frames) {
      if (!frame.has_imu || gravity_count >= 50) continue;
      const Quat world_from_sensor = multiply(
          options.imu_world_from_magnetic, frame.imu_native_q);
      gravity_sum = gravity_sum +
          rotate(world_from_sensor, frame.imu_accel_g * gravity_mps2);
      ++gravity_count;
    }
    if (gravity_count == 0 || length(gravity_sum) <= 1e-6f)
      return matched;
    const Vec3 gravity_world = normalize(gravity_sum) * gravity_mps2;
    Vec3 position{};
    Vec3 velocity{};
    Vec3 previous_acceleration{};
    int64_t previous_t = 0;
    bool initialized = false;
    for (Frame &frame : frames) {
      if (!frame.has_imu) continue;
      const Quat world_from_sensor = multiply(
          options.imu_world_from_magnetic, frame.imu_native_q);
      const Vec3 acceleration =
          rotate(world_from_sensor, frame.imu_accel_g * gravity_mps2) -
          gravity_world;
      if (!initialized) {
        if (!frame.probe_world.valid) continue;
        position = frame.probe_world.p;
        velocity = {};
        initialized = true;
      } else {
        const float dt = static_cast<float>((frame.has_association_time ? frame.timestamp_ns : frame.clarius_timestamp_ns) -
                                            previous_t) * 1e-9f;
        if (dt <= 0.0f) continue;
        const Vec3 average_acceleration =
            (previous_acceleration + acceleration) * 0.5f;
        position = position + velocity * dt +
                   average_acceleration * (0.5f * dt * dt);
        velocity = velocity + average_acceleration * dt;
      }
      frame.imu_position_world = position;
      frame.has_imu_position = true;
      previous_acceleration = acceleration;
      previous_t = frame.has_association_time ? frame.timestamp_ns : frame.clarius_timestamp_ns;
    }
  }
  std::cout << "IMU: " << matched << " image frames; " << options.imu_status << '\n';
  return matched;
}

struct ForcePlaybackOverride {
  std::filesystem::path session;
  std::filesystem::path directory;
  std::string label;
};
ForcePlaybackOverride force_playback_override;

void configureForcePlaybackOverride(const std::string &root,
                                    const std::string &session) {
  force_playback_override = {};
  const auto config = std::filesystem::path(root)/"config/force_playback_overrides.yaml";
  if (session.empty() || !std::filesystem::exists(config)) return;
  const auto source = std::filesystem::weakly_canonical(session);
  const auto entries = YAML::LoadFile(config.string())["sessions"];
  if (!entries) return;
  for (const auto &entry : entries) {
    if (std::filesystem::weakly_canonical(entry["source_session"].as<std::string>()) != source)
      continue;
    auto directory = std::filesystem::path(entry["force_directory"].as<std::string>());
    if (directory.is_relative()) directory = config.parent_path()/directory;
    directory = std::filesystem::weakly_canonical(directory);
    const auto metadata_path = std::filesystem::exists(directory/"force_reprocessing.json")
        ? directory/"force_reprocessing.json" : directory/"minus_z_reprocessing.json";
    const auto metadata = YAML::LoadFile(metadata_path.string());
    if (std::filesystem::weakly_canonical(metadata["source_session"].as<std::string>()) != source)
      throw std::runtime_error("Force playback override belongs to another session");
    for (const char *file : {"wrench.csv", "force_by_frame.csv"})
      if (!std::filesystem::is_regular_file(directory/file))
        throw std::runtime_error("Missing force playback override: " + (directory/file).string());
    force_playback_override = {source, directory, entry["label"].as<std::string>()};
    std::cout << "Force playback: " << force_playback_override.label
              << " (" << directory << ")\n";
    return;
  }
}

std::string forcePlaybackPath(const std::string &session, const char *file) {
  if (!force_playback_override.directory.empty() &&
      std::filesystem::weakly_canonical(session) == force_playback_override.session)
    return (force_playback_override.directory/file).string();
  return (std::filesystem::path(session)/"force_sensor"/file).string();
}

bool loadBotaForceAtCameraTimes(const std::string &session,
                                std::map<int,Frame> &frames,
                                size_t &loaded_samples,std::string &error) {
  loaded_samples=0;
  const auto path=forcePlaybackPath(session,"wrench.csv");
  std::ifstream input(path); std::string line;
  if (!std::getline(input,line)) { error="Could not read "+path; return false; }
  const auto header=headerMap(splitCsvLine(line));
  std::map<int64_t,Frame> samples;
  while (std::getline(input,line)) {
    const auto row=splitCsvLine(line);
    const int64_t stamp=toInt64(getField(row,header,"msg_stamp_sec"))*1000000000LL+
                        toInt64(getField(row,header,"msg_stamp_nanosec"));
    if (stamp<=0) continue;
    const auto number=[&](const std::string &name) {
      return toFloat(getField(row,header,name),std::numeric_limits<float>::quiet_NaN());
    };
    const auto vector=[&](const std::string &prefix) {
      return Vec3{number(prefix+"x_n"),number(prefix+"y_n"),number(prefix+"z_n")};
    };
    const auto finite=[](const Vec3 &v) { return std::isfinite(v.x)&&std::isfinite(v.y)&&std::isfinite(v.z); };
    Frame value;
    value.bota_force_sensor_n=vector("force_");
    value.has_bota_force=finite(value.bota_force_sensor_n);
    value.bota_contact_force_sensor_n=vector("contact_force_");
    value.bota_contact_force_probe_n=vector("probe_contact_force_");
    value.bota_normal_force_n=number("probe_normal_force_signed_n");
    value.bota_tangential_force_n=number("probe_tangential_force_n");
    value.has_bota_contact=getField(row,header,"gravity_compensation_valid")=="1" &&
        finite(value.bota_contact_force_sensor_n) && finite(value.bota_contact_force_probe_n) &&
        std::isfinite(value.bota_normal_force_n) && std::isfinite(value.bota_tangential_force_n);
    samples[stamp]=value;
  }
  for (auto &[id,frame]:frames) {
    auto best=samples.end(), upper=samples.lower_bound(frame.timestamp_ns);
    if (upper!=samples.end()) best=upper;
    if (upper!=samples.begin()) {
      auto lower=std::prev(upper);
      if (best==samples.end() || frame.timestamp_ns-lower->first <= best->first-frame.timestamp_ns) best=lower;
    }
    if (best==samples.end() || std::llabs(best->first-frame.timestamp_ns)>50000000LL) continue;
    const auto &value=best->second;
    frame.has_bota_force=value.has_bota_force;
    frame.has_bota_contact=value.has_bota_contact;
    frame.bota_force_sensor_n=value.bota_force_sensor_n;
    frame.bota_contact_force_sensor_n=value.bota_contact_force_sensor_n;
    frame.bota_contact_force_probe_n=value.bota_contact_force_probe_n;
    frame.bota_normal_force_n=value.bota_normal_force_n;
    frame.bota_tangential_force_n=value.bota_tangential_force_n;
    frame.bota_sample_count=value.has_bota_force ? 1 : 0;
    loaded_samples+=frame.bota_sample_count;
  }
  return true;
}

bool loadBotaForceByFrame(const std::string &session,
                          std::map<int, Frame> &frames,
                          size_t &loaded_samples,
                          std::string &error) {
  if (sessionWithoutClarius(session))
    return loadBotaForceAtCameraTimes(session,frames,loaded_samples,error);
  const std::string path = forcePlaybackPath(session, "force_by_frame.csv");
  std::ifstream in(path);
  if (!in) {
    error = "Could not open " + path;
    return false;
  }
  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty BOTA force_by_frame.csv";
    return false;
  }
  const auto header = headerMap(splitCsvLine(line));
  loaded_samples = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto row = splitCsvLine(line);
    const int index = toInt(getField(row, header, "frame_index"), -1);
    auto frame_it = frames.find(index);
    if (frame_it == frames.end()) continue;
    const int count = toInt(
        getField(row, header, "sample_count"),
        0);
    if (count <= 0) continue;
    Frame &frame = frame_it->second;
    frame.has_bota_force = true;
    frame.bota_sample_count = count;
    frame.bota_force_sensor_n = {
        toFloat(getField(row, header, "force_x_mean_n"),
                std::numeric_limits<float>::quiet_NaN()),
        toFloat(getField(row, header, "force_y_mean_n"),
                std::numeric_limits<float>::quiet_NaN()),
        toFloat(getField(row, header, "force_z_mean_n"),
                std::numeric_limits<float>::quiet_NaN())};
    frame.has_bota_force = std::isfinite(frame.bota_force_sensor_n.x) &&
        std::isfinite(frame.bota_force_sensor_n.y) &&
        std::isfinite(frame.bota_force_sensor_n.z);
    frame.bota_contact_force_sensor_n = {
        toFloat(getField(row, header, "contact_force_x_mean_n"), std::numeric_limits<float>::quiet_NaN()),
        toFloat(getField(row, header, "contact_force_y_mean_n"), std::numeric_limits<float>::quiet_NaN()),
        toFloat(getField(row, header, "contact_force_z_mean_n"), std::numeric_limits<float>::quiet_NaN())};
    frame.bota_contact_force_probe_n = {
        toFloat(getField(row, header, "probe_contact_force_x_mean_n")),
        toFloat(getField(row, header, "probe_contact_force_y_mean_n")),
        toFloat(getField(row, header, "probe_contact_force_z_mean_n"))};
    frame.bota_normal_force_n =
        toFloat(getField(row, header, "probe_normal_force_signed_mean_n"));
    frame.bota_tangential_force_n =
        toFloat(getField(row, header, "probe_tangential_force_mean_n"));
    frame.has_bota_contact =
        toInt(getField(row, header, "contact_sample_count"), 0) > 0;
    for (const char *column : {"contact_force_x_mean_n", "contact_force_y_mean_n", "contact_force_z_mean_n",
                              "probe_contact_force_x_mean_n",
                              "probe_contact_force_y_mean_n",
                              "probe_contact_force_z_mean_n",
                              "probe_normal_force_signed_mean_n",
                              "probe_tangential_force_mean_n"}) {
      const float value = toFloat(getField(row, header, column),
                                  std::numeric_limits<float>::quiet_NaN());
      frame.has_bota_contact = frame.has_bota_contact && std::isfinite(value);
    }
    loaded_samples += static_cast<size_t>(count);
  }
  return true;
}

// Plot saved per-frame averages without recalibration or filtering.
void drawRecordedForceGraph(const std::vector<Frame> &frames, int current) {
  if (frames.empty() || !std::any_of(frames.begin(), frames.end(),
          [](const Frame &f) { return f.has_bota_force || f.has_bota_contact; })) return;
  if (!ImGui::CollapsingHeader("Recorded force (N)",
                               ImGuiTreeNodeFlags_DefaultOpen)) return;
  static bool compensated = true;
  ImGui::Checkbox("Gravity-compensated force", &compensated);
  if (compensated && !force_playback_override.label.empty())
    ImGui::TextWrapped("%s", force_playback_override.label.c_str());
  const auto valid = [&](const Frame &f) {
    return compensated ? f.has_bota_contact : f.has_bota_force;
  };
  const ImU32 colors[] = {IM_COL32(80, 200, 255, 255),
                         IM_COL32(255, 170, 70, 255),
                         IM_COL32(130, 230, 130, 255)};
  ImGui::TextUnformatted("Sensor axes: Fx (blue) | Fy (orange) | Fz (green)");
  ImGui::TextUnformatted("Frame: ft_sensor0_wrench");
  if (compensated && force_playback_override.label.empty())
    ImGui::TextWrapped("Saved acquisition compensation (session payload and tare)");
  const auto values = [&](const Frame &f) {
    if (compensated)
      return std::array<float, 3>{f.bota_contact_force_sensor_n.x,
          f.bota_contact_force_sensor_n.y, f.bota_contact_force_sensor_n.z};
    return std::array<float, 3>{f.bota_force_sensor_n.x,
        f.bota_force_sensor_n.y, f.bota_force_sensor_n.z};
  };
  float low = 0.0f, high = 0.0f;
  int64_t first = frames.front().timestamp_ns, last = first;
  for (const auto &f : frames) {
    first = std::min(first, f.timestamp_ns);
    last = std::max(last, f.timestamp_ns);
    if (valid(f)) for (float v : values(f)) {
      low = std::min(low, v); high = std::max(high, v);
    }
  }
  const float pad = std::max(0.1f, (high - low) * 0.08f);
  low -= pad; high += pad;
  const double duration = std::max(1e-9, (last - first) * 1e-9);
  const ImVec2 origin = ImGui::GetCursorScreenPos();
  const ImVec2 size(std::max(100.0f, ImGui::GetContentRegionAvail().x), 145.0f);
  ImGui::InvisibleButton("recorded_force_plot", size);
  auto *draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(origin, {origin.x + size.x, origin.y + size.y},
                      IM_COL32(25, 28, 32, 255));
  const auto point = [&](int64_t stamp, float value) {
    return ImVec2(origin.x + 55.0f + static_cast<float>((stamp - first) * 1e-9 / duration) * (size.x - 65.0f),
                  origin.y + 8.0f + (high - value) / (high - low) * (size.y - 16.0f));
  };
  for (int tick = 0; tick <= 2; ++tick) {
    const float value = low + (high - low) * tick / 2.0f;
    const auto a = point(first, value), b = point(last, value);
    draw->AddLine(a, b, IM_COL32(65, 65, 65, 255));
    char label[32]; std::snprintf(label, sizeof(label), "%.2f", value);
    draw->AddText({origin.x + 2.0f, a.y - 6.0f}, IM_COL32(220, 220, 220, 255), label);
  }
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto &f = frames[i];
    if (!valid(f)) continue;
    const auto v = values(f);
    for (size_t axis = 0; axis < v.size(); ++axis) {
      const auto p = point(f.timestamp_ns, v[axis]);
      if (i > 0 && valid(frames[i - 1]) &&
          frames[i - 1].timestamp_ns < f.timestamp_ns) {
        draw->AddLine(point(frames[i - 1].timestamp_ns,
                            values(frames[i - 1])[axis]), p, colors[axis], 1.5f);
      } else draw->AddCircleFilled(p, 2.0f, colors[axis]);
    }
  }
  const auto &f = frames[static_cast<size_t>(current)];
  const float x = point(f.timestamp_ns, 0.0f).x;
  draw->AddLine({x, origin.y}, {x, origin.y + size.y}, IM_COL32(255,255,255,220));
  ImGui::Text("Time: 0 to %.2f s | cursor %.2f s | saved per-frame averages",
              (last - first) * 1e-9, (f.timestamp_ns - first) * 1e-9);
  if (valid(f)) {
    const auto v = values(f);
    ImGui::Text("Fx %.3f N | Fy %.3f N | Fz %.3f N | Magnitude %.3f N",
                v[0], v[1], v[2], compensated ? length(f.bota_contact_force_sensor_n)
                                            : length(f.bota_force_sensor_n));
  } else ImGui::TextUnformatted(compensated
      ? "No valid compensated contact force for this frame"
      : "No valid recorded sensor force for this frame");
}

bool loadBotaSensorOrientation(const std::string &session, Quat &orientation,
                               std::string &error) {
  const std::string path = forcePlaybackPath(session, "wrench.csv");
  std::ifstream in(path);
  if (!in) {
    error = "Could not open " + path;
    return false;
  }
  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty BOTA wrench.csv";
    return false;
  }
  const auto header = headerMap(splitCsvLine(line));
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const auto row = splitCsvLine(line);
    orientation = {
        toFloat(getField(row, header, "probe_sensor_qx")),
        toFloat(getField(row, header, "probe_sensor_qy")),
        toFloat(getField(row, header, "probe_sensor_qz")),
        toFloat(getField(row, header, "probe_sensor_qw"), 1.0f)};
    const float norm = std::sqrt(orientation.x * orientation.x +
                                 orientation.y * orientation.y +
                                 orientation.z * orientation.z +
                                 orientation.w * orientation.w);
    if (norm <= 1e-6f) continue;
    orientation.x /= norm;
    orientation.y /= norm;
    orientation.z /= norm;
    orientation.w /= norm;
    return true;
  }
  error = "No BOTA orientation stored in wrench.csv";
  return false;
}

bool loadMocapByFrame(const std::string &session, std::map<int, Frame> &frames,
                      const Vec3 &tip_in_probe,
                      const Quat &probe_frame_correction,
                      const std::array<int, 3> &tip_axis_remap,
                      const Quat &probe_tip_in_probe_correction,
                      const Quat &probe_tip_frame_world_correction,
                      std::string &error) {
  const std::string path = session + "/mocap/rigid_bodies_by_frame.csv";
  std::ifstream in(path);
  if (!in) {
    error = "Could not open " + path;
    return false;
  }

  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty mocap CSV";
    return false;
  }
  const auto header = headerMap(splitCsvLine(line));
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    const int frame_index = toInt(getField(row, header, "frame_index"));
    const std::string role = getField(row, header, "role");
    const bool valid = toInt(getField(row, header, "pose_valid")) != 0;
    if (!valid || frames.find(frame_index) == frames.end()) {
      continue;
    }

    Pose pose;
    pose.valid = true;
    pose.p = {toFloat(getField(row, header, "x")),
              toFloat(getField(row, header, "y")),
              toFloat(getField(row, header, "z"))};
    pose.q = {toFloat(getField(row, header, "qx")),
              toFloat(getField(row, header, "qy")),
              toFloat(getField(row, header, "qz")),
              toFloat(getField(row, header, "qw"), 1.0f)};

    if (role == "probe") {
      frames[frame_index].probe_world = pose;
      frames[frame_index].probe_rigid_body_world = pose;
    } else if (role == "probe_tip") {
      frames[frame_index].probe_tip_world_csv = pose;
      frames[frame_index].probe_tip_world = pose;
    } else if (role == "phantom") {
      frames[frame_index].phantom_world_csv = pose;
      frames[frame_index].phantom_world = pose;
    }
  }

  for (auto &kv : frames) {
    Frame &f = kv.second;
    if (f.probe_world.valid) {
      const Pose raw_probe = f.probe_world;
      const Pose corrected_probe =
          applyWorldRotationCorrection(raw_probe, probe_frame_correction);
      f.probe_world = corrected_probe;
      if (f.probe_tip_world.valid) {
        const Vec3 raw_tip_in_probe =
            inverseTransformPoint(raw_probe, f.probe_tip_world.p);
        const Vec3 remapped_tip_in_probe =
            remapAxes(raw_tip_in_probe, tip_axis_remap);
        const Vec3 corrected_tip_in_probe =
            rotate(probe_tip_in_probe_correction, remapped_tip_in_probe);
        const Vec3 corrected_tip_local =
            rotate(probe_tip_frame_world_correction, corrected_tip_in_probe);
        f.probe_tip_world.p = transformPoint(corrected_probe,
                                             corrected_tip_local);
        f.probe_tip_world.q =
            multiply(corrected_probe.q, probe_tip_frame_world_correction);
      } else {
        f.probe_tip_world =
            makeProbeTipPose(corrected_probe, tip_in_probe, tip_axis_remap,
                             probe_tip_in_probe_correction,
                             probe_tip_frame_world_correction);
      }
    }
    if (f.probe_tip_world.valid && f.phantom_world.valid) {
      f.tip_in_phantom =
          inverseTransformPoint(f.phantom_world, f.probe_tip_world.p);
      f.probe_pose_in_phantom =
          inverseTransformPose(f.phantom_world, f.probe_tip_world);
      f.has_tip_in_phantom = true;
    }
    if (f.probe_tip_world_csv.valid && f.phantom_world.valid) {
      f.csv_tip_in_phantom =
          inverseTransformPoint(f.phantom_world, f.probe_tip_world_csv.p);
      f.has_csv_tip_in_phantom = true;
    }
    if (f.probe_world.valid && f.phantom_world.valid) {
      f.probe_marker_pose_in_phantom =
          inverseTransformPose(f.phantom_world, f.probe_world);
    }
  }
  return true;
}

std::vector<DigitalMarker> loadDigitalMarkers(const std::string &path,
                                              std::string &error) {
  std::ifstream in(path);
  if (!in) {
    error = "Could not open digital marker CSV: " + path;
    return {};
  }

  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty digital marker CSV: " + path;
    return {};
  }
  const auto header = headerMap(splitCsvLine(line));
  std::vector<DigitalMarker> markers;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    DigitalMarker marker;
    marker.index = toInt(getField(row, header, "index"));
    marker.stl_m = {toFloat(getField(row, header, "x_phantom_meters")),
                    toFloat(getField(row, header, "y_phantom_meters")),
                    toFloat(getField(row, header, "z_phantom_meters"))};
    markers.push_back(marker);
  }
  std::sort(markers.begin(), markers.end(),
            [](const DigitalMarker &a, const DigitalMarker &b) {
              return a.index < b.index;
            });
  return markers;
}

std::vector<Vec3> loadProbeMarkerFrames(const std::string &path,
                                        size_t expected_marker_count, const std::string &model,
                                        std::string &error) {
  std::ifstream in(path);
  if (!in) {
    error = "Could not open probe marker-frame CSV: " + path;
    return {};
  }
  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty probe marker-frame CSV: " + path;
    return {};
  }
  const auto header = headerMap(splitCsvLine(line));
  std::vector<Vec3> markers;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    Vec3 marker;
    if (header.count("coordinate_frame")) {
      if (getField(row, header, "category") != "marker" ||
          getField(row, header, "coordinate_frame") != "local") continue;
      if (getField(row, header, "parent_frame") != model + "_local") {
        error = "Expected " + model + "_local marker coordinates: " + path;
        return {};
      }
      marker = {toFloat(getField(row, header, "x_mm")) * .001f,
                toFloat(getField(row, header, "y_mm")) * .001f,
                toFloat(getField(row, header, "z_mm")) * .001f};
    } else {
      marker = {toFloat(getField(row, header, "x_meters")),
                toFloat(getField(row, header, "y_meters")),
                toFloat(getField(row, header, "z_meters"))};
    }
    markers.push_back(marker);
  }
  if (expected_marker_count > 0 && markers.size() != expected_marker_count) {
    error = "Probe marker-frame CSV contains " +
            std::to_string(markers.size()) + " markers, expected " +
            std::to_string(expected_marker_count) + ": " + path;
    return {};
  }
  for (const Vec3 &marker : markers) {
    if (length(marker) <= 1e-9f) {
      error = "Probe marker-frame CSV contains a zero marker origin: " + path;
      return {};
    }
  }
  return markers;
}

RawMocapSeries loadRawMocapSeries(const std::string &session,
                                  const std::string &probe_rigid_body_name,
                                  const std::string &phantom_rigid_body_name,
                                  std::string &error) {
  const std::string path = session + "/mocap/rigid_bodies_raw.csv";
  std::ifstream in(path);
  if (!in) {
    error = "Could not open " + path;
    return {};
  }

  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty raw mocap CSV";
    return {};
  }
  const auto header = headerMap(splitCsvLine(line));
  RawMocapSeries series;
  std::map<std::string, std::pair<size_t, size_t>> marker_availability;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    const std::string rigid_body_name = getField(row, header, "rigid_body_name");
    if (rigid_body_name != probe_rigid_body_name &&
        rigid_body_name != phantom_rigid_body_name) {
      continue;
    }
    RawPoseSample sample;
    const int64_t sec = toInt64(getField(row, header, "msg_stamp_sec"));
    const int64_t nsec = toInt64(getField(row, header, "msg_stamp_nanosec"));
    sample.timestamp_ns = sec * 1000000000LL + nsec;
    sample.pose.valid = true;
    sample.pose.p = {toFloat(getField(row, header, "x")),
                     toFloat(getField(row, header, "y")),
                     toFloat(getField(row, header, "z"))};
    sample.pose.q = {toFloat(getField(row, header, "qx")),
                     toFloat(getField(row, header, "qy")),
                     toFloat(getField(row, header, "qz")),
                     toFloat(getField(row, header, "qw"), 1.0f)};
    const int marker_count = toInt(getField(row, header, "marker_count"));
    auto &availability = marker_availability[rigid_body_name];
    ++availability.first;
    if (marker_count <= 0) ++availability.second;
    if (marker_count > 0) {
      sample.marker_centroid = {
          toFloat(getField(row, header, "marker_centroid_x")),
          toFloat(getField(row, header, "marker_centroid_y")),
          toFloat(getField(row, header, "marker_centroid_z"))};
      sample.has_marker_centroid = true;
    }

    if (rigid_body_name == probe_rigid_body_name) {
      series.probe.push_back(sample);
    } else {
      series.phantom.push_back(sample);
    }
  }

  auto sort_and_unique = [](std::vector<RawPoseSample> &samples) {
    std::sort(samples.begin(), samples.end(),
              [](const RawPoseSample &a, const RawPoseSample &b) {
                return a.timestamp_ns < b.timestamp_ns;
              });
    samples.erase(std::unique(samples.begin(), samples.end(),
                              [](const RawPoseSample &a,
                                 const RawPoseSample &b) {
                                return a.timestamp_ns == b.timestamp_ns;
                              }),
                  samples.end());
  };
  sort_and_unique(series.probe);
  sort_and_unique(series.phantom);
  for (const auto &[rigid_body, availability] : marker_availability) {
    if (availability.second == 0) continue;
    std::cerr << "Warning: rigid body " << rigid_body << " has no individual "
              << "marker positions in " << availability.second << "/"
              << availability.first << " samples; its rigid-body pose is kept.\n";
  }
  return series;
}

const RawMarkerSample *nearestMarkerSample(
    const std::vector<RawMarkerSample> &samples, int64_t timestamp_ns,
    int64_t max_span_ns) {
  if (samples.empty() || timestamp_ns <= 0) {
    return nullptr;
  }
  auto upper = std::lower_bound(
      samples.begin(), samples.end(), timestamp_ns,
      [](const RawMarkerSample &sample, int64_t t) {
        return sample.timestamp_ns < t;
      });
  const RawMarkerSample *best = nullptr;
  auto consider = [&](const RawMarkerSample *sample) {
    if (!sample) {
      return;
    }
    const int64_t dt = std::llabs(sample->timestamp_ns - timestamp_ns);
    if (dt > max_span_ns) {
      return;
    }
    if (!best || dt < std::llabs(best->timestamp_ns - timestamp_ns)) {
      best = sample;
    }
  };
  if (upper != samples.end()) {
    consider(&*upper);
  }
  if (upper != samples.begin()) {
    --upper;
    consider(&*upper);
  }
  return best;
}

bool interpolatePoseAt(const std::vector<RawPoseSample> &samples,
                       int64_t timestamp_ns, int64_t max_span_ns, Pose &out);

bool loadRawMarkerSamplesForFrames(
    const std::string &session, std::vector<Frame> &frames,
    const RawMocapSeries &mocap_series,
    const Quat &mocap_world_upright_correction,
    const Quat &probe_frame_correction,
    const Quat &probe_marker_world_correction, int64_t max_span_ns,
    std::string &error) {
  const std::string path = session + "/mocap/rigid_body_markers_raw.csv";
  std::ifstream in(path);
  if (!in) {
    error = "Could not open " + path;
    return false;
  }

  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty raw marker CSV";
    return false;
  }
  const auto header = headerMap(splitCsvLine(line));
  std::map<std::string, std::map<int64_t, RawMarkerSample>> by_body_stamp;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    const std::string rigid_body_name = getField(row, header, "rigid_body_name");
    if (rigid_body_name != "1" && rigid_body_name != "2") {
      continue;
    }
    const int64_t sec = toInt64(getField(row, header, "msg_stamp_sec"));
    const int64_t nsec = toInt64(getField(row, header, "msg_stamp_nanosec"));
    const int64_t stamp = sec * 1000000000LL + nsec;
    RawMarkerSample &sample = by_body_stamp[rigid_body_name][stamp];
    sample.timestamp_ns = stamp;
    TrackedMarker marker;
    marker.index = toInt(getField(row, header, "marker_index"));
    const Vec3 raw_world = {toFloat(getField(row, header, "x")),
                            toFloat(getField(row, header, "y")),
                            toFloat(getField(row, header, "z"))};
    // Session poses have already received the mocap-world upright correction
    // when this CSV is loaded.  Bring late-loaded markers into that same frame
    // exactly once before computing local coordinates or rigid fits.
    marker.world = rotate(mocap_world_upright_correction, raw_world);
    sample.markers.push_back(marker);
  }

  auto flatten = [&](const std::string &body) {
    std::vector<RawMarkerSample> out;
    const auto it = by_body_stamp.find(body);
    if (it == by_body_stamp.end()) {
      return out;
    }
    out.reserve(it->second.size());
    for (auto &[_, sample] : it->second) {
      out.push_back(std::move(sample));
    }
    std::sort(out.begin(), out.end(),
              [](const RawMarkerSample &a, const RawMarkerSample &b) {
                return a.timestamp_ns < b.timestamp_ns;
              });
    return out;
  };

  const std::vector<RawMarkerSample> robot_samples;
  const std::vector<RawMarkerSample> phantom_samples = flatten("1");
  const std::vector<RawMarkerSample> probe_samples = flatten("2");

  auto assign_markers = [](const RawMarkerSample *sample,
                           const Pose &phantom_pose,
                           std::vector<TrackedMarker> &dst) {
    dst.clear();
    if (!sample) {
      return;
    }
    dst = sample->markers;
    for (TrackedMarker &marker : dst) {
      marker.phantom_local =
          phantom_pose.valid ? inverseTransformPoint(phantom_pose, marker.world)
                             : marker.world;
    }
  };

  for (Frame &frame : frames) {
    const RawMarkerSample *probe =
        nearestMarkerSample(probe_samples, frame.timestamp_ns, max_span_ns);
    const RawMarkerSample *robot =
        nearestMarkerSample(robot_samples, frame.timestamp_ns, max_span_ns);
    const RawMarkerSample *phantom =
        nearestMarkerSample(phantom_samples, frame.timestamp_ns, max_span_ns);
    assign_markers(probe, frame.phantom_world, frame.probe_markers);
    assign_markers(robot, frame.phantom_world, frame.robot_base_markers);
    assign_markers(phantom, frame.phantom_world, frame.phantom_markers);
    bool probe_markers_reprojected = false;
    if (probe && frame.probe_world.valid && !frame.probe_markers.empty()) {
      Pose probe_at_marker_time;
      if (interpolatePoseAt(mocap_series.probe, probe->timestamp_ns,
                            max_span_ns, probe_at_marker_time)) {
        probe_at_marker_time = applyWorldRotationCorrection(
            probe_at_marker_time, probe_frame_correction);
        for (TrackedMarker &marker : frame.probe_markers) {
          const Vec3 corrected_marker_world = rotateWorldPointAround(
              marker.world, probe_at_marker_time.p,
              probe_marker_world_correction);
          const Vec3 marker_in_probe = inverseTransformPoint(
              probe_at_marker_time, corrected_marker_world);
          marker.world = transformPoint(frame.probe_world, marker_in_probe);
          marker.phantom_local =
              frame.phantom_world.valid
                  ? inverseTransformPoint(frame.phantom_world, marker.world)
                  : marker.world;
        }
        probe_markers_reprojected = true;
      }
    }
    if (!frame.probe_markers.empty()) {
      Vec3 sum{};
      for (const TrackedMarker &marker : frame.probe_markers) {
        sum = sum + marker.world;
      }
      frame.probe_marker_centroid_world =
          sum / static_cast<float>(frame.probe_markers.size());
      frame.has_probe_marker_centroid = true;
      frame.probe_marker_centroid_in_phantom =
          frame.phantom_world.valid
              ? inverseTransformPoint(frame.phantom_world,
                                      frame.probe_marker_centroid_world)
              : frame.probe_marker_centroid_world;
    }
    if (!probe_markers_reprojected) {
      applyProbeCsvPointWorldCorrection(frame, probe_marker_world_correction);
    }
  }
  return true;
}

std::vector<Frame> initialMarkerFitFrames(const std::vector<Frame> &frames,
                                          int max_frames) {
  // Phantom marker indices can be permuted by Motive between observations.
  // Registration must use one simultaneous complete constellation, never an
  // index-wise average across time. The rigid-body pose itself remains stable.
  for (const Frame &frame : frames) {
    std::set<int> indices;
    for (const TrackedMarker &marker : frame.phantom_markers)
      indices.insert(marker.index);
    if (indices.size() >= 4) return {frame};
  }
  std::vector<Frame> out;
  const int limit = max_frames > 0 ? max_frames : static_cast<int>(frames.size());
  out.reserve(static_cast<size_t>(std::min(limit, static_cast<int>(frames.size()))));
  for (const Frame &frame : frames) {
    if (static_cast<int>(out.size()) >= limit) {
      break;
    }
    if (frame.phantom_markers.empty()) {
      continue;
    }
    out.push_back(frame);
  }
  return out.empty() ? frames : out;
}

std::vector<Frame> loadManualMocapCsv(const std::string &path,
                                      const Vec3 &tip_in_probe,
                                      const Quat &probe_frame_correction,
                                      const Quat &probe_marker_world_correction,
                                      const std::array<int, 3> &tip_axis_remap,
                                      const Quat &probe_tip_in_probe_correction,
                                      const Quat &probe_tip_frame_world_correction,
                                      RawMocapSeries &series,
                                      std::string &error) {
  std::ifstream in(path);
  if (!in) {
    error = "Could not open mocap CSV: " + path;
    return {};
  }

  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty mocap CSV: " + path;
    return {};
  }
  const auto header = headerMap(splitCsvLine(line));
  std::vector<Frame> frames;
  int row_index = 0;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    const int64_t sec = toInt64(getField(row, header, "mocap_stamp_sec"));
    const int64_t nsec = toInt64(getField(row, header, "mocap_stamp_nanosec"));

    Pose probe;
    probe.valid = true;
    probe.p = {toFloat(getField(row, header, "probe_x")),
               toFloat(getField(row, header, "probe_y")),
               toFloat(getField(row, header, "probe_z"))};
    probe.q = {toFloat(getField(row, header, "probe_qx")),
               toFloat(getField(row, header, "probe_qy")),
               toFloat(getField(row, header, "probe_qz")),
               toFloat(getField(row, header, "probe_qw"), 1.0f)};

    Pose phantom;
    phantom.valid = true;
    phantom.p = {toFloat(getField(row, header, "phantom_x")),
                 toFloat(getField(row, header, "phantom_y")),
                 toFloat(getField(row, header, "phantom_z"))};
    phantom.q = {toFloat(getField(row, header, "phantom_qx")),
                 toFloat(getField(row, header, "phantom_qy")),
                 toFloat(getField(row, header, "phantom_qz")),
                 toFloat(getField(row, header, "phantom_qw"), 1.0f)};

    Frame frame;
    frame.frame_index = toInt(getField(row, header, "mocap_frame_number"),
                              row_index);
    frame.timestamp_ns = sec * 1000000000LL + nsec;
    frame.width = 0;
    frame.height = 0;
    frame.pixel_spacing_mm = 0.0f;
    frame.encoding.clear();
    const Pose corrected_probe = applyWorldRotationCorrection(
        probe, probe_frame_correction);
    frame.probe_world = corrected_probe;
    frame.probe_rigid_body_world = probe;
    frame.probe_tip_world =
        makeProbeTipPose(corrected_probe, tip_in_probe, tip_axis_remap,
                         probe_tip_in_probe_correction,
                         probe_tip_frame_world_correction);
    frame.phantom_world = phantom;
    frame.tip_in_phantom =
        inverseTransformPoint(frame.phantom_world, frame.probe_tip_world.p);
    frame.probe_pose_in_phantom =
        inverseTransformPose(frame.phantom_world, frame.probe_tip_world);
    frame.probe_marker_pose_in_phantom =
        inverseTransformPose(frame.phantom_world, frame.probe_world);
    frame.has_tip_in_phantom = true;
    frame.probe_marker_centroid_world = {
        toFloat(getField(row, header, "probe_marker_centroid_x")),
        toFloat(getField(row, header, "probe_marker_centroid_y")),
        toFloat(getField(row, header, "probe_marker_centroid_z"))};
    frame.has_probe_marker_centroid =
        toInt(getField(row, header, "probe_marker_count")) > 0;
    if (frame.has_probe_marker_centroid) {
      frame.probe_marker_centroid_in_phantom =
          inverseTransformPoint(frame.phantom_world,
                                frame.probe_marker_centroid_world);
    }
    frame.probe_markers =
        parseMarkersJson(getField(row, header, "probe_markers_json"),
                         frame.phantom_world);
    applyProbeCsvPointWorldCorrection(frame, probe_marker_world_correction);
    frame.robot_base_markers =
        parseMarkersJson(getField(row, header, "robot_base_markers_json"),
                         frame.phantom_world);
    frame.phantom_markers =
        parseMarkersJson(getField(row, header, "phantom_markers_json"),
                         frame.phantom_world);
    for (size_t camera = 0; camera < frame.cameras.size(); ++camera) {
      const std::string prefix = camera == 0 ? "d415" : "d435";
      auto &obs = frame.cameras[camera];
      obs.rigid_body_name = getField(row, header, prefix + "_rigid_body_name");
      if (obs.rigid_body_name.empty()) continue;
      const float nan = std::numeric_limits<float>::quiet_NaN();
      obs.world.p = {toFloat(getField(row,header,prefix+"_x"),nan),
                     toFloat(getField(row,header,prefix+"_y"),nan),
                     toFloat(getField(row,header,prefix+"_z"),nan)};
      obs.world.q = {toFloat(getField(row,header,prefix+"_qx"),nan),
                     toFloat(getField(row,header,prefix+"_qy"),nan),
                     toFloat(getField(row,header,prefix+"_qz"),nan),
                     toFloat(getField(row,header,prefix+"_qw"),nan)};
      const auto &q = obs.world.q;
      const double norm = q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w;
      obs.world.valid = std::isfinite(obs.world.p.x) && std::isfinite(obs.world.p.y) &&
                        std::isfinite(obs.world.p.z) && std::isfinite(norm) && norm > .25;
      if (obs.world.valid) obs.world.q = normalize(obs.world.q);
      obs.markers = parseMarkersJson(getField(row,header,prefix+"_markers_json"), phantom);
    }
    frames.push_back(frame);

    RawPoseSample probe_sample;
    probe_sample.timestamp_ns = frame.timestamp_ns;
    probe_sample.pose = corrected_probe;
    probe_sample.marker_centroid = {
        toFloat(getField(row, header, "probe_marker_centroid_x")),
        toFloat(getField(row, header, "probe_marker_centroid_y")),
        toFloat(getField(row, header, "probe_marker_centroid_z"))};
    probe_sample.has_marker_centroid =
        toInt(getField(row, header, "probe_marker_count")) > 0;
    series.probe.push_back(probe_sample);

    RawPoseSample phantom_sample;
    phantom_sample.timestamp_ns = frame.timestamp_ns;
    phantom_sample.pose = phantom;
    phantom_sample.marker_centroid = {
        toFloat(getField(row, header, "phantom_marker_centroid_x")),
        toFloat(getField(row, header, "phantom_marker_centroid_y")),
        toFloat(getField(row, header, "phantom_marker_centroid_z"))};
    phantom_sample.has_marker_centroid =
        toInt(getField(row, header, "phantom_marker_count")) > 0;
    series.phantom.push_back(phantom_sample);

    ++row_index;
  }

  return frames;
}

bool interpolatePoseAt(const std::vector<RawPoseSample> &samples,
                       int64_t timestamp_ns, int64_t max_span_ns, Pose &out) {
  if (samples.size() < 2 || timestamp_ns <= 0) {
    return false;
  }
  auto upper = std::lower_bound(
      samples.begin(), samples.end(), timestamp_ns,
      [](const RawPoseSample &sample, int64_t t) {
        return sample.timestamp_ns < t;
      });
  if (upper != samples.end() && upper->timestamp_ns == timestamp_ns) {
    out = upper->pose;
    return out.valid;
  }
  if (upper == samples.begin() || upper == samples.end()) {
    return false;
  }
  const RawPoseSample &b = *upper;
  const RawPoseSample &a = *(upper - 1);
  const int64_t span = b.timestamp_ns - a.timestamp_ns;
  if (span <= 0 || span > max_span_ns) {
    return false;
  }
  const float t =
      static_cast<float>(timestamp_ns - a.timestamp_ns) / static_cast<float>(span);
  out.valid = a.pose.valid && b.pose.valid;
  out.p = a.pose.p + (b.pose.p - a.pose.p) * t;
  out.q = slerp(a.pose.q, b.pose.q, t);
  return out.valid;
}

size_t interpolateMissingFrameMocap(std::vector<Frame> &frames,
                                    const RawMocapSeries &series,
                                    const Vec3 &tip_in_probe,
                                    const Quat &probe_frame_correction,
                                    const std::array<int, 3> &tip_axis_remap,
                                    const Quat &probe_tip_in_probe_correction,
                                    const Quat &probe_tip_frame_world_correction,
                                    int64_t max_span_ns) {
  Vec3 measured_tip_in_corrected_probe{};
  size_t measured_tip_count = 0;
  for (const Frame &frame : frames) {
    if (!frame.probe_world.valid || !frame.probe_tip_world.valid) continue;
    measured_tip_in_corrected_probe =
        measured_tip_in_corrected_probe +
        inverseTransformPoint(frame.probe_world, frame.probe_tip_world.p);
    ++measured_tip_count;
  }
  if (measured_tip_count > 0) {
    measured_tip_in_corrected_probe =
        measured_tip_in_corrected_probe /
        static_cast<float>(measured_tip_count);
  }

  size_t filled = 0;
  for (Frame &frame : frames) {
    if (frame.has_tip_in_phantom) {
      continue;
    }
    Pose probe;
    Pose phantom;
    if (!interpolatePoseAt(series.probe, frame.timestamp_ns, max_span_ns,
                           probe) ||
        !interpolatePoseAt(series.phantom, frame.timestamp_ns, max_span_ns,
                           phantom)) {
      continue;
    }

    frame.probe_rigid_body_world = probe;
    probe = applyWorldRotationCorrection(probe, probe_frame_correction);
    frame.probe_world = probe;
    if (measured_tip_count > 0) {
      frame.probe_tip_world.valid = true;
      frame.probe_tip_world.p =
          transformPoint(probe, measured_tip_in_corrected_probe);
      frame.probe_tip_world.q =
          multiply(probe.q, probe_tip_frame_world_correction);
    } else {
      frame.probe_tip_world =
          makeProbeTipPose(probe, tip_in_probe, tip_axis_remap,
                           probe_tip_in_probe_correction,
                           probe_tip_frame_world_correction);
    }
    frame.phantom_world = phantom;
    frame.tip_in_phantom =
        inverseTransformPoint(frame.phantom_world, frame.probe_tip_world.p);
    frame.probe_pose_in_phantom =
        inverseTransformPose(frame.phantom_world, frame.probe_tip_world);
    frame.probe_marker_pose_in_phantom =
        inverseTransformPose(frame.phantom_world, frame.probe_world);
    frame.has_tip_in_phantom = true;
    ++filled;
  }
  return filled;
}

Pose chooseStaticPhantomReference(const RawMocapSeries &series,
                                  int max_reference_samples,
                                  float orientation_dot_min,
                                  int *used_sample_count = nullptr) {
  Pose reference;
  if (used_sample_count) {
    *used_sample_count = 0;
  }
  if (series.phantom.empty()) {
    return reference;
  }

  const Quat seed = normalize(series.phantom.front().pose.q);
  Vec3 position_sum{};
  Quat quat_sum{};
  int count = 0;
  int seen = 0;
  for (const auto &sample : series.phantom) {
    if (max_reference_samples > 0 && seen >= max_reference_samples) {
      break;
    }
    ++seen;
    if (!sample.pose.valid) {
      continue;
    }
    Quat q = normalize(sample.pose.q);
    float d = q.x * seed.x + q.y * seed.y + q.z * seed.z + q.w * seed.w;
    if (std::abs(d) < orientation_dot_min) {
      continue;
    }
    if (d < 0.0f) {
      q = {-q.x, -q.y, -q.z, -q.w};
    }
    position_sum = position_sum + sample.pose.p;
    quat_sum = {quat_sum.x + q.x, quat_sum.y + q.y, quat_sum.z + q.z,
                quat_sum.w + q.w};
    ++count;
  }

  if (count == 0) {
    reference = series.phantom.front().pose;
    if (used_sample_count) {
      *used_sample_count = 1;
    }
    return reference;
  }
  reference.valid = true;
  reference.p = position_sum / static_cast<float>(count);
  reference.q = normalize(quat_sum);
  if (used_sample_count) {
    *used_sample_count = count;
  }
  return reference;
}

void applyStaticPhantomReference(std::vector<Frame> &frames,
                                 const Pose &phantom_reference) {
  if (!phantom_reference.valid) {
    return;
  }
  for (Frame &frame : frames) {
    if (!frame.probe_tip_world.valid) {
      continue;
    }
    frame.phantom_world = phantom_reference;
    frame.tip_in_phantom =
        inverseTransformPoint(frame.phantom_world, frame.probe_tip_world.p);
    frame.probe_pose_in_phantom =
        inverseTransformPose(frame.phantom_world, frame.probe_tip_world);
    if (frame.probe_world.valid) {
      frame.probe_marker_pose_in_phantom =
          inverseTransformPose(frame.phantom_world, frame.probe_world);
    }
    if (frame.has_probe_marker_centroid) {
      frame.probe_marker_centroid_in_phantom =
          inverseTransformPoint(frame.phantom_world,
                                frame.probe_marker_centroid_world);
    }
    for (TrackedMarker &marker : frame.probe_markers) {
      marker.phantom_local =
          inverseTransformPoint(frame.phantom_world, marker.world);
    }
    // The static reference replaces the per-frame phantom pose. Phantom
    // markers must be expressed in that same reference as well; otherwise
    // mapping/fitting uses their old rigid-body-local coordinates while the
    // final report and rendering use the calibrated static pose.
    for (TrackedMarker &marker : frame.phantom_markers) {
      marker.phantom_local =
          inverseTransformPoint(frame.phantom_world, marker.world);
    }
    frame.has_tip_in_phantom = true;
    if (frame.probe_tip_world_csv.valid) {
      frame.csv_tip_in_phantom =
          inverseTransformPoint(frame.phantom_world,
                                frame.probe_tip_world_csv.p);
      frame.has_csv_tip_in_phantom = true;
    }
  }
}

RegistrationDebugMarkers buildRegistrationDebugMarkers(
    const std::vector<DigitalMarker> &digital_markers,
    const RawMocapSeries &series, const Pose &phantom_reference,
    const SceneOptions &options, int max_reference_samples,
    float orientation_dot_min) {
  RegistrationDebugMarkers debug;
  debug.digital_markers = digital_markers;
  if (!debug.digital_markers.empty()) {
    Vec3 sum{};
    std::map<int, Vec3> transformed_markers;
    for (const auto &marker : debug.digital_markers) {
      const Vec3 transformed = transformStlMetersPoint(marker.stl_m, options);
      transformed_markers[marker.index] = transformed;
      sum = sum + transformed;
    }
    debug.digital_centroid =
        sum / static_cast<float>(debug.digital_markers.size());
    debug.has_digital_centroid = true;
    if (transformed_markers.count(1) && transformed_markers.count(2) &&
        transformed_markers.count(3) && transformed_markers.count(4)) {
      const Vec3 right_mid =
          (transformed_markers[1] + transformed_markers[2]) / 2.0f;
      const Vec3 left_mid =
          (transformed_markers[3] + transformed_markers[4]) / 2.0f;
      const Vec3 top_mid =
          (transformed_markers[1] + transformed_markers[4]) / 2.0f;
      const Vec3 bottom_mid =
          (transformed_markers[2] + transformed_markers[3]) / 2.0f;
      debug.digital_axis_x = normalize(right_mid - left_mid);
      debug.digital_axis_y = normalize(top_mid - bottom_mid);
      debug.digital_axis_z =
          normalize(cross(debug.digital_axis_x, debug.digital_axis_y));
      debug.digital_axis_y =
          normalize(cross(debug.digital_axis_z, debug.digital_axis_x));
      debug.has_digital_plane = length(debug.digital_axis_z) > 1e-6f;
    }
  }

  if (series.phantom.empty() || !phantom_reference.valid) {
    return debug;
  }
  debug.mocap_reference_world = phantom_reference;
  const Quat seed = normalize(series.phantom.front().pose.q);
  Vec3 centroid_sum{};
  int count = 0;
  int seen = 0;
  for (const auto &sample : series.phantom) {
    if (max_reference_samples > 0 && seen >= max_reference_samples) {
      break;
    }
    ++seen;
    if (!sample.pose.valid) {
      continue;
    }
    if (!sample.has_marker_centroid) {
      continue;
    }
    const Quat q = normalize(sample.pose.q);
    const float d = q.x * seed.x + q.y * seed.y + q.z * seed.z + q.w * seed.w;
    if (std::abs(d) < orientation_dot_min) {
      continue;
    }
    // In old sessions this is the only marker information saved by mocap:
    // the centroid of the visible phantom rigid-body markers.
    centroid_sum = centroid_sum + sample.marker_centroid;
    ++count;
  }
  if (count > 0) {
    debug.mocap_centroid_world = centroid_sum / static_cast<float>(count);
    debug.mocap_centroid_phantom =
        inverseTransformPoint(phantom_reference, debug.mocap_centroid_world);
    debug.has_mocap_centroid = true;
  }
  return debug;
}

bool alignMarkerCentroidsToMocap(SceneOptions &options,
                                 const RegistrationDebugMarkers &debug,
                                 Vec3 &correction) {
  correction = {};
  if (!debug.has_digital_centroid || !debug.has_mocap_centroid) {
    return false;
  }
  correction = debug.mocap_centroid_phantom - debug.digital_centroid;
  options.stl_offset = options.stl_offset + correction;
  return true;
}

std::vector<RawMocapPoint> loadRawMocapTipTrail(const std::string &session,
                                                const Vec3 &tip_in_probe,
                                                const Quat &probe_frame_correction,
                                                const std::array<int, 3> &tip_axis_remap,
                                                const Quat &probe_tip_in_probe_correction,
                                                const Quat &probe_tip_frame_world_correction,
                                                const Pose *phantom_reference,
                                                std::string &error) {
  const std::string path = session + "/mocap/rigid_bodies_raw.csv";
  std::ifstream in(path);
  if (!in) {
    error = "Could not open " + path;
    return {};
  }

  std::string line;
  if (!std::getline(in, line)) {
    error = "Empty raw mocap CSV";
    return {};
  }
  const auto header = headerMap(splitCsvLine(line));
  struct TimestampedPose {
    int64_t timestamp_ns = 0;
    Pose pose;
  };
  std::map<uint64_t, TimestampedPose> probe_by_sample;
  std::map<uint64_t, TimestampedPose> phantom_by_sample;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    const std::string rigid_body_name = getField(row, header, "rigid_body_name");
    if (rigid_body_name != "2" && rigid_body_name != "1") {
      continue;
    }
    Pose pose;
    pose.valid = true;
    pose.p = {toFloat(getField(row, header, "x")),
              toFloat(getField(row, header, "y")),
              toFloat(getField(row, header, "z"))};
    pose.q = {toFloat(getField(row, header, "qx")),
              toFloat(getField(row, header, "qy")),
              toFloat(getField(row, header, "qz")),
              toFloat(getField(row, header, "qw"), 1.0f)};
    const uint64_t sample_index =
        static_cast<uint64_t>(std::stoull(getField(row, header, "sample_index")));
    const int64_t sec = toInt64(getField(row, header, "msg_stamp_sec"));
    const int64_t nsec = toInt64(getField(row, header, "msg_stamp_nanosec"));
    TimestampedPose timestamped;
    timestamped.timestamp_ns = sec * 1000000000LL + nsec;
    timestamped.pose = pose;
    if (rigid_body_name == "2") {
      probe_by_sample[sample_index] = timestamped;
    } else {
      phantom_by_sample[sample_index] = timestamped;
    }
  }

  std::vector<RawMocapPoint> trail;
  trail.reserve(phantom_reference && phantom_reference->valid
                    ? probe_by_sample.size()
                    : std::min(probe_by_sample.size(), phantom_by_sample.size()));
  for (const auto &kv : probe_by_sample) {
    Pose phantom_pose;
    if (phantom_reference && phantom_reference->valid) {
      phantom_pose = *phantom_reference;
    } else {
      const auto phantom_it = phantom_by_sample.find(kv.first);
      if (phantom_it == phantom_by_sample.end()) {
        continue;
      }
      phantom_pose = phantom_it->second.pose;
    }
    RawMocapPoint point;
    const Pose corrected_probe =
        applyWorldRotationCorrection(kv.second.pose, probe_frame_correction);
    const Pose tip_pose =
        makeProbeTipPose(corrected_probe, tip_in_probe, tip_axis_remap,
                         probe_tip_in_probe_correction,
                         probe_tip_frame_world_correction);
    point.timestamp_ns = kv.second.timestamp_ns;
    point.world = tip_pose.p;
    point.phantom_local = inverseTransformPoint(phantom_pose, point.world);
    point.valid = true;
    trail.push_back(point);
  }
  return trail;
}

bool readBinaryStl(std::ifstream &in, Mesh &mesh) {
  in.seekg(80, std::ios::beg);
  uint32_t tri_count = 0;
  in.read(reinterpret_cast<char *>(&tri_count), sizeof(uint32_t));
  if (!in || tri_count == 0 || tri_count > 20000000u) {
    return false;
  }
  mesh.vertices.reserve(static_cast<size_t>(tri_count) * 3);
  for (uint32_t i = 0; i < tri_count; ++i) {
    float normal[3];
    float v[9];
    uint16_t attr = 0;
    in.read(reinterpret_cast<char *>(normal), sizeof(normal));
    in.read(reinterpret_cast<char *>(v), sizeof(v));
    in.read(reinterpret_cast<char *>(&attr), sizeof(attr));
    if (!in) {
      return false;
    }
    mesh.vertices.push_back({v[0], v[1], v[2]});
    mesh.vertices.push_back({v[3], v[4], v[5]});
    mesh.vertices.push_back({v[6], v[7], v[8]});
  }
  return true;
}

bool readAsciiStl(std::ifstream &in, Mesh &mesh) {
  in.clear();
  in.seekg(0, std::ios::beg);
  std::string word;
  while (in >> word) {
    if (word != "vertex") {
      continue;
    }
    Vec3 v;
    in >> v.x >> v.y >> v.z;
    if (!in) {
      return false;
    }
    mesh.vertices.push_back(v);
  }
  return !mesh.vertices.empty();
}

bool loadStl(const std::string &path, Mesh &mesh, std::string &error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    error = "Could not open phantom STL: " + path;
    return false;
  }

  char header[6] = {};
  in.read(header, 5);
  in.clear();
  in.seekg(0, std::ios::beg);
  const bool looks_ascii = std::string(header) == "solid";
  bool ok = false;
  if (looks_ascii) {
    ok = readAsciiStl(in, mesh);
    if (!ok) {
      in.clear();
      in.seekg(0, std::ios::beg);
      ok = readBinaryStl(in, mesh);
    }
  } else {
    ok = readBinaryStl(in, mesh);
  }

  if (!ok || mesh.vertices.empty()) {
    error = "Could not parse phantom STL: " + path;
    return false;
  }

  mesh.min = mesh.max = mesh.vertices.front();
  for (const auto &v : mesh.vertices) {
    mesh.min.x = std::min(mesh.min.x, v.x);
    mesh.min.y = std::min(mesh.min.y, v.y);
    mesh.min.z = std::min(mesh.min.z, v.z);
    mesh.max.x = std::max(mesh.max.x, v.x);
    mesh.max.y = std::max(mesh.max.y, v.y);
    mesh.max.z = std::max(mesh.max.z, v.z);
  }
  mesh.valid = true;
  return true;
}

// Display only probe and support; keep the complete export and marker frames intact.
// Loading components at runtime preserves this choice across future CAD refreshes.
bool loadProbeDisplayMesh(const std::string &assembly_path, const std::string &model, Mesh &mesh, std::string &error) {
  const auto directory = std::filesystem::path(assembly_path).parent_path();
  const auto body = model + ".stl";
  Mesh probe, support;
  if (!loadStl((directory / body).string(), probe, error) ||
      !loadStl((directory / "support.stl").string(), support, error)) return false;
  mesh = std::move(probe);
  mesh.vertices.insert(mesh.vertices.end(), support.vertices.begin(), support.vertices.end());
  mesh.min = {std::min(mesh.min.x,support.min.x), std::min(mesh.min.y,support.min.y), std::min(mesh.min.z,support.min.z)};
  mesh.max = {std::max(mesh.max.x,support.max.x), std::max(mesh.max.y,support.max.y), std::max(mesh.max.z,support.max.z)};
  std::cout << "Probe display: " << body << " + support.stl (stand hidden)\n";
  return true;
}

Vec3 meshVertexCentroid(const Mesh &mesh) {
  Vec3 sum{};
  if (mesh.vertices.empty()) return sum;
  for (const Vec3 &vertex : mesh.vertices) sum = sum + vertex;
  return sum / static_cast<float>(mesh.vertices.size());
}

bool loadBotaCadMount(const std::string &path, const Mesh &bota_mesh,
                     SceneOptions &options) {
  if (!std::filesystem::exists(path)) return false;
  const auto document = YAML::LoadFile(path);
  if (document["convention"].as<std::string>() !=
      "probe_cad_T_mounting_stl; translation in metres; quaternion xyzw")
    throw std::runtime_error("Unsupported BOTA CAD mount convention: " + path);
  const auto t = document["translation_m"].as<std::vector<float>>();
  const auto q = document["quaternion_xyzw"].as<std::vector<float>>();
  if (t.size()!=3 || q.size()!=4 || !bota_mesh.valid)
    throw std::runtime_error("Invalid BOTA CAD mount or mesh: " + path);
  for (float v:t) if (!std::isfinite(v))
    throw std::runtime_error("Non-finite BOTA CAD translation: " + path);
  double norm=0; for(float v:q) norm+=v*v;
  if (!std::isfinite(norm) || std::abs(norm-1)>1e-4)
    throw std::runtime_error("Invalid BOTA CAD quaternion: " + path);
  const Quat cad_rotation=quatFromRpy(options.probe_stl_rpy_probe);
  options.bota_mesh_orientation_in_probe=multiply(cad_rotation,{q[0],q[1],q[2],q[3]});
  options.bota_sensor_origin_in_probe_m=
      rotate(cad_rotation,{t[0],t[1],t[2]})+options.probe_stl_offset_probe_m;
  options.bota_mesh_centroid_in_probe_m=options.bota_sensor_origin_in_probe_m+
      rotate(options.bota_mesh_orientation_in_probe,meshVertexCentroid(bota_mesh));
  std::cout << "BOTA CAD mount: " << path << " (PAL_FINAL flange and connector reference)\n";
  return true;
}

bool deriveBotaMountTransform(const Mesh &probe_mesh, const Mesh &bota_mesh,
                              bool mount_on_probe_rear_axis,
                              SceneOptions &options) {
  if (!probe_mesh.valid || !bota_mesh.valid ||
      !options.bota_probe_sensor_orientation_valid) {
    return false;
  }
  Vec3 probe_centroid{};
  for (const Vec3 &vertex : probe_mesh.vertices) {
    probe_centroid = probe_centroid +
        rotateEuler(vertex * options.probe_stl_scale,
                    options.probe_stl_rpy_probe) +
        options.probe_stl_offset_probe_m;
  }
  probe_centroid = probe_centroid /
      static_cast<float>(probe_mesh.vertices.size());
  const Vec3 active_surface =
      rotateEuler(options.probe_active_surface_center_cad_m,
                  options.probe_stl_rpy_probe) +
      options.probe_stl_offset_probe_m;
  options.bota_mesh_orientation_in_probe =
      options.bota_probe_sensor_orientation;
  if (mount_on_probe_rear_axis) {
    // CAGE CAD contract: inner-shell rear flange Y=+10 mm and outer-shell
    // inner flange Y=-28 mm.  The BOTA mesh spans Z=-3..+35 mm, so mapping
    // BOTA +Z to CAGE +Y places its two flat faces exactly on both flanges.
    // Keep this visual mounting transform separate from the calibrated
    // sensor-to-rigid-body rotation used to interpret force samples.
    constexpr float kHalfPi = 1.57079632679f;
    constexpr float kPi = 3.14159265359f;
    // Rotate around the BOTA mounting normal so that the cable connector
    // faces the probe fan. This does not change either flange contact plane.
    const Quat bota_to_cage = multiply(
        quatFromRpy({-kHalfPi, 0.0f, 0.0f}),
        quatFromRpy({0.0f, 0.0f, kPi}));
    options.bota_mesh_orientation_in_probe =
        multiply(quatFromRpy(options.probe_stl_rpy_probe), bota_to_cage);
    const float inner_rear_y_m = probe_mesh.min.y * options.probe_stl_scale;
    const Vec3 bota_origin_in_cage_m{
        0.0f, inner_rear_y_m - bota_mesh.max.z, 0.0f};
    options.bota_sensor_origin_in_probe_m =
        rotateEuler(bota_origin_in_cage_m, options.probe_stl_rpy_probe) +
        options.probe_stl_offset_probe_m;
    options.bota_mesh_centroid_in_probe_m =
        options.bota_sensor_origin_in_probe_m +
        rotate(options.bota_mesh_orientation_in_probe,
               meshVertexCentroid(bota_mesh));
    return true;
  }
  // Legacy probe meshes have no separate flange reference. Retain their
  // calibrated sensor-axis placement.
  Vec3 mounting_axis = normalize(rotate(
      options.bota_probe_sensor_orientation, {0.0f, 0.0f, 1.0f}));
  // Sensor +Z has an arbitrary sign after a fitted quaternion. Choose the
  // sign that points away from the acoustic face, so the BOTA is attached to
  // the probe rear rather than accidentally to its active surface.
  if (dot(mounting_axis, active_surface - probe_centroid) > 0.0f) {
    mounting_axis = mounting_axis * -1.0f;
  }
  float probe_mount = -std::numeric_limits<float>::infinity();
  for (const Vec3 &vertex : probe_mesh.vertices) {
    const Vec3 in_probe =
        rotateEuler(vertex * options.probe_stl_scale,
                    options.probe_stl_rpy_probe) +
        options.probe_stl_offset_probe_m;
    probe_mount = std::max(probe_mount, dot(in_probe, mounting_axis));
  }
  float bota_mount = std::numeric_limits<float>::infinity();
  for (const Vec3 &vertex : bota_mesh.vertices) {
    const Vec3 oriented = rotate(options.bota_probe_sensor_orientation, vertex);
    bota_mount = std::min(bota_mount, dot(oriented, mounting_axis));
  }
  options.bota_sensor_origin_in_probe_m =
      mounting_axis * (probe_mount - bota_mount);
  options.bota_mesh_centroid_in_probe_m =
      options.bota_sensor_origin_in_probe_m +
      rotate(options.bota_probe_sensor_orientation,
             meshVertexCentroid(bota_mesh));
  return true;
}

GLuint compileShader(GLenum type, const char *source, std::string &error) {
  const GLuint shader = glCreateShader(type);
  glShaderSource(shader, 1, &source, nullptr);
  glCompileShader(shader);
  GLint ok = GL_FALSE;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (ok != GL_TRUE) {
    GLint length = 0;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
    std::string log(static_cast<size_t>(std::max(1, length)), '\0');
    glGetShaderInfoLog(shader, length, nullptr, log.data());
    error = log;
    glDeleteShader(shader);
    return 0;
  }
  return shader;
}

GLuint createProgram(std::string &error) {
  static const char *vertex_source = R"GLSL(
#version 150
in vec3 a_pos;
in vec3 a_normal;
out vec3 v_normal;

uniform float u_stl_scale;
uniform vec3 u_stl_axis_sign;
uniform vec3 u_stl_offset;
uniform vec3 u_stl_rpy;
uniform vec3 u_center;
uniform float u_yaw;
uniform float u_pitch;
uniform float u_zoom;
uniform vec2 u_viewport;
uniform bool u_z_up;
uniform int u_use_global;
uniform vec3 u_phantom_t;
uniform vec4 u_phantom_q;
uniform int u_attach_probe;
uniform vec3 u_probe_t;
uniform vec4 u_probe_q;

mat3 rpyMatrix(vec3 rpy) {
  float cr = cos(rpy.x);
  float sr = sin(rpy.x);
  float cp = cos(rpy.y);
  float sp = sin(rpy.y);
  float cy = cos(rpy.z);
  float sy = sin(rpy.z);
  mat3 rx = mat3(1.0, 0.0, 0.0,
                 0.0, cr, sr,
                 0.0, -sr, cr);
  mat3 ry = mat3(cp, 0.0, -sp,
                 0.0, 1.0, 0.0,
                 sp, 0.0, cp);
  mat3 rz = mat3(cy, sy, 0.0,
                 -sy, cy, 0.0,
                 0.0, 0.0, 1.0);
  return rz * ry * rx;
}

vec3 qrot(vec4 q, vec3 v) {
  vec3 u = q.xyz;
  return v + 2.0 * q.w * cross(u, v) + 2.0 * cross(u, cross(u, v));
}

vec3 viewRotate(vec3 p) {
  if (u_z_up) p = vec3(p.x, p.z, -p.y);
  float cy = cos(u_yaw);
  float sy = sin(u_yaw);
  float cp = cos(u_pitch);
  float sp = sin(u_pitch);
  vec3 r = vec3(cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z);
  return vec3(r.x, cp * r.y - sp * r.z, sp * r.y + cp * r.z);
}

void main() {
  mat3 stl_r = rpyMatrix(u_stl_rpy);
  vec3 signed_scale = u_stl_axis_sign * u_stl_scale;
  vec3 p = stl_r * (a_pos * signed_scale) + u_stl_offset;
  vec3 n = normalize(stl_r * (a_normal * u_stl_axis_sign));
  if (u_attach_probe != 0) {
    p = u_probe_t + qrot(u_probe_q, p);
    n = normalize(qrot(u_probe_q, n));
  } else if (u_use_global != 0) {
    p = u_phantom_t + qrot(u_phantom_q, p);
    n = normalize(qrot(u_phantom_q, n));
  }
  vec3 view = viewRotate(p - u_center);
  vec3 n_view = normalize(viewRotate(n));
  float m = min(u_viewport.x, u_viewport.y);
  float sx = u_zoom * m / max(1.0, u_viewport.x * 0.5);
  float sy = u_zoom * m / max(1.0, u_viewport.y * 0.5);
  gl_Position = vec4(view.x * sx, view.y * sy, -view.z * 0.08, 1.0);
  v_normal = n_view;
}
)GLSL";

  static const char *fragment_source = R"GLSL(
#version 150
in vec3 v_normal;
out vec4 out_color;

uniform float u_opacity;
uniform vec3 u_base_color;

void main() {
  vec3 n = normalize(v_normal);
  if (!gl_FrontFacing) {
    n = -n;
  }
  vec3 light = normalize(vec3(0.25, -0.45, 1.0));
  float lambert = max(0.0, dot(n, light));
  float rim = pow(1.0 - abs(n.z), 2.0) * 0.18;
  vec3 base = u_base_color;
  vec3 color = base * (0.38 + 0.62 * lambert) + rim;
  out_color = vec4(color, u_opacity);
}
)GLSL";

  const GLuint vertex = compileShader(GL_VERTEX_SHADER, vertex_source, error);
  if (vertex == 0) {
    return 0;
  }
  const GLuint fragment =
      compileShader(GL_FRAGMENT_SHADER, fragment_source, error);
  if (fragment == 0) {
    glDeleteShader(vertex);
    return 0;
  }
  const GLuint program = glCreateProgram();
  glAttachShader(program, vertex);
  glAttachShader(program, fragment);
  glBindAttribLocation(program, 0, "a_pos");
  glBindAttribLocation(program, 1, "a_normal");
  glLinkProgram(program);
  glDeleteShader(vertex);
  glDeleteShader(fragment);
  GLint ok = GL_FALSE;
  glGetProgramiv(program, GL_LINK_STATUS, &ok);
  if (ok != GL_TRUE) {
    GLint length = 0;
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
    std::string log(static_cast<size_t>(std::max(1, length)), '\0');
    glGetProgramInfoLog(program, length, nullptr, log.data());
    error = log;
    glDeleteProgram(program);
    return 0;
  }
  return program;
}

bool uploadMeshToGl(const Mesh &mesh, GlScene &gl_scene, std::string &error) {
  if (!mesh.valid || mesh.vertices.empty()) {
    error = "Cannot upload empty STL mesh.";
    return false;
  }
  gl_scene.program = createProgram(error);
  if (gl_scene.program == 0) {
    error = "Could not create mesh shader: " + error;
    return false;
  }

  std::vector<float> data;
  data.reserve(mesh.vertices.size() * 6);
  for (size_t i = 0; i + 2 < mesh.vertices.size(); i += 3) {
    const Vec3 a = mesh.vertices[i + 0];
    const Vec3 b = mesh.vertices[i + 1];
    const Vec3 c = mesh.vertices[i + 2];
    Vec3 normal = normalize(cross(b - a, c - a));
    if (length(normal) <= 1e-8f) {
      normal = {0.0f, 0.0f, 1.0f};
    }
    const Vec3 tri[3] = {a, b, c};
    for (const Vec3 &p : tri) {
      data.push_back(p.x);
      data.push_back(p.y);
      data.push_back(p.z);
      data.push_back(normal.x);
      data.push_back(normal.y);
      data.push_back(normal.z);
    }
  }

  glGenVertexArrays(1, &gl_scene.vao);
  glBindVertexArray(gl_scene.vao);
  glGenBuffers(1, &gl_scene.vbo);
  glBindBuffer(GL_ARRAY_BUFFER, gl_scene.vbo);
  glBufferData(GL_ARRAY_BUFFER,
               static_cast<GLsizeiptr>(data.size() * sizeof(float)),
               data.data(), GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float),
                        reinterpret_cast<void *>(0));
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float),
                        reinterpret_cast<void *>(3 * sizeof(float)));
  glBindVertexArray(0);
  gl_scene.vertex_count = static_cast<GLsizei>(mesh.vertices.size());

  glGenFramebuffers(1, &gl_scene.fbo);
  glGenTextures(1, &gl_scene.color);
  glGenRenderbuffers(1, &gl_scene.depth);
  gl_scene.valid = true;
  return true;
}

void ensureSceneFramebuffer(GlScene &gl_scene, int width, int height) {
  width = std::max(1, width);
  height = std::max(1, height);
  if (gl_scene.width == width && gl_scene.height == height) {
    return;
  }
  gl_scene.width = width;
  gl_scene.height = height;
  gl_scene.depth_pixels.clear();

  glBindTexture(GL_TEXTURE_2D, gl_scene.color);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA,
               GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glBindRenderbuffer(GL_RENDERBUFFER, gl_scene.depth);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
  glBindFramebuffer(GL_FRAMEBUFFER, gl_scene.fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                         gl_scene.color, 0);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                            GL_RENDERBUFFER, gl_scene.depth);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void cleanupGlScene(GlScene &gl_scene) {
  if (gl_scene.depth != 0) {
    glDeleteRenderbuffers(1, &gl_scene.depth);
  }
  if (gl_scene.color != 0) {
    glDeleteTextures(1, &gl_scene.color);
  }
  if (gl_scene.fbo != 0) {
    glDeleteFramebuffers(1, &gl_scene.fbo);
  }
  if (gl_scene.vbo != 0) {
    glDeleteBuffers(1, &gl_scene.vbo);
  }
  if (gl_scene.vao != 0) {
    glDeleteVertexArrays(1, &gl_scene.vao);
  }
  if (gl_scene.program != 0) {
    glDeleteProgram(gl_scene.program);
  }
  gl_scene = {};
}

bool loadAlignmentConfig(const std::string &path, SceneOptions &options,
                         std::string &phantom_stl_path,
                         std::string &probe_stl_path,
                         std::string &error) {
  std::ifstream in(path);
  if (!in) {
    error = "Could not open alignment config: " + path;
    return false;
  }

  options.image_calibration_available = false;
  options.plane_reference_frame = "probe_tip"; // Legacy explicit transforms.
  options.plane_offset_probe_m = {};
  options.plane_rpy_probe = {};
  options.flip_lr = options.flip_ud = options.swap_axes = false;
  options.plane_calibration_file.clear();
  options.plane_original_calibration_file.clear();
  options.use_image_geometry_correction = true;
  options.plane_reference_image_center_m.reset();
  options.plane_recovered_temporal_offset_s = 0.0;
  bool have_image_translation = false, have_image_rotation = false;
  std::string section;
  std::string line;
  while (std::getline(in, line)) {
    line = trim(stripComment(line));
    if (line.empty()) {
      continue;
    }
    if (line.back() == ':' && line.find(':') == line.size() - 1) {
      section = trim(line.substr(0, line.size() - 1));
      continue;
    }

    const size_t colon = line.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    const std::string key = trim(line.substr(0, colon));
    const std::string value = trim(line.substr(colon + 1));

    if (section == "phantom_stl_alignment") {
      if (key == "stl_path") {
        phantom_stl_path = resolvePathRelativeTo(path, unquote(value));
      } else if (key == "markers_csv") {
        options.markers_csv_path = resolvePathRelativeTo(path, unquote(value));
      } else if (key == "uncorrected_markers_csv") {
        options.uncorrected_markers_csv_path =
            resolvePathRelativeTo(path, unquote(value));
      } else if (key == "derive_frame_from_markers") {
        options.derive_stl_frame_from_markers =
            parseBoolValue(value, options.derive_stl_frame_from_markers);
      } else if (key == "align_marker_centroids_to_mocap") {
        options.align_marker_centroids_to_mocap =
            parseBoolValue(value, options.align_marker_centroids_to_mocap);
      } else if (key == "align_marker_yaw_to_mocap") {
        options.align_marker_yaw_to_mocap =
            parseBoolValue(value, options.align_marker_yaw_to_mocap);
      } else if (key == "fit_marker_rpy_to_mocap") {
        options.fit_marker_rpy_to_mocap =
            parseBoolValue(value, options.fit_marker_rpy_to_mocap);
      } else if (key == "match_marker_indices") {
        options.match_marker_indices =
            parseBoolValue(value, options.match_marker_indices);
      } else if (key == "use_marker_position_corrections") {
        options.use_marker_position_corrections =
            parseBoolValue(value, options.use_marker_position_corrections);
      } else if (key == "marker_anchor_index") {
        options.marker_anchor_index = toInt(value, options.marker_anchor_index);
      } else if (key == "marker_origin_anchor_mocap_index") {
        options.marker_origin_anchor_mocap_index =
            toInt(value, options.marker_origin_anchor_mocap_index);
      } else if (key == "marker_mocap_indices") {
        options.marker_mocap_indices = parseIntListValue(value);
      } else if (key.rfind("marker_correction_m", 0) == 0) {
        const int marker_index =
            toInt(key.substr(std::string("marker_correction_m").size()), 0);
        Vec3 parsed{};
        if (marker_index > 0 && parseVec3Value(value, parsed)) {
          options.marker_position_corrections_m[marker_index] = parsed;
        }
      } else if (key == "stl_scale") {
        options.stl_scale = toFloat(value, options.stl_scale);
      } else if (key == "stl_axis_sign") {
        parseVec3Value(value, options.stl_axis_sign);
      } else if (key == "opacity") {
        options.mesh_opacity = toFloat(value, options.mesh_opacity);
      } else if (key == "draw_edges") {
        options.draw_mesh_edges = parseBoolValue(value, options.draw_mesh_edges);
      } else if (key == "draw_mocap_world_frame") {
        options.draw_mocap_world_frame =
            parseBoolValue(value, options.draw_mocap_world_frame);
      } else if (key == "translation_m") {
        parseVec3Value(value, options.stl_offset);
      } else if (key == "rpy_rad") {
        parseVec3Value(value, options.stl_rpy);
      } else if (key == "mesh_upright_rpy_rad") {
        parseVec3Value(value, options.phantom_mesh_rpy_correction);
      } else if (key == "mesh_upright_pivot_m") {
        parseVec3Value(value, options.phantom_mesh_correction_pivot_m);
      } else if (key == "uncorrected_translation_m") {
        Vec3 parsed{};
        if (parseVec3Value(value, parsed)) {
          options.uncorrected_stl_offset = parsed;
        }
      } else if (key == "uncorrected_rpy_rad") {
        Vec3 parsed{};
        if (parseVec3Value(value, parsed)) {
          options.uncorrected_stl_rpy = parsed;
        }
      } else if (key == "use_fixed_world_pose") {
        options.use_fixed_phantom_world_pose =
            parseBoolValue(value, options.use_fixed_phantom_world_pose);
      } else if (key == "fixed_world_position_m") {
        parseVec3Value(value, options.fixed_phantom_world_pose.p);
      } else if (key == "fixed_world_quaternion_xyz") {
        Vec3 xyz{};
        if (parseVec3Value(value, xyz)) {
          options.fixed_phantom_world_pose.q.x = xyz.x;
          options.fixed_phantom_world_pose.q.y = xyz.y;
          options.fixed_phantom_world_pose.q.z = xyz.z;
        }
      } else if (key == "fixed_world_quaternion_w") {
        options.fixed_phantom_world_pose.q.w =
            toFloat(value, options.fixed_phantom_world_pose.q.w);
      }
    } else if (section == "trajectory_display") {
      if (key == "mocap_global_frame") {
        options.mocap_global_frame =
            parseBoolValue(value, options.mocap_global_frame);
      } else if (key == "mocap_world_upright_rpy_rad") {
        parseVec3Value(value, options.mocap_world_upright_rpy);
      } else if (key == "smooth_trail") {
        options.smooth_trail = parseBoolValue(value, options.smooth_trail);
      } else if (key == "smooth_window") {
        options.smooth_trail_window =
            std::max(1, toInt(value, options.smooth_trail_window));
      } else if (key == "break_distance_m") {
        options.trail_break_distance_m =
            toFloat(value, options.trail_break_distance_m);
      } else if (key == "static_phantom_reference_samples") {
        options.static_phantom_reference_samples =
            toInt(value, options.static_phantom_reference_samples);
      } else if (key == "static_phantom_orientation_dot_min") {
        options.static_phantom_orientation_dot_min =
            toFloat(value, options.static_phantom_orientation_dot_min);
      }
    } else if (section == "transducer_footprint") {
      if (key == "show") {
        options.draw_transducer_footprint =
            parseBoolValue(value, options.draw_transducer_footprint);
      } else if (key == "width_m") {
        options.transducer_width_m =
            toFloat(value, options.transducer_width_m);
      } else if (key == "short_side_m") {
        options.transducer_short_m = toFloat(value, options.transducer_short_m);
      } else if (key == "translation_m") {
        parseVec3Value(value, options.transducer_offset_probe_m);
      }
    } else if (section == "probe_tracking_point" ||
               section == "probe_tip_calibration") {
      if (key == "point_in_probe_rigid_body_m" ||
          key == "tip_point_in_probe_rigid_body_m" ||
          key == "probe_tip_in_probe_marker_m") {
        parseVec3Value(value, options.probe_tip_in_probe_marker);
      } else if (key == "probe_rigid_body_rpy_correction_rad" ||
                 key == "rigid_body_rpy_correction_rad") {
        parseVec3Value(value, options.probe_rigid_body_rpy_correction);
      } else if (key == "probe_marker_world_rpy_correction_rad" ||
                 key == "marker_world_rpy_correction_rad") {
        parseVec3Value(value, options.probe_marker_world_rpy_correction);
      } else if (key == "probe_tip_in_probe_rpy_correction_rad" ||
                 key == "tip_in_probe_rpy_correction_rad" ||
                 key == "probe_tip_world_rpy_correction_rad" ||
                 key == "tip_world_rpy_correction_rad") {
        parseVec3Value(value, options.probe_tip_in_probe_rpy_correction);
      } else if (key == "probe_tip_frame_world_rpy_correction_rad" ||
                 key == "tip_frame_world_rpy_correction_rad") {
        parseVec3Value(value, options.probe_tip_frame_world_rpy_correction);
      } else if (key == "tip_axis_remap") {
        const std::vector<int> remap = parseIntListValue(value);
        if (remap.size() == 3) {
          options.probe_tip_axis_remap = {{remap[0], remap[1], remap[2]}};
        }
      }
    } else if (section == "probe_marker_frame_correction") {
      if (key == "probe_marker_world_rpy_correction_rad" ||
          key == "marker_world_rpy_correction_rad") {
        parseVec3Value(value, options.probe_marker_world_rpy_correction);
      } else if (key == "probe_tip_in_probe_rpy_correction_rad" ||
                 key == "tip_in_probe_rpy_correction_rad" ||
                 key == "probe_tip_world_rpy_correction_rad" ||
                 key == "tip_world_rpy_correction_rad") {
        parseVec3Value(value, options.probe_tip_in_probe_rpy_correction);
      } else if (key == "probe_tip_frame_world_rpy_correction_rad" ||
                 key == "tip_frame_world_rpy_correction_rad") {
        parseVec3Value(value, options.probe_tip_frame_world_rpy_correction);
      } else if (key == "tip_axis_remap") {
        const std::vector<int> remap = parseIntListValue(value);
        if (remap.size() == 3) {
          options.probe_tip_axis_remap = {{remap[0], remap[1], remap[2]}};
        }
      }
    } else if (section == "probe_image_plane") {
      if (key == "reference_frame") {
        options.plane_reference_frame = unquote(value);
        if (options.plane_reference_frame != "rigid_body" && options.plane_reference_frame != "probe_tip") {
          error = "Unsupported probe_image_plane reference_frame";
          return false;
        }
      } else if (key == "original_calibration_file") {
        options.plane_original_calibration_file = resolvePathRelativeTo(path, unquote(value));
      } else if (key == "calibration_file") {
        options.plane_calibration_file = resolvePathRelativeTo(path, unquote(value));
      } else if (key == "reference_image_center_from_probe_origin_m") {
        Vec3 value_m;
        if (!parseVec3Value(value, value_m) || !std::isfinite(value_m.x) || !std::isfinite(value_m.y) || !std::isfinite(value_m.z)) {
          error = "Invalid reference image geometry"; return false;
        }
        options.plane_reference_image_center_m = value_m;
      } else if (key == "recovered_temporal_offset_s") {
        options.plane_recovered_temporal_offset_s = std::stod(value);
      } else if (key == "auto_size_from_pixels") {
        options.auto_plane_size =
            parseBoolValue(value, options.auto_plane_size);
      } else if (key == "width_m") {
        options.plane_width_m = toFloat(value, options.plane_width_m);
      } else if (key == "height_m") {
        options.plane_height_m = toFloat(value, options.plane_height_m);
      } else if (key == "translation_m") {
        have_image_translation = parseVec3Value(value, options.plane_offset_probe_m);
      } else if (key == "rpy_rad") {
        have_image_rotation = parseVec3Value(value, options.plane_rpy_probe);
      } else if (key == "flip_lr") {
        options.flip_lr = parseBoolValue(value, options.flip_lr);
      } else if (key == "flip_ud") {
        options.flip_ud = parseBoolValue(value, options.flip_ud);
      } else if (key == "swap_axes") {
        options.swap_axes = parseBoolValue(value, options.swap_axes);
      }
    } else if (section == "probe_stl_reference") {
      if (key == "stl_path") {
        probe_stl_path = resolvePathRelativeTo(path, unquote(value));
      } else if (key == "marker_frames_csv") {
        options.probe_marker_frames_csv_path =
            resolvePathRelativeTo(path, unquote(value));
      } else if (key == "marker_mocap_indices") {
        options.probe_marker_mocap_indices = parseIntListValue(value);
      } else if (key == "show") {
        options.draw_probe_mesh = parseBoolValue(value, options.draw_probe_mesh);
      } else if (key == "attach_to_rigid_body") {
        options.probe_mesh_attach_to_rigid_body =
            parseBoolValue(value, options.probe_mesh_attach_to_rigid_body);
      } else if (key == "draw_centers") {
        options.draw_probe_centers =
            parseBoolValue(value, options.draw_probe_centers);
      } else if (key == "stl_scale") {
        options.probe_stl_scale = toFloat(value, options.probe_stl_scale);
      } else if (key == "translation_m") {
        parseVec3Value(value, options.probe_stl_offset_probe_m);
      } else if (key == "rpy_rad") {
        parseVec3Value(value, options.probe_stl_rpy_probe);
      } else if (key == "active_surface_center_cad_m") {
        parseVec3Value(value, options.probe_active_surface_center_cad_m);
      } else if (key == "auto_fit_to_tip") {
        options.probe_stl_auto_fit_to_tip =
            parseBoolValue(value, options.probe_stl_auto_fit_to_tip);
      } else if (key == "preserve_saved_cad_center") {
        options.probe_stl_preserve_saved_center =
            parseBoolValue(value, options.probe_stl_preserve_saved_center);
      } else if (key == "fit_marker_surface_offset") {
        options.probe_stl_fit_marker_surface_offset =
            parseBoolValue(value, options.probe_stl_fit_marker_surface_offset);
      } else if (key == "marker_surface_offset_m") {
        options.probe_stl_marker_surface_offset_m =
            toFloat(value, options.probe_stl_marker_surface_offset_m);
      } else if (key == "marker_surface_iterations") {
        options.probe_stl_marker_surface_iterations =
            std::max(1, toInt(value,
                              options.probe_stl_marker_surface_iterations));
      } else if (key == "marker_surface_max_triangles") {
        options.probe_stl_marker_surface_max_triangles =
            std::max(100, toInt(value,
                                options.probe_stl_marker_surface_max_triangles));
      } else if (key == "marker_surface_weight") {
        options.probe_stl_marker_surface_weight =
            toFloat(value, options.probe_stl_marker_surface_weight);
      } else if (key == "marker_surface_tip_weight") {
        options.probe_stl_marker_surface_tip_weight =
            toFloat(value, options.probe_stl_marker_surface_tip_weight);
      } else if (key == "marker_surface_center_weight") {
        options.probe_stl_marker_surface_center_weight =
            toFloat(value, options.probe_stl_marker_surface_center_weight);
      } else if (key == "marker_surface_yaw_y_only") {
        options.probe_stl_marker_surface_yaw_y_only =
            parseBoolValue(value,
                           options.probe_stl_marker_surface_yaw_y_only);
      } else if (key == "marker_surface_rotate_about_centroid") {
        options.probe_stl_marker_surface_rotate_about_centroid =
            parseBoolValue(
                value,
                options.probe_stl_marker_surface_rotate_about_centroid);
      } else if (key == "marker_surface_shift_after_rotation") {
        options.probe_stl_marker_surface_shift_after_rotation =
            parseBoolValue(
                value,
                options.probe_stl_marker_surface_shift_after_rotation);
      } else if (key == "manual_tip_pivot_rpy_deg") {
        parseVec3Value(value, options.probe_stl_manual_tip_pivot_rpy_deg);
      } else if (key == "manual_centroid_shift_m") {
        parseVec3Value(value, options.probe_stl_manual_centroid_shift_m);
      } else if (key == "preferred_rpy_rad") {
        parseVec3Value(value, options.probe_stl_preferred_rpy_probe);
      } else if (key == "saved_rb_origin_to_cad_center_m" ||
                 key == "rb_origin_to_cad_center_m" ||
                 key == "cad_center_in_probe_rigid_body_m") {
        Vec3 parsed{};
        if (parseVec3Value(value, parsed)) {
          options.probe_rb_origin_to_cad_center_m = parsed;
        }
      } else if (key == "saved_marker_centroid_to_cad_center_m" ||
                 key == "marker_centroid_to_cad_center_m") {
        Vec3 parsed{};
        if (parseVec3Value(value, parsed)) {
          options.probe_marker_centroid_to_cad_center_m = parsed;
        }
      }
    }
  }

  options.image_calibration_available = have_image_translation && have_image_rotation;
  if (options.image_calibration_available) {
    const auto finite = [](const Vec3 &v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
    options.image_calibration_available = finite(options.plane_offset_probe_m) && finite(options.plane_rpy_probe);
  }
  return true;
}

std::string yamlBool(bool value) { return value ? "true" : "false"; }

std::string yamlVec3(const Vec3 &v) {
  std::ostringstream ss;
  ss << std::fixed << std::setprecision(9) << "[" << v.x << ", " << v.y
     << ", " << v.z << "]";
  return ss.str();
}

std::string yamlInt3(const std::array<int, 3> &v) {
  std::ostringstream ss;
  ss << "[" << v[0] << ", " << v[1] << ", " << v[2] << "]";
  return ss.str();
}

bool saveAlignmentConfig(const std::string &path, const SceneOptions &options,
                         const std::string &phantom_stl_path,
                         const std::string &probe_stl_path,
                         std::string &error) {
  const auto portablePath = [&path](const std::string &value) {
    if (value.empty()) return value;
    const auto relative = std::filesystem::absolute(value).lexically_normal()
        .lexically_relative(std::filesystem::absolute(path).parent_path().lexically_normal());
    return relative.empty() ? value : relative.generic_string();
  };
  std::ofstream out(path);
  if (!out) {
    error = "Could not write alignment config: " + path;
    return false;
  }
  out << "# Generated by offline_viewer --save\n";
  out << "phantom_stl_alignment:\n";
  out << "  stl_path: \"" << portablePath(phantom_stl_path) << "\"\n";
  out << "  markers_csv: \"" << portablePath(options.markers_csv_path) << "\"\n";
  if (!options.uncorrected_markers_csv_path.empty()) {
    out << "  uncorrected_markers_csv: \""
        << portablePath(options.uncorrected_markers_csv_path) << "\"\n";
  }
  out << "  stl_scale: " << std::setprecision(9) << options.stl_scale << "\n";
  out << "  stl_axis_sign: " << yamlVec3(options.stl_axis_sign) << "\n";
  out << "  opacity: " << options.mesh_opacity << "\n";
  out << "  draw_edges: " << yamlBool(options.draw_mesh_edges) << "\n";
  out << "  draw_mocap_world_frame: "
      << yamlBool(options.draw_mocap_world_frame) << "\n";
  out << "  align_marker_centroids_to_mocap: "
      << yamlBool(options.align_marker_centroids_to_mocap) << "\n";
  out << "  align_marker_yaw_to_mocap: "
      << yamlBool(options.align_marker_yaw_to_mocap) << "\n";
  out << "  fit_marker_rpy_to_mocap: "
      << yamlBool(options.fit_marker_rpy_to_mocap) << "\n";
  out << "  match_marker_indices: " << yamlBool(options.match_marker_indices)
      << "\n";
  out << "  use_marker_position_corrections: "
      << yamlBool(options.use_marker_position_corrections) << "\n";
  out << "  marker_anchor_index: " << options.marker_anchor_index << "\n";
  out << "  marker_origin_anchor_mocap_index: "
      << options.marker_origin_anchor_mocap_index << "\n";
  if (!options.marker_mocap_indices.empty()) {
    out << "  marker_mocap_indices: [";
    for (size_t i = 0; i < options.marker_mocap_indices.size(); ++i) {
      out << (i == 0 ? "" : ", ") << options.marker_mocap_indices[i];
    }
    out << "]\n";
  }
  for (const auto &[index, correction] : options.marker_position_corrections_m) {
    out << "  marker_correction_m" << index << ": " << yamlVec3(correction)
        << "\n";
  }
  if (options.uncorrected_stl_offset) {
    out << "  uncorrected_translation_m: "
        << yamlVec3(*options.uncorrected_stl_offset) << "\n";
  }
  if (options.uncorrected_stl_rpy) {
    out << "  uncorrected_rpy_rad: " << yamlVec3(*options.uncorrected_stl_rpy)
        << "\n";
  }
  out << "  translation_m: " << yamlVec3(options.stl_offset) << "\n";
  out << "  rpy_rad: " << yamlVec3(options.stl_rpy) << "\n\n";
  out << "  mesh_upright_rpy_rad: "
      << yamlVec3(options.phantom_mesh_rpy_correction) << "\n";
  out << "  mesh_upright_pivot_m: "
      << yamlVec3(options.phantom_mesh_correction_pivot_m) << "\n\n";
  out << "  use_fixed_world_pose: "
      << yamlBool(options.use_fixed_phantom_world_pose) << "\n";
  out << "  fixed_world_position_m: "
      << yamlVec3(options.fixed_phantom_world_pose.p) << "\n";
  out << "  fixed_world_quaternion_xyz: "
      << yamlVec3({options.fixed_phantom_world_pose.q.x,
                   options.fixed_phantom_world_pose.q.y,
                   options.fixed_phantom_world_pose.q.z}) << "\n";
  out << "  fixed_world_quaternion_w: "
      << options.fixed_phantom_world_pose.q.w << "\n\n";

  out << "trajectory_display:\n";
  out << "  mocap_global_frame: " << yamlBool(options.mocap_global_frame)
      << "\n";
  out << "  mocap_world_upright_rpy_rad: "
      << yamlVec3(options.mocap_world_upright_rpy) << "\n";
  out << "  smooth_trail: " << yamlBool(options.smooth_trail) << "\n";
  out << "  smooth_window: " << options.smooth_trail_window << "\n";
  out << "  break_distance_m: " << options.trail_break_distance_m << "\n";
  out << "  static_phantom_reference_samples: "
      << options.static_phantom_reference_samples << "\n";
  out << "  static_phantom_orientation_dot_min: "
      << options.static_phantom_orientation_dot_min << "\n\n";

  out << "transducer_footprint:\n";
  out << "  show: " << yamlBool(options.draw_transducer_footprint) << "\n";
  out << "  width_m: " << options.transducer_width_m << "\n";
  out << "  short_side_m: " << options.transducer_short_m << "\n";
  out << "  translation_m: " << yamlVec3(options.transducer_offset_probe_m)
      << "\n\n";

  out << "probe_tracking_point:\n";
  out << "  point_in_probe_rigid_body_m: "
      << yamlVec3(options.probe_tip_in_probe_marker) << "\n";
  out << "  probe_rigid_body_rpy_correction_rad: "
      << yamlVec3(options.probe_rigid_body_rpy_correction) << "\n\n";

  out << "probe_marker_frame_correction:\n";
  out << "  marker_world_rpy_correction_rad: "
      << yamlVec3(options.probe_marker_world_rpy_correction) << "\n";
  out << "  tip_in_probe_rpy_correction_rad: "
      << yamlVec3(options.probe_tip_in_probe_rpy_correction) << "\n";
  out << "  tip_frame_world_rpy_correction_rad: "
      << yamlVec3(options.probe_tip_frame_world_rpy_correction) << "\n";
  out << "  tip_axis_remap: " << yamlInt3(options.probe_tip_axis_remap)
      << "\n\n";

  out << "probe_image_plane:\n";
  out << "  reference_frame: " << options.plane_reference_frame << "\n";
  if (!options.plane_calibration_file.empty()) out << "  calibration_file: \"" << portablePath(options.plane_calibration_file) << "\"\n";
  out << "  recovered_temporal_offset_s: " << options.plane_recovered_temporal_offset_s << "\n";
  if (!options.plane_original_calibration_file.empty())
    out << "  original_calibration_file: \"" << portablePath(options.plane_original_calibration_file) << "\"\n";
  if (options.plane_reference_image_center_m)
    out << "  reference_image_center_from_probe_origin_m: " << yamlVec3(*options.plane_reference_image_center_m) << "\n";
  out << "  auto_size_from_pixels: " << yamlBool(options.auto_plane_size)
      << "\n";
  out << "  width_m: " << options.plane_width_m << "\n";
  out << "  height_m: " << options.plane_height_m << "\n";
  if (options.image_calibration_available) out << "  translation_m: " << yamlVec3(options.plane_offset_probe_m)
      << "\n";
  if (options.image_calibration_available) out << "  rpy_rad: " << yamlVec3(options.plane_rpy_probe) << "\n";
  out << "  flip_lr: " << yamlBool(options.flip_lr) << "\n";
  out << "  flip_ud: " << yamlBool(options.flip_ud) << "\n";
  out << "  swap_axes: " << yamlBool(options.swap_axes) << "\n\n";

  out << "probe_stl_reference:\n";
  out << "  stl_path: \"" << portablePath(probe_stl_path) << "\"\n";
  out << "  marker_frames_csv: \""
      << portablePath(options.probe_marker_frames_csv_path) << "\"\n";
  out << "  marker_mocap_indices: [";
  for (size_t i = 0; i < options.probe_marker_mocap_indices.size(); ++i) {
    out << (i == 0 ? "" : ", ") << options.probe_marker_mocap_indices[i];
  }
  out << "]\n";
  out << "  show: " << yamlBool(options.draw_probe_mesh) << "\n";
  out << "  attach_to_rigid_body: "
      << yamlBool(options.probe_mesh_attach_to_rigid_body) << "\n";
  out << "  draw_centers: " << yamlBool(options.draw_probe_centers) << "\n";
  out << "  stl_scale: " << options.probe_stl_scale << "\n";
  out << "  translation_m: " << yamlVec3(options.probe_stl_offset_probe_m)
      << "\n";
  out << "  rpy_rad: " << yamlVec3(options.probe_stl_rpy_probe) << "\n";
  out << "  active_surface_center_cad_m: "
      << yamlVec3(options.probe_active_surface_center_cad_m) << "\n";
  out << "  auto_fit_to_tip: "
      << yamlBool(options.probe_stl_auto_fit_to_tip) << "\n";
  out << "  preserve_saved_cad_center: "
      << yamlBool(options.probe_stl_preserve_saved_center) << "\n";
  out << "  fit_marker_surface_offset: "
      << yamlBool(options.probe_stl_fit_marker_surface_offset) << "\n";
  out << "  marker_surface_offset_m: "
      << options.probe_stl_marker_surface_offset_m << "\n";
  out << "  marker_surface_iterations: "
      << options.probe_stl_marker_surface_iterations << "\n";
  out << "  marker_surface_max_triangles: "
      << options.probe_stl_marker_surface_max_triangles << "\n";
  out << "  marker_surface_weight: "
      << options.probe_stl_marker_surface_weight << "\n";
  out << "  marker_surface_tip_weight: "
      << options.probe_stl_marker_surface_tip_weight << "\n";
  out << "  marker_surface_center_weight: "
      << options.probe_stl_marker_surface_center_weight << "\n";
  out << "  marker_surface_yaw_y_only: "
      << yamlBool(options.probe_stl_marker_surface_yaw_y_only) << "\n";
  out << "  marker_surface_rotate_about_centroid: "
      << yamlBool(options.probe_stl_marker_surface_rotate_about_centroid)
      << "\n";
  out << "  marker_surface_shift_after_rotation: "
      << yamlBool(options.probe_stl_marker_surface_shift_after_rotation)
      << "\n";
  out << "  manual_tip_pivot_rpy_deg: "
      << yamlVec3(options.probe_stl_manual_tip_pivot_rpy_deg) << "\n";
  out << "  manual_centroid_shift_m: "
      << yamlVec3(options.probe_stl_manual_centroid_shift_m) << "\n";
  out << "  preferred_rpy_rad: "
      << yamlVec3(options.probe_stl_preferred_rpy_probe) << "\n";
  if (options.probe_rb_origin_to_cad_center_m) {
    out << "  saved_rb_origin_to_cad_center_m: "
        << yamlVec3(*options.probe_rb_origin_to_cad_center_m) << "\n";
  }
  if (options.probe_marker_centroid_to_cad_center_m) {
    out << "  saved_marker_centroid_to_cad_center_m: "
        << yamlVec3(*options.probe_marker_centroid_to_cad_center_m) << "\n";
  }
  return true;
}

bool deriveStlFrameFromMarkers(SceneOptions &options, std::string &message) {
  if (options.markers_csv_path.empty()) {
    message = "No markers_csv path configured.";
    return false;
  }
  std::ifstream in(options.markers_csv_path);
  if (!in) {
    message = "Could not open marker CSV: " + options.markers_csv_path;
    return false;
  }

  std::string line;
  if (!std::getline(in, line)) {
    message = "Empty marker CSV: " + options.markers_csv_path;
    return false;
  }
  const auto header = headerMap(splitCsvLine(line));
  std::map<int, Vec3> markers;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto row = splitCsvLine(line);
    const int index = toInt(getField(row, header, "index"));
    markers[index] = {toFloat(getField(row, header, "x_phantom_meters")),
                      toFloat(getField(row, header, "y_phantom_meters")),
                      toFloat(getField(row, header, "z_phantom_meters"))};
  }
  if (markers.size() < 4 || !markers.count(1) || !markers.count(2) ||
      !markers.count(3) || !markers.count(4)) {
    message = "Marker CSV must contain Marker indices 1..4.";
    return false;
  }

  const Vec3 origin = (markers[1] + markers[2] + markers[3] + markers[4]) / 4.0f;
  const Vec3 right_mid = (markers[1] + markers[2]) / 2.0f;
  const Vec3 left_mid = (markers[3] + markers[4]) / 2.0f;
  const Vec3 top_mid = (markers[1] + markers[4]) / 2.0f;
  const Vec3 bottom_mid = (markers[2] + markers[3]) / 2.0f;

  const Vec3 x_axis = normalize(right_mid - left_mid);
  Vec3 y_axis = normalize(top_mid - bottom_mid);
  Vec3 z_axis = normalize(cross(x_axis, y_axis));
  y_axis = normalize(cross(z_axis, x_axis));

  float r[3][3] = {
      {x_axis.x, x_axis.y, x_axis.z},
      {y_axis.x, y_axis.y, y_axis.z},
      {z_axis.x, z_axis.y, z_axis.z},
  };
  options.stl_rpy = rpyFromRzRyRx(r);
  options.stl_offset = {-dot(x_axis, origin), -dot(y_axis, origin),
                        -dot(z_axis, origin)};
  options.stl_scale = 0.001f;

  std::ostringstream out;
  out << "Derived STL->phantom marker frame from " << options.markers_csv_path
      << " with origin [" << origin.x << ", " << origin.y << ", "
      << origin.z << "] m";
  message = out.str();
  return true;
}

bool loadImage(const std::string &path, int width, int height,
               const std::string &encoding, std::vector<unsigned char> &rgba,
               std::string &error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    error = "Could not open image: " + path;
    return false;
  }

  if (encoding == "rgba8") {
    const size_t bytes = static_cast<size_t>(width) * height * 4;
    rgba.resize(bytes);
    in.read(reinterpret_cast<char *>(rgba.data()),
            static_cast<std::streamsize>(bytes));
    if (!in) {
      error = "Could not read RGBA image: " + path;
      return false;
    }
    return true;
  }

  if (encoding == "mono8") {
    std::string magic;
    in >> magic;
    if (magic != "P5") {
      error = "Unsupported mono image format: " + path;
      return false;
    }
    int w = 0;
    int h = 0;
    int max_value = 0;
    in >> w >> h >> max_value;
    in.get();
    std::vector<unsigned char> gray(static_cast<size_t>(w) * h);
    in.read(reinterpret_cast<char *>(gray.data()),
            static_cast<std::streamsize>(gray.size()));
    if (!in) {
      error = "Could not read PGM image: " + path;
      return false;
    }
    rgba.resize(static_cast<size_t>(w) * h * 4);
    for (size_t i = 0; i < gray.size(); ++i) {
      rgba[i * 4 + 0] = gray[i];
      rgba[i * 4 + 1] = gray[i];
      rgba[i * 4 + 2] = gray[i];
      rgba[i * 4 + 3] = 255;
    }
    return true;
  }

  error = "Unsupported image encoding: " + encoding;
  return false;
}

void uploadTexture(Texture &texture, const std::string &path, int width,
                   int height, const std::string &encoding) {
  if (texture.path == path && texture.id != 0) {
    return;
  }
  std::vector<unsigned char> rgba;
  std::string error;
  if (encoding == "png") {
    png_image image{}; image.version=PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&image,path.c_str())) {
      std::cerr << "Cannot read camera PNG: " << path << "\n";
      png_image_free(&image); return;
    }
    image.format=PNG_FORMAT_RGBA;
    rgba.resize(PNG_IMAGE_SIZE(image));
    width=image.width; height=image.height;
    if (!png_image_finish_read(&image,nullptr,rgba.data(),0,nullptr)) {
      std::cerr << "Invalid camera PNG: " << path << "\n";
      png_image_free(&image); return;
    }
    png_image_free(&image);
  } else if (!loadImage(path, width, height, encoding, rgba, error)) {
    std::cerr << error << std::endl;
    return;
  }
  if (texture.id == 0) {
    glGenTextures(1, &texture.id);
  }
  glBindTexture(GL_TEXTURE_2D, texture.id);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA,
               GL_UNSIGNED_BYTE, rgba.data());
  texture.path = path;
  texture.width = width;
  texture.height = height;
}

ImVec2 fitImage(ImVec2 available, int width, int height) {
  if (available.x <= 0.0f || available.y <= 0.0f || width <= 0 ||
      height <= 0) {
    return {0.0f, 0.0f};
  }
  const float image_aspect = static_cast<float>(width) / height;
  const float avail_aspect = available.x / available.y;
  if (avail_aspect > image_aspect) {
    return {available.y * image_aspect, available.y};
  }
  return {available.x, available.x / image_aspect};
}

std::vector<Frame> compactFrames(const std::map<int, Frame> &frame_map) {
  std::vector<Frame> frames;
  frames.reserve(frame_map.size());
  for (const auto &kv : frame_map) {
    frames.push_back(kv.second);
  }
  return frames;
}

Vec3 viewPoint(const Vec3 &p, float yaw, float pitch, const Vec3 &center) {
  Vec3 v = p - center;
  if (view_z_up) v = {v.x, v.z, -v.y};
  const float cy = std::cos(yaw);
  const float sy = std::sin(yaw);
  const float cp = std::cos(pitch);
  const float sp = std::sin(pitch);

  Vec3 r;
  r.x = cy * v.x + sy * v.z;
  r.z = -sy * v.x + cy * v.z;
  r.y = v.y;

  Vec3 rp;
  rp.x = r.x;
  rp.y = cp * r.y - sp * r.z;
  rp.z = sp * r.y + cp * r.z;
  return rp;
}

ImVec2 projectViewPoint(const Vec3 &rp, const ImVec2 &origin,
                        const ImVec2 &size, float zoom) {
  const float s = zoom * std::min(size.x, size.y);
  return {origin.x + size.x * 0.5f + rp.x * s,
          origin.y + size.y * 0.5f - rp.y * s};
}

ImVec2 projectPoint(const Vec3 &p, const ImVec2 &origin, const ImVec2 &size,
                    float yaw, float pitch, float zoom,
                    const Vec3 &center) {
  return projectViewPoint(viewPoint(p, yaw, pitch, center), origin, size, zoom);
}

float projectedDepth01(const Vec3 &p, float yaw, float pitch,
                       const Vec3 &center) {
  const Vec3 view = viewPoint(p, yaw, pitch, center);
  return 0.5f - view.z * 0.04f;
}

bool pointPassesDepth(const GlScene &gl_scene, const Vec3 &p,
                      const ImVec2 &origin, const ImVec2 &size, float yaw,
                      float pitch, float zoom, const Vec3 &center,
                      float bias = 0.004f) {
  if (gl_scene.depth_pixels.empty() || gl_scene.width <= 0 ||
      gl_scene.height <= 0) {
    return true;
  }
  const ImVec2 screen = projectPoint(p, origin, size, yaw, pitch, zoom, center);
  const float sx = static_cast<float>(gl_scene.width) / std::max(1.0f, size.x);
  const float sy = static_cast<float>(gl_scene.height) / std::max(1.0f, size.y);
  const int x = static_cast<int>((screen.x - origin.x) * sx);
  const int y_top = static_cast<int>((screen.y - origin.y) * sy);
  if (x < 0 || x >= gl_scene.width || y_top < 0 || y_top >= gl_scene.height) {
    return false;
  }
  const int y = gl_scene.height - 1 - y_top;
  const float mesh_depth =
      gl_scene.depth_pixels[static_cast<size_t>(y) *
                                static_cast<size_t>(gl_scene.width) +
                            static_cast<size_t>(x)];
  if (mesh_depth >= 0.9999f) {
    return true;
  }
  return projectedDepth01(p, yaw, pitch, center) <= mesh_depth + bias;
}

struct ProjectedTri {
  ImVec2 a;
  ImVec2 b;
  ImVec2 c;
  float depth = 0.0f;
  int shade = 0;
};

Vec3 meshCenter(const Mesh &mesh, const SceneOptions &options) {
  return transformModelPoint((mesh.min + mesh.max) * 0.5f, options);
}

Vec3 rawMeshCenterMeters(const Mesh &mesh, float scale) {
  return (mesh.min + mesh.max) * (0.5f * scale);
}

Vec3 rawMeshTipMeters(const Mesh &mesh, float scale) {
  return {(mesh.min.x + mesh.max.x) * 0.5f * scale,
          (mesh.min.y + mesh.max.y) * 0.5f * scale,
          mesh.max.z * scale};
}


float wrappedAngleDistance(float a, float b) {
  constexpr float kPi = 3.14159265358979323846f;
  constexpr float kTwoPi = 2.0f * kPi;
  float d = std::fmod(a - b + kPi, kTwoPi);
  if (d < 0.0f) {
    d += kTwoPi;
  }
  return d - kPi;
}

float probeCenterFitCost(const Vec3 &rpy, const Vec3 &raw_tip_to_center,
                         const Vec3 &desired_tip_to_center,
                         const Vec3 &preferred_rpy) {
  const Vec3 delta =
      rotateEuler(raw_tip_to_center, rpy) - desired_tip_to_center;
  const float dr = wrappedAngleDistance(rpy.x, preferred_rpy.x);
  const float dp = wrappedAngleDistance(rpy.y, preferred_rpy.y);
  const float dy = wrappedAngleDistance(rpy.z, preferred_rpy.z);
  // The CAD-center constraint dominates. The tiny angular term selects the
  // solution closest to the requested orientation among equivalent twists.
  return dot(delta, delta) + 1e-9f * (dr * dr + dp * dp + dy * dy);
}

Vec3 fitProbeMeshRpyPreservingTipAndCenter(
    const Vec3 &raw_tip, const Vec3 &raw_center,
    const Vec3 &desired_tip, const Vec3 &desired_center,
    const Vec3 &preferred_rpy) {
  const Vec3 raw_tip_to_center = raw_center - raw_tip;
  const Vec3 desired_tip_to_center = desired_center - desired_tip;

  Vec3 best = preferred_rpy;
  float best_cost = probeCenterFitCost(best, raw_tip_to_center,
                                       desired_tip_to_center, preferred_rpy);

  // Multi-start coordinate descent avoids depending on a single Euler seed.
  const std::array<Vec3, 5> seeds = {
      preferred_rpy,
      Vec3{0.0f, 0.0f, 0.0f},
      Vec3{preferred_rpy.x, preferred_rpy.y, preferred_rpy.z + 1.57079632679f},
      Vec3{preferred_rpy.x, preferred_rpy.y + 1.57079632679f, preferred_rpy.z},
      Vec3{preferred_rpy.x + 1.57079632679f, preferred_rpy.y, preferred_rpy.z},
  };

  for (Vec3 candidate : seeds) {
    float candidate_cost = probeCenterFitCost(
        candidate, raw_tip_to_center, desired_tip_to_center, preferred_rpy);
    float step = 0.78539816339f;
    while (step > 1e-6f) {
      bool improved = false;
      for (int axis = 0; axis < 3; ++axis) {
        for (float sign : {-1.0f, 1.0f}) {
          Vec3 trial = candidate;
          if (axis == 0) {
            trial.x += sign * step;
          } else if (axis == 1) {
            trial.y += sign * step;
          } else {
            trial.z += sign * step;
          }
          const float cost = probeCenterFitCost(
              trial, raw_tip_to_center, desired_tip_to_center, preferred_rpy);
          if (cost < candidate_cost) {
            candidate = trial;
            candidate_cost = cost;
            improved = true;
          }
        }
      }
      if (!improved) {
        step *= 0.5f;
      }
    }
    if (candidate_cost < best_cost) {
      best = candidate;
      best_cost = candidate_cost;
    }
  }
  return best;
}

std::optional<Vec3>
meanProbeMarkerCentroidInProbeFrame(const std::vector<Frame> &frames) {
  Vec3 sum{};
  size_t count = 0;
  for (const Frame &frame : frames) {
    if (!frame.probe_world.valid || !frame.has_probe_marker_centroid) {
      continue;
    }
    sum = sum + inverseTransformPoint(frame.probe_world,
                                      frame.probe_marker_centroid_world);
    ++count;
  }
  if (count == 0) {
    return std::nullopt;
  }
  return sum / static_cast<float>(count);
}

std::optional<Vec3> meanProbeTipInProbeFrame(const std::vector<Frame> &frames) {
  Vec3 sum{};
  size_t count = 0;
  for (const Frame &frame : frames) {
    if (!frame.probe_world.valid || !frame.probe_tip_world.valid) {
      continue;
    }
    sum = sum + inverseTransformPoint(frame.probe_world,
                                      frame.probe_tip_world.p);
    ++count;
  }
  if (count == 0) {
    return std::nullopt;
  }
  return sum / static_cast<float>(count);
}

std::vector<Vec3> meanProbeMarkersInProbeFrame(const std::vector<Frame> &frames) {
  std::map<int, std::pair<Vec3, size_t>> accum;
  for (const Frame &frame : frames) {
    if (!frame.probe_world.valid) {
      continue;
    }
    for (const TrackedMarker &marker : frame.probe_markers) {
      auto &entry = accum[marker.index];
      entry.first = entry.first + (marker.world - frame.probe_world.p);
      ++entry.second;
    }
  }
  std::vector<Vec3> markers;
  markers.reserve(accum.size());
  for (const auto &kv : accum) {
    if (kv.second.second == 0) {
      continue;
    }
    markers.push_back(kv.second.first /
                      static_cast<float>(kv.second.second));
  }
  return markers;
}

std::map<int, Vec3>
meanIndexedProbeMarkersInProbeFrame(const std::vector<Frame> &frames) {
  std::map<int, std::pair<Vec3, size_t>> accum;
  for (const Frame &frame : frames) {
    if (!frame.probe_world.valid) {
      continue;
    }
    for (const TrackedMarker &marker : frame.probe_markers) {
      auto &entry = accum[marker.index];
      entry.first = entry.first +
                    inverseTransformPoint(frame.probe_world, marker.world);
      ++entry.second;
    }
  }
  std::map<int, Vec3> result;
  for (const auto &[index, value] : accum) {
    if (value.second > 0) {
      result[index] = value.first / static_cast<float>(value.second);
    }
  }
  return result;
}

std::map<int, Vec3> firstCompleteProbeMarkersInProbeFrame(
    const std::vector<Frame> &frames, size_t required_count) {
  // Motive marker indices are transient. Never average marker positions by
  // index across frames: that can create a geometrically plausible cloud with
  // the probe CAD flipped relative to the markers. Use one simultaneous full
  // observation and solve its permutation from pairwise geometry.
  std::map<int, Vec3> best_observation;
  for (const Frame &frame : frames) {
    if (!frame.probe_world.valid) continue;
    std::map<int, Vec3> observed;
    for (const TrackedMarker &marker : frame.probe_markers) {
      observed[marker.index] =
          inverseTransformPoint(frame.probe_world, marker.world);
    }
    if (observed.size() == required_count) return observed;
    if (observed.size() > best_observation.size())
      best_observation = std::move(observed);
  }
  return best_observation;
}

std::map<int, Vec3>
firstCompletePhantomMarkersInPhantomFrame(const std::vector<Frame> &frames) {
  // Motive's marker_index values are not persistent marker identities: with a
  // nearly symmetric four-marker rigid body they can be permuted from one
  // frame to the next. Averaging positions by index therefore collapses the
  // rectangle and can make the CAD fit converge to a 90-degree axis flip.
  // Use one complete, simultaneous observation; pairwise geometry then maps
  // its transient indices to the CAD markers without mixing permutations.
  for (const Frame &frame : frames) {
    std::map<int, Vec3> observed;
    for (const TrackedMarker &marker : frame.phantom_markers) {
      observed[marker.index] = inverseTransformPoint(frame.phantom_world, marker.world);
    }
    if (observed.size() >= 4) return observed;
  }
  return {};
}

PhantomMarkerMapping autoMapPhantomMarkersByGeometry(
    const std::vector<DigitalMarker> &cad,
    const std::map<int, Vec3> &tracked,
    int origin_anchor_mocap_index) {
  PhantomMarkerMapping result;
  const size_t n = cad.size();
  if (n < 3 || tracked.size() != n || n > 9) return result;
  std::vector<int> ids;
  std::vector<Vec3> points;
  for (const auto &[id, point] : tracked) {
    ids.push_back(id);
    points.push_back(point);
  }
  std::vector<size_t> permutation(n);
  std::iota(permutation.begin(), permutation.end(), 0);
  size_t cad_origin_anchor = 0;
  for (size_t i = 1; i < n; ++i) {
    if (length(cad[i].stl_m) < length(cad[cad_origin_anchor].stl_m))
      cad_origin_anchor = i;
  }
  std::optional<size_t> tracked_origin_anchor;
  if (origin_anchor_mocap_index > 0) {
    const auto it = std::find(ids.begin(), ids.end(), origin_anchor_mocap_index);
    if (it == ids.end()) return result;
    tracked_origin_anchor = static_cast<size_t>(std::distance(ids.begin(), it));
  }
  struct Candidate { double rmse; std::vector<size_t> permutation; };
  std::vector<Candidate> candidates;
  do {
    if (tracked_origin_anchor &&
        permutation[cad_origin_anchor] != *tracked_origin_anchor)
      continue;
    double sum_sq = 0.0;
    size_t pairs = 0;
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = i + 1; j < n; ++j) {
        const double delta = length(cad[i].stl_m - cad[j].stl_m) -
                             length(points[permutation[i]] - points[permutation[j]]);
        sum_sq += delta * delta;
        ++pairs;
      }
    }
    candidates.push_back({std::sqrt(sum_sq / static_cast<double>(pairs)),
                          permutation});
  } while (std::next_permutation(permutation.begin(), permutation.end()));
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &a, const Candidate &b) { return a.rmse < b.rmse; });
  if (candidates.empty()) return result;
  result.valid = true;
  result.cad_origin_anchor_index = cad[cad_origin_anchor].index;
  result.mocap_origin_anchor_index = origin_anchor_mocap_index;
  result.pair_distance_rmse_m = candidates[0].rmse;
  result.runner_up_rmse_m = candidates.size() > 1 ? candidates[1].rmse
                                                   : candidates[0].rmse;
  // A nearly rectangular four-marker pattern can produce multiple plausible
  // labelings. 0.5 mm is deliberately conservative for accepting identity.
  result.ambiguous = candidates.size() > 1 &&
      result.runner_up_rmse_m - result.pair_distance_rmse_m < 0.0005;
  for (size_t p : candidates[0].permutation) result.mocap_indices.push_back(ids[p]);
  return result;
}

double phantomMappingDistanceRmse(const std::vector<DigitalMarker> &cad,
                                  const std::map<int, Vec3> &tracked,
                                  const std::vector<int> &mapping) {
  if (cad.size() < 2 || mapping.size() != cad.size())
    return std::numeric_limits<double>::quiet_NaN();
  double sum_sq = 0.0;
  size_t pairs = 0;
  for (size_t i = 0; i < cad.size(); ++i) {
    for (size_t j = i + 1; j < cad.size(); ++j) {
      const auto a = tracked.find(mapping[i]);
      const auto b = tracked.find(mapping[j]);
      if (a == tracked.end() || b == tracked.end())
        return std::numeric_limits<double>::quiet_NaN();
      const double delta = length(cad[i].stl_m - cad[j].stl_m) -
                           length(a->second - b->second);
      sum_sq += delta * delta;
      ++pairs;
    }
  }
  return std::sqrt(sum_sq / static_cast<double>(pairs));
}

ProbeMarkerFit fitPhantomMarkersWithKnownMapping(
    const std::vector<DigitalMarker> &cad,
    const std::map<int, Vec3> &tracked,
    const std::vector<int> &mapping) {
  ProbeMarkerFit result;
  if (cad.size() < 3 || mapping.size() != cad.size()) return result;
  Vec3 cad_center{}, tracked_center{};
  std::vector<Vec3> targets;
  targets.reserve(cad.size());
  for (size_t i = 0; i < cad.size(); ++i) {
    const auto it = tracked.find(mapping[i]);
    if (it == tracked.end()) return result;
    cad_center = cad_center + cad[i].stl_m;
    tracked_center = tracked_center + it->second;
    targets.push_back(it->second);
    result.mapping.emplace_back(cad[i].index, mapping[i]);
  }
  cad_center = cad_center / static_cast<float>(cad.size());
  tracked_center = tracked_center / static_cast<float>(cad.size());
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  for (size_t i=0; i<cad.size(); ++i) {
    const Vec3 a = cad[i].stl_m-cad_center, b = targets[i]-tracked_center;
    covariance += Eigen::Vector3d(a.x,a.y,a.z)*Eigen::Vector3d(b.x,b.y,b.z).transpose();
  }
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
  if (!svd.singularValues().allFinite() || svd.singularValues()[1] < 1e-12) return result;
  Eigen::Matrix3d proper = Eigen::Matrix3d::Identity();
  proper(2,2) = (svd.matrixV()*svd.matrixU().transpose()).determinant() < 0 ? -1 : 1;
  const Eigen::Quaterniond q(svd.matrixV()*proper*svd.matrixU().transpose());
  result.rpy_rad = rpyFromQuat({float(q.x()),float(q.y()),float(q.z()),float(q.w())});
  result.translation_m = tracked_center-rotateEuler(cad_center,result.rpy_rad);
  double sum_sq = 0;
  for (size_t i=0;i<cad.size();++i) {
    const double e = length(rotateEuler(cad[i].stl_m,result.rpy_rad)+result.translation_m-targets[i]);
    sum_sq += e*e;
  }
  result.fit_rmse_m = std::sqrt(sum_sq / static_cast<double>(cad.size()));
  result.valid = std::isfinite(result.fit_rmse_m);
  return result;
}

struct MultiFramePhantomFit {
  ProbeMarkerFit fit;
  PhantomMarkerMapping mapping;
  std::map<int, Vec3> mean_markers;
  std::vector<Frame> frames; // Relabelled copies for residual/correction calculations only.
  size_t rejected = 0, duplicates = 0;
  double observation_rmse_m = 0;
};

MultiFramePhantomFit fitPhantomMarkersMultiFrame(
    const std::vector<DigitalMarker> &cad, const std::vector<Frame> &input,
    double limit_m = .003, size_t minimum_frames = 10,
    const std::vector<int> &fixed_order = {}) {
  MultiFramePhantomFit result;
  if (!fixed_order.empty()) {
    if (fixed_order.size()!=cad.size() || std::set<int>(fixed_order.begin(),fixed_order.end()).size()!=cad.size() ||
        std::any_of(fixed_order.begin(),fixed_order.end(),[](int id){return id<=0;}))
      throw std::runtime_error("Phantom marker order must contain distinct positive IDs, one per CAD marker.");
    result.mapping.valid=true;
    result.mapping.mocap_indices=fixed_order;
  }
  if (cad.size()<3 || cad.size()>9) return result;
  std::set<int64_t> stamps;
  std::vector<Vec3> reference;
  std::vector<int> reference_ids = fixed_order;
  std::vector<Frame> candidates;
  for (const auto &source : input) {
    if (!stamps.insert(source.timestamp_ns).second) { ++result.duplicates; continue; }
    if (!source.phantom_world.valid || source.phantom_markers.size()!=cad.size()) {
      ++result.rejected; continue;
    }
    std::set<int> ids;
    std::vector<Vec3> points;
    bool finite = true;
    for (const auto &marker : source.phantom_markers) {
      ids.insert(marker.index);
      const auto point = inverseTransformPoint(source.phantom_world,marker.world);
      finite = finite && std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
      points.push_back(point);
    }
    if (!finite || ids.size()!=cad.size()) { ++result.rejected; continue; }
    if (!fixed_order.empty()) {
      Frame frame=source;
      frame.phantom_markers.clear();
      for (int id:fixed_order) {
        for (size_t i=0;i<source.phantom_markers.size();++i) if (source.phantom_markers[i].index==id) {
          auto marker=source.phantom_markers[i];
          marker.phantom_local=points[i];
          frame.phantom_markers.push_back(marker);
        }
      }
      if (frame.phantom_markers.size()!=cad.size()) {++result.rejected;continue;}
      candidates.push_back(std::move(frame));
      continue; // Explicit IDs are authoritative; never remap them geometrically.
    }
    if (reference.empty()) {
      // Establish a spatial constellation, not CAD identities. A rectangular
      // phantom can have ambiguous CAD labels; re-solving those per frame flips it.
      std::map<int,Vec3> tracked;
      for (size_t i=0;i<points.size();++i) tracked[source.phantom_markers[i].index]=points[i];
      const auto mapping = autoMapPhantomMarkersByGeometry(cad,tracked,0);
      const auto fit = fitPhantomMarkersWithKnownMapping(cad,tracked,mapping.mocap_indices);
      if (!fit.valid || fit.fit_rmse_m>=limit_m) { ++result.rejected; continue; }
      reference=points;
      for (const auto &marker : source.phantom_markers) reference_ids.push_back(marker.index);
    }
    // Match each simultaneous observation to the same RB-local locations.
    // Exhaustive assignment is small (4!); no transient index is averaged blindly.
    std::vector<size_t> perm(points.size()), best;
    std::iota(perm.begin(),perm.end(),0);
    double best_cost=std::numeric_limits<double>::infinity();
    do {
      double cost=0;
      for (size_t i=0;i<points.size();++i) {
        const double d=length(points[perm[i]]-reference[i]); cost+=d*d;
      }
      if (cost<best_cost) {best_cost=cost;best=perm;}
    } while (std::next_permutation(perm.begin(),perm.end()));
    Frame frame=source;
    frame.phantom_markers.clear();
    for (size_t i=0;i<points.size();++i) {
      auto marker=source.phantom_markers[best[i]];
      marker.index=reference_ids[i];
      marker.phantom_local=points[best[i]];
      frame.phantom_markers.push_back(marker);
    }
    candidates.push_back(std::move(frame));
  }
  if (candidates.size()<minimum_frames) return result;
  auto median=[](std::vector<float> v) {
    const size_t middle=v.size()/2;
    std::nth_element(v.begin(),v.begin()+middle,v.end());return v[middle];
  };
  std::vector<Vec3> centers(cad.size());
  for (size_t i=0;i<cad.size();++i) {
    std::vector<float> xs,ys,zs;
    for (const auto &frame:candidates) {
      const auto p=frame.phantom_markers[i].phantom_local;
      xs.push_back(p.x);ys.push_back(p.y);zs.push_back(p.z);
    }
    centers[i]={median(xs),median(ys),median(zs)};
  }
  std::vector<Eigen::Vector3d> sums(cad.size(),Eigen::Vector3d::Zero());
  for (auto &frame:candidates) {
    bool keep=true;
    for (size_t i=0;i<cad.size();++i)
      if (length(frame.phantom_markers[i].phantom_local-centers[i])>limit_m) keep=false;
    if (!keep) {++result.rejected;continue;}
    for (size_t i=0;i<cad.size();++i) {
      const auto p=frame.phantom_markers[i].phantom_local;
      sums[i]+=Eigen::Vector3d(p.x,p.y,p.z);
    }
    result.frames.push_back(std::move(frame));
  }
  if (result.frames.size()<minimum_frames) return result;
  for (size_t i=0;i<cad.size();++i) {
    const auto p=(sums[i]/double(result.frames.size())).eval();
    result.mean_markers[reference_ids[i]]={float(p.x()),float(p.y()),float(p.z())};
  }
  if (fixed_order.empty()) result.mapping=autoMapPhantomMarkersByGeometry(cad,result.mean_markers,0);
  else result.mapping.pair_distance_rmse_m=phantomMappingDistanceRmse(cad,result.mean_markers,fixed_order);
  result.fit=fitPhantomMarkersWithKnownMapping(cad,result.mean_markers,result.mapping.mocap_indices);
  if (!result.fit.valid) return result;
  double sum_sq=0;
  for (const auto &frame:result.frames) for (size_t i=0;i<cad.size();++i) {
    const int id=result.mapping.mocap_indices[i];
    for (const auto &marker:frame.phantom_markers) if (marker.index==id) {
      const double d=length(rotateEuler(cad[i].stl_m,result.fit.rpy_rad)+result.fit.translation_m-marker.phantom_local);
      sum_sq+=d*d;
    }
  }
  result.observation_rmse_m=std::sqrt(sum_sq/(result.frames.size()*cad.size()));
  result.fit.valid=result.fit.fit_rmse_m<limit_m && result.observation_rmse_m<limit_m;
  return result;
}

ProbeMarkerFit fitProbeMarkersByDistanceSignature(
    const std::vector<Vec3> &cad_markers,
    const std::map<int, Vec3> &tracked_by_index,
    double max_fit_rmse_m = 0.0012) {
  ProbeMarkerFit result;
  const size_t n = cad_markers.size();
  if (n < 3 || tracked_by_index.size() != n || n > 20) {
    return result;
  }
  std::vector<int> tracked_indices;
  std::vector<Vec3> tracked;
  for (const auto &[index, point] : tracked_by_index) {
    tracked_indices.push_back(index);
    tracked.push_back(point);
  }
  auto signatures = [](const std::vector<Vec3> &points) {
    std::vector<std::vector<double>> out(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
      for (size_t j = 0; j < points.size(); ++j) {
        if (i != j) out[i].push_back(length(points[i] - points[j]));
      }
      std::sort(out[i].begin(), out[i].end());
    }
    return out;
  };
  const auto cad_sig = signatures(cad_markers);
  const auto tracked_sig = signatures(tracked);
  std::vector<std::vector<double>> cost(n, std::vector<double>(n, 0.0));
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      for (size_t k = 0; k + 1 < n; ++k) {
        const double d = cad_sig[i][k] - tracked_sig[j][k];
        cost[i][j] += d * d;
      }
    }
  }

  const size_t states = size_t{1} << n;
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> dp(states, inf);
  std::vector<int> parent_choice(states, -1);
  std::vector<size_t> parent_mask(states, 0);
  dp[0] = 0.0;
  for (size_t mask = 0; mask < states; ++mask) {
    const size_t cad_i = static_cast<size_t>(__builtin_popcountll(mask));
    if (cad_i >= n || !std::isfinite(dp[mask])) continue;
    for (size_t tracked_i = 0; tracked_i < n; ++tracked_i) {
      if (mask & (size_t{1} << tracked_i)) continue;
      const size_t next = mask | (size_t{1} << tracked_i);
      const double candidate = dp[mask] + cost[cad_i][tracked_i];
      if (candidate < dp[next]) {
        dp[next] = candidate;
        parent_choice[next] = static_cast<int>(tracked_i);
        parent_mask[next] = mask;
      }
    }
  }
  std::vector<size_t> assignment(n, 0);
  size_t mask = states - 1;
  for (size_t cad_i = n; cad_i-- > 0;) {
    if (parent_choice[mask] < 0) return result;
    assignment[cad_i] = static_cast<size_t>(parent_choice[mask]);
    mask = parent_mask[mask];
  }
  result.signature_rmse_m =
      std::sqrt(dp.back() / static_cast<double>(n * (n - 1)));

  Vec3 cad_center{};
  Vec3 tracked_center{};
  for (size_t i = 0; i < n; ++i) {
    cad_center = cad_center + cad_markers[i];
    tracked_center = tracked_center + tracked[assignment[i]];
    result.mapping.emplace_back(static_cast<int>(i + 1),
                                tracked_indices[assignment[i]]);
  }
  cad_center = cad_center / static_cast<float>(n);
  tracked_center = tracked_center / static_cast<float>(n);
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  for (size_t i = 0; i < n; ++i) {
    const Vec3 a = cad_markers[i] - cad_center;
    const Vec3 b = tracked[assignment[i]] - tracked_center;
    covariance += Eigen::Vector3d(a.x,a.y,a.z) * Eigen::Vector3d(b.x,b.y,b.z).transpose();
  }
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
  if (!svd.singularValues().allFinite() || svd.singularValues()[1] < 1e-12)
    return result;  // Collinear/coincident markers cannot determine orientation.
  Eigen::Matrix3d proper = Eigen::Matrix3d::Identity();
  proper(2,2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0 ? -1 : 1;
  const Eigen::Quaterniond q(svd.matrixV() * proper * svd.matrixU().transpose());
  result.rpy_rad = rpyFromQuat({float(q.x()), float(q.y()), float(q.z()), float(q.w())});
  result.translation_m = tracked_center - rotateEuler(cad_center, result.rpy_rad);
  double sum_sq = 0;
  for (size_t i = 0; i < n; ++i) {
    const double residual = length(rotateEuler(cad_markers[i], result.rpy_rad) +
                                   result.translation_m - tracked[assignment[i]]);
    sum_sq += residual * residual;
  }
  result.fit_rmse_m = std::sqrt(sum_sq / n);
  result.valid = std::isfinite(result.fit_rmse_m) && result.fit_rmse_m < max_fit_rmse_m;

  return result;
}

struct MultiFrameProbeFit {
  ProbeMarkerFit fit;
  std::map<int, Vec3> mean_markers; // Keys are the first accepted frame's display indices.
  size_t used = 0, rejected = 0, duplicates = 0;
  size_t complete = 0, invalid = 0, rigid_rejected = 0;
  std::map<int, Vec3> preview_markers;
  ProbeMarkerFit preview_fit; // Best complete observation, never an accepted calibration.
  double best_frame_rmse_m = std::numeric_limits<double>::infinity();
  double observation_rmse_m = std::numeric_limits<double>::quiet_NaN();
};

MultiFrameProbeFit fitProbeMarkersMultiFrame(const std::vector<Vec3> &cad,
                                            const std::vector<Frame> &frames,
                                            double limit_m, size_t minimum_frames = 10) {
  MultiFrameProbeFit result;
  std::set<int64_t> timestamps;
  std::vector<std::vector<Vec3>> observations;
  std::vector<std::pair<int,int>> display_mapping;
  for (const Frame &frame : frames) {
    if (!timestamps.insert(frame.timestamp_ns).second) { ++result.duplicates; continue; }
    std::map<int, Vec3> tracked;
    bool finite = frame.probe_world.valid;
    for (const auto &marker : frame.probe_markers) {
      const Vec3 point = inverseTransformPoint(frame.probe_world, marker.world);
      finite = finite && std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
      tracked[marker.index] = point;
    }
    if (!finite || frame.probe_markers.size() != cad.size() || tracked.size() != cad.size()) {
      ++result.rejected; ++result.invalid; continue;
    }
    ++result.complete;
    // Indices can change on every frame: solve identity BEFORE any averaging.
    const auto fit = fitProbeMarkersByDistanceSignature(cad, tracked, std::numeric_limits<double>::infinity());
    if (fit.valid && fit.fit_rmse_m < result.best_frame_rmse_m) {
      result.best_frame_rmse_m = fit.fit_rmse_m;
      result.preview_fit = fit;
      result.preview_markers = tracked;
    }
    if (!fit.valid || fit.fit_rmse_m >= limit_m) {
      ++result.rejected; ++result.rigid_rejected; continue;
    }
    if (display_mapping.empty()) display_mapping = fit.mapping;
    std::vector<Vec3> ordered(cad.size());
    for (const auto &[cad_index, tracked_index] : fit.mapping)
      ordered[cad_index-1] = tracked.at(tracked_index);
    observations.push_back(std::move(ordered));
  }
  if (observations.size() < minimum_frames) return result;
  // Reject gross temporal outliers in RB-local coordinates, including whole-cloud jumps.
  std::vector<Vec3> medians(cad.size());
  auto median = [](std::vector<float> values) {
    const size_t mid = values.size()/2;
    std::nth_element(values.begin(), values.begin()+mid, values.end());
    return values[mid];
  };
  for (size_t i=0; i<cad.size(); ++i) {
    std::vector<float> xs,ys,zs;
    for (const auto &obs : observations) { xs.push_back(obs[i].x); ys.push_back(obs[i].y); zs.push_back(obs[i].z); }
    medians[i] = {median(xs),median(ys),median(zs)};
  }
  std::vector<const std::vector<Vec3> *> accepted;
  std::vector<Eigen::Vector3d> sums(cad.size(), Eigen::Vector3d::Zero());
  for (const auto &obs : observations) {
    bool keep = true;
    for (size_t i=0; i<cad.size(); ++i)
      if (length(obs[i]-medians[i]) > limit_m) keep = false;
    if (!keep) { ++result.rejected; continue; }
    accepted.push_back(&obs);
    for (size_t i=0; i<cad.size(); ++i) sums[i] += Eigen::Vector3d(obs[i].x,obs[i].y,obs[i].z);
  }
  result.used = accepted.size();
  if (result.used < minimum_frames) return result;
  for (const auto &[cad_index, display_index] : display_mapping) {
    const auto mean = (sums[cad_index-1] / double(result.used)).eval();
    result.mean_markers[display_index] = {float(mean.x()),float(mean.y()),float(mean.z())};
  }
  result.fit = fitProbeMarkersByDistanceSignature(cad, result.mean_markers, limit_m);
  if (!result.fit.valid) return result;
  double sum_sq = 0;
  for (const auto *obs : accepted) for (size_t i=0; i<cad.size(); ++i) {
    const double residual = length(rotateEuler(cad[i], result.fit.rpy_rad) + result.fit.translation_m - (*obs)[i]);
    sum_sq += residual*residual;
  }
  result.observation_rmse_m = std::sqrt(sum_sq / (result.used*cad.size()));
  result.fit.valid = result.observation_rmse_m < limit_m;
  return result;
}

// Camera STL and x/y/z_blender_units share the original mesh frame, in metres.
// The export's x/y/z_meters fields are incorrectly scaled; never use them.
void fitCameraCads(const std::vector<Frame> &frames, const std::string &root,
                   const std::string &selected = "", bool correct = false, bool save = false) {
  for (size_t index = 0; index < camera_cads.size(); ++index) {
    auto &camera = camera_cads[index];
    camera = CameraCad{};
    if (!selected.empty() && selected != physicalCameraKey(index)) continue;
    camera.name = index == 0 ? (first_camera_is_d405 ? "D405" : "D415") : "D435if";
    std::vector<Frame> observations;
    for (const auto &frame : frames) {
      const auto &obs = frame.cameras[index];
      if (!obs.rigid_body_name.empty()) camera.ids.insert(obs.rigid_body_name);
      Frame proxy;
      proxy.timestamp_ns = frame.timestamp_ns;
      proxy.probe_world = obs.world;
      proxy.probe_markers = obs.markers;
      observations.push_back(std::move(proxy));
    }
    camera.present = !camera.ids.empty();
    if (!camera.present) continue;
    // CSV camera columns carry the association captured by the logger.
    if (camera.ids.size()!=1) {
      camera.error = "mixed rigid-body IDs in one camera stream";
      continue;
    }
    const auto directory = std::filesystem::path(root).parent_path() /
        "ros2_ws/src/realsense_dual_camera/models/optitrack" / physicalCameraKey(index);
    const std::string stem = "camera_" + physicalCameraKey(index).substr(1);
    const auto corrected_path = directory / (stem + "_frames_corrected.csv");
    const auto source_path = !correct && std::filesystem::exists(corrected_path)
        ? corrected_path : directory / (stem + "_frames.csv");
    std::ifstream input(source_path);
    std::string line;
    if (!std::getline(input,line)) { camera.error = "missing camera CAD marker CSV"; continue; }
    const auto header = headerMap(splitCsvLine(line));
    while (std::getline(input,line)) {
      if (line.empty()) continue;
      const auto row = splitCsvLine(line);
      const float nan = std::numeric_limits<float>::quiet_NaN();
      Vec3 point{toFloat(getField(row,header,"x_blender_units"),nan),
                 toFloat(getField(row,header,"y_blender_units"),nan),
                 toFloat(getField(row,header,"z_blender_units"),nan)};
      if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
        camera.error = "invalid camera CAD marker coordinates"; break;
      }
      camera.markers.push_back(point);
      camera.marker_names.push_back(getField(row,header,"name"));
    }
    if (!camera.error.empty()) continue;
    if (camera.markers.size() != 3) { camera.error = "expected three CAD markers"; continue; }
    auto result = fitProbeMarkersMultiFrame(camera.markers, observations, .003, 10);
    if (correct && result.fit.valid) {
      const double before = result.observation_rmse_m;
      const auto q = quatFromRpy(result.fit.rpy_rad);
      const Quat inverse_q{-q.x,-q.y,-q.z,q.w};
      for (const auto &[cad, tracked] : result.fit.mapping)
        camera.markers.at(cad-1) = rotate(inverse_q, result.mean_markers.at(tracked) - result.fit.translation_m);
      result = fitProbeMarkersMultiFrame(camera.markers, observations, .003, 10);
      if (!result.fit.valid) { camera.error = "Corrected camera geometry failed validation"; continue; }
      std::cout << camera.name << " marker correction: " << before*1000 << " -> "
                << result.observation_rmse_m*1000 << " mm on the SAME samples (not independent validation).\n";
      if (save) {
        const auto temporary = corrected_path.string()+".tmp";
        std::ofstream out(temporary);
        out << "name,x_blender_units,y_blender_units,z_blender_units\n" << std::setprecision(10);
        for (size_t j=0;j<camera.markers.size();++j) {
          const auto &v=camera.markers[j];
          out << camera.marker_names[j] << ',' << v.x << ',' << v.y << ',' << v.z << '\n';
        }
        out.close();
        if (!out) throw std::runtime_error("Cannot save corrected camera geometry");
        std::filesystem::rename(temporary,corrected_path);
        std::cout << "Saved corrected camera markers: " << corrected_path << '\n';
      }
    }
    camera.fit = result.fit;
    camera.used = result.used; camera.rejected = result.rejected; camera.duplicates = result.duplicates;
    camera.observation_rmse = result.observation_rmse_m;
    if (!camera.fit.valid) { camera.error = "fit rejected (need >=10 distinct frames and RMSE <3 mm)"; continue; }
    const auto mesh_path = index == 0 ? directory/(stem+"_rigid_body.stl")
        : directory.parent_path()/"d435if/camera_435if_rigid_body_10.stl";
    if (!loadStl(mesh_path.string(),camera.mesh,camera.error)) continue;
    if (index == 0 && first_camera_is_d405) {
      // The approved printable assembly is in millimetres. Viewer fits are in metres.
      for (auto &v : camera.mesh.vertices) v = v * .001f;
      camera.mesh.min = camera.mesh.min * .001f;
      camera.mesh.max = camera.mesh.max * .001f;
    }
  }
}

void loadCameraOpticalCalibration(const std::string& path) {
  // Never retain optical transforms from an earlier session or partial document.
  for(auto& camera : camera_cads) {
    camera.calibrated_optical = Pose{};
    camera.calibrated_ir = Pose{};
    camera.nominal_optical = false;
    camera.ir_in_world = true;
    camera.ir_calibration_status = "No optional IR calibration saved in this session.";
    camera.optical_frame.clear();
    camera.optical_in_world = false;
    camera.require_live_tracking = false;
  }
  if(!std::filesystem::exists(path)) {
    std::cerr << "Camera optical calibration unavailable: " << path
              << "; no external calibration substituted.\n";
    return;
  }
  const auto document=YAML::LoadFile(path);
  if(document["convention"].as<std::string>()!="parent_T_child; translation in metres; quaternion xyzw")
    throw std::runtime_error("Unsupported camera calibration convention");
  for(size_t i=0;i<camera_cads.size();++i) {
    auto& camera=camera_cads[i];const std::string key=physicalCameraKey(i);
    const auto entry=document["cameras"][key];if(!entry || !entry["reference_frame"]) continue;
    const auto frame=entry["reference_frame"].as<std::string>();
    if(frame!=key+"_depth_optical_frame") continue; // CAD link estimates are not optical calibrations.
    const bool marker_bound=static_cast<bool>(entry["marker_binding"]);
    const bool in_world=entry["calibration_mode"] && entry["calibration_mode"].as<std::string>()=="fixed_world";
    if(marker_bound && in_world)
      throw std::runtime_error("Marker-bound camera calibration cannot use a fixed world pose");
    camera.require_live_tracking=marker_bound;
    if(in_world && (!entry["parent_frame"] || entry["parent_frame"].as<std::string>()!="map"))
      throw std::runtime_error("Fixed camera calibration must use raw OptiTrack map frame");
    if (key == "d405" && entry["calibration_mode"].as<std::string>("") == "factory_only") {
      // The SDK relates the imagers. CAD and the tracked markers locate them in the world.
      if (camera.fit.valid && camera.error.empty()) {
        const auto rb_q_mesh = quatFromRpy(camera.fit.rpy_rad);
        camera.calibrated_optical = {true,
          camera.fit.translation_m + rotate(rb_q_mesh, {.009f, 0, -.0038f}),
          multiply(rb_q_mesh, {0, 0, 1, 0})};
        camera.nominal_optical = true;
        camera.optical_frame = frame;
      }
    } else {
      const auto transform=entry[in_world ? "world_T_reference_frame" : "rigid_body_T_reference_frame"];
      const auto t=transform["translation_m"].as<std::vector<float>>();
      const auto q=transform["quaternion_xyzw"].as<std::vector<float>>();
      if(t.size()!=3 || q.size()!=4) throw std::runtime_error("Invalid optical calibration dimensions");
      for(float x:t) if(!std::isfinite(x)) throw std::runtime_error("Invalid optical translation");
      double norm=0;for(float x:q) norm+=x*x;
      if(!std::isfinite(norm) || std::abs(norm-1)>.02) throw std::runtime_error("Invalid optical quaternion");
      camera.calibrated_optical.p={t[0],t[1],t[2]};camera.calibrated_optical.q={q[0],q[1],q[2],q[3]};
      camera.calibrated_optical.valid=true;camera.optical_frame=frame;camera.optical_in_world=in_world;
      camera.nominal_optical = entry["calibration_mode"].as<std::string>("") == "cad_factory";
    }
    // An optional IR result is isolated from the required RGB calibration.
    if(const auto ir=entry["optional_ir_calibration"]) {
      try {
        const auto mode=ir["calibration_mode"].as<std::string>();
        const bool ir_world=mode=="fixed_world";
        if(ir["camera_serial"].as<std::string>()!=entry["camera_serial"].as<std::string>() ||
           ir["reference_frame"].as<std::string>()!=frame ||
           ir["source_sensor_frame"].as<std::string>()!=key+"_infra1_optical_frame" ||
           (mode!="fixed_world" && mode!="tracked_camera") ||
           (ir_world && ir["parent_frame"].as<std::string>()!="map") ||
           (!ir_world && (!ir["marker_binding"] ||
             ir["rigid_body_name"].as<std::string>()!=entry["rigid_body_name"].as<std::string>())))
          throw std::runtime_error("incompatible IR identity or frames");
        const auto value=ir[ir_world ? "world_T_reference_frame" : "rigid_body_T_reference_frame"];
        const auto it=value["translation_m"].as<std::vector<float>>();
        const auto iq=value["quaternion_xyzw"].as<std::vector<float>>();
        if(it.size()!=3 || iq.size()!=4) throw std::runtime_error("invalid IR transform dimensions");
        for(float x:it) if(!std::isfinite(x)) throw std::runtime_error("invalid IR translation");
        double inorm=0;for(float x:iq) inorm+=x*x;
        if(!std::isfinite(inorm) || std::abs(inorm-1)>.02) throw std::runtime_error("invalid IR quaternion");
        camera.calibrated_ir={true,{it[0],it[1],it[2]},normalize({iq[0],iq[1],iq[2],iq[3]})};
        camera.ir_in_world=ir_world;
        camera.ir_calibration_status=ir_world
            ? "IR: fixed world pose; valid while camera and OptiTrack origin remain unchanged."
            : "IR: local camera mount; follows recorded OptiTrack camera pose.";
      } catch(const std::exception &error) {
        camera.ir_calibration_status=std::string("Optional IR calibration unavailable: ")+error.what();
        std::cerr<<key<<": "<<camera.ir_calibration_status<<"; RGB retained.\n";
      }
    }
    std::cout<<key<<" calibrated optical frame loaded: "<<path<<" (CSV camera identity, independent of streaming ID)\n";
  }
}

#include "session_cameras.hpp"

void printCameraFits() {
  for (const auto &camera : camera_cads) {
    if (!camera.present) continue;
    std::cout << camera.name << " camera | rigid body";
    for (const auto &id : camera.ids) std::cout << " " << id;
    std::cout << " | " << (camera.fit.valid && camera.error.empty() ? "OK" : "REJECTED")
              << " | " << camera.used << " frames used, " << camera.rejected
              << " rejected, " << camera.duplicates << " duplicates\n";
    if (!camera.error.empty()) std::cout << "  " << camera.error << "\n";
    if (!camera.fit.valid) continue;
    std::cout << "  Multi-frame marker RMSE: " << camera.observation_rmse*1000
              << " mm; mean-geometry fit: " << camera.fit.fit_rmse_m*1000 << " mm\n";
    std::cout << "  First accepted marker mapping (indices may change per frame):";
    for (const auto &[cad,tracked] : camera.fit.mapping)
      std::cout << " " << camera.marker_names.at(cad-1) << "->" << tracked;
    const auto &t = camera.fit.translation_m; const auto q = quatFromRpy(camera.fit.rpy_rad);
    const auto precision = std::cout.precision();
    std::cout << std::setprecision(6) << "\n  RB_T_CAD_mesh translation [m]: " << t.x << ", " << t.y << ", " << t.z
              << "; quaternion xyzw: " << q.x << ", " << q.y << ", " << q.z << ", " << q.w
              << "\n  Camera fit is saved only with --save.\n";
    std::cout.precision(precision);
  }
}

bool saveCameraFits(const std::string &output, const std::string &root,
                    const std::string &source_csv, std::string &error) {
  try {
    const std::filesystem::path target(output);
    if (target.string().find("mounting_baseline") != std::string::npos)
      throw std::runtime_error("refusing to overwrite protected mounting baseline");
    YAML::Node document = std::filesystem::exists(target) ? YAML::LoadFile(output) : YAML::Node(YAML::NodeType::Map);
    const auto geometry_path = std::filesystem::path(root).parent_path() /
        "ros2_ws/src/realsense_dual_camera/models/optitrack/marker_centers_in_camera_link.yaml";
    const auto geometry = YAML::LoadFile(geometry_path.string());
    const auto rpy = geometry["derivation"]["mesh_to_link_rpy_rad"].as<std::vector<float>>();
    if (rpy.size()!=3) throw std::runtime_error("invalid mesh-to-link rotation");
    const Quat link_q_mesh = quatFromRpy({rpy[0],rpy[1],rpy[2]});
    const Quat mesh_q_link{-link_q_mesh.x,-link_q_mesh.y,-link_q_mesh.z,link_q_mesh.w};
    document["schema_version"]=1;
    document["convention"]="parent_T_child; translation in metres; quaternion xyzw";
    for (size_t i=0;i<camera_cads.size();++i) {
      const auto &camera=camera_cads[i];
      if (!camera.present) continue;
      if (!camera.fit.valid || !camera.error.empty()) throw std::runtime_error(camera.name+": rejected camera fit");
      const std::string key=physicalCameraKey(i);
      const auto t=geometry["cameras"][key]["mesh_to_link_translation_m"].as<std::vector<float>>();
      if (t.size()!=3) throw std::runtime_error("invalid mesh-to-link translation");
      // RB_T_link = RB_T_mesh * inverse(link_T_mesh).
      const Quat rb_q_link=multiply(quatFromRpy(camera.fit.rpy_rad),mesh_q_link);
      const Vec3 rb_t_link=camera.fit.translation_m-rotate(rb_q_link,{t[0],t[1],t[2]});
      YAML::Node entry;
      entry["rigid_body_name"]=*camera.ids.begin();
      entry["source_csv_prefix"]=key;
      entry["source_csv"]=std::filesystem::absolute(source_csv).string();
      entry["reference_frame"]=key+"_link";
      entry["rigid_body_T_reference_frame"]["translation_m"]=std::vector<double>{rb_t_link.x,rb_t_link.y,rb_t_link.z};
      entry["rigid_body_T_reference_frame"]["quaternion_xyzw"]=std::vector<double>{rb_q_link.x,rb_q_link.y,rb_q_link.z,rb_q_link.w};
      entry["samples"]["accepted"]=camera.used;
      entry["samples"]["rejected"]=camera.rejected;
      entry["marker_fit_rmse_mm"]["mean"]=camera.observation_rmse*1000;
      entry["marker_mapping_note"]="First accepted frame; OptiTrack marker indices may change between frames/captures.";
      for (const auto &[cad,tracked]:camera.fit.mapping)
        entry["marker_correspondence"][camera.marker_names.at(cad-1)]=tracked;
      // CAD fitting must not replace an independently calibrated optical transform.
      if(document["cameras"][key]["calibration_method"])
        document["cameras"][key]["cad_mounting_estimate"]=entry;
      else document["cameras"][key]=entry;
    }
    std::filesystem::create_directories(std::filesystem::absolute(target).parent_path());
    const auto temporary=target.string()+".tmp";
    std::ofstream stream(temporary);
    YAML::Emitter emitter;
    for (auto camera : document["cameras"])
      if (camera.second["rigid_body_name"])
        camera.second["rigid_body_name"].SetTag("tag:yaml.org,2002:str");
    emitter << document;
    stream << emitter.c_str() << "\n"; stream.close();
    if (!stream) throw std::runtime_error("cannot write camera calibration");
    std::filesystem::rename(temporary,target);
    return true;
  } catch (const std::exception &e) { error=e.what(); return false; }
}

bool saveCorrectedProbeMarkerFrames(
    const std::string &source_csv, const std::vector<Vec3> &cad_markers,
    const std::map<int, Vec3> &tracked_by_index,
    const ProbeMarkerFit &fit, std::string &message, size_t observation_count = 1,
    const std::string &output_base = "") {
  if (!fit.valid || fit.mapping.size() != cad_markers.size()) {
    message = "Cannot save corrected marker frames without a valid full fit.";
    return false;
  }
  const Quat fit_q = normalize(quatFromRpy(fit.rpy_rad));
  const Quat inverse_fit{-fit_q.x, -fit_q.y, -fit_q.z, fit_q.w};
  std::vector<Vec3> corrected;
  corrected.reserve(fit.mapping.size());
  for (const auto &[cad_index, mocap_index] : fit.mapping) {
    const auto tracked = tracked_by_index.find(mocap_index);
    if (cad_index != static_cast<int>(corrected.size() + 1) ||
        tracked == tracked_by_index.end()) {
      message = "Invalid CAD/OptiTrack marker mapping while saving corrections.";
      return false;
    }
    corrected.push_back(
        rotate(inverse_fit, tracked->second - fit.translation_m));
  }

  const std::filesystem::path source(output_base.empty() ? source_csv : output_base);
  if (source.string().find("mounting_baseline") != std::string::npos) {
    message = "Refusing to overwrite protected mounting baseline";
    return false;
  }
  std::string stem = source.stem().string();
  const std::string corrected_suffix = "_corrected";
  if (stem.size() >= corrected_suffix.size() &&
      stem.compare(stem.size() - corrected_suffix.size(),
                   corrected_suffix.size(), corrected_suffix) == 0) {
    stem.resize(stem.size() - corrected_suffix.size());
  }
  const std::filesystem::path csv_path =
      source.parent_path() / (stem + "_corrected.csv");
  const std::filesystem::path json_path =
      source.parent_path() / (stem + "_corrected.json");
  std::ofstream csv(csv_path);
  if (!csv) {
    message = "Could not write " + csv_path.string();
    return false;
  }
  csv << "name,center_definition,x_blender_units,y_blender_units,z_blender_units,"
         "x_meters,y_meters,z_meters,x_millimeters,y_millimeters,z_millimeters,"
         "roll_x_radians,pitch_y_radians,yaw_z_radians,qx,qy,qz,qw,"
         "m00,m01,m02,m03,m10,m11,m12,m13,m20,m21,m22,m23,m30,m31,m32,m33\n";
  csv << std::setprecision(12);
  for (size_t i = 0; i < corrected.size(); ++i) {
    const Vec3 &p = corrected[i];
    const Vec3 mm = p * 1000.0f;
    csv << "marker" << i + 1
        << ",OptiTrack multi-frame mean corrected marker center expressed in probe CAD frame,"
        << mm.x << ',' << mm.y << ',' << mm.z << ','
        << p.x << ',' << p.y << ',' << p.z << ','
        << mm.x << ',' << mm.y << ',' << mm.z
        << ",0,0,0,0,0,0,1,1,0,0," << p.x
        << ",0,1,0," << p.y << ",0,0,1," << p.z << ",0,0,0,1\n";
  }
  csv.close();

  std::ofstream json(json_path);
  if (!json) {
    message = "Could not write " + json_path.string();
    return false;
  }
  json << std::setprecision(12)
       << "{\n  \"description\": \"Probe marker centers corrected from multi-frame mean "
          "OptiTrack samples; coordinates remain in the original CAD frame.\",\n"
       << "  \"source_csv\": \"" << source.filename().string() << "\",\n"
       << "  \"rigid_fit_rmse_mm\": " << fit.fit_rmse_m * 1000.0 << ",\n"
       << "  \"frame_count\": " << observation_count << ",\n"
       << "  \"frames\": [\n";
  for (size_t i = 0; i < corrected.size(); ++i) {
    const Vec3 &p = corrected[i];
    json << "    {\"name\": \"marker" << i + 1
         << "\", \"position_meters\": [" << p.x << ", " << p.y << ", "
         << p.z << "]}" << (i + 1 == corrected.size() ? "\n" : ",\n");
  }
  json << "  ]\n}\n";
  const ProbeMarkerFit corrected_fit = fitProbeMarkersByDistanceSignature(
      corrected, tracked_by_index, 0.003);
  message = "Saved corrected probe marker frames:\n  " + csv_path.string() +
            "\n  " + json_path.string() +
            "\nPost-correction distance-signature RMSE [mm]: " +
            std::to_string(corrected_fit.signature_rmse_m * 1000.0) +
            "\nPost-correction rigid-fit RMSE [mm]: " +
            std::to_string(corrected_fit.fit_rmse_m * 1000.0);
  return true;
}

Vec3 closestPointOnTriangle(const Vec3 &p, const Vec3 &a, const Vec3 &b,
                            const Vec3 &c) {
  const Vec3 ab = b - a;
  const Vec3 ac = c - a;
  const Vec3 ap = p - a;
  const float d1 = dot(ab, ap);
  const float d2 = dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    return a;
  }

  const Vec3 bp = p - b;
  const float d3 = dot(ab, bp);
  const float d4 = dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    return b;
  }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / (d1 - d3);
    return a + ab * v;
  }

  const Vec3 cp = p - c;
  const float d5 = dot(ab, cp);
  const float d6 = dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    return c;
  }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / (d2 - d6);
    return a + ac * w;
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return b + (c - b) * w;
  }

  const float denom = 1.0f / (va + vb + vc);
  const float v = vb * denom;
  const float w = vc * denom;
  return a + ab * v + ac * w;
}

float nearestProbeSurfaceDistance(const Mesh &mesh, const Vec3 &marker,
                                  const Vec3 &rpy, const Vec3 &offset,
                                  float stl_scale, int max_triangles,
                                  size_t *sampled = nullptr) {
  const size_t tri_count = mesh.vertices.size() / 3;
  if (tri_count == 0) {
    return 0.0f;
  }
  const size_t stride =
      max_triangles > 0 && tri_count > static_cast<size_t>(max_triangles)
          ? (tri_count + static_cast<size_t>(max_triangles) - 1) /
                static_cast<size_t>(max_triangles)
          : 1;
  float best_sq = std::numeric_limits<float>::max();
  size_t used = 0;
  for (size_t tri = 0; tri < tri_count; tri += stride) {
    const Vec3 a =
        rotateEuler(mesh.vertices[tri * 3 + 0] * stl_scale, rpy) + offset;
    const Vec3 b =
        rotateEuler(mesh.vertices[tri * 3 + 1] * stl_scale, rpy) + offset;
    const Vec3 c =
        rotateEuler(mesh.vertices[tri * 3 + 2] * stl_scale, rpy) + offset;
    const Vec3 closest = closestPointOnTriangle(marker, a, b, c);
    const float d2 = dot(marker - closest, marker - closest);
    if (d2 < best_sq) {
      best_sq = d2;
    }
    ++used;
  }
  if (sampled) {
    *sampled = used;
  }
  return std::sqrt(best_sq);
}

ProbeSurfaceFitReport evaluateProbeSurfaceFit(
    const Mesh &mesh, const std::vector<Vec3> &markers, const Vec3 &rpy,
    const Vec3 &offset, const Vec3 &raw_tip, const Vec3 &raw_center,
    const Vec3 &target_tip, const Vec3 &target_center,
    const SceneOptions &options) {
  ProbeSurfaceFitReport report;
  if (!mesh.valid || markers.empty()) {
    return report;
  }
  double sum = 0.0;
  double sum_sq = 0.0;
  double max_err = 0.0;
  double sum_distance = 0.0;
  size_t sampled = 0;
  for (const Vec3 &marker : markers) {
    size_t used = 0;
    const float distance = nearestProbeSurfaceDistance(
        mesh, marker, rpy, offset,
        options.probe_stl_scale,
        options.probe_stl_marker_surface_max_triangles, &used);
    sampled = std::max(sampled, used);
    const double err =
        static_cast<double>(distance - options.probe_stl_marker_surface_offset_m);
    sum += err;
    sum_sq += err * err;
    max_err = std::max(max_err, std::abs(err));
    sum_distance += distance;
  }
  const Vec3 tip = rotateEuler(raw_tip, rpy) + offset;
  const Vec3 center = rotateEuler(raw_center, rpy) + offset;
  report.valid = true;
  report.markers = markers.size();
  report.sampled_triangles = sampled;
  report.mean_surface_error_m = sum / static_cast<double>(markers.size());
  report.rmse_surface_error_m =
      std::sqrt(sum_sq / static_cast<double>(markers.size()));
  report.max_surface_error_m = max_err;
  report.mean_marker_distance_m =
      sum_distance / static_cast<double>(markers.size());
  report.tip_error_m = length(tip - target_tip);
  report.center_error_m = length(center - target_center);
  return report;
}

double probeSurfaceFitCost(const ProbeSurfaceFitReport &report,
                           const SceneOptions &options) {
  if (!report.valid) {
    return std::numeric_limits<double>::max();
  }
  const double s = report.rmse_surface_error_m *
                   options.probe_stl_marker_surface_weight;
  const double t = report.tip_error_m *
                   options.probe_stl_marker_surface_tip_weight;
  const double c = report.center_error_m *
                   options.probe_stl_marker_surface_center_weight;
  return s * s + t * t + c * c;
}

double probeSurfaceOnlyCost(const ProbeSurfaceFitReport &report,
                            const SceneOptions &options) {
  if (!report.valid) {
    return std::numeric_limits<double>::max();
  }
  const double s = report.rmse_surface_error_m *
                   options.probe_stl_marker_surface_weight;
  return s * s;
}

ProbeSurfaceFitReport fitProbeSurfaceOffset(
    const Mesh &mesh, const std::vector<Vec3> &markers, const Vec3 &raw_tip,
    const Vec3 &raw_center, const Vec3 &target_tip,
    const Vec3 &target_center, SceneOptions &options) {
  Vec3 rpy = options.probe_stl_rpy_probe;
  auto offsetForRpy = [&](const Vec3 &candidate_rpy) {
    if (options.probe_stl_marker_surface_rotate_about_centroid) {
      return target_tip - rotateEuler(raw_tip, candidate_rpy);
    }
    return target_tip - rotateEuler(raw_tip, candidate_rpy);
  };
  Vec3 offset = offsetForRpy(rpy);
  ProbeSurfaceFitReport best = evaluateProbeSurfaceFit(
      mesh, markers, rpy, offset, raw_tip, raw_center, target_tip,
      target_center, options);
  double best_cost = options.probe_stl_marker_surface_rotate_about_centroid
                         ? probeSurfaceOnlyCost(best, options)
                         : probeSurfaceFitCost(best, options);
  if (options.probe_stl_marker_surface_yaw_y_only) {
    constexpr float kPi = 3.14159265358979323846f;
    constexpr int kYawSamples = 73;
    const float base_y = rpy.y;
    for (int i = 0; i < kYawSamples; ++i) {
      Vec3 trial_rpy = rpy;
      trial_rpy.y =
          base_y - kPi + (2.0f * kPi * static_cast<float>(i)) /
                            static_cast<float>(kYawSamples - 1);
      const Vec3 trial_offset = offsetForRpy(trial_rpy);
      const ProbeSurfaceFitReport report = evaluateProbeSurfaceFit(
          mesh, markers, trial_rpy, trial_offset, raw_tip, raw_center,
          target_tip, target_center, options);
      const double cost = options.probe_stl_marker_surface_rotate_about_centroid
                              ? probeSurfaceOnlyCost(report, options)
                              : probeSurfaceFitCost(report, options);
      if (cost < best_cost) {
        best = report;
        best_cost = cost;
        rpy = trial_rpy;
        offset = trial_offset;
      }
    }
  }
  float rot_step = 0.08f;
  const int iterations =
      std::max(1, options.probe_stl_marker_surface_iterations);
  for (int iter = 0; iter < iterations; ++iter) {
    bool improved = true;
    while (improved) {
      improved = false;
      for (int axis = 0; axis < 3; ++axis) {
        if (options.probe_stl_marker_surface_yaw_y_only && axis != 1) {
          continue;
        }
        for (float sign : {-1.0f, 1.0f}) {
          Vec3 trial_rpy = rpy;
          if (axis == 0) {
            trial_rpy.x += sign * rot_step;
          } else if (axis == 1) {
            trial_rpy.y += sign * rot_step;
          } else {
            trial_rpy.z += sign * rot_step;
          }
          const Vec3 trial_offset = offsetForRpy(trial_rpy);
          const ProbeSurfaceFitReport report = evaluateProbeSurfaceFit(
              mesh, markers, trial_rpy, trial_offset, raw_tip, raw_center,
              target_tip, target_center, options);
          const double cost =
              options.probe_stl_marker_surface_rotate_about_centroid
                  ? probeSurfaceOnlyCost(report, options)
                  : probeSurfaceFitCost(report, options);
          if (cost < best_cost) {
            best = report;
            best_cost = cost;
            rpy = trial_rpy;
            offset = trial_offset;
            improved = true;
          }
        }
      }
    }
    rot_step *= 0.5f;
  }
  if (options.probe_stl_marker_surface_shift_after_rotation) {
    double shift_cost = probeSurfaceOnlyCost(best, options);
    float trans_step = 0.01f;
    for (int iter = 0; iter < iterations; ++iter) {
      bool improved = true;
      while (improved) {
        improved = false;
        for (int axis = 0; axis < 3; ++axis) {
          for (float sign : {-1.0f, 1.0f}) {
            Vec3 trial_offset = offset;
            if (axis == 0) {
              trial_offset.x += sign * trans_step;
            } else if (axis == 1) {
              trial_offset.y += sign * trans_step;
            } else {
              trial_offset.z += sign * trans_step;
            }
            const ProbeSurfaceFitReport report = evaluateProbeSurfaceFit(
                mesh, markers, rpy, trial_offset, raw_tip, raw_center,
                target_tip, target_center, options);
            const double cost = probeSurfaceOnlyCost(report, options);
            if (cost < shift_cost) {
              best = report;
              shift_cost = cost;
              offset = trial_offset;
              improved = true;
            }
          }
        }
      }
      trans_step *= 0.5f;
    }
  }
  options.probe_stl_rpy_probe = rpy;
  options.probe_stl_offset_probe_m = offset;
  return best;
}

void applyManualProbeStlAdjustments(SceneOptions &options, const Vec3 &raw_tip) {
  constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
  const Vec3 manual_rpy_rad =
      options.probe_stl_manual_tip_pivot_rpy_deg * kDegToRad;
  if (length(manual_rpy_rad) > 1e-8f) {
    const Vec3 tip_pivot =
        rotateEuler(raw_tip, options.probe_stl_rpy_probe) +
        options.probe_stl_offset_probe_m;
    const Quat manual_q = quatFromRpy(manual_rpy_rad);
    const Quat current_q = quatFromRpy(options.probe_stl_rpy_probe);
    options.probe_stl_rpy_probe = rpyFromQuat(multiply(manual_q, current_q));
    options.probe_stl_offset_probe_m =
        tip_pivot - rotateEuler(raw_tip, options.probe_stl_rpy_probe);
  }

  if (length(options.probe_stl_manual_centroid_shift_m) > 1e-8f) {
    options.probe_stl_offset_probe_m =
        options.probe_stl_offset_probe_m +
        rotateEuler(options.probe_stl_manual_centroid_shift_m,
                    options.probe_stl_rpy_probe);
  }
}

void drawMeshGl(const GlScene &mesh_gl, float stl_scale, const Vec3 &axis_sign,
                const Vec3 &offset, const Vec3 &rpy, const SceneOptions &options,
                const Pose *global_phantom_pose, bool use_global,
                const Pose *probe_pose, const Vec3 &center, float yaw,
                float pitch, float zoom, const ImVec2 &size, bool attach_probe,
                float opacity, const Vec3 &base_color) {
  glUseProgram(mesh_gl.program);
  auto uniform = [&](const char *name) {
    return glGetUniformLocation(mesh_gl.program, name);
  };
  glUniform1f(uniform("u_stl_scale"), stl_scale);
  glUniform3f(uniform("u_stl_axis_sign"), axis_sign.x, axis_sign.y,
              axis_sign.z);
  glUniform3f(uniform("u_stl_offset"), offset.x, offset.y, offset.z);
  glUniform3f(uniform("u_stl_rpy"), rpy.x, rpy.y, rpy.z);
  glUniform3f(uniform("u_center"), center.x, center.y, center.z);
  glUniform1i(uniform("u_z_up"), view_z_up ? 1 : 0);
  glUniform1f(uniform("u_yaw"), yaw);
  glUniform1f(uniform("u_pitch"), pitch);
  glUniform1f(uniform("u_zoom"), zoom);
  glUniform2f(uniform("u_viewport"), size.x, size.y);
  glUniform1f(uniform("u_opacity"), opacity);
  glUniform3f(uniform("u_base_color"), base_color.x, base_color.y,
              base_color.z);
  glUniform1i(uniform("u_use_global"), use_global ? 1 : 0);
  glUniform1i(uniform("u_attach_probe"), attach_probe ? 1 : 0);
  if (use_global && global_phantom_pose && global_phantom_pose->valid) {
    const Pose &p = *global_phantom_pose;
    glUniform3f(uniform("u_phantom_t"), p.p.x, p.p.y, p.p.z);
    glUniform4f(uniform("u_phantom_q"), p.q.x, p.q.y, p.q.z, p.q.w);
  } else {
    glUniform3f(uniform("u_phantom_t"), 0.0f, 0.0f, 0.0f);
    glUniform4f(uniform("u_phantom_q"), 0.0f, 0.0f, 0.0f, 1.0f);
  }
  if (probe_pose && probe_pose->valid) {
    glUniform3f(uniform("u_probe_t"), probe_pose->p.x, probe_pose->p.y,
                probe_pose->p.z);
    glUniform4f(uniform("u_probe_q"), probe_pose->q.x, probe_pose->q.y,
                probe_pose->q.z, probe_pose->q.w);
  } else {
    glUniform3f(uniform("u_probe_t"), 0.0f, 0.0f, 0.0f);
    glUniform4f(uniform("u_probe_q"), 0.0f, 0.0f, 0.0f, 1.0f);
  }
  glBindVertexArray(mesh_gl.vao);
  glDrawArrays(GL_TRIANGLES, 0, mesh_gl.vertex_count);
  glBindVertexArray(0);
  glUseProgram(0);
}

void renderMeshFramebuffer(GlScene &gl_scene, const GlScene *probe_gl,
                           const GlScene *bota_gl,
                           const Frame *current_frame,
                           const SceneOptions &options,
                           const Pose *global_phantom_pose, bool use_global,
                           const Vec3 &center, float yaw, float pitch,
                           float zoom, const ImVec2 &size) {
  if (!gl_scene.valid) {
    return;
  }
  const ImVec2 fb_scale = ImGui::GetIO().DisplayFramebufferScale;
  const int width = std::max(1, static_cast<int>(size.x * fb_scale.x));
  const int height = std::max(1, static_cast<int>(size.y * fb_scale.y));
  ensureSceneFramebuffer(gl_scene, width, height);

  glBindFramebuffer(GL_FRAMEBUFFER, gl_scene.fbo);
  glViewport(0, 0, width, height);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LESS);
  glEnable(GL_CULL_FACE);
  glCullFace(GL_BACK);
  if (options.mesh_opacity < 0.995f) {
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  } else {
    glDisable(GL_BLEND);
  }
  glClearColor(0.078f, 0.090f, 0.106f, 1.0f);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  if (options.draw_mesh && gl_scene.vertex_count > 0) {
    // The phantom STL export is inverted relative to its marker-coordinate
    // export. Keep the calibrated CAD-marker transform untouched and apply
    // this correction only to mesh vertices, about the marker centroid.
    const Quat fitted_q = quatFromRpy(options.stl_rpy);
    const Quat upright_q = quatFromRpy(options.phantom_mesh_rpy_correction);
    const Vec3 pivot = options.phantom_mesh_correction_pivot_m;
    const Vec3 mesh_rpy = rpyFromQuat(multiply(fitted_q, upright_q));
    const Vec3 mesh_offset = options.stl_offset +
        rotate(fitted_q, pivot - rotate(upright_q, pivot));
    drawMeshGl(gl_scene, options.stl_scale, options.stl_axis_sign,
               mesh_offset, mesh_rpy, options,
               global_phantom_pose, use_global, nullptr, center, yaw, pitch,
               zoom, {static_cast<float>(width), static_cast<float>(height)},
               false, options.mesh_opacity, {0.66f, 0.52f, 0.56f});
  }
  if (options.draw_probe_mesh && probe_gl && probe_gl->valid &&
      current_frame && current_frame->has_tip_in_phantom) {
    const Pose probe_pose =
        options.probe_mesh_attach_to_rigid_body
            ? (use_global ? current_frame->probe_world
                          : current_frame->probe_marker_pose_in_phantom)
            : (use_global ? current_frame->probe_tip_world
                          : current_frame->probe_pose_in_phantom);
    if (probe_pose.valid) {
      drawMeshGl(*probe_gl, options.probe_stl_scale,
                 {1.0f, 1.0f, 1.0f}, options.probe_stl_offset_probe_m,
                 options.probe_stl_rpy_probe, options, global_phantom_pose,
                 use_global, &probe_pose, center, yaw, pitch, zoom,
                 {static_cast<float>(width), static_cast<float>(height)}, true,
                 0.92f, {0.42f, 0.51f, 0.60f});
    }
  }
  if (options.draw_bota && options.bota_probe_sensor_orientation_valid &&
      options.draw_probe_mesh && bota_gl && bota_gl->valid && current_frame &&
      current_frame->probe_world.valid) {
    const Pose probe_pose =
        use_global ? current_frame->probe_world
                   : current_frame->probe_marker_pose_in_phantom;
    if (probe_pose.valid) {
      Pose sensor_pose;
      sensor_pose.valid = true;
      // The imported calibration declares the probe rigid-body and wrench
      // frames at the same origin (torque_translation_term: none_same_origin).
      sensor_pose.p = probe_pose.p +
                      rotate(probe_pose.q,
                             options.bota_sensor_origin_in_probe_m);
      sensor_pose.q = multiply(probe_pose.q,
                               options.bota_mesh_orientation_in_probe);
      drawMeshGl(*bota_gl, 1.0f, {1.0f, 1.0f, 1.0f}, {}, {}, options,
                 global_phantom_pose, use_global, &sensor_pose, center, yaw,
                 pitch, zoom,
                 {static_cast<float>(width), static_cast<float>(height)}, true,
                 0.96f, {0.18f, 0.20f, 0.22f});
    }
  }

  if (show_camera_cads && current_frame) {
    for (size_t i=0; i<camera_cads.size(); ++i) {
      const auto &camera = camera_cads[i];
      Pose pose = current_frame->cameras[i].world;
      if (!camera.fit.valid || !camera.gl.valid || !pose.valid) continue;
      if (!use_global && global_phantom_pose && global_phantom_pose->valid)
        pose = inverseTransformPose(*global_phantom_pose,pose);
      drawMeshGl(camera.gl,1.0f,{1,1,1},camera.fit.translation_m,camera.fit.rpy_rad,
                 options,global_phantom_pose,use_global,&pose,center,yaw,pitch,zoom,
                 {float(width),float(height)},true,1.0f,{.35f,.65f,.40f});
    }
  }

  gl_scene.depth_pixels.resize(static_cast<size_t>(width) *
                               static_cast<size_t>(height));
  glReadPixels(0, 0, width, height, GL_DEPTH_COMPONENT, GL_FLOAT,
               gl_scene.depth_pixels.data());

  glDisable(GL_CULL_FACE);
  glDisable(GL_BLEND);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void drawOrientationTriad(ImDrawList *draw, const Vec3 &origin3,
                          const Quat &orientation, const ImVec2 &screen_origin,
                          const ImVec2 &screen_size, float yaw, float pitch,
                          float zoom, const Vec3 &center, float axis_length,
                          float thickness, int alpha) {
  const ImVec2 p0 =
      projectPoint(origin3, screen_origin, screen_size, yaw, pitch, zoom, center);
  const Vec3 x_end = origin3 + rotate(orientation, {axis_length, 0.0f, 0.0f});
  const Vec3 y_end = origin3 + rotate(orientation, {0.0f, axis_length, 0.0f});
  const Vec3 z_end = origin3 + rotate(orientation, {0.0f, 0.0f, axis_length});
  const ImVec2 px =
      projectPoint(x_end, screen_origin, screen_size, yaw, pitch, zoom, center);
  const ImVec2 py =
      projectPoint(y_end, screen_origin, screen_size, yaw, pitch, zoom, center);
  const ImVec2 pz =
      projectPoint(z_end, screen_origin, screen_size, yaw, pitch, zoom, center);
  draw->AddLine(p0, px, IM_COL32(235, 83, 83, alpha), thickness);
  draw->AddLine(p0, py, IM_COL32(66, 205, 128, alpha), thickness);
  draw->AddLine(p0, pz, IM_COL32(94, 151, 255, alpha), thickness);
  draw->AddCircleFilled(px, thickness + 1.0f, IM_COL32(235, 83, 83, alpha));
  draw->AddCircleFilled(py, thickness + 1.0f, IM_COL32(66, 205, 128, alpha));
  draw->AddCircleFilled(pz, thickness + 1.0f, IM_COL32(94, 151, 255, alpha));
}

void drawImageCalibrationToggle(SceneOptions &options) {
  bool enabled = imageCalibrationEnabled(options);
  ImGui::BeginDisabled(!options.image_calibration_available);
  if (ImGui::Checkbox("Apply US calibration", &enabled)) options.use_image_calibration = enabled;
  ImGui::EndDisabled();
  const bool can_correct = options.plane_reference_image_center_m.has_value();
  ImGui::BeginDisabled(!enabled || !can_correct);
  bool corrected = options.use_image_geometry_correction && can_correct;
  if (ImGui::Checkbox("Use depth-corrected calibration", &corrected))
    options.use_image_geometry_correction = corrected;
  ImGui::EndDisabled();
  if (enabled)
    ImGui::TextUnformatted(corrected ? "Corrected: uses this frame's recorded image geometry."
                                   : "Uses the saved session/reference matrix without per-frame geometry adjustment.");
  if (!options.image_calibration_available)
    ImGui::TextUnformatted("No saved US calibration: using identity at RB origin.");
  else if (!options.use_image_calibration)
    ImGui::TextUnformatted("US calibration off: using identity at RB origin.");
}

void drawImageCalibrationFrame(ImDrawList *draw, const Frame &frame,
                               const SceneOptions &options, bool global,
                               const ImVec2 &origin, const ImVec2 &size,
                               float yaw, float pitch, float zoom, const Vec3 &center) {
  if (!options.draw_calibration_frame) return;
  const Pose base = imagePlaneBasePose(frame, options, global);
  if (!base.valid) return;
  const Vec3 zero = imageCalibrationPoint(base, options, {0, 0, 0}, &frame);
  const ImVec2 p0 = projectPoint(zero, origin, size, yaw, pitch, zoom, center);
  const float a = options.orientation_axis_length_m;
  const Vec3 axes[] = {{a,0,0}, {0,a,0}, {0,0,a}};
  const ImU32 colors[] = {IM_COL32(235,83,83,255), IM_COL32(66,205,128,255), IM_COL32(94,151,255,255)};
  const char *labels[] = {"X image", "Y image", "Z normal"};
  for (int i = 0; i < 3; ++i) {
    const ImVec2 end = projectPoint(imageCalibrationPoint(base, options, axes[i], &frame),
                                   origin, size, yaw, pitch, zoom, center);
    draw->AddLine(p0, end, colors[i], 3.0f);
    draw->AddCircleFilled(end, 4.0f, colors[i]);
    draw->AddText({end.x+5, end.y-8}, colors[i], labels[i]);
  }
  draw->AddCircleFilled(p0, 4.0f, IM_COL32(255,255,255,255));
  draw->AddText({p0.x+7, p0.y+7}, IM_COL32(255,255,255,255),
      !imageCalibrationEnabled(options) ? "US frame (identity at RB origin)" :
      options.plane_reference_frame == "rigid_body" ? "US image centre (RB calibration)"
                                                    : "US image centre (legacy tip calibration)");
}

void drawAxisSegment(ImDrawList *draw, const Vec3 &origin3, const Vec3 &axis,
                     ImU32 color, const ImVec2 &screen_origin,
                     const ImVec2 &screen_size, float yaw, float pitch,
                     float zoom, const Vec3 &center, float axis_length,
                     float thickness) {
  const ImVec2 p0 =
      projectPoint(origin3, screen_origin, screen_size, yaw, pitch, zoom, center);
  const ImVec2 p1 = projectPoint(origin3 + normalize(axis) * axis_length,
                                 screen_origin, screen_size, yaw, pitch, zoom,
                                 center);
  draw->AddLine(p0, p1, color, thickness);
  draw->AddCircleFilled(p1, thickness + 1.5f, color);
}

void drawProbeMeshBounds(ImDrawList *draw, const Mesh &mesh,
                         const Pose &probe_pose, const SceneOptions &options,
                         const ImVec2 &origin, const ImVec2 &size, float yaw,
                         float pitch, float zoom, const Vec3 &center) {
  if (!mesh.valid || !probe_pose.valid) {
    return;
  }
  const std::array<Vec3, 8> corners = {
      Vec3{mesh.min.x, mesh.min.y, mesh.min.z},
      Vec3{mesh.max.x, mesh.min.y, mesh.min.z},
      Vec3{mesh.max.x, mesh.max.y, mesh.min.z},
      Vec3{mesh.min.x, mesh.max.y, mesh.min.z},
      Vec3{mesh.min.x, mesh.min.y, mesh.max.z},
      Vec3{mesh.max.x, mesh.min.y, mesh.max.z},
      Vec3{mesh.max.x, mesh.max.y, mesh.max.z},
      Vec3{mesh.min.x, mesh.max.y, mesh.max.z},
  };
  auto toScene = [&](const Vec3 &p) {
    const Vec3 local =
        rotateEuler(p * options.probe_stl_scale, options.probe_stl_rpy_probe) +
        options.probe_stl_offset_probe_m;
    return probe_pose.p + rotate(probe_pose.q, local);
  };
  std::array<ImVec2, 8> projected{};
  for (size_t i = 0; i < corners.size(); ++i) {
    projected[i] =
        projectPoint(toScene(corners[i]), origin, size, yaw, pitch, zoom, center);
  }
  const int edges[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0},
                            {4, 5}, {5, 6}, {6, 7}, {7, 4},
                            {0, 4}, {1, 5}, {2, 6}, {3, 7}};
  for (const auto &edge : edges) {
    draw->AddLine(projected[edge[0]], projected[edge[1]],
                  IM_COL32(255, 145, 64, 235), 2.0f);
  }
}

Vec3 transformedProbeMeshCenter(const Mesh &mesh, const Pose &probe_pose,
                                const SceneOptions &options) {
  const Vec3 raw_center = (mesh.min + mesh.max) * 0.5f;
  const Vec3 local =
      rotateEuler(raw_center * options.probe_stl_scale,
                  options.probe_stl_rpy_probe) +
      options.probe_stl_offset_probe_m;
  return probe_pose.p + rotate(probe_pose.q, local);
}

Vec3 transformedProbeMeshTip(const Mesh &mesh, const Pose &probe_pose,
                             const SceneOptions &options) {
  const Vec3 raw_tip = rawMeshTipMeters(mesh, options.probe_stl_scale);
  const Vec3 local =
      rotateEuler(raw_tip, options.probe_stl_rpy_probe) +
      options.probe_stl_offset_probe_m;
  return probe_pose.p + rotate(probe_pose.q, local);
}

ProbeTipErrorReport computeProbeTipErrorReport(const std::vector<Frame> &frames,
                                               const Mesh &probe_mesh,
                                               const SceneOptions &options) {
  ProbeTipErrorReport report;
  if (!probe_mesh.valid) {
    return report;
  }
  for (const Frame &frame : frames) {
    if (!frame.has_tip_in_phantom) {
      continue;
    }
    const Pose probe_pose =
        options.probe_mesh_attach_to_rigid_body
            ? frame.probe_marker_pose_in_phantom
            : frame.probe_pose_in_phantom;
    if (!probe_pose.valid) {
      continue;
    }
    const Vec3 mesh_reference = options.probe_mesh_attach_to_rigid_body
                                    ? transformedProbeMeshCenter(
                                          probe_mesh, probe_pose, options)
                                    : transformedProbeMeshTip(
                                          probe_mesh, probe_pose, options);
    const Vec3 tracking_reference = options.probe_mesh_attach_to_rigid_body
                                        ? probe_pose.p
                                        : frame.tip_in_phantom;
    const double error_m =
        static_cast<double>(length(mesh_reference - tracking_reference));
    ++report.samples;
    report.sum_m += error_m;
    report.sum_sq_m += error_m * error_m;
    report.max_m = std::max(report.max_m, error_m);
  }
  return report;
}

void printProbeTipErrorReport(const ProbeTipErrorReport &report) {
  std::cout << "Probe CAD/tracking-frame registration error:\n";
  if (report.samples == 0) {
    std::cout << "  no samples\n";
    return;
  }
  const double mean_m = report.sum_m / static_cast<double>(report.samples);
  const double rmse_m =
      std::sqrt(report.sum_sq_m / static_cast<double>(report.samples));
  std::cout << "  samples=" << report.samples
            << " mean=" << mean_m * 1000.0
            << " mm rmse=" << rmse_m * 1000.0
            << " mm max=" << report.max_m * 1000.0 << " mm\n";
}

void drawLabeledPoint(ImDrawList *draw, const Vec3 &point, const char *label,
                      ImU32 fill, ImU32 outline, const ImVec2 &origin,
                      const ImVec2 &size, float yaw, float pitch, float zoom,
                      const Vec3 &center, float radius = 6.0f,
                      ImVec2 label_offset = {0.0f, 0.0f}) {
  const ImVec2 p = projectPoint(point, origin, size, yaw, pitch, zoom, center);
  draw->AddCircleFilled(p, radius, fill);
  draw->AddCircle(p, radius + 2.0f, outline, 20, 1.6f);
  draw->AddText({p.x + radius + 4.0f + label_offset.x,
                 p.y - radius + label_offset.y},
                outline, label);
}

void drawMocapWorldFrame(ImDrawList *draw, const Pose *global_phantom_pose,
                         bool use_global, const ImVec2 &screen_origin,
                         const ImVec2 &screen_size, float yaw, float pitch,
                         float zoom, const Vec3 &center, float axis_length) {
  Vec3 origin3{};
  Vec3 x_axis{1.0f, 0.0f, 0.0f};
  Vec3 y_axis{0.0f, 1.0f, 0.0f};
  Vec3 z_axis{0.0f, 0.0f, 1.0f};

  if (!use_global) {
    if (!global_phantom_pose || !global_phantom_pose->valid) {
      return;
    }
    origin3 = inverseTransformPoint(*global_phantom_pose, {0.0f, 0.0f, 0.0f});
    x_axis = inverseTransformPoint(*global_phantom_pose, {1.0f, 0.0f, 0.0f}) -
             origin3;
    y_axis = inverseTransformPoint(*global_phantom_pose, {0.0f, 1.0f, 0.0f}) -
             origin3;
    z_axis = inverseTransformPoint(*global_phantom_pose, {0.0f, 0.0f, 1.0f}) -
             origin3;
  }

  drawAxisSegment(draw, origin3, x_axis, IM_COL32(255, 80, 80, 245),
                  screen_origin, screen_size, yaw, pitch, zoom, center,
                  axis_length, 4.0f);
  drawAxisSegment(draw, origin3, y_axis, IM_COL32(60, 220, 120, 245),
                  screen_origin, screen_size, yaw, pitch, zoom, center,
                  axis_length, 4.0f);
  drawAxisSegment(draw, origin3, z_axis, IM_COL32(80, 150, 255, 245),
                  screen_origin, screen_size, yaw, pitch, zoom, center,
                  axis_length, 4.0f);

  const ImVec2 p0 =
      projectPoint(origin3, screen_origin, screen_size, yaw, pitch, zoom,
                   center);
  const ImVec2 px = projectPoint(origin3 + normalize(x_axis) * axis_length,
                                 screen_origin, screen_size, yaw, pitch, zoom,
                                 center);
  const ImVec2 py = projectPoint(origin3 + normalize(y_axis) * axis_length,
                                 screen_origin, screen_size, yaw, pitch, zoom,
                                 center);
  const ImVec2 pz = projectPoint(origin3 + normalize(z_axis) * axis_length,
                                 screen_origin, screen_size, yaw, pitch, zoom,
                                 center);
  draw->AddCircleFilled(p0, 5.0f, IM_COL32(255, 255, 255, 245));
  draw->AddText({p0.x + 8.0f, p0.y + 4.0f}, IM_COL32(245, 245, 245, 245),
                "mocap world");
  draw->AddText({px.x + 6.0f, px.y - 8.0f}, IM_COL32(255, 120, 120, 245),
                "X");
  draw->AddText({py.x + 6.0f, py.y - 8.0f}, IM_COL32(120, 245, 160, 245),
                "Y");
  draw->AddText({pz.x + 6.0f, pz.y - 8.0f}, IM_COL32(130, 180, 255, 245),
                "Z");
}

void drawTrackedMarkers(ImDrawList *draw,
                        const std::vector<TrackedMarker> &markers,
                        const std::function<Vec3(const TrackedMarker &)> &to_scene,
                        const ImVec2 &screen_origin, const ImVec2 &screen_size,
                        float yaw, float pitch, float zoom, const Vec3 &center,
                        ImU32 fill_color, ImU32 outline_color,
                        const char *label_prefix,
                        const std::function<bool(const Vec3 &)> &visible = {}) {
  for (const auto &marker : markers) {
    const Vec3 p3 = to_scene(marker);
    if (visible && !visible(p3)) {
      continue;
    }
    const ImVec2 p =
        projectPoint(p3, screen_origin, screen_size, yaw, pitch, zoom, center);
    draw->AddCircleFilled(p, 5.5f, fill_color, 18);
    draw->AddCircle(p, 7.0f, outline_color, 18, 1.5f);
    char label[32];
    std::snprintf(label, sizeof(label), "%s%d", label_prefix, marker.index);
    draw->AddText({p.x + 7.0f, p.y - 8.0f}, outline_color, label);
  }
}

std::optional<Vec3> findDigitalMarkerLocal(
    const std::vector<DigitalMarker> &markers, int index,
    const SceneOptions &options) {
  for (const auto &marker : markers) {
    if (marker.index == index) {
      return transformStlMetersPoint(marker.stl_m, options);
    }
  }
  return std::nullopt;
}

std::optional<Vec3> findTrackedMarkerScene(
    const std::vector<TrackedMarker> &markers, int index,
    const std::function<Vec3(const TrackedMarker &)> &to_scene) {
  for (const auto &marker : markers) {
    if (marker.index == index) {
      return to_scene(marker);
    }
  }
  return std::nullopt;
}

std::optional<Vec3> findTrackedMarkerLocal(
    const std::vector<TrackedMarker> &markers, int index) {
  for (const auto &marker : markers) {
    if (marker.index == index) {
      return marker.phantom_local;
    }
  }
  return std::nullopt;
}

Vec3 rotateAroundZ(const Vec3 &p, const Vec3 &center, float yaw) {
  const float c = std::cos(yaw);
  const float s = std::sin(yaw);
  const Vec3 d = p - center;
  return {center.x + c * d.x - s * d.y, center.y + s * d.x + c * d.y,
          p.z};
}

std::vector<std::pair<int, Vec3>> transformedDigitalMarkers(
    const RegistrationDebugMarkers &debug, const SceneOptions &options,
    float extra_yaw_rad = 0.0f) {
  std::vector<std::pair<int, Vec3>> markers;
  markers.reserve(debug.digital_markers.size());
  Vec3 center{};
  for (const auto &marker : debug.digital_markers) {
    Vec3 local = transformStlMetersPoint(marker.stl_m, options);
    if (options.use_marker_position_corrections) {
      const auto correction =
          options.marker_position_corrections_m.find(marker.index);
      if (correction != options.marker_position_corrections_m.end()) {
        local = local + correction->second;
      }
    }
    markers.push_back({marker.index, local});
    center = center + local;
  }
  if (markers.empty()) {
    return markers;
  }
  center = center / static_cast<float>(markers.size());
  if (std::abs(extra_yaw_rad) <= 1e-8f) {
    return markers;
  }
  for (auto &[index, local] : markers) {
    (void)index;
    local = rotateAroundZ(local, center, extra_yaw_rad);
  }
  return markers;
}

std::vector<MarkerMatch> matchMarkersByNearest(
    const std::vector<std::pair<int, Vec3>> &digital_markers,
    const std::vector<TrackedMarker> &mocap_markers) {
  struct Candidate {
    size_t digital_i = 0;
    size_t mocap_i = 0;
    double error_m = 0.0;
  };

  std::vector<Candidate> candidates;
  for (size_t di = 0; di < digital_markers.size(); ++di) {
    for (size_t mi = 0; mi < mocap_markers.size(); ++mi) {
      candidates.push_back(
          {di, mi, static_cast<double>(
                       length(mocap_markers[mi].phantom_local -
                              digital_markers[di].second))});
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &a, const Candidate &b) {
              return a.error_m < b.error_m;
            });

  std::vector<bool> used_digital(digital_markers.size(), false);
  std::vector<bool> used_mocap(mocap_markers.size(), false);
  std::vector<MarkerMatch> matches;
  matches.reserve(std::min(digital_markers.size(), mocap_markers.size()));
  for (const Candidate &candidate : candidates) {
    if (used_digital[candidate.digital_i] || used_mocap[candidate.mocap_i]) {
      continue;
    }
    used_digital[candidate.digital_i] = true;
    used_mocap[candidate.mocap_i] = true;
    MarkerMatch match;
    match.stl_index = digital_markers[candidate.digital_i].first;
    match.mocap_index = mocap_markers[candidate.mocap_i].index;
    match.digital_local = digital_markers[candidate.digital_i].second;
    match.mocap_local = mocap_markers[candidate.mocap_i].phantom_local;
    match.error_m = candidate.error_m;
    matches.push_back(match);
  }
  return matches;
}

std::optional<Vec3> findDigitalMarkerLocal(
    const std::vector<std::pair<int, Vec3>> &markers, int index) {
  for (const auto &[marker_index, local] : markers) {
    if (marker_index == index) {
      return local;
    }
  }
  return std::nullopt;
}

int mocapIndexForDigitalMarker(int digital_index,
                               const SceneOptions &options) {
  if (digital_index > 0 &&
      static_cast<size_t>(digital_index) <=
          options.marker_mocap_indices.size()) {
    return options.marker_mocap_indices[static_cast<size_t>(digital_index - 1)];
  }
  return digital_index;
}

std::vector<MarkerMatch> matchMarkersByIndex(
    const std::vector<std::pair<int, Vec3>> &digital_markers,
    const std::vector<TrackedMarker> &mocap_markers,
    const SceneOptions &options) {
  std::vector<MarkerMatch> matches;
  matches.reserve(std::min(digital_markers.size(), mocap_markers.size()));
  for (const auto &[digital_index, digital_local] : digital_markers) {
    const int mocap_index = mocapIndexForDigitalMarker(digital_index, options);
    const auto mocap_local = findTrackedMarkerLocal(mocap_markers, mocap_index);
    if (!mocap_local) {
      continue;
    }
    MarkerMatch match;
    match.stl_index = digital_index;
    match.mocap_index = mocap_index;
    match.digital_local = digital_local;
    match.mocap_local = *mocap_local;
    match.error_m = static_cast<double>(length(*mocap_local - digital_local));
    matches.push_back(match);
  }
  return matches;
}

std::vector<MarkerMatch> matchMarkers(
    const std::vector<std::pair<int, Vec3>> &digital_markers,
    const std::vector<TrackedMarker> &mocap_markers,
    const SceneOptions &options) {
  if (options.match_marker_indices) {
    return matchMarkersByIndex(digital_markers, mocap_markers, options);
  }
  return matchMarkersByNearest(digital_markers, mocap_markers);
}

std::optional<Vec3> averageMocapMarkerLocal(const std::vector<Frame> &frames,
                                            int marker_index) {
  Vec3 sum{};
  size_t count = 0;
  for (const Frame &frame : frames) {
    const auto marker = findTrackedMarkerLocal(frame.phantom_markers,
                                               marker_index);
    if (!marker) {
      continue;
    }
    sum = sum + *marker;
    ++count;
  }
  if (count == 0) {
    return std::nullopt;
  }
  return sum / static_cast<float>(count);
}

std::map<int, Vec3> mappedMocapMarkerTargets(
    const std::vector<Frame> &frames,
    const RegistrationDebugMarkers &debug,
    const SceneOptions &options) {
  std::map<int, Vec3> targets_by_digital_index;
  for (const auto &marker : debug.digital_markers) {
    const int mocap_index =
        mocapIndexForDigitalMarker(marker.index, options);
    const auto target = averageMocapMarkerLocal(frames, mocap_index);
    if (target) {
      targets_by_digital_index[marker.index] = *target;
    }
  }
  return targets_by_digital_index;
}

Vec3 centroidForMappedDigitalMarkers(
    const std::vector<std::pair<int, Vec3>> &digital_markers,
    const std::map<int, Vec3> &targets_by_digital_index,
    bool target_centroid) {
  Vec3 sum{};
  size_t count = 0;
  for (const auto &[index, local] : digital_markers) {
    const auto target_it = targets_by_digital_index.find(index);
    if (target_it == targets_by_digital_index.end()) {
      continue;
    }
    sum = sum + (target_centroid ? target_it->second : local);
    ++count;
  }
  if (count == 0) {
    return {};
  }
  return sum / static_cast<float>(count);
}

MarkerYawFit fitMarkerRpyToMocap(const std::vector<Frame> &frames,
                                 const RegistrationDebugMarkers &debug,
                                 const SceneOptions &options) {
  MarkerYawFit best;
  const auto targets = mappedMocapMarkerTargets(frames, debug, options);
  if (targets.size() < 3) {
    return best;
  }

  auto evaluate = [&](const Vec3 &extra_rpy, size_t *match_count_out) {
    SceneOptions candidate = options;
    candidate.stl_rpy = candidate.stl_rpy + extra_rpy;
    const auto digital = transformedDigitalMarkers(debug, candidate);
    const Vec3 digital_centroid =
        centroidForMappedDigitalMarkers(digital, targets, false);
    const Vec3 target_centroid =
        centroidForMappedDigitalMarkers(digital, targets, true);
    const Vec3 translation = target_centroid - digital_centroid;

    double sum_sq = 0.0;
    size_t count = 0;
    for (const auto &[digital_index, local] : digital) {
      const auto target_it = targets.find(digital_index);
      if (target_it == targets.end()) {
        continue;
      }
      const double err =
          static_cast<double>(length(target_it->second - (local + translation)));
      sum_sq += err * err;
      ++count;
    }
    if (match_count_out) {
      *match_count_out = count;
    }
    if (count == 0) {
      return std::numeric_limits<double>::infinity();
    }
    return std::sqrt(sum_sq / static_cast<double>(count));
  };

  constexpr float pi = 3.14159265358979323846f;
  Vec3 current{};
  size_t current_count = 0;
  double current_rmse = evaluate(current, &current_count);
  const std::array<float, 7> steps{
      pi / 2.0f, pi / 6.0f, pi / 18.0f, pi / 60.0f,
      pi / 180.0f, pi / 600.0f, pi / 1800.0f};
  for (const float step : steps) {
    bool improved = true;
    while (improved) {
      improved = false;
      const std::array<Vec3, 6> deltas{{{step, 0.0f, 0.0f},
                                        {-step, 0.0f, 0.0f},
                                        {0.0f, step, 0.0f},
                                        {0.0f, -step, 0.0f},
                                        {0.0f, 0.0f, step},
                                        {0.0f, 0.0f, -step}}};
      for (const Vec3 &delta : deltas) {
        size_t count = 0;
        const Vec3 candidate = current + delta;
        const double rmse = evaluate(candidate, &count);
        if (rmse + 1e-10 < current_rmse) {
          current = candidate;
          current_rmse = rmse;
          current_count = count;
          improved = true;
        }
      }
    }
  }

  if (current_count > 0 && std::isfinite(current_rmse)) {
    best.valid = true;
    best.rpy_rad = current;
    best.yaw_rad = current.z;
    best.rmse_m = current_rmse;
    best.match_count = current_count;
  }
  return best;
}

MarkerYawFit fitMarkerYawToMocap(const std::vector<Frame> &frames,
                                 const RegistrationDebugMarkers &debug,
                                 const SceneOptions &options) {
  MarkerYawFit best;
  if (debug.digital_markers.empty()) {
    return best;
  }

  auto evaluate = [&](float yaw_rad, size_t *match_count_out) {
    double sum_sq = 0.0;
    size_t count = 0;
    const auto base_digital = transformedDigitalMarkers(debug, options);
    const auto digital_anchor =
        findDigitalMarkerLocal(base_digital, options.marker_anchor_index);
    if (options.marker_anchor_index > 0 && digital_anchor) {
      for (const Frame &frame : frames) {
        const auto mocap_anchor = findTrackedMarkerLocal(
            frame.phantom_markers,
            mocapIndexForDigitalMarker(options.marker_anchor_index, options));
        if (!mocap_anchor) {
          continue;
        }
        std::vector<std::pair<int, Vec3>> anchored_digital;
        anchored_digital.reserve(base_digital.size());
        for (const auto &[index, local] : base_digital) {
          const Vec3 rotated = rotateAroundZ(local, *digital_anchor, yaw_rad);
          anchored_digital.push_back(
              {index, rotated + (*mocap_anchor - *digital_anchor)});
        }
        const auto matches = matchMarkers(anchored_digital,
                                          frame.phantom_markers, options);
        for (const MarkerMatch &match : matches) {
          sum_sq += match.error_m * match.error_m;
          ++count;
        }
      }
      if (match_count_out) {
        *match_count_out = count;
      }
      if (count == 0) {
        return std::numeric_limits<double>::infinity();
      }
      return std::sqrt(sum_sq / static_cast<double>(count));
    }

    const auto digital = transformedDigitalMarkers(debug, options, yaw_rad);
    for (const Frame &frame : frames) {
      if (frame.phantom_markers.empty()) {
        continue;
      }
      const auto matches = matchMarkers(digital, frame.phantom_markers,
                                        options);
      for (const MarkerMatch &match : matches) {
        sum_sq += match.error_m * match.error_m;
        ++count;
      }
    }
    if (match_count_out) {
      *match_count_out = count;
    }
    if (count == 0) {
      return std::numeric_limits<double>::infinity();
    }
    return std::sqrt(sum_sq / static_cast<double>(count));
  };

  constexpr float pi = 3.14159265358979323846f;
  double best_rmse = std::numeric_limits<double>::infinity();
  float best_yaw = 0.0f;
  size_t best_count = 0;
  const float coarse_step = pi / 180.0f;
  for (int i = -180; i <= 180; ++i) {
    const float yaw = static_cast<float>(i) * coarse_step;
    size_t count = 0;
    const double rmse = evaluate(yaw, &count);
    if (rmse < best_rmse) {
      best_rmse = rmse;
      best_yaw = yaw;
      best_count = count;
    }
  }

  const float fine_step = pi / 1800.0f;
  const float fine_begin = best_yaw - coarse_step;
  const float fine_end = best_yaw + coarse_step;
  for (float yaw = fine_begin; yaw <= fine_end + 0.5f * fine_step;
       yaw += fine_step) {
    size_t count = 0;
    const double rmse = evaluate(yaw, &count);
    if (rmse < best_rmse) {
      best_rmse = rmse;
      best_yaw = yaw;
      best_count = count;
    }
  }

  if (best_count > 0 && std::isfinite(best_rmse)) {
    best.valid = true;
    best.yaw_rad = best_yaw;
    best.rpy_rad = {0.0f, 0.0f, best_yaw};
    best.rmse_m = best_rmse;
    best.match_count = best_count;
  }
  return best;
}

std::optional<Vec3> averageTrackedMarkerScene(
    const std::vector<TrackedMarker> &markers,
    const std::vector<int> &indices,
    const std::function<Vec3(const TrackedMarker &)> &to_scene) {
  Vec3 sum{};
  int count = 0;
  for (int index : indices) {
    const auto marker = findTrackedMarkerScene(markers, index, to_scene);
    if (!marker) {
      return std::nullopt;
    }
    sum = sum + *marker;
    ++count;
  }
  if (count == 0) {
    return std::nullopt;
  }
  return sum / static_cast<float>(count);
}

MarkerErrorReport computeMarkerErrorReport(
    const std::vector<Frame> &frames, const RegistrationDebugMarkers &debug,
    const SceneOptions &options, float extra_yaw_rad = 0.0f) {
  MarkerErrorReport report;
  report.fitted_yaw_rad = extra_yaw_rad;
  const auto digital_markers =
      transformedDigitalMarkers(debug, options, extra_yaw_rad);
  report.per_marker.reserve(digital_markers.size());
  std::map<int, size_t> marker_to_accumulator;
  for (size_t i = 0; i < digital_markers.size(); ++i) {
    MarkerErrorAccumulator acc;
    acc.stl_index = digital_markers[i].first;
    marker_to_accumulator[acc.stl_index] = i;
    report.per_marker.push_back(acc);
  }

  for (const auto &frame : frames) {
    const auto matches = matchMarkers(digital_markers, frame.phantom_markers,
                                      options);
    if (!matches.empty()) {
      report.frames_with_matches += 1;
    }
    for (const MarkerMatch &match : matches) {
      const Vec3 delta = match.mocap_local - match.digital_local;
      MarkerErrorAccumulator &acc =
          report.per_marker[marker_to_accumulator[match.stl_index]];
      acc.count += 1;
      acc.sum_m += match.error_m;
      acc.sum_sq_m += match.error_m * match.error_m;
      acc.max_m = std::max(acc.max_m, match.error_m);
      acc.sum_delta = acc.sum_delta + delta;
      acc.mocap_index_counts[match.mocap_index] += 1;

      report.total_matches += 1;
      report.sum_m += match.error_m;
      report.sum_sq_m += match.error_m * match.error_m;
      report.max_m = std::max(report.max_m, match.error_m);
    }
  }

  return report;
}

void printMarkerErrorReport(const MarkerErrorReport &report) {
  std::cout << "Marker registration error, mocap phantom markers vs digital "
               "markers:\n";
  if (report.total_matches == 0) {
    std::cout << "  no matched marker pairs found in the CSV\n";
    return;
  }

  const double mean_mm =
      1000.0 * report.sum_m / static_cast<double>(report.total_matches);
  const double rmse_mm =
      1000.0 *
      std::sqrt(report.sum_sq_m / static_cast<double>(report.total_matches));
  const double max_mm = 1000.0 * report.max_m;

  const std::ios::fmtflags old_flags = std::cout.flags();
  const std::streamsize old_precision = std::cout.precision();
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "  fitted extra yaw around phantom Z: "
            << (180.0 * static_cast<double>(report.fitted_yaw_rad) /
                3.14159265358979323846)
            << " deg\n";
  std::cout << "  fitted extra RPY: ["
            << (180.0 * static_cast<double>(report.fitted_rpy_rad.x) /
                3.14159265358979323846)
            << ", "
            << (180.0 * static_cast<double>(report.fitted_rpy_rad.y) /
                3.14159265358979323846)
            << ", "
            << (180.0 * static_cast<double>(report.fitted_rpy_rad.z) /
                3.14159265358979323846)
            << "] deg\n";
  std::cout << "  frames with marker matches: " << report.frames_with_matches
            << "\n";
  std::cout << "  all pairs: n=" << report.total_matches
            << " mean=" << mean_mm << " mm"
            << " rmse=" << rmse_mm << " mm"
            << " max=" << max_mm << " mm\n";

  for (const auto &acc : report.per_marker) {
    if (acc.count == 0) {
      std::cout << "  digital M" << acc.stl_index
                << " <-> mocap: no samples\n";
      continue;
    }
    const double marker_mean_mm =
        1000.0 * acc.sum_m / static_cast<double>(acc.count);
    const double marker_rmse_mm =
        1000.0 * std::sqrt(acc.sum_sq_m / static_cast<double>(acc.count));
    const double marker_max_mm = 1000.0 * acc.max_m;
    const Vec3 mean_delta = acc.sum_delta / static_cast<float>(acc.count);
    std::cout << "  digital M" << acc.stl_index << " <-> mocap: n="
              << acc.count
              << " mean=" << marker_mean_mm << " mm"
              << " rmse=" << marker_rmse_mm << " mm"
              << " max=" << marker_max_mm << " mm"
              << " mean_delta=[" << 1000.0f * mean_delta.x << ", "
              << 1000.0f * mean_delta.y << ", "
              << 1000.0f * mean_delta.z << "] mm";
    if (!acc.mocap_index_counts.empty()) {
      std::cout << " mocap_ids={";
      bool first = true;
      for (const auto &[mocap_index, count] : acc.mocap_index_counts) {
        if (!first) {
          std::cout << ", ";
        }
        std::cout << mocap_index << ":" << count;
        first = false;
      }
      std::cout << "}";
    }
    std::cout << "\n";
  }
  std::cout.flags(old_flags);
  std::cout.precision(old_precision);
}

void printMarkerErrorSummary(const MarkerErrorReport &report) {
  if (report.total_matches == 0) {
    std::cout << "Phantom fit: no matched markers\n";
    return;
  }
  const double rmse_mm = 1000.0 * std::sqrt(
      report.sum_sq_m / static_cast<double>(report.total_matches));
  std::cout << "Phantom fit: " << report.total_matches
            << " pairs, RMSE=" << std::fixed << std::setprecision(2)
            << rmse_mm << " mm\n";
  std::cout.unsetf(std::ios::floatfield);
}

bool refitMarkerPositionOffsets(SceneOptions &options,
                                const MarkerErrorReport &report) {
  bool changed = false;
  for (const MarkerErrorAccumulator &acc : report.per_marker) {
    if (acc.count == 0) {
      continue;
    }
    const Vec3 mean_delta = acc.sum_delta / static_cast<float>(acc.count);
    options.marker_position_corrections_m[acc.stl_index] =
        options.marker_position_corrections_m[acc.stl_index] + mean_delta;
    changed = true;
  }
  if (changed) {
    options.use_marker_position_corrections = true;
  }
  return changed;
}

void drawMocapMarkerPlaneAxes(ImDrawList *draw, const Frame &frame,
                              const std::function<Vec3(const TrackedMarker &)> &to_scene,
                              const ImVec2 &origin, const ImVec2 &size,
                              float yaw, float pitch, float zoom,
                              const Vec3 &center,
                              const std::function<bool(const Vec3 &)> &visible = {}) {
  const auto ph1 = findTrackedMarkerScene(frame.phantom_markers, 1, to_scene);
  const auto ph2 = findTrackedMarkerScene(frame.phantom_markers, 2, to_scene);
  const auto ph3 = findTrackedMarkerScene(frame.phantom_markers, 3, to_scene);
  const auto ph4 = findTrackedMarkerScene(frame.phantom_markers, 4, to_scene);
  if (!ph1 || !ph2 || !ph3 || !ph4) {
    return;
  }

  // Same physical axes as the STL marker plane after the current assignment:
  // M1->ph2, M2->ph1, M3->ph4, M4->ph3.
  const Vec3 centroid = (*ph1 + *ph2 + *ph3 + *ph4) / 4.0f;
  const Vec3 right_mid = (*ph2 + *ph1) / 2.0f;
  const Vec3 left_mid = (*ph4 + *ph3) / 2.0f;
  const Vec3 top_mid = (*ph2 + *ph3) / 2.0f;
  const Vec3 bottom_mid = (*ph1 + *ph4) / 2.0f;
  const Vec3 x_axis = normalize(right_mid - left_mid);
  Vec3 y_axis = normalize(top_mid - bottom_mid);
  Vec3 z_axis = normalize(cross(x_axis, y_axis));
  y_axis = normalize(cross(z_axis, x_axis));
  if (visible && !visible(centroid)) {
    return;
  }

  drawAxisSegment(draw, centroid, x_axis, IM_COL32(255, 130, 130, 255),
                  origin, size, yaw, pitch, zoom, center, 0.045f, 3.0f);
  drawAxisSegment(draw, centroid, y_axis, IM_COL32(120, 240, 150, 255),
                  origin, size, yaw, pitch, zoom, center, 0.045f, 3.0f);
  drawAxisSegment(draw, centroid, z_axis, IM_COL32(130, 180, 255, 255),
                  origin, size, yaw, pitch, zoom, center, 0.045f, 3.0f);
}

// Diagnostic overlay: magnify the vector only; the label always reports true mm.
void drawMarkerErrorVector(ImDrawList *draw, const Vec3 &predicted,
                           const Vec3 &measured, const std::string &label,
                           float scale, ImU32 color, const ImVec2 &origin,
                           const ImVec2 &size, float yaw, float pitch,
                           float zoom, const Vec3 &center) {
  const Vec3 delta = measured - predicted;
  const ImVec2 a = projectPoint(predicted, origin, size, yaw, pitch, zoom, center);
  const ImVec2 b = projectPoint(predicted + delta * scale, origin, size, yaw, pitch, zoom, center);
  draw->AddCircleFilled(a, 3.0f, color);
  const float dx=b.x-a.x, dy=b.y-a.y;
  const float distance=std::sqrt(dx*dx+dy*dy);
  if (distance > 0.5f) {
    draw->AddLine(a,b,color,2.5f);
    const float ux=dx/distance, uy=dy/distance;
    const float head=std::min(8.0f,distance*0.5f);
    draw->AddTriangleFilled(b, {b.x-head*ux-head*.5f*uy,b.y-head*uy+head*.5f*ux},
                               {b.x-head*ux+head*.5f*uy,b.y-head*uy-head*.5f*ux},color);
  } else {
    // A vector along the viewing direction projects to a point.
    draw->AddCircle(b,5.0f,color,12,2.0f);
  }
  std::ostringstream text;
  text << label << " " << std::fixed << std::setprecision(2) << length(delta)*1000.0f << " mm";
  draw->AddText({b.x+7,b.y-15},color,text.str().c_str());
}

void drawPhantomMarkerMatches(ImDrawList *draw,
                              const RegistrationDebugMarkers &debug,
                              const Frame &frame,
                              const SceneOptions &options,
                              const std::function<Vec3(const Vec3 &)> &to_scene,
                              const ImVec2 &origin,
                              const ImVec2 &size, float yaw, float pitch,
                              float zoom, const Vec3 &center,
                              const std::function<bool(const Vec3 &)> &visible = {}) {
  const auto digital_markers = transformedDigitalMarkers(debug, options);
  const auto matches = matchMarkers(digital_markers, frame.phantom_markers,
                                    options);
  for (const MarkerMatch &match : matches) {
    const Vec3 stl_scene = to_scene(match.digital_local);
    const Vec3 mocap_scene = to_scene(match.mocap_local);
    if (options.draw_marker_error_vectors) {
      drawMarkerErrorVector(draw, stl_scene, mocap_scene,
          "Ph M" + std::to_string(match.stl_index), options.marker_error_vector_scale,
          IM_COL32(255, 195, 65, 255), origin, size, yaw, pitch, zoom, center);
      continue;
    }
    if (visible && (!visible(stl_scene) || !visible(mocap_scene))) {
      continue;
    }
    const ImVec2 a =
        projectPoint(stl_scene, origin, size, yaw, pitch, zoom, center);
    const ImVec2 b =
        projectPoint(mocap_scene, origin, size, yaw, pitch, zoom, center);
    draw->AddLine(a, b, IM_COL32(255, 255, 255, 125), 1.5f);
  }
}

void drawRegistrationMarkers(ImDrawList *draw,
                             const RegistrationDebugMarkers &debug,
                             const SceneOptions &options,
                             const std::function<Vec3(const Vec3 &)> &to_scene,
                             const ImVec2 &origin, const ImVec2 &size,
                             float yaw, float pitch, float zoom,
                             const Vec3 &center,
                             const std::function<bool(const Vec3 &)> &visible = {}) {
  if (!options.draw_registration_markers) {
    return;
  }

  for (const auto &marker : debug.digital_markers) {
    const Vec3 local = transformStlMetersPoint(marker.stl_m, options);
    const Vec3 scene = to_scene(local);
    if (visible && !visible(scene)) {
      continue;
    }
    const ImVec2 p = projectPoint(scene, origin, size, yaw, pitch, zoom, center);
    draw->AddCircleFilled(p, 7.0f, IM_COL32(235, 67, 67, 245));
    draw->AddCircle(p, 7.0f, IM_COL32(255, 235, 235, 245), 18, 1.5f);
    std::string label = "STL M" + std::to_string(marker.index);
    draw->AddText({p.x + 8.0f, p.y - 8.0f}, IM_COL32(255, 210, 210, 245),
                  label.c_str());
  }

  if (debug.has_digital_centroid) {
    const Vec3 scene = to_scene(debug.digital_centroid);
    if (visible && !visible(scene)) {
      return;
    }
    const ImVec2 p = projectPoint(scene, origin, size, yaw, pitch, zoom, center);
    draw->AddCircleFilled(p, 8.0f, IM_COL32(255, 210, 58, 255));
    draw->AddCircle(p, 10.0f, IM_COL32(255, 245, 180, 255), 24, 2.0f);
    draw->AddText({p.x + 10.0f, p.y - 10.0f},
                  IM_COL32(255, 235, 150, 255), "STL centroid");
    if (debug.has_digital_plane) {
      const Vec3 origin3 = to_scene(debug.digital_centroid);
      const float axis_len = 0.045f;
      drawAxisSegment(draw, origin3, to_scene(debug.digital_centroid +
                                              debug.digital_axis_x) -
                                      origin3,
                      IM_COL32(235, 83, 83, 255), origin, size, yaw, pitch,
                      zoom, center, axis_len, 3.0f);
      drawAxisSegment(draw, origin3, to_scene(debug.digital_centroid +
                                              debug.digital_axis_y) -
                                      origin3,
                      IM_COL32(66, 205, 128, 255), origin, size, yaw, pitch,
                      zoom, center, axis_len, 3.0f);
      drawAxisSegment(draw, origin3, to_scene(debug.digital_centroid +
                                              debug.digital_axis_z) -
                                      origin3,
                      IM_COL32(94, 151, 255, 255), origin, size, yaw, pitch,
                      zoom, center, axis_len, 3.0f);
    }
  }

  if (debug.has_mocap_centroid) {
    const Vec3 scene = options.mocap_global_frame
                           ? debug.mocap_centroid_world
                           : to_scene(debug.mocap_centroid_phantom);
    const ImVec2 p = projectPoint(scene, origin, size, yaw, pitch, zoom, center);
    draw->AddCircleFilled(p, 8.0f, IM_COL32(54, 205, 255, 255));
    draw->AddCircle(p, 11.0f, IM_COL32(190, 244, 255, 255), 24, 2.0f);
    draw->AddText({p.x + 10.0f, p.y + 2.0f}, IM_COL32(180, 240, 255, 255),
                  "mocap centroid");
  }

}

int normalizedSmoothWindow(int window) {
  window = std::max(1, window);
  if (window % 2 == 0) {
    ++window;
  }
  return std::min(window, 101);
}

Vec3 rawTrailScenePoint(const RawMocapPoint &raw, bool use_global) {
  return use_global ? raw.world : raw.phantom_local;
}

Vec3 smoothedRawTrailPoint(const std::vector<RawMocapPoint> &trail,
                           size_t index, bool use_global,
                           const SceneOptions &options) {
  const RawMocapPoint &current = trail[index];
  const Vec3 center = rawTrailScenePoint(current, use_global);
  if (!options.smooth_trail || options.smooth_trail_window <= 1) {
    return center;
  }
  const int window = normalizedSmoothWindow(options.smooth_trail_window);
  const int half = window / 2;
  const size_t begin =
      index > static_cast<size_t>(half) ? index - static_cast<size_t>(half) : 0;
  const size_t end =
      std::min(trail.size(), index + static_cast<size_t>(half) + 1);
  const float max_distance =
      std::max(0.002f, options.trail_break_distance_m * 2.5f);
  Vec3 sum{};
  size_t count = 0;
  for (size_t i = begin; i < end; ++i) {
    if (!trail[i].valid) {
      continue;
    }
    const double dt =
        std::abs(static_cast<double>(trail[i].timestamp_ns -
                                     current.timestamp_ns)) *
        1e-9;
    const Vec3 sample = rawTrailScenePoint(trail[i], use_global);
    if (dt <= 0.25 && length(sample - center) <= max_distance) {
      sum = sum + sample;
      ++count;
    }
  }
  return count > 0 ? sum / static_cast<float>(count) : center;
}

std::optional<Vec3> frameTipScenePoint(const Frame &frame, bool use_global) {
  if (!frame.has_tip_in_phantom) {
    return std::nullopt;
  }
  if (use_global) {
    if (!frame.probe_tip_world.valid) {
      return std::nullopt;
    }
    return frame.probe_tip_world.p;
  }
  return frame.tip_in_phantom;
}

Vec3 smoothedFrameTipPoint(const std::vector<Frame> &frames, size_t index,
                           bool use_global, const SceneOptions &options) {
  const std::optional<Vec3> current_opt =
      frameTipScenePoint(frames[index], use_global);
  if (!current_opt) {
    return {};
  }
  const Vec3 center = *current_opt;
  if (!options.smooth_trail || options.smooth_trail_window <= 1) {
    return center;
  }
  const int window = normalizedSmoothWindow(options.smooth_trail_window);
  const int half = window / 2;
  const size_t begin =
      index > static_cast<size_t>(half) ? index - static_cast<size_t>(half) : 0;
  const size_t end =
      std::min(frames.size(), index + static_cast<size_t>(half) + 1);
  const float max_distance =
      std::max(0.002f, options.trail_break_distance_m * 2.5f);
  Vec3 sum{};
  size_t count = 0;
  for (size_t i = begin; i < end; ++i) {
    const std::optional<Vec3> sample_opt =
        frameTipScenePoint(frames[i], use_global);
    if (sample_opt && length(*sample_opt - center) <= max_distance) {
      sum = sum + *sample_opt;
      ++count;
    }
  }
  return count > 0 ? sum / static_cast<float>(count) : center;
}

void drawScene(const Mesh &mesh, GlScene &gl_scene, const Mesh *probe_mesh,
               const GlScene *probe_gl, const GlScene *bota_gl,
               const std::vector<Frame> &frames,
               const std::vector<RawMocapPoint> &raw_mocap_trail,
               const RegistrationDebugMarkers &registration_debug,
               int current_index, float &yaw, float &pitch, float &zoom,
               const SceneOptions &options,
               const std::vector<MultiSessionLayer> *multi_layers = nullptr) {
  ImGui::BeginChild("scene_view", ImVec2(0, 0), true,
                    ImGuiWindowFlags_NoScrollbar |
                        ImGuiWindowFlags_NoScrollWithMouse);
  const ImVec2 origin = ImGui::GetCursorScreenPos();
  const ImVec2 size = ImGui::GetContentRegionAvail();
  ImDrawList *draw = ImGui::GetWindowDrawList();
  ImGui::InvisibleButton("scene_drag_surface", size,
                         ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
  const bool scene_hovered = ImGui::IsItemHovered();
  if (scene_hovered && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
    const ImVec2 delta = ImGui::GetIO().MouseDelta;
    yaw += delta.x * 0.01f;
    pitch += delta.y * 0.01f;
    pitch = std::max(-1.45f, std::min(1.45f, pitch));
  }
  if (scene_hovered && ImGui::GetIO().MouseWheel != 0.0f) {
    zoom *= (1.0f + ImGui::GetIO().MouseWheel * 0.08f);
    zoom = std::max(0.2f, std::min(80.0f, zoom));
  }

  const Frame *current_frame = nullptr;
  if (current_index >= 0 && current_index < static_cast<int>(frames.size())) {
    current_frame = &frames[static_cast<size_t>(current_index)];
  }
  const Pose *global_phantom_pose =
      registration_debug.mocap_reference_world.valid
          ? &registration_debug.mocap_reference_world
          : (current_frame && current_frame->phantom_world.valid
                 ? &current_frame->phantom_world
                 : nullptr);
  const bool use_global = options.mocap_global_frame &&
                          global_phantom_pose &&
                          global_phantom_pose->valid;
  auto toScene = [&](const Vec3 &phantom_local) {
    if (use_global) {
      return transformPoint(*global_phantom_pose, phantom_local);
    }
    return phantom_local;
  };
  auto phantomMarkerToScene = [&](const TrackedMarker &marker) {
    return toScene(marker.phantom_local);
  };
  auto probeMarkerToScene = [&](const TrackedMarker &marker) {
    if (use_global) {
      return marker.world;
    }
    return marker.phantom_local;
  };
  auto worldPoseToScene = [&](const Pose &world_pose) {
    Pose out = world_pose;
    if (!use_global && global_phantom_pose && global_phantom_pose->valid) {
      out = inverseTransformPose(*global_phantom_pose, world_pose);
    }
    return out;
  };

  const Vec3 local_mesh_center =
      mesh.valid ? meshCenter(mesh, options) : Vec3{0.0f, 0.0f, 0.0f};
  Vec3 center = toScene(local_mesh_center);
  if (options.focus_camera < 0 && options.focus_probe && current_frame) {
    auto focusedProbePose = [&](const Frame &frame) {
      return use_global ? frame.probe_world : frame.probe_marker_pose_in_phantom;
    };
    Pose probe_pose = focusedProbePose(*current_frame);
    // A short tracking dropout must not switch the camera reference from the
    // probe to the phantom for one frame. Reuse the nearest valid probe pose.
    if (!probe_pose.valid) {
      for (int distance = 1; distance < static_cast<int>(frames.size());
           ++distance) {
        const int before = current_index - distance;
        const int after = current_index + distance;
        if (before >= 0) {
          probe_pose = focusedProbePose(frames[static_cast<size_t>(before)]);
          if (probe_pose.valid) break;
        }
        if (after < static_cast<int>(frames.size())) {
          probe_pose = focusedProbePose(frames[static_cast<size_t>(after)]);
          if (probe_pose.valid) break;
        }
      }
    }
    if (probe_pose.valid) {
      center = probe_pose.p;
    }
  }

  if (options.focus_camera >= 0 && options.focus_camera < 2 && current_frame) {
    const size_t camera_index = static_cast<size_t>(options.focus_camera);
    Pose pose = current_frame->cameras[camera_index].world;
    // Keep the selected orbit target stable across short tracking gaps.
    for (int distance=1; !pose.valid && distance<static_cast<int>(frames.size()); ++distance) {
      const int before=current_index-distance, after=current_index+distance;
      if (before>=0) pose=frames[static_cast<size_t>(before)].cameras[camera_index].world;
      if (!pose.valid && after<static_cast<int>(frames.size()))
        pose=frames[static_cast<size_t>(after)].cameras[camera_index].world;
    }
    if (pose.valid) {
      const auto &camera=camera_cads[camera_index];
      Vec3 local_center{};
      if (camera.fit.valid && camera.mesh.valid)
        local_center=rotateEuler((camera.mesh.min+camera.mesh.max)/2.0f,
                                 camera.fit.rpy_rad)+camera.fit.translation_m;
      center=transformPoint(worldPoseToScene(pose),local_center);
    }
  }

  if (scene_hovered && ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
    const auto delta = ImGui::GetIO().MouseDelta;
    const float scale = zoom * std::max(1.0f, std::min(size.x, size.y));
    // Transpose of the orthonormal world-to-view rotation maps screen pan
    // back to the same world basis used by mesh and overlay rendering.
    const Vec3 ex = viewPoint({1,0,0}, yaw, pitch, {});
    const Vec3 ey = viewPoint({0,1,0}, yaw, pitch, {});
    const Vec3 ez = viewPoint({0,0,1}, yaw, pitch, {});
    view_pan = view_pan + Vec3{(-delta.x*ex.x+delta.y*ex.y)/scale,
                              (-delta.x*ey.x+delta.y*ey.y)/scale,
                              (-delta.x*ez.x+delta.y*ez.y)/scale};
  }
  center = center + view_pan;
  if (size.x > 1.0f && size.y > 1.0f && gl_scene.valid) {
    renderMeshFramebuffer(gl_scene, probe_gl, bota_gl, current_frame, options,
                          global_phantom_pose, use_global, center, yaw, pitch,
                          zoom, size);
    draw->AddImage(reinterpret_cast<ImTextureID>(
                       static_cast<intptr_t>(gl_scene.color)),
                   origin, {origin.x + size.x, origin.y + size.y},
                   ImVec2(0, 1), ImVec2(1, 0));
  } else {
    draw->AddRectFilled(origin, {origin.x + size.x, origin.y + size.y},
                        IM_COL32(20, 23, 27, 255));
  }

  if (show_camera_cads && current_frame) {
    for (size_t i=0; i<camera_cads.size(); ++i) {
      const auto &camera = camera_cads[i]; const auto &obs = current_frame->cameras[i];
      if (!camera.present || (!obs.world.valid && !camera.optical_in_world)) continue;
      const auto pose = worldPoseToScene(obs.world);
      if(camera.calibrated_optical.valid) {
        Pose optical=camera.calibrated_optical;
        if(camera.optical_in_world) {
          reexpressPoseInRotatedWorld(optical,quatFromRpy(options.mocap_world_upright_rpy));
          optical=worldPoseToScene(optical);
        } else {
          optical.p=transformPoint(pose,optical.p);optical.q=multiply(pose.q,optical.q);
        }
        const Vec3 optical_origin=optical.p;
        const Quat optical_rotation=optical.q;
        drawOrientationTriad(draw,optical_origin,optical_rotation,origin,size,yaw,pitch,zoom,center,.05f,2.f,255);
        const auto label=projectPoint(optical_origin,origin,size,yaw,pitch,zoom,center);
        draw->AddText(ImVec2(label.x+8,label.y+15),IM_COL32(120,210,255,255),camera.optical_frame.c_str());
      }
      if (!obs.world.valid) continue;
      const auto anchor = projectPoint(pose.p,origin,size,yaw,pitch,zoom,center);
      draw->AddText(anchor,IM_COL32(130,255,160,255),camera.name.c_str());
      std::map<int,Vec3> local;
      for (const auto &m : obs.markers) local[m.index] = inverseTransformPoint(obs.world,m.world);
      const auto mapping = fitProbeMarkersByDistanceSignature(camera.markers,local,
                                  std::numeric_limits<double>::infinity());
      for (const auto &m : obs.markers) {
        const Vec3 point = !use_global && global_phantom_pose && global_phantom_pose->valid
                               ? inverseTransformPoint(*global_phantom_pose,m.world) : m.world;
        const auto measured = projectPoint(point,origin,size,yaw,pitch,zoom,center);
        draw->AddCircleFilled(measured,4,IM_COL32(255,220,70,255));
        if (!camera.fit.valid || !mapping.valid) continue;
        for (const auto &[cad,tracked] : mapping.mapping) {
          if (tracked != m.index) continue;
          const auto fitted = transformPoint(pose,rotateEuler(camera.markers[cad-1],camera.fit.rpy_rad)+camera.fit.translation_m);
          const auto projected = projectPoint(fitted,origin,size,yaw,pitch,zoom,center);
          draw->AddCircle(projected,6,IM_COL32(90,255,120,255),12,2);
          draw->AddLine(measured,projected,IM_COL32(90,255,120,255));
          char label[96]; std::snprintf(label,sizeof(label),"%s / %d: %.2f mm",
                  camera.marker_names[cad-1].c_str(),tracked,length(fitted-point)*1000);
          draw->AddText(ImVec2(measured.x+8,measured.y),IM_COL32(160,255,180,255),label);
        }
      }
    }
  }

  auto visible = [&](const Vec3 &p) {
    return pointPassesDepth(gl_scene, p, origin, size, yaw, pitch, zoom, center);
  };

  if (session_cameras.show_cloud) {
    std::vector<std::pair<float,size_t>> order;
    order.reserve(session_cameras.cloud.size());
    auto cloudScenePoint=[&](const Vec3 &world) {
      return !use_global && global_phantom_pose && global_phantom_pose->valid
          ? inverseTransformPoint(*global_phantom_pose,world) : world;
    };
    for(size_t i=0;i<session_cameras.cloud.size();++i) {
      const auto point=cloudScenePoint(session_cameras.cloud[i].world);
      order.emplace_back(projectedDepth01(point,yaw,pitch,center),i);
    }
    std::sort(order.rbegin(),order.rend());
    draw->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
    for(const auto &[depth,i]:order) {
      const auto &point=session_cameras.cloud[i];
      const auto position=cloudScenePoint(point.world);
      if(visible(position)) draw->AddCircleFilled(projectPoint(position,origin,size,yaw,pitch,zoom,center),session_cameras.point_radius_px,point.color,8);
    }
    draw->PopClipRect();
  }

  if (options.draw_mesh) {
    drawRegistrationMarkers(draw, registration_debug, options, toScene, origin,
                            size, yaw, pitch, zoom, center, visible);
  }

  if (options.draw_mocap_world_frame) {
    drawMocapWorldFrame(draw, global_phantom_pose, use_global, origin, size,
                        yaw, pitch, zoom, center,
                        std::max(0.08f,
                                 options.orientation_axis_length_m * 3.0f));
  }

  if (options.draw_mesh && options.draw_csv_phantom_rigid_body) {
    int drawn = 0;
    const int limit = std::max(1, options.static_phantom_reference_samples);
    const int stride = std::max(1, limit / 40);
    for (int i = 0; i < static_cast<int>(frames.size()) && drawn < limit; ++i) {
      const Frame &frame = frames[static_cast<size_t>(i)];
      if (!frame.phantom_world_csv.valid) {
        continue;
      }
      if (drawn % stride == 0) {
        const Pose pose = worldPoseToScene(frame.phantom_world_csv);
        if (!visible(pose.p)) {
          ++drawn;
          continue;
        }
        drawOrientationTriad(draw, pose.p, pose.q, origin, size, yaw, pitch,
                             zoom, center,
                             options.orientation_axis_length_m * 0.75f, 1.5f,
                             120);
        const ImVec2 p = projectPoint(pose.p, origin, size, yaw, pitch, zoom,
                                      center);
        draw->AddCircleFilled(p, 4.5f, IM_COL32(255, 145, 64, 160));
      }
      ++drawn;
    }
    if (current_frame && current_frame->phantom_world_csv.valid) {
      const Pose pose = worldPoseToScene(current_frame->phantom_world_csv);
      if (visible(pose.p)) {
        drawOrientationTriad(draw, pose.p, pose.q, origin, size, yaw, pitch,
                             zoom, center,
                             options.orientation_axis_length_m * 1.2f, 3.0f,
                             245);
        drawLabeledPoint(draw, pose.p, "CSV phantom RB raw",
                         IM_COL32(255, 145, 64, 245),
                         IM_COL32(255, 220, 170, 245), origin, size, yaw,
                         pitch, zoom, center, 5.5f, {0.0f, 18.0f});
      }
    }
  }

  if (current_frame && options.draw_registration_markers) {
    if (options.draw_mesh) {
      drawTrackedMarkers(draw, current_frame->phantom_markers,
                         phantomMarkerToScene, origin, size, yaw, pitch, zoom,
                         center,
                         IM_COL32(255, 210, 58, 245),
                         IM_COL32(255, 245, 180, 255), "ph", visible);
      drawPhantomMarkerMatches(draw, registration_debug, *current_frame,
                               options, toScene, origin, size, yaw, pitch, zoom,
                               center, visible);
      drawMocapMarkerPlaneAxes(draw, *current_frame, phantomMarkerToScene,
                               origin, size, yaw, pitch, zoom, center, visible);
    }
    drawTrackedMarkers(draw, current_frame->robot_base_markers,
                       phantomMarkerToScene, origin, size, yaw, pitch, zoom,
                       center,
                       IM_COL32(198, 119, 255, 235),
                       IM_COL32(236, 210, 255, 255), "rb", visible);
    drawTrackedMarkers(draw, current_frame->probe_markers,
                       probeMarkerToScene, origin, size, yaw, pitch, zoom,
                       center, IM_COL32(255, 65, 205, 245),
                       IM_COL32(255, 205, 240, 255), "trk", visible);
  }

  if (options.draw_trail && options.draw_bmode_trail) {
    bool have_prev = false;
    Vec3 prev_tip{};
    ImVec2 prev{};
    for (size_t i = 0; i < frames.size(); ++i) {
      const std::optional<Vec3> raw_tip = frameTipScenePoint(frames[i], use_global);
      if (!raw_tip) {
        have_prev = false;
        continue;
      }
      const Vec3 tip = smoothedFrameTipPoint(frames, i, use_global, options);
      const ImVec2 p = projectPoint(tip, origin, size, yaw, pitch, zoom, center);
      if (have_prev && length(tip - prev_tip) <= options.trail_break_distance_m &&
          visible(prev_tip) && visible(tip)) {
        draw->AddLine(prev, p, IM_COL32(255, 214, 91, 185), 2.0f);
      }
      prev_tip = tip;
      prev = p;
      have_prev = true;
    }
  }

  if (options.draw_trail && options.draw_csv_probe_tip_trail) {
    bool have_prev = false;
    Vec3 prev_tip{};
    ImVec2 prev{};
    for (size_t i = 0; i < frames.size(); ++i) {
      const Frame &frame = frames[i];
      if (!frame.has_csv_tip_in_phantom || !frame.probe_tip_world_csv.valid) {
        have_prev = false;
        continue;
      }
      const Vec3 tip =
          use_global ? frame.probe_tip_world_csv.p : frame.csv_tip_in_phantom;
      const ImVec2 p = projectPoint(tip, origin, size, yaw, pitch, zoom, center);
      if (have_prev && length(tip - prev_tip) <= options.trail_break_distance_m &&
          visible(prev_tip) && visible(tip)) {
        draw->AddLine(prev, p, IM_COL32(255, 80, 210, 220), 2.0f);
      }
      prev_tip = tip;
      prev = p;
      have_prev = true;
    }
  }

  if (options.draw_tip_trajectory) {
    bool have_prev = false;
    Vec3 prev_tip{};
    ImVec2 prev{};
    const Vec3 active_surface_local =
        rotateEuler(options.probe_active_surface_center_cad_m,
                    options.probe_stl_rpy_probe) +
        options.probe_stl_offset_probe_m;
    for (size_t frame_index = 0; frame_index < frames.size(); ++frame_index) {
      const Frame &frame = frames[frame_index];
      const Pose probe_pose =
          use_global ? frame.probe_world : frame.probe_marker_pose_in_phantom;
      if (!probe_pose.valid) {
        have_prev = false;
        continue;
      }
      Vec3 tip = transformPoint(probe_pose, active_surface_local);
      if (options.smooth_trail) {
        const int radius = std::max(1, options.smooth_trail_window) / 2;
        const size_t begin = frame_index > static_cast<size_t>(radius)
                                 ? frame_index - static_cast<size_t>(radius)
                                 : 0;
        const size_t end = std::min(
            frames.size() - 1, frame_index + static_cast<size_t>(radius));
        Vec3 sum{};
        size_t count = 0;
        for (size_t j = begin; j <= end; ++j) {
          const Pose candidate = use_global
                                     ? frames[j].probe_world
                                     : frames[j].probe_marker_pose_in_phantom;
          if (!candidate.valid) continue;
          sum = sum + transformPoint(candidate, active_surface_local);
          ++count;
        }
        if (count > 0) tip = sum / static_cast<float>(count);
      }
      const ImVec2 p = projectPoint(tip, origin, size, yaw, pitch, zoom, center);
      if (have_prev && length(tip - prev_tip) <=
                           options.trail_break_distance_m &&
          visible(prev_tip) && visible(tip)) {
        draw->AddLine(prev, p, IM_COL32(255, 125, 40, 235), 2.5f);
      }
      prev_tip = tip;
      prev = p;
      have_prev = true;
    }
  }

  if (options.draw_probe_centroid_trajectory) {
    bool have_prev = false;
    Vec3 prev{};
    ImVec2 prev_screen{};
    for (const Frame &frame : frames) {
      const Pose centroid_pose =
          use_global ? frame.probe_world : frame.probe_marker_pose_in_phantom;
      if (!centroid_pose.valid) {
        have_prev = false;
        continue;
      }
      const Vec3 point = centroid_pose.p;
      const ImVec2 screen =
          projectPoint(point, origin, size, yaw, pitch, zoom, center);
      if (have_prev &&
          length(point - prev) <= options.trail_break_distance_m &&
          visible(prev) && visible(point)) {
        draw->AddLine(prev_screen, screen, IM_COL32(35, 225, 255, 235), 2.5f);
      }
      prev = point;
      prev_screen = screen;
      have_prev = true;
    }
  }

  if (multi_layers) {
    for (const MultiSessionLayer &layer : *multi_layers) {
      if (!layer.enabled || layer.frames.empty()) continue;
      const ImU32 tip_color = ImGui::ColorConvertFloat4ToU32(layer.color);
      ImVec4 centroid_rgba = layer.color;
      centroid_rgba.x *= 0.55f;
      centroid_rgba.y *= 0.55f;
      centroid_rgba.z *= 0.55f;
      const ImU32 centroid_color =
          ImGui::ColorConvertFloat4ToU32(centroid_rgba);
      const Vec3 active_local =
          rotateEuler(layer.options.probe_active_surface_center_cad_m,
                      layer.options.probe_stl_rpy_probe) +
          layer.options.probe_stl_offset_probe_m;
      auto draw_path = [&](bool tip_path, ImU32 color) {
        bool have_prev = false;
        Vec3 previous{};
        ImVec2 previous_screen{};
        for (size_t frame_i = 0; frame_i < layer.frames.size(); ++frame_i) {
          const Frame &f = layer.frames[frame_i];
          if (!f.probe_world.valid) {
            have_prev = false;
            continue;
          }
          Vec3 point =
              tip_path ? transformPoint(f.probe_world, active_local)
                       : f.probe_world.p;
          if (layer.smooth) {
            Vec3 sum{};
            size_t count = 0;
            const size_t begin = frame_i > 3 ? frame_i - 3 : 0;
            const size_t end =
                std::min(layer.frames.size() - 1, frame_i + 3);
            for (size_t j = begin; j <= end; ++j) {
              const Frame &candidate = layer.frames[j];
              if (!candidate.probe_world.valid) continue;
              sum = sum +
                    (tip_path ? transformPoint(candidate.probe_world,
                                                active_local)
                              : candidate.probe_world.p);
              ++count;
            }
            if (count > 0) point = sum / static_cast<float>(count);
          }
          const ImVec2 screen =
              projectPoint(point, origin, size, yaw, pitch, zoom, center);
          if (have_prev &&
              length(point - previous) <=
                  layer.options.trail_break_distance_m &&
              visible(previous) && visible(point)) {
            draw->AddLine(previous_screen, screen, color, 2.5f);
          }
          previous = point;
          previous_screen = screen;
          have_prev = true;
        }
      };
      if (layer.show_tip) draw_path(true, tip_color);
      if (layer.show_centroid) draw_path(false, centroid_color);

      const size_t index = std::min(static_cast<size_t>(std::max(0, current_index)),
                                    layer.frames.size() - 1);
      const Frame &current_layer_frame = layer.frames[index];
      drawImageCalibrationFrame(draw, current_layer_frame, layer.options, true,
                                origin, size, yaw, pitch, zoom, center);
      if (current_layer_frame.probe_world.valid) {
        const Vec3 point = layer.show_tip
                               ? transformPoint(current_layer_frame.probe_world,
                                                active_local)
                               : current_layer_frame.probe_world.p;
        draw->AddCircleFilled(
            projectPoint(point, origin, size, yaw, pitch, zoom, center), 5.0f,
            tip_color);
        if (layer.show_probe) {
          drawProbeMeshBounds(draw, layer.probe_mesh,
                              current_layer_frame.probe_world, layer.options,
                              origin, size, yaw, pitch, zoom, center);
          drawOrientationTriad(
              draw, transformPoint(current_layer_frame.probe_world,
                                   active_local),
              current_layer_frame.probe_world.q, origin, size, yaw, pitch,
              zoom, center, layer.options.orientation_axis_length_m, 2.0f,
              220);
        }
        if (layer.show_markers) {
          for (const Vec3 &cad_marker : layer.options.probe_marker_frames) {
            const Vec3 marker_local =
                rotateEuler(cad_marker, layer.options.probe_stl_rpy_probe) +
                layer.options.probe_stl_offset_probe_m;
            const Vec3 marker = transformPoint(
                current_layer_frame.probe_world, marker_local);
            draw->AddCircleFilled(
                projectPoint(marker, origin, size, yaw, pitch, zoom, center),
                3.5f, tip_color);
          }
        }
      }
    }
  }

  if (options.draw_orientation_history) {
    const int stride = std::max(1, options.orientation_stride);
    for (int i = 0; i < static_cast<int>(frames.size()); i += stride) {
      const Frame &f = frames[static_cast<size_t>(i)];
      if (!f.has_tip_in_phantom ||
          (use_global && !f.probe_tip_world.valid) ||
          (!use_global && !f.probe_pose_in_phantom.valid)) {
        continue;
      }
      const Vec3 base = use_global ? f.probe_tip_world.p : f.tip_in_phantom;
      if (!visible(base)) {
        continue;
      }
      drawOrientationTriad(draw, base, sceneOrientation(f, use_global), origin,
                           size, yaw, pitch, zoom, center,
                           options.orientation_axis_length_m * 0.55f, 1.5f,
                           130);
    }
  }

  if (current_index >= 0 && current_index < static_cast<int>(frames.size()) &&
      frames[static_cast<size_t>(current_index)].has_tip_in_phantom) {
    const Frame &cur = frames[static_cast<size_t>(current_index)];
    const Vec3 current_tip =
        use_global && cur.probe_tip_world.valid ? cur.probe_tip_world.p
                                                : cur.tip_in_phantom;
    const bool current_tip_visible = visible(current_tip);
    const ImVec2 p =
        projectPoint(current_tip, origin, size, yaw, pitch, zoom, center);
    if (current_tip_visible) {
      draw->AddCircleFilled(p, 6.0f, IM_COL32(255, 203, 77, 255));
    }
    if (cur.has_csv_tip_in_phantom && cur.probe_tip_world_csv.valid &&
        options.draw_csv_probe_tip_trail) {
      const Vec3 csv_tip =
          use_global ? cur.probe_tip_world_csv.p : cur.csv_tip_in_phantom;
      drawLabeledPoint(draw, csv_tip, "CSV probe_tip raw",
                       IM_COL32(255, 80, 210, 245),
                       IM_COL32(255, 205, 240, 245), origin, size, yaw,
                       pitch, zoom, center, 5.0f, {0.0f, -28.0f});
    }

    if (options.draw_registration_markers && options.draw_probe_mesh &&
        !options.probe_marker_frames.empty()) {
      const Pose probe_pose =
          options.probe_mesh_attach_to_rigid_body
              ? (use_global ? cur.probe_world : cur.probe_marker_pose_in_phantom)
              : (use_global ? cur.probe_tip_world : cur.probe_pose_in_phantom);
      if (probe_pose.valid) {
        const Quat cad_orientation =
            multiply(probe_pose.q, quatFromRpy(options.probe_stl_rpy_probe));
        std::vector<Vec3> cad_marker_scene;
        cad_marker_scene.reserve(options.probe_marker_frames.size());
        for (size_t i = 0; i < options.probe_marker_frames.size(); ++i) {
          const Vec3 local =
              rotateEuler(options.probe_marker_frames[i],
                          options.probe_stl_rpy_probe) +
              options.probe_stl_offset_probe_m;
          const Vec3 marker = transformPoint(probe_pose, local);
          cad_marker_scene.push_back(marker);
          if (!visible(marker)) continue;
          drawOrientationTriad(draw, marker, cad_orientation, origin, size,
                               yaw, pitch, zoom, center,
                               options.orientation_axis_length_m * 0.45f,
                               1.5f, 220);
          const std::string marker_label = "CAD" + std::to_string(i + 1);
          drawLabeledPoint(draw, marker, marker_label.c_str(),
                           IM_COL32(55, 230, 255, 245),
                           IM_COL32(190, 245, 255, 255), origin, size, yaw,
                           pitch, zoom, center, 3.5f, {5.0f, 5.0f});
        }
        if (options.draw_marker_error_vectors) {
          // Re-establish identities on this frame: recorded marker indices can change.
          std::map<int,Vec3> measured;
          for (const auto &tracked : cur.probe_markers)
            measured[tracked.index] = probeMarkerToScene(tracked);
          const auto association = fitProbeMarkersByDistanceSignature(
              options.probe_marker_frames, measured, std::numeric_limits<double>::infinity());
          if (association.valid) for (const auto &[cad_id, tracked_id] : association.mapping) {
            drawMarkerErrorVector(draw, cad_marker_scene[cad_id-1], measured.at(tracked_id),
                "Pr M" + std::to_string(cad_id), options.marker_error_vector_scale,
                IM_COL32(80, 235, 255, 255), origin, size, yaw, pitch, zoom, center);
          }
        }
        Vec3 cad_centroid{};
        for (const Vec3 &marker : cad_marker_scene) {
          cad_centroid = cad_centroid + marker;
        }
        if (!cad_marker_scene.empty()) {
          cad_centroid =
              cad_centroid / static_cast<float>(cad_marker_scene.size());
          Vec3 tracked_centroid{};
          size_t tracked_centroid_count = 0;
          for (const TrackedMarker &tracked : cur.probe_markers) {
            tracked_centroid = tracked_centroid + probeMarkerToScene(tracked);
            ++tracked_centroid_count;
          }
          if (tracked_centroid_count > 0) {
            tracked_centroid =
                tracked_centroid /
                static_cast<float>(tracked_centroid_count);
          }
          drawLabeledPoint(draw, cad_centroid, "CAD origin (marker centroid)",
                           IM_COL32(35, 225, 255, 255),
                           IM_COL32(190, 245, 255, 255), origin, size, yaw,
                           pitch, zoom, center, 6.0f, {8.0f, -22.0f});
          if (tracked_centroid_count > 0) {
            drawLabeledPoint(draw, tracked_centroid,
                             "OptiTrack marker centroid",
                             IM_COL32(80, 255, 145, 255),
                             IM_COL32(205, 255, 225, 255), origin, size, yaw,
                             pitch, zoom, center, 6.0f, {8.0f, 8.0f});
          }
          drawLabeledPoint(draw, probe_pose.p, "OptiTrack RB origin",
                           IM_COL32(255, 65, 205, 255),
                           IM_COL32(255, 205, 240, 255), origin, size, yaw,
                           pitch, zoom, center, 5.0f, {8.0f, 25.0f});
          if (tracked_centroid_count > 0 &&
              (visible(cad_centroid) || visible(tracked_centroid))) {
            draw->AddLine(projectPoint(cad_centroid, origin, size, yaw, pitch,
                                       zoom, center),
                          projectPoint(tracked_centroid, origin, size, yaw,
                                       pitch, zoom, center),
                          IM_COL32(255, 255, 255, 210), 2.0f);
          }
        }
      }
    }

    if (options.draw_current_orientation && current_tip_visible) {
      drawOrientationTriad(draw, current_tip, sceneOrientation(cur, use_global),
                           origin, size, yaw, pitch, zoom, center,
                           options.orientation_axis_length_m, 3.0f, 255);
    }

    if (options.draw_probe_mesh && probe_mesh && probe_mesh->valid) {
      const Pose probe_pose =
          options.probe_mesh_attach_to_rigid_body
              ? (use_global ? cur.probe_world : cur.probe_marker_pose_in_phantom)
              : (use_global ? cur.probe_tip_world : cur.probe_pose_in_phantom);
      if (probe_pose.valid) {
        if (options.draw_probe_centers) {
          drawLabeledPoint(draw, current_tip, "tracking point",
                           IM_COL32(255, 203, 77, 255),
                           IM_COL32(255, 248, 190, 255), origin, size, yaw,
                           pitch, zoom, center, 6.5f, {0.0f, -18.0f});
          drawLabeledPoint(draw, probe_pose.p, "probe RB origin",
                           IM_COL32(255, 92, 92, 245),
                           IM_COL32(255, 210, 210, 245), origin, size, yaw,
                           pitch, zoom, center, 5.5f, {0.0f, 12.0f});
          const ImVec2 rb_origin_p =
              projectPoint(probe_pose.p, origin, size, yaw, pitch, zoom, center);
          const ImVec2 robot_tip_p =
              projectPoint(current_tip, origin, size, yaw, pitch, zoom, center);
          draw->AddLine(rb_origin_p, robot_tip_p, IM_COL32(255, 203, 77, 210),
                        2.0f);
          const Vec3 mesh_center =
              transformedProbeMeshCenter(*probe_mesh, probe_pose, options);
          drawLabeledPoint(draw, mesh_center, "pal CAD center",
                           IM_COL32(255, 150, 64, 245),
                           IM_COL32(255, 220, 170, 245), origin, size, yaw,
                           pitch, zoom, center, 5.5f);
          const Vec3 mesh_tip =
              transformedProbeMeshTip(*probe_mesh, probe_pose, options);
          drawLabeledPoint(draw, mesh_tip, "pal mesh tip",
                           IM_COL32(255, 225, 84, 245),
                           IM_COL32(255, 248, 180, 245), origin, size, yaw,
                           pitch, zoom, center, 5.5f, {0.0f, 16.0f});
          if (length(mesh_tip - current_tip) > 0.0005f) {
            const ImVec2 tip_p =
                projectPoint(current_tip, origin, size, yaw, pitch, zoom, center);
            const ImVec2 mesh_tip_p =
                projectPoint(mesh_tip, origin, size, yaw, pitch, zoom, center);
            draw->AddLine(tip_p, mesh_tip_p, IM_COL32(255, 235, 120, 220),
                          2.0f);
          }
        }
      }
    }

    if (options.draw_transducer_footprint) {
      const Quat q = sceneOrientation(cur, use_global);
      // CAD tip footprint in the exported linear-array frame's X-Z plane.
      // This reference geometry is not an independently calibrated image plane.
      Vec3 lateral_axis = rotate(q, {1.0f, 0.0f, 0.0f});
      Vec3 footprint_short_axis = rotate(q, {0.0f, 0.0f, 1.0f});
      Quat ultrasound_gizmo_orientation = q;
      Vec3 footprint_center = current_tip;
      { // Reference pose does not depend on mesh visibility or mesh loading.
        const Pose probe_pose =
            options.probe_mesh_attach_to_rigid_body
                ? (use_global ? cur.probe_world : cur.probe_marker_pose_in_phantom)
                : (use_global ? cur.probe_tip_world : cur.probe_pose_in_phantom);
        if (probe_pose.valid) {
          const Vec3 active_surface_local =
              rotateEuler(options.probe_active_surface_center_cad_m,
                          options.probe_stl_rpy_probe) +
              options.probe_stl_offset_probe_m;
          footprint_center = transformPoint(probe_pose, active_surface_local);
          // Both position and orientation follow the fitted CAD-to-rigid-body
          // transform. This keeps the transducer plane attached to the active
          // surface after a cage/marker recalibration.
          ultrasound_gizmo_orientation = multiply(
              multiply(probe_pose.q, quatFromRpy(options.probe_stl_rpy_probe)),
              options.linear_array_orientation_cad);
          lateral_axis = rotate(
              ultrasound_gizmo_orientation, {1.0f, 0.0f, 0.0f});
          footprint_short_axis = rotate(
              ultrasound_gizmo_orientation, {0.0f, 0.0f, 1.0f});
        }
      }
      lateral_axis = normalize(lateral_axis);
      footprint_short_axis = normalize(footprint_short_axis);
      const float half_long = options.transducer_width_m * 0.5f;
      const float half_short = options.transducer_short_m * 0.5f;
      const Vec3 lateral_vec = lateral_axis * half_long;
      const Vec3 short_vec = footprint_short_axis * half_short;
      const Vec3 f0 = footprint_center - lateral_vec - short_vec;
      const Vec3 f1 = footprint_center + lateral_vec - short_vec;
      const Vec3 f2 = footprint_center + lateral_vec + short_vec;
      const Vec3 f3 = footprint_center - lateral_vec + short_vec;
      const ImVec2 fp0 = projectPoint(f0, origin, size, yaw, pitch, zoom, center);
      const ImVec2 fp1 = projectPoint(f1, origin, size, yaw, pitch, zoom, center);
      const ImVec2 fp2 = projectPoint(f2, origin, size, yaw, pitch, zoom, center);
      const ImVec2 fp3 = projectPoint(f3, origin, size, yaw, pitch, zoom, center);
      if (visible(footprint_center) || visible(f0) || visible(f1) ||
          visible(f2) || visible(f3)) {
        draw->AddQuadFilled(fp0, fp1, fp2, fp3, IM_COL32(255, 210, 84, 70));
        draw->AddQuad(fp0, fp1, fp2, fp3, IM_COL32(255, 210, 84, 235), 2.0f);
        drawOrientationTriad(draw, footprint_center,
                             ultrasound_gizmo_orientation, origin, size, yaw,
                             pitch, zoom, center,
                             options.orientation_axis_length_m, 3.0f, 255);
      }
    }

    // BOTA is a component of the probe assembly: when synchronized force data
    // are available, follow the probe-mesh visibility instead of requiring a
    // separate command-line/UI switch.
    if (options.draw_bota && options.bota_probe_sensor_orientation_valid &&
        options.draw_probe_mesh && cur.probe_world.valid) {
      const Pose probe_pose =
          use_global ? cur.probe_world : cur.probe_marker_pose_in_phantom;
      if (probe_pose.valid) {
        const Quat force_sensor_orientation =
            multiply(probe_pose.q, options.bota_probe_sensor_orientation);
        const Quat mesh_orientation =
            multiply(probe_pose.q, options.bota_mesh_orientation_in_probe);
        // Anchor the mesh axes and arrows at the CAD sensor origin. Force
        // directions still use the recorded sensor calibration; this visual
        // placement does not introduce a wrench/torque translation term.
        const Vec3 sensor_position =
            probe_pose.p + rotate(probe_pose.q,
                                  options.bota_sensor_origin_in_probe_m);
        const ImVec2 sensor_px = projectPoint(
            sensor_position, origin, size, yaw, pitch, zoom, center);
        draw->AddCircleFilled(sensor_px, 8.0f,
                              IM_COL32(35, 35, 38, 255));
        draw->AddCircle(sensor_px, 8.0f, IM_COL32(255, 180, 55, 255),
                        0, 2.5f);
        drawOrientationTriad(draw, sensor_position, mesh_orientation, origin,
                             size, yaw, pitch, zoom, center, 0.035f, 3.0f,
                             255);
        if (!cur.has_bota_force) {
          draw->AddText({sensor_px.x + 9.0f, sensor_px.y + 5.0f},
                        IM_COL32(255, 170, 90, 255),
                        "BOTA: no samples");
        } else {
          const float raw_norm = length(cur.bota_force_sensor_n);
          const Vec3 raw_world = rotate(force_sensor_orientation,
                                        cur.bota_force_sensor_n);
          if (raw_norm > 1e-6f) {
            const Vec3 raw_end = sensor_position +
                normalize(raw_world) * std::min(0.18f, raw_norm * 0.008f);
            drawAxisSegment(draw, sensor_position, raw_end - sensor_position,
                            IM_COL32(70, 220, 255, 255), origin, size, yaw,
                            pitch, zoom, center,
                            length(raw_end - probe_pose.p), 4.0f);
          }
          const float contact_norm = length(cur.bota_contact_force_probe_n);
          if (contact_norm > 1e-6f) {
            const Vec3 contact_world = rotate(
                probe_pose.q, cur.bota_contact_force_probe_n);
            const Vec3 contact_end = sensor_position + normalize(contact_world) *
                std::min(0.18f, contact_norm * 0.012f);
            drawAxisSegment(draw, sensor_position,
                            contact_end - sensor_position,
                            IM_COL32(255, 155, 55, 255), origin, size, yaw,
                            pitch, zoom, center,
                            length(contact_end - probe_pose.p), 4.0f);
          }
          char label[160];
          std::snprintf(label, sizeof(label),
                        "BOTA raw %.2f N | contact %.2f N | normal %.2f N | tang %.2f N",
                        raw_norm, contact_norm, cur.bota_normal_force_n,
                        cur.bota_tangential_force_n);
          draw->AddText({sensor_px.x + 9.0f, sensor_px.y + 5.0f},
                        IM_COL32(230, 245, 255, 255), label);
        }
      }
    }

    drawImageCalibrationFrame(draw, cur, options, use_global, origin, size, yaw, pitch, zoom, center);
    const Pose plane_base_pose = imagePlaneBasePose(cur, options, use_global);
    if (options.draw_image_plane && plane_base_pose.valid) {
      float plane_w = options.plane_width_m;
      float plane_h = options.plane_height_m;
      if (options.auto_plane_size && cur.pixel_spacing_mm > 0.0f &&
          cur.width > 0 && cur.height > 0) {
        plane_w = static_cast<float>(cur.width) * cur.pixel_spacing_mm * 0.001f;
        plane_h = static_cast<float>(cur.height) * cur.pixel_spacing_mm * 0.001f;
      }

      auto planeLocal = [&](float u, float v) {
        return imageCalibrationPoint(plane_base_pose, options, {u, v, 0}, &cur);
      };

      const Vec3 c0 = planeLocal(-plane_w * 0.5f, -plane_h * 0.5f);
      const Vec3 c1 = planeLocal(plane_w * 0.5f, -plane_h * 0.5f);
      const Vec3 c2 = planeLocal(plane_w * 0.5f, plane_h * 0.5f);
      const Vec3 c3 = planeLocal(-plane_w * 0.5f, plane_h * 0.5f);
      const ImVec2 p0 = projectPoint(c0, origin, size, yaw, pitch, zoom, center);
      const ImVec2 p1 = projectPoint(c1, origin, size, yaw, pitch, zoom, center);
      const ImVec2 p2 = projectPoint(c2, origin, size, yaw, pitch, zoom, center);
      const ImVec2 p3 = projectPoint(c3, origin, size, yaw, pitch, zoom, center);
      draw->AddQuadFilled(p0, p1, p2, p3, IM_COL32(60, 132, 255, 55));
      draw->AddQuad(p0, p1, p2, p3, IM_COL32(60, 132, 255, 230), 2.0f);

      const Vec3 center3 = planeLocal(0.0f, 0.0f);
      const ImVec2 pc =
          projectPoint(center3, origin, size, yaw, pitch, zoom, center);
      const ImVec2 plr =
          projectPoint(planeLocal(plane_w * 0.35f, 0.0f), origin, size, yaw,
                       pitch, zoom, center);
      const ImVec2 pud =
          projectPoint(planeLocal(0.0f, plane_h * 0.35f), origin, size, yaw,
                       pitch, zoom, center);
      draw->AddLine(pc, plr, IM_COL32(255, 75, 75, 255), 3.0f);
      draw->AddCircleFilled(plr, 4.0f, IM_COL32(255, 75, 75, 255));
      draw->AddLine(pc, pud, IM_COL32(105, 176, 255, 255), 3.0f);
      draw->AddCircleFilled(pud, 4.0f, IM_COL32(105, 176, 255, 255));
    }

  }

  if (options.draw_imu) {
    bool have_previous_imu = false;
    Vec3 previous_imu{};
    ImVec2 previous_imu_screen{};
    for (const Frame &frame : frames) {
      if (!frame.has_imu_position) {
        have_previous_imu = false;
        continue;
      }
      Pose world_position;
      world_position.valid = true;
      world_position.p = frame.imu_position_world;
      const Vec3 point = worldPoseToScene(world_position).p;
      const ImVec2 screen =
          projectPoint(point, origin, size, yaw, pitch, zoom, center);
      if (have_previous_imu &&
          length(point - previous_imu) <= options.trail_break_distance_m &&
          visible(previous_imu) && visible(point))
        draw->AddLine(previous_imu_screen, screen,
                      IM_COL32(66, 205, 128, 235), 2.5f);
      previous_imu = point;
      previous_imu_screen = screen;
      have_previous_imu = true;
    }

    const ImVec2 panel_size{std::min(320.0f, size.x), std::min(210.0f, size.y)};
    const ImVec2 panel{origin.x + size.x-panel_size.x, origin.y + size.y-panel_size.y};
    draw->AddRectFilled(panel, {panel.x+panel_size.x, panel.y+panel_size.y},
                        IM_COL32(15, 19, 25, 235), 6.0f);
    draw->AddText({panel.x+10, panel.y+8}, IM_COL32(220, 230, 240, 255),
                  "IMU | native Clarius orientation");
    if (current_frame && current_frame->has_imu) {
      const Quat q = current_frame->imu_native_q;
      const ImVec2 axes_origin{panel.x, panel.y+25};
      const ImVec2 axes_size{panel_size.x, std::max(1.0f,panel_size.y-75)};
      drawOrientationTriad(draw, {}, q, axes_origin, axes_size,
                           -0.5f, 0.35f, 1.0f, {}, 0.32f, 3.0f, 255);
      const Vec3 axes[] = {{.36f,0,0}, {0,.36f,0}, {0,0,.36f}};
      const char *labels[] = {"X", "Y", "Z"};
      const ImU32 colors[] = {IM_COL32(235,83,83,255), IM_COL32(66,205,128,255),
                              IM_COL32(94,151,255,255)};
      for (int i = 0; i < 3; ++i)
        draw->AddText(projectPoint(rotate(q, axes[i]), axes_origin, axes_size,
                                   -.5f, .35f, 1.0f, {}), colors[i], labels[i]);
      char value[128];
      std::snprintf(value, sizeof(value), "wxyz: %.3f %.3f %.3f %.3f", q.w,q.x,q.y,q.z);
      draw->AddText({panel.x+10,panel.y+panel_size.y-42}, IM_COL32(190,205,220,255), value);
      draw->AddText({panel.x+10,panel.y+panel_size.y-23}, IM_COL32(180,195,210,255),
                    options.imu_world_alignment_valid ? "Scene anchor: PAL HD3 IMU" :
                    "OptiTrack alignment unavailable");
      if (options.imu_world_alignment_valid &&
          (current_frame->has_imu_position || current_frame->probe_world.valid)) {
        Pose imu_pose;
        imu_pose.valid = true;
        imu_pose.p = current_frame->has_imu_position
                         ? current_frame->imu_position_world
                         : current_frame->probe_world.p;
        imu_pose.q = multiply(
            multiply(options.imu_world_from_magnetic, q),
            inverse(options.imu_rb_from_sensor));
        imu_pose = worldPoseToScene(imu_pose);
        drawOrientationTriad(draw, imu_pose.p, imu_pose.q, origin, size, yaw,
                              pitch, zoom, center, options.orientation_axis_length_m,
                              3.0f, 255);
        drawLabeledPoint(draw, imu_pose.p,
                         current_frame->has_imu_position ? "IMU dead reckoning"
                                                         : "IMU @ RB2 origin",
                         IM_COL32(66,205,128,255),
                         IM_COL32(185,245,205,255), origin,size,yaw,pitch,zoom,center,
                         4.0f, {6.0f,-15.0f});
      }
    } else {
      draw->AddText({panel.x+10,panel.y+40}, IM_COL32(210,190,150,255),
                    "No valid IMU sample for this frame");
    }
  }

  ImGui::EndChild();
}

std::string resolvePlaybackSession(const std::string &session,
                                   const std::filesystem::path &output_root) {
  const std::filesystem::path requested(session);
  if (std::filesystem::is_directory(requested)) return session;
  if (!requested.has_parent_path() &&
      std::filesystem::is_directory(output_root / requested))
    return (output_root / requested).string();
  throw std::runtime_error("Session directory does not exist: " + session +
      ". Pass --session with the full session directory path.");
}

std::string playbackCalibrationPath(const std::string &session) {
  const auto path = std::filesystem::path(session)/"calibration/phantom_alignment.yaml";
  const auto snapshot_dir = std::filesystem::weakly_canonical(std::filesystem::path(session)/"calibration");
  if (std::filesystem::weakly_canonical(path).parent_path() != snapshot_dir)
    throw std::runtime_error("Playback calibration must be a copy inside this session's calibration folder: " + path.string());
  if (!std::filesystem::is_regular_file(path))
    throw std::runtime_error("Missing playback calibration: " + path.string() +
        ". Restore the session snapshot. "
        "The active calibration will not be substituted automatically.");
  return path.string();
}

bool validatePlaybackMarkers(const SceneOptions &options,std::string &error) {
  for (const auto &path : {options.markers_csv_path,options.probe_marker_frames_csv_path}) {
    if (path.empty() || !std::filesystem::is_regular_file(path)) {
      error="Missing playback calibration marker geometry: " + path;
      return false;
    }
  }
  return true;
}

bool loadMultiSessionLayer(const std::string &session_dir,
                           const std::string &asset_root,
                           MultiSessionLayer &layer, std::string &error) {
  layer.session_dir = session_dir;
  layer.name = std::filesystem::path(session_dir).filename().string();
  std::string phantom_stl_path;
  std::string probe_stl_path;
  std::string selected_config;
  try { selected_config=playbackCalibrationPath(session_dir); }
  catch (const std::exception &e) { error=e.what(); return false; }
  if (!loadAlignmentConfig(selected_config, layer.options,
                           phantom_stl_path, probe_stl_path, error) ||
      !validatePlaybackMarkers(layer.options,error)) return false;
  std::cout << "Session calibration: " << selected_config << "\n";
  // A calibrated fixed world pose belongs to the calibration capture, not to
  // arbitrary later sessions. Session playback anchors the calibrated phantom
  // CAD to that session's tracked phantom rigid body.
  layer.options.use_fixed_phantom_world_pose = false;
  layer.options.draw_calibration_frame = true;
  const std::string snapshot_probe_markers =
      layer.options.probe_marker_frames_csv_path;
  std::string role_error;
  layer.probe_id =
      loadSessionRigidBodyName(session_dir, "probe", role_error).value_or("?");
  selectProbeAssetForSession(session_dir, asset_root, layer.options,
                             probe_stl_path);
  if (std::filesystem::exists(snapshot_probe_markers))
    layer.options.probe_marker_frames_csv_path = snapshot_probe_markers;
  std::string mesh_error;
  if (!loadProbeDisplayMesh(probe_stl_path, layer.options.probe_model, layer.probe_mesh, mesh_error)) {
    std::cerr << "Multi-session: " << mesh_error << "\n";
  }
  layer.options.probe_marker_frames = loadProbeMarkerFrames(
      layer.options.probe_marker_frames_csv_path,
      layer.options.probe_marker_mocap_indices.size(),
      layer.options.probe_model, mesh_error);

  const Vec3 tip = layer.options.probe_tip_in_probe_marker;
  const Quat frame_correction =
      quatFromRpy(layer.options.probe_rigid_body_rpy_correction);
  const Quat tip_correction =
      quatFromRpy(layer.options.probe_tip_in_probe_rpy_correction);
  const Quat tip_world_correction =
      quatFromRpy(layer.options.probe_tip_frame_world_rpy_correction);
  const auto axis_remap = layer.options.probe_tip_axis_remap;
  std::map<int, Frame> frame_map;
  if (!loadFrameMetadata(session_dir, frame_map, error) ||
      !loadMocapByFrame(session_dir, frame_map, tip, frame_correction,
                        axis_remap, tip_correction, tip_world_correction,
                        error)) {
    return false;
  }
  layer.frames = compactFrames(frame_map);
  role_error.clear();
  const std::string phantom_id =
      loadSessionRigidBodyName(session_dir, "phantom", role_error)
          .value_or("1");
  RawMocapSeries raw = loadRawMocapSeries(
      session_dir, layer.probe_id, phantom_id, error);
  interpolateMissingFrameMocap(layer.frames, raw, tip, frame_correction,
                               axis_remap, tip_correction,
                               tip_world_correction, 100000000LL);
  if (layer.options.prefer_configured_probe_tip) {
    for (Frame &frame : layer.frames) {
      if (!frame.probe_world.valid) continue;
      frame.probe_tip_world = makeProbeTipPose(
          frame.probe_world, tip, axis_remap, tip_correction,
          tip_world_correction);
      refreshProbeTipInPhantom(frame);
    }
  }
  setProbeTipFromLinearArray(layer.frames, layer.options);
  Pose phantom_reference = layer.options.use_fixed_phantom_world_pose
                               ? layer.options.fixed_phantom_world_pose
                               : chooseStaticPhantomReference(
                                     raw,
                                     layer.options.static_phantom_reference_samples,
                                     layer.options.static_phantom_orientation_dot_min);
  phantom_reference.valid = phantom_reference.valid ||
                            layer.options.use_fixed_phantom_world_pose;
  applyStaticPhantomReference(layer.frames, phantom_reference);
  loadImuForViewer(session_dir, layer.frames, layer.options);
  layer.options.mocap_global_frame = true;
  return !layer.frames.empty();
}

Args parseArgs(int argc, char **argv) {
  Args args;
  const std::string root = executableRoot(argv[0]);
  args.alignment_config = (std::filesystem::path(root) / "config" /
                           "phantom_alignment.yaml")
                              .string();
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--session" && i + 1 < argc) {
      args.session_dir = argv[++i];
    } else if (key == "--multi-session" && i + 1 < argc) {
      args.multi_session_dir = argv[++i];
    } else if (key == "--mocap-only") {
      args.mocap_only_requested = true;
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
        args.mocap_only_csv = argv[++i];
    } else if (key == "--l7") {
      args.l7 = true;
      args.alignment_config = (std::filesystem::path(root) / "config/phantom_alignment_l7.yaml").string();
    } else if (key == "--probe-only") {
      args.probe_only = true;
    } else if (key == "--phantom-marker-order") {
      if (i+1>=argc) throw std::runtime_error("--phantom-marker-order requires four IDs, e.g. \"1 2 3 4\"");
      std::string value=argv[++i];
      for (char &c:value) if (c==',' || c=='{' || c=='}' || c=='[' || c==']') c=' ';
      std::istringstream input(value);
      int id;
      args.phantom_marker_order.clear();
      while (input>>id) args.phantom_marker_order.push_back(id);
      if (!input.eof() || args.phantom_marker_order.size()!=4 ||
          std::set<int>(args.phantom_marker_order.begin(),args.phantom_marker_order.end()).size()!=4 ||
          std::any_of(args.phantom_marker_order.begin(),args.phantom_marker_order.end(),[](int n){return n<=0;}))
        throw std::runtime_error("--phantom-marker-order expects four distinct positive IDs in quotes, e.g. \"2 1 3 4\"");
    } else if (key == "--phantom-only") {
      args.phantom_only = true;
    } else if (key == "--save") {
      args.save_alignment = true;
    } else if (key == "--d405") {
      first_camera_is_d405 = true;
    } else if (key == "--camera-only" && i + 1 < argc) {
      args.camera_only = argv[++i];
      if (args.camera_only == "d405") first_camera_is_d405 = true;
      if (args.camera_only != "d405" && args.camera_only != "d415" && args.camera_only != "d435")
        throw std::runtime_error("--camera-only expects d405, d415 or d435");
    } else if (key == "--correct-markers-offset") {
      args.correct_marker_offsets = true;
    } else if (key == "--bota") {
      args.draw_bota = true;
    } else if (key.rfind("--", 0) != 0 &&
               std::filesystem::path(key).extension() == ".csv") {
      // Also accept: offline_viewer FILE.csv --mocap-only
      args.mocap_only_csv = key;
    } else if (key.rfind("--", 0) == 0) {
      throw std::runtime_error("Unknown option: " + key);
    }
  }
  return args;
}

std::vector<std::string> discoverSessionDirectories(const std::string &root) {
  std::vector<std::string> sessions;
  std::error_code ec;
  for (const auto &entry : std::filesystem::directory_iterator(root, ec)) {
    if (!entry.is_directory()) continue;
    const auto dir = entry.path();
    if (std::filesystem::exists(dir / "session.json") &&
        std::filesystem::exists(dir / "clarius" / "processed" /
                                "frame_metadata.csv")) {
      sessions.push_back(dir.string());
    }
  }
  std::sort(sessions.begin(), sessions.end());
  return sessions;
}

size_t sessionFrameCount(const std::string &session) {
  std::ifstream in(std::filesystem::path(session) / "clarius" / "processed" /
                   "frame_metadata.csv");
  size_t count = 0;
  std::string line;
  if (std::getline(in, line)) {
    while (std::getline(in, line)) {
      if (!trim(line).empty()) ++count;
    }
  }
  return count;
}

bool snapshotSessionCalibration(const std::string &session,
                                const std::string &source_config,
                                const SceneOptions &options,
                                const std::string &phantom_stl_path,
                                const std::string &probe_stl_path,
                                const std::string &asset_root,
                                std::string &error) {
  namespace fs = std::filesystem;
  const fs::path calibration_dir = fs::path(session) / "calibration";
  const fs::path snapshot_config = calibration_dir / "phantom_alignment.yaml";
  const fs::path static_csv = fs::path(asset_root).parent_path().parent_path() /
                              "optitrack_rigid_body_samples.csv";
  std::error_code ec;
  if (fs::exists(snapshot_config)) {
    const fs::path static_snapshot =
        calibration_dir / "phantom_static_mocap_samples.csv";
    if (!fs::exists(static_snapshot) && fs::exists(static_csv))
      fs::copy_file(static_csv, static_snapshot,
                    fs::copy_options::overwrite_existing, ec);
    return true;
  }
  fs::create_directories(calibration_dir, ec);
  if (ec) {
    error = "Could not create session calibration directory: " + ec.message();
    return false;
  }

  SceneOptions snapshot = options;
  const auto copy_file = [&](const fs::path &source, const fs::path &target) {
    if (source.empty() || !fs::exists(source)) return;
    std::error_code copy_ec;
    fs::copy_file(source, target, fs::copy_options::overwrite_existing, copy_ec);
  };
  const fs::path corrected_markers = calibration_dir / "phantom_markers_corrected.csv";
  const fs::path original_markers = calibration_dir / "phantom_markers_original.csv";
  const fs::path probe_markers = calibration_dir / "probe_marker_frames.csv";
  copy_file(options.markers_csv_path, corrected_markers);
  copy_file(options.uncorrected_markers_csv_path, original_markers);
  copy_file(options.probe_marker_frames_csv_path, probe_markers);
  const fs::path imu_frames = calibration_dir / "imu_frames.json";
  copy_file(options.imu_frames_json_path, imu_frames);
  const fs::path imu_to_cad = calibration_dir / "imu_to_cad.yaml";
  copy_file(options.imu_to_cad_yaml_path, imu_to_cad);
  if (fs::exists(corrected_markers)) snapshot.markers_csv_path = corrected_markers.string();
  if (fs::exists(original_markers))
    snapshot.uncorrected_markers_csv_path = original_markers.string();
  if (fs::exists(probe_markers))
    snapshot.probe_marker_frames_csv_path = probe_markers.string();

  copy_file(static_csv, calibration_dir / "phantom_static_mocap_samples.csv");
  if (!saveAlignmentConfig(snapshot_config.string(), snapshot,
                           phantom_stl_path, probe_stl_path, error)) return false;

  std::ofstream manifest(calibration_dir / "calibration_manifest.json");
  manifest << "{\n"
           << "  \"type\": \"immutable_session_calibration_snapshot\",\n"
           << "  \"source_alignment_config\": \"" << source_config << "\",\n"
           << "  \"phantom_static_mocap_csv\": \"phantom_static_mocap_samples.csv\",\n"
           << "  \"phantom_alignment\": \"phantom_alignment.yaml\",\n"
           << "  \"phantom_markers_corrected\": \"phantom_markers_corrected.csv\",\n"
           << "  \"probe_marker_frames\": \"probe_marker_frames.csv\"";
  if (fs::exists(imu_frames))
    manifest << ",\n  \"imu_frames\": \"imu_frames.json\"";
  if (fs::exists(imu_to_cad))
    manifest << ",\n  \"imu_to_cad\": \"imu_to_cad.yaml\"";
  manifest << "\n}\n";
  return true;
}

bool initWindow(GLFWwindow *&window) {
  if (!glfwInit()) {
    return false;
  }
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
  window = glfwCreateWindow(1500, 900, "Digital trajectory rehearsal", nullptr,
                            nullptr);
  if (!window) {
    glfwTerminate();
    return false;
  }
  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);
  glewExperimental = GL_TRUE;
  return glewInit() == GLEW_OK;
}

} // namespace


// Keep legacy diagnostics available, but show only the result summary by default.
// Early errors restore and print captured output, so failures never disappear.
class FitDiagnosticOutput {
  std::ostringstream output_, errors_;
  std::streambuf *out_ = nullptr, *err_ = nullptr;
public:
  explicit FitDiagnosticOutput(bool quiet) {
    if (quiet) { out_=std::cout.rdbuf(output_.rdbuf()); err_=std::cerr.rdbuf(errors_.rdbuf()); }
  }
  void finish(bool replay=false) {
    if (!out_) return;
    std::cout.rdbuf(out_);std::cerr.rdbuf(err_);out_=err_=nullptr;
    if (replay) {std::cout<<output_.str();std::cerr<<errors_.str();}
  }
  ~FitDiagnosticOutput() {finish(true);}
};

struct FitTerminalSummary {
  std::string name;
  bool requested=false, accepted=false, ambiguous=false, candidate=false;
  size_t used=0, rejected=0, duplicates=0;
  double rmse=std::numeric_limits<double>::quiet_NaN();
  std::vector<std::pair<double,int>> worst;
};

void summarizeFitMarkers(FitTerminalSummary &summary, const std::vector<Vec3> &cad,
                         const std::map<int,Vec3> &observed, const ProbeMarkerFit &fit) {
  for (const auto &[cad_id, tracked_id]:fit.mapping) {
    if (cad_id<=0 || size_t(cad_id)>cad.size() || !observed.count(tracked_id)) continue;
    const double residual=length(rotateEuler(cad[cad_id-1],fit.rpy_rad)+fit.translation_m-observed.at(tracked_id));
    summary.worst.emplace_back(residual,cad_id);
  }
  std::sort(summary.worst.rbegin(),summary.worst.rend());
}

void printFitTerminalSummary(const FitTerminalSummary &s, double limit) {
  if (!s.requested) return;
  std::cout<<s.name<<": "<<(s.accepted ? (s.ambiguous ? "REVIEW (ambiguous mapping)" : "OK") : "REJECTED");
  if (std::isfinite(s.rmse)) std::cout<<" | RMSE "<<s.rmse*1000<<" mm";
  else std::cout<<" | RMSE unavailable";
  std::cout<<" | limit "<<limit*1000<<" mm\n";
  std::cout<<"  Frames: "<<s.used<<" used, "<<s.rejected<<" rejected, "<<s.duplicates<<" duplicates";
  if (s.candidate) std::cout<<". Error refers to ONE diagnostic candidate frame, not the multi-frame fit";
  std::cout<<".\n";
  if (!s.worst.empty()) {
    std::cout<<"  Worst STL markers (geometric residual"<<(s.candidate ? " of candidate" : " on mean centers")<<"): ";
    for (size_t i=0;i<std::min(size_t(3),s.worst.size());++i)
      std::cout<<(i ? "; " : "")<<"M"<<s.worst[i].second<<" = "<<s.worst[i].first*1000<<" mm";
    std::cout<<".\n";
  }
}

int runViewer(int argc, char **argv) {
  Args args = parseArgs(argc, argv);
  FitDiagnosticOutput diagnostic_output(args.mocap_only_requested || !args.mocap_only_csv.empty() || args.probe_only || args.phantom_only);
  FitTerminalSummary phantom_summary, probe_summary;
  phantom_summary.name="Phantom";probe_summary.name="Probe";
  std::vector<std::string> multi_session_dirs;
  if (!args.session_dir.empty()) {
    args.session_dir = resolvePlaybackSession(args.session_dir,
        std::filesystem::path(executableRoot(argv[0])).lexically_normal().parent_path().parent_path() /
            "output");
  }
  if (!args.multi_session_dir.empty()) {
    multi_session_dirs = discoverSessionDirectories(args.multi_session_dir);
    if (multi_session_dirs.empty()) {
      std::cerr << "No dataset sessions found directly inside "
                << args.multi_session_dir << "\n";
      return 1;
    }
    const auto longest = std::max_element(
        multi_session_dirs.begin(), multi_session_dirs.end(),
        [](const std::string &a, const std::string &b) {
          return sessionFrameCount(a) < sessionFrameCount(b);
        });
    args.session_dir = *longest;
    std::cout << "Multi-session: found " << multi_session_dirs.size()
              << " sessions; longest/video session is " << args.session_dir
              << " (" << sessionFrameCount(args.session_dir) << " frames).\n";
  }
  if (args.session_dir.empty() && args.mocap_only_csv.empty()) {
    const std::filesystem::path default_csv =
        std::filesystem::path(executableRoot(argv[0])).parent_path().parent_path() /
        "ros2_ws" / "optitrack_rigid_body_samples.csv";
    if (std::filesystem::exists(default_csv))
      args.mocap_only_csv = default_csv.string();
  }
  const bool mocap_only = !args.mocap_only_csv.empty();
  if (args.l7 && !mocap_only)
    throw std::runtime_error("--l7 selects marker-fit geometry; playback reads the recorded probe model.");
  const std::string fit_model = args.l7 ? "l7hd3" : "palhd3";
  const auto fit_assets = probeDirectory(executableRoot(argv[0]), fit_model);
  const auto fit_frames = fit_assets / (fit_model + "_frames.csv");
  if (first_camera_is_d405 && args.camera_only == "d415")
    throw std::runtime_error("--d405 conflicts with --camera-only d415");
  if (!mocap_only && !args.session_dir.empty()) {
    const auto metadata = std::filesystem::path(args.session_dir)/"realsense/optitrack_extrinsics.yaml";
    if (std::filesystem::exists(metadata)) {
      const auto cams = YAML::LoadFile(metadata.string())["cameras"];
      const bool d405 = cams && static_cast<bool>(cams["d405"]);
      if (first_camera_is_d405 && cams && cams["d415"] && !d405)
        throw std::runtime_error("Session records a D415; --d405 conflicts with its calibration");
      first_camera_is_d405 = first_camera_is_d405 || d405;
    }
  }
  configureForcePlaybackOverride(executableRoot(argv[0]), args.session_dir);
  const bool probe_only = args.probe_only;
  const bool phantom_only = args.phantom_only;
  if (!args.camera_only.empty() && (!mocap_only || probe_only || phantom_only))
    throw std::runtime_error("--camera-only requires --mocap-only and excludes probe/phantom selectors");
  if (!args.phantom_marker_order.empty() && (!mocap_only || probe_only))
    throw std::runtime_error("--phantom-marker-order requires mocap fitting with the phantom selected.");
  if (probe_only && phantom_only) {
    std::cerr << "--probe-only and --phantom-only are mutually exclusive.\n";
    return 1;
  }
  if ((probe_only || phantom_only) && !mocap_only) {
    std::cerr << "No default mocap CSV found for the selected element.\n";
    return 1;
  }
  if (args.correct_marker_offsets && !mocap_only) {
    std::cerr << "--correct-markers-offset requires standalone mocap data.\n";
    return 1;
  }
  if (args.draw_bota && args.session_dir.empty()) {
    std::cerr << "--bota requires --session SESSION_DIR.\n";
    return 1;
  }
  if (args.session_dir.empty() && !mocap_only) {
    std::cerr << "Usage: offline_viewer --session SESSION_DIR "
                 "[--bota]\n"
                 "   or: offline_viewer --multi-session PARENT_DIR "
                 "\n"
                 "   or: offline_viewer --mocap-only MOCAP_CSV "
                 "[--d405] [--l7] [--probe-only|--phantom-only|--camera-only d405|d415|d435] "
                 "[--correct-markers-offset] [--phantom-marker-order IDS] [--save]\n";
    return 1;
  }

  SceneOptions scene_options;
  std::string phantom_stl_path;
  std::string probe_stl_path;
  std::string error;
  if (!mocap_only) {
    if (args.save_alignment) {
      std::cerr << "--save requires --mocap-only; session snapshots are read-only during playback.\n";
      return 1;
    }
    try {
      args.alignment_config=playbackCalibrationPath(args.session_dir);
    } catch (const std::exception &e) { std::cerr << e.what() << "\n"; return 1; }
    std::cout << "Session calibration: " << args.alignment_config << "\n";
  }
  if (!loadAlignmentConfig(args.alignment_config, scene_options,
                           phantom_stl_path, probe_stl_path, error)) {
    std::cerr << error << std::endl;
    return 1;
  }
  if (!mocap_only && !validatePlaybackMarkers(scene_options,error)) {
    std::cerr << error << "\n"; return 1;
  }
  scene_options.draw_bota = args.draw_bota;
  scene_options.draw_calibration_frame = !mocap_only;
  const std::string configured_probe_marker_frames =
      scene_options.probe_marker_frames_csv_path;
  if (mocap_only) {
    scene_options.probe_model = fit_model;
    // A CAD-to-phantom-rigid-body calibration must be expressed in the
    // phantom RB frame, not in the world pose stored by an older calibration
    // capture.  Anchor both calibration CSV playback and session playback to
    // the first stable pose from their own recording.  This makes a transform
    // saved with --save directly reusable by --session, independently of
    // where the phantom was placed in Motive.
    scene_options.use_fixed_phantom_world_pose = false;
    std::string id_error;
    if (!loadMocapCsvProbeRigidBodyName(args.mocap_only_csv, id_error))
      throw std::runtime_error(id_error);
    if (!phantom_only)
      selectProbeAssetForMocapCsv(args.mocap_only_csv, fit_model, executableRoot(argv[0]),
                                  scene_options, probe_stl_path);
  } else {
    selectProbeAssetForSession(args.session_dir, executableRoot(argv[0]),
                               scene_options, probe_stl_path);
    // Asset selection must not replace session-specific corrected marker geometry.
    scene_options.probe_marker_frames_csv_path = configured_probe_marker_frames;
    // Ignore legacy calibration-capture world poses during ordinary playback.
    scene_options.use_fixed_phantom_world_pose = false;
  }
  if (args.alignment_config.find("mounting_baseline") != std::string::npos && args.save_alignment) {
    std::cerr << "Refusing to overwrite protected mounting baseline\n";
    return 1;
  }
  if (args.correct_marker_offsets && !phantom_only) {
    if (!mocap_only) {
      std::cerr << "--correct-markers-offset requires --mocap-only.\n";
      return 1;
    }
    const auto baseline = fit_assets / "mounting_baseline" / "palhd3_frames.csv";
    if (!std::filesystem::exists(baseline)) {
      std::cerr << "Protected probe mounting baseline is missing: " << baseline << "\n";
      return 1;
    }
    scene_options.probe_marker_frames_csv_path = baseline.string();
  }

  // A calibration fit must start from the immutable CAD export transform.
  // Starting from the previously fitted transform and adding another RPY
  // correction makes every invocation cumulative and eventually separates
  // the mesh from its markers.
  if (mocap_only && !probe_only) {
    if (scene_options.uncorrected_stl_offset)
      scene_options.stl_offset = *scene_options.uncorrected_stl_offset;
    if (scene_options.uncorrected_stl_rpy)
      scene_options.stl_rpy = *scene_options.uncorrected_stl_rpy;
  }
  std::string alignment_message;
  if (scene_options.derive_stl_frame_from_markers &&
      !deriveStlFrameFromMarkers(scene_options, alignment_message)) {
    std::cerr << alignment_message << std::endl;
  } else if (!alignment_message.empty()) {
    std::cout << alignment_message << std::endl;
  }
  if (phantom_stl_path.empty()) {
    phantom_stl_path =
        (std::filesystem::path(executableRoot(argv[0])) / "assets" /
         "phantom_export" / "phantom_with_markers.stl")
            .string();
  }
  if (probe_stl_path.empty()) {
    probe_stl_path =
        (probeDirectory(executableRoot(argv[0]), scene_options.probe_model) /
         (scene_options.probe_model + "_assembly.stl"))
            .string();
  }
  if (scene_options.probe_marker_frames_csv_path.empty()) {
    scene_options.probe_marker_frames_csv_path =
        (std::filesystem::path(probe_stl_path).parent_path() /
         (scene_options.probe_model + "_frames.csv"))
            .string();
  }
  if (scene_options.markers_csv_path.empty()) {
    scene_options.markers_csv_path =
        (std::filesystem::path(executableRoot(argv[0])) / "assets" /
         "phantom_export" / "phantom_markers.csv")
            .string();
  }
  // Use saved corrected CAD geometry unless new offsets are requested.
  if (mocap_only) {
    auto originalCsv = [](std::string path) {
      const auto suffix = path.rfind("_corrected.csv");
      if (suffix != std::string::npos && suffix + 14 == path.size())
        path.replace(suffix, 14, ".csv");
      return path;
    };
    if (!probe_only) {
      if (args.correct_marker_offsets)
        scene_options.markers_csv_path = originalCsv(
            scene_options.uncorrected_markers_csv_path.empty()
                ? scene_options.markers_csv_path
                : scene_options.uncorrected_markers_csv_path);
      else if (args.phantom_marker_order.empty() &&
               scene_options.markers_csv_path.find("_corrected.csv") != std::string::npos)
        args.phantom_marker_order = scene_options.marker_mocap_indices;
      scene_options.use_marker_position_corrections = false;
      scene_options.marker_position_corrections_m.clear();
      // Recorded marker indices are transient; a saved origin anchor must
      // not exclude permutations when fitting a fresh CSV from original CAD.
      scene_options.marker_origin_anchor_mocap_index = 0;
      if (!std::filesystem::exists(scene_options.markers_csv_path)) {
        std::cerr << "Active phantom CAD markers missing: "
                  << scene_options.markers_csv_path << "\n";
        return 1;
      }
      std::cout << "Active phantom CAD markers: "
                << scene_options.markers_csv_path << "\n";
    }
    if (!phantom_only) {
      if (args.correct_marker_offsets)
        scene_options.probe_marker_frames_csv_path =
            originalCsv(scene_options.probe_marker_frames_csv_path);
      if (!std::filesystem::exists(scene_options.probe_marker_frames_csv_path)) {
        std::cerr << "Active probe CAD markers missing: "
                  << scene_options.probe_marker_frames_csv_path << "\n";
        return 1;
      }
      std::cout << "Active probe CAD markers: "
                << scene_options.probe_marker_frames_csv_path << "\n";
    }
  }
  const bool configured_draw_transducer_footprint =
      scene_options.draw_transducer_footprint;
  const bool runtime_phantom_marker_fit = mocap_only && !probe_only;
  if (mocap_only) {
    scene_options.draw_image_plane = false;
    scene_options.draw_bmode_trail = true;
  }
  if (probe_only) {
    scene_options.probe_mesh_attach_to_rigid_body = true;
    scene_options.focus_probe = true;
    scene_options.draw_probe_mesh = true;
    scene_options.draw_mesh = false;
    scene_options.draw_registration_markers = true;
    scene_options.draw_transducer_footprint = configured_draw_transducer_footprint;
    scene_options.draw_image_plane = false;
    scene_options.draw_bmode_trail = false;
    scene_options.draw_raw_mocap_trail = false;
    scene_options.draw_mocap_world_frame = true;
  }
  if (phantom_only) {
    scene_options.draw_mesh = true;
    scene_options.draw_probe_mesh = false;
    scene_options.draw_registration_markers = true;
    scene_options.draw_transducer_footprint = false;
    scene_options.draw_tip_trajectory = false;
    scene_options.draw_probe_centroid_trajectory = false;
    scene_options.draw_bmode_trail = false;
    scene_options.draw_raw_mocap_trail = false;
    scene_options.focus_probe = false;
  }

  error.clear();
  const Vec3 probe_tip_in_probe_marker = scene_options.probe_tip_in_probe_marker;
  const Quat probe_frame_correction =
      quatFromRpy(scene_options.probe_rigid_body_rpy_correction);
  const Quat probe_marker_world_correction =
      quatFromRpy(scene_options.probe_marker_world_rpy_correction);
  const Quat probe_tip_in_probe_correction =
      quatFromRpy(scene_options.probe_tip_in_probe_rpy_correction);
  const Quat probe_tip_frame_world_correction =
      quatFromRpy(scene_options.probe_tip_frame_world_rpy_correction);
  const std::array<int, 3> probe_tip_axis_remap =
      scene_options.probe_tip_axis_remap;
  std::vector<Frame> frames;
  RawMocapSeries raw_mocap_series;
  size_t loaded_bota_samples = 0;
  if (mocap_only) {
    frames = loadManualMocapCsv(args.mocap_only_csv,
                                probe_tip_in_probe_marker,
                                probe_frame_correction,
                                probe_marker_world_correction,
                                probe_tip_axis_remap,
                                probe_tip_in_probe_correction,
                                probe_tip_frame_world_correction,
                                raw_mocap_series, error);
    if (!error.empty()) {
      std::cerr << error << std::endl;
      return 1;
    }
    if (!args.camera_only.empty()) {
      fitCameraCads(frames, executableRoot(argv[0]), args.camera_only,
                    args.correct_marker_offsets, args.save_alignment);
      printCameraFits();
      const auto &camera = camera_cads[args.camera_only == "d435" ? 1 : 0];
      if (!camera.present || !camera.fit.valid || !camera.error.empty()) return 1;
      if (args.save_alignment) {
        if (args.camera_extrinsics_config.empty())
          args.camera_extrinsics_config = (std::filesystem::path(executableRoot(argv[0])).parent_path()/"calibration/realsense_optitrack_extrinsics.yaml").string();
        if (!saveCameraFits(args.camera_extrinsics_config, executableRoot(argv[0]), args.mocap_only_csv, error))
          throw std::runtime_error(error);
        std::cout << "Saved selected camera calibration; other bodies unchanged.\n";
      }
      return 0;
    }
  } else {
    std::map<int, Frame> frame_map;
    if (!loadFrameMetadata(args.session_dir, frame_map, error)) {
      std::cerr << error << std::endl;
      return 1;
    }
    // Load recorded force for the default graph; 3D arrows remain opt-in.
    {
      std::string bota_error;
      if (loadBotaForceByFrame(args.session_dir, frame_map,
                               loaded_bota_samples, bota_error) &&
          loaded_bota_samples > 0) {
        std::string orientation_error;
        Quat stored_orientation;
        if (loadBotaSensorOrientation(args.session_dir, stored_orientation,
                                      orientation_error)) {
          scene_options.bota_probe_sensor_orientation = stored_orientation;
          scene_options.bota_probe_sensor_orientation_valid = true;
          scene_options.draw_bota = args.draw_bota;
  scene_options.draw_calibration_frame = !mocap_only;
          std::cout << "BOTA: " << loaded_bota_samples
                    << " synchronized samples; transform read from run\n";
        } else {
          scene_options.draw_bota = false;
          std::cerr << "BOTA: " << orientation_error
                    << "; visualization disabled\n";
        }
      } else {
        scene_options.draw_bota = false;
        std::cerr << "BOTA: "
                  << (bota_error.empty() ? "no force samples in this session"
                                         : bota_error)
                  << "\n";
      }
    }
    if (!sessionWithoutClarius(args.session_dir) &&
        !loadMocapByFrame(args.session_dir, frame_map, probe_tip_in_probe_marker,
                          probe_frame_correction,
                          probe_tip_axis_remap,
                          probe_tip_in_probe_correction,
                          probe_tip_frame_world_correction, error)) {
      std::cerr << error << std::endl;
      return 1;
    }
    frames = compactFrames(frame_map);
  }
  if (frames.empty()) {
    std::cerr << "No frames loaded." << std::endl;
    return 1;
  }
  size_t valid_tip_count_before_interpolation = 0;
  for (const auto &f : frames) {
    if (f.has_tip_in_phantom) {
      ++valid_tip_count_before_interpolation;
    }
  }

  size_t interpolated_frame_count = 0;
  if (!mocap_only) {
    error.clear();
    std::string role_error;
    const std::string session_probe_id =
        loadSessionRigidBodyName(args.session_dir, "probe", role_error)
            .value_or("2");
    role_error.clear();
    const std::string session_phantom_id =
        loadSessionRigidBodyName(args.session_dir, "phantom", role_error)
            .value_or("1");
    raw_mocap_series = loadRawMocapSeries(
        args.session_dir, session_probe_id, session_phantom_id, error);
    if (!error.empty() && raw_mocap_series.probe.empty() &&
        raw_mocap_series.phantom.empty()) {
      std::cerr << error << std::endl;
    }
    interpolated_frame_count = interpolateMissingFrameMocap(
        frames, raw_mocap_series, probe_tip_in_probe_marker,
        probe_frame_correction, probe_tip_axis_remap,
        probe_tip_in_probe_correction,
        probe_tip_frame_world_correction, 100000000LL);
  }
  if (!mocap_only) loadSessionCameraObservations(args.session_dir,frames,executableRoot(argv[0]));
  // Keep the persisted raw fixed pose immutable. The upright basis change is
  // runtime-only; otherwise --save bakes it into YAML and the next launch
  // applies it a second time.
  Pose runtime_fixed_phantom_pose = scene_options.fixed_phantom_world_pose;
  if (scene_options.use_fixed_phantom_world_pose)
    runtime_fixed_phantom_pose.valid = true;
  applyMocapWorldUprightCorrection(
      frames, raw_mocap_series, runtime_fixed_phantom_pose,
      scene_options.mocap_world_upright_rpy);
  if (length(scene_options.mocap_world_upright_rpy) > 1e-8f) {
    std::cout << (probe_only ? "Probe" : (phantom_only ? "Phantom" : "Mocap"))
              << " upright correction RPY [rad]: "
              << scene_options.mocap_world_upright_rpy.x << ", "
              << scene_options.mocap_world_upright_rpy.y << ", "
              << scene_options.mocap_world_upright_rpy.z
              << "\n";
  }
  if (scene_options.prefer_configured_probe_tip) {
    for (Frame &frame : frames) {
      if (!frame.probe_world.valid) {
        continue;
      }
      frame.probe_tip_world =
          makeProbeTipPose(frame.probe_world, probe_tip_in_probe_marker,
                           probe_tip_axis_remap,
                           probe_tip_in_probe_correction,
                           probe_tip_frame_world_correction);
      refreshProbeTipInPhantom(frame);
    }
  }
  setProbeTipFromLinearArray(frames, scene_options);
  int static_phantom_reference_used_samples = 0;
  Pose static_phantom_reference = scene_options.use_fixed_phantom_world_pose
      ? runtime_fixed_phantom_pose
      : chooseStaticPhantomReference(
            raw_mocap_series, scene_options.static_phantom_reference_samples,
            scene_options.static_phantom_orientation_dot_min,
            &static_phantom_reference_used_samples);
  if (scene_options.use_fixed_phantom_world_pose) {
    static_phantom_reference.valid = true;
    static_phantom_reference_used_samples = 0;
    if (!probe_only)
      std::cout << "Phantom reference: fixed calibration pose\n";
  }
  const std::vector<Frame> phantom_calibration_frames = mocap_only && !probe_only ? frames : std::vector<Frame>{};
  applyStaticPhantomReference(frames, static_phantom_reference);
  if (!mocap_only)
    loadImuForViewer(args.session_dir, frames, scene_options);
  if (!mocap_only) {
    std::string marker_error;
    if (!loadRawMarkerSamplesForFrames(args.session_dir, frames,
                                       raw_mocap_series,
                                       quatFromRpy(scene_options.mocap_world_upright_rpy),
                                       probe_frame_correction,
                                       probe_marker_world_correction,
                                       100000000LL, marker_error)) {
      std::cerr << marker_error << std::endl;
    }
  }
  std::vector<Frame> marker_fit_frames =
      initialMarkerFitFrames(frames, scene_options.static_phantom_reference_samples);

  error.clear();
  std::vector<DigitalMarker> original_digital_markers;
  if (!scene_options.uncorrected_markers_csv_path.empty()) {
    original_digital_markers = loadDigitalMarkers(
        scene_options.uncorrected_markers_csv_path, error);
    if (!error.empty() && original_digital_markers.empty()) std::cerr << error << '\n';
  }
  std::map<int, Vec3> tracked_phantom_markers =
      firstCompletePhantomMarkersInPhantomFrame(marker_fit_frames);
  bool calibration_failed = false;
  bool phantom_fit_failed = false;
  bool probe_fit_failed = false;
  bool absolute_phantom_rb_fit_applied = false;
  // The corrected marker centres describe the current physical phantom and
  // are therefore the ground truth for marker identity and registration.
  // Keep the immutable export only as a diagnostic baseline for drift.
  error.clear();
  std::vector<DigitalMarker> mapping_reference_markers =
      loadDigitalMarkers(scene_options.markers_csv_path, error);
  if (!error.empty() && mapping_reference_markers.empty()) std::cerr << error << '\n';
  if (mocap_only && !probe_only && mapping_reference_markers.empty()) {
    std::cerr << "Cannot fit phantom without valid CAD marker geometry. No calibration saved.\n";
    return 1;
  }
  if (mocap_only && !probe_only && !mapping_reference_markers.empty()) {
    phantom_summary.requested=true;
    const auto multi_phantom = fitPhantomMarkersMultiFrame(
        mapping_reference_markers, phantom_calibration_frames, args.correct_marker_offsets ? .005 : .003,
        10, args.phantom_marker_order);
    std::cout << "Multi-frame phantom fit: used=" << multi_phantom.frames.size()
              << ", rejected=" << multi_phantom.rejected << ", duplicates=" << multi_phantom.duplicates
              << ", observation RMSE=" << multi_phantom.observation_rmse_m*1000.0 << " mm\n";
    phantom_summary.accepted=multi_phantom.fit.valid;
    phantom_summary.used=multi_phantom.frames.size();
    phantom_summary.rejected=multi_phantom.rejected;
    phantom_summary.duplicates=multi_phantom.duplicates;
    if (multi_phantom.fit.valid) phantom_summary.rmse=multi_phantom.observation_rmse_m;
    if (!multi_phantom.fit.valid) {
      std::cerr << "Phantom calibration failed: requires >=10 accepted distinct complete frames and acceptable RMSE. Diagnostic preview only.\n";
      calibration_failed = phantom_fit_failed = true;
    }
    if (!multi_phantom.frames.empty()) marker_fit_frames = multi_phantom.frames;
    if (!multi_phantom.mean_markers.empty()) tracked_phantom_markers = multi_phantom.mean_markers;
    else tracked_phantom_markers = firstCompletePhantomMarkersInPhantomFrame(phantom_calibration_frames);
    const auto automatic_mapping = multi_phantom.mapping.valid ? multi_phantom.mapping :
        autoMapPhantomMarkersByGeometry(mapping_reference_markers, tracked_phantom_markers, 0);
    if (automatic_mapping.valid) {
      scene_options.marker_mocap_indices = automatic_mapping.mocap_indices;
      std::cout << "Mode: " << (phantom_only ? "phantom" : "both")
                << " | phantom mapping CAD->OptiTrack ("
                << (args.phantom_marker_order.empty() ? "automatic" : "explicit") << "):";
      for (size_t i = 0; i < automatic_mapping.mocap_indices.size(); ++i)
        std::cout << ' ' << (i + 1) << "->" << automatic_mapping.mocap_indices[i];
      std::cout << " | geometry RMSE="
                << automatic_mapping.pair_distance_rmse_m * 1000.0 << " mm";
      if (automatic_mapping.mocap_origin_anchor_index > 0)
        std::cout << " | anchor CAD" << automatic_mapping.cad_origin_anchor_index
                  << "->trk" << automatic_mapping.mocap_origin_anchor_index;
      std::cout << '\n';
      if (automatic_mapping.ambiguous)
        std::cerr << "WARNING: phantom marker geometry is nearly symmetric; "
                     "the best mapping is displayed but must not be treated as "
                     "a uniquely observed marker identity.\n";

      // Solve the CAD -> phantom-RB transform directly in the rigid-body
      // frame.  The older incremental fit added Euler corrections to a
      // world-pose-dependent transform, so the same YAML did not reproduce
      // the alignment when a session placed the phantom elsewhere.
      const ProbeMarkerFit absolute_fit = fitPhantomMarkersWithKnownMapping(
          mapping_reference_markers, tracked_phantom_markers,
          automatic_mapping.mocap_indices);
      phantom_summary.ambiguous=automatic_mapping.ambiguous;
      phantom_summary.candidate=!multi_phantom.fit.valid && multi_phantom.mean_markers.empty();
      if (!multi_phantom.fit.valid && absolute_fit.valid) phantom_summary.rmse=absolute_fit.fit_rmse_m;
      std::vector<Vec3> summary_cad;
      for (const auto &marker:mapping_reference_markers) summary_cad.push_back(marker.stl_m);
      summarizeFitMarkers(phantom_summary,summary_cad,tracked_phantom_markers,absolute_fit);
      if (absolute_fit.valid) {
        scene_options.stl_rpy = absolute_fit.rpy_rad;
        scene_options.stl_offset = absolute_fit.translation_m;
        absolute_phantom_rb_fit_applied = true;
        std::cout << "Phantom CAD->RB rigid fit RMSE="
                  << absolute_fit.fit_rmse_m * 1000.0 << " mm\n";
      }
    }
  }
  error.clear();
  std::vector<DigitalMarker> digital_markers =
      loadDigitalMarkers(scene_options.markers_csv_path, error);
  if (!error.empty() && digital_markers.empty()) {
    std::cerr << error << std::endl;
  }
  if (mocap_only && !probe_only && !original_digital_markers.empty() &&
      !scene_options.marker_mocap_indices.empty()) {
    const double original_rmse = phantomMappingDistanceRmse(
        original_digital_markers, tracked_phantom_markers,
        scene_options.marker_mocap_indices);
    const double corrected_rmse = phantomMappingDistanceRmse(
        digital_markers, tracked_phantom_markers,
        scene_options.marker_mocap_indices);
    const bool active_is_original =
        scene_options.markers_csv_path ==
        scene_options.uncorrected_markers_csv_path;
    std::cout << "Dataset marker-geometry diagnostic only "
                 "(fixed CAD calibration is unchanged):\n"
              << "  original CAD pair-distance RMSE [mm]: "
              << original_rmse * 1000.0
              << "\n  " << (active_is_original ? "active/original" : "corrected CAD")
              << " pair-distance RMSE [mm]: "
              << corrected_rmse * 1000.0 << '\n';
  }
  RegistrationDebugMarkers registration_debug = buildRegistrationDebugMarkers(
      digital_markers, raw_mocap_series, static_phantom_reference,
      scene_options, scene_options.static_phantom_reference_samples,
      scene_options.static_phantom_orientation_dot_min);
  Vec3 centroid_alignment_correction{};
  const bool centroid_alignment_applied =
      runtime_phantom_marker_fit && !phantom_fit_failed && !absolute_phantom_rb_fit_applied &&
      scene_options.align_marker_centroids_to_mocap &&
      alignMarkerCentroidsToMocap(scene_options, registration_debug,
                                  centroid_alignment_correction);
  if (centroid_alignment_applied) {
    registration_debug = buildRegistrationDebugMarkers(
        digital_markers, raw_mocap_series, static_phantom_reference,
        scene_options, scene_options.static_phantom_reference_samples,
        scene_options.static_phantom_orientation_dot_min);
  }
  const MarkerErrorReport pre_fit_marker_error_report =
      computeMarkerErrorReport(marker_fit_frames, registration_debug,
                               scene_options);
  MarkerYawFit marker_yaw_fit;
  Vec3 post_yaw_centroid_alignment_correction{};
  bool post_yaw_centroid_alignment_applied = false;
  const bool fit_marker_rotation =
      runtime_phantom_marker_fit && !phantom_fit_failed && !absolute_phantom_rb_fit_applied &&
      (scene_options.fit_marker_rpy_to_mocap ||
       scene_options.align_marker_yaw_to_mocap);
  if (fit_marker_rotation) {
    marker_yaw_fit =
        scene_options.fit_marker_rpy_to_mocap
            ? fitMarkerRpyToMocap(marker_fit_frames, registration_debug,
                                   scene_options)
            : fitMarkerYawToMocap(marker_fit_frames, registration_debug,
                                  scene_options);
    if (marker_yaw_fit.valid) {
      scene_options.stl_rpy = scene_options.stl_rpy + marker_yaw_fit.rpy_rad;
      registration_debug = buildRegistrationDebugMarkers(
          digital_markers, raw_mocap_series, static_phantom_reference,
          scene_options, scene_options.static_phantom_reference_samples,
          scene_options.static_phantom_orientation_dot_min);
      const auto targets =
          mappedMocapMarkerTargets(marker_fit_frames, registration_debug,
                                   scene_options);
      const auto transformed =
          transformedDigitalMarkers(registration_debug, scene_options);
      if (!targets.empty() && !transformed.empty()) {
        const Vec3 digital_centroid =
            centroidForMappedDigitalMarkers(transformed, targets, false);
        const Vec3 target_centroid =
            centroidForMappedDigitalMarkers(transformed, targets, true);
        scene_options.stl_offset =
            scene_options.stl_offset + (target_centroid - digital_centroid);
        registration_debug = buildRegistrationDebugMarkers(
            digital_markers, raw_mocap_series, static_phantom_reference,
            scene_options, scene_options.static_phantom_reference_samples,
            scene_options.static_phantom_orientation_dot_min);
      }
      post_yaw_centroid_alignment_applied =
          scene_options.align_marker_centroids_to_mocap &&
          alignMarkerCentroidsToMocap(scene_options, registration_debug,
                                      post_yaw_centroid_alignment_correction);
      if (post_yaw_centroid_alignment_applied) {
        registration_debug = buildRegistrationDebugMarkers(
            digital_markers, raw_mocap_series, static_phantom_reference,
            scene_options, scene_options.static_phantom_reference_samples,
            scene_options.static_phantom_orientation_dot_min);
      }
    }
  }

  error.clear();
  std::vector<RawMocapPoint> raw_mocap_trail;
  if (mocap_only) {
    raw_mocap_trail.reserve(frames.size());
    for (const auto &frame : frames) {
      if (!frame.has_tip_in_phantom) {
        continue;
      }
      RawMocapPoint point;
      point.timestamp_ns = frame.timestamp_ns;
      point.world = frame.probe_tip_world.p;
      point.phantom_local = frame.tip_in_phantom;
      point.valid = true;
      raw_mocap_trail.push_back(point);
    }
  } else {
    raw_mocap_trail =
        loadRawMocapTipTrail(args.session_dir, probe_tip_in_probe_marker,
                              probe_frame_correction,
                              probe_tip_axis_remap,
                              probe_tip_in_probe_correction,
                              probe_tip_frame_world_correction,
                              static_phantom_reference.valid
                                  ? &static_phantom_reference
                                  : nullptr,
                             error);
    if (!error.empty() && raw_mocap_trail.empty()) {
      std::cerr << error << std::endl;
    }
  }

  Mesh phantom;
  if (!loadStl(phantom_stl_path, phantom, error)) {
    std::cerr << error << std::endl;
  }
  Mesh probe_mesh;
  error.clear();
  if (!loadProbeDisplayMesh(probe_stl_path, scene_options.probe_model, probe_mesh, error)) {
    std::cerr << error << std::endl;
  }
  Mesh bota_mesh;
  error.clear();
  std::vector<Vec3> probe_marker_frames;
  if (!phantom_only) {
    probe_marker_frames = loadProbeMarkerFrames(
        scene_options.probe_marker_frames_csv_path,
        scene_options.probe_marker_mocap_indices.size(),
        scene_options.probe_model, error);
    if (!error.empty()) {
      std::cerr << error << std::endl;
      return 1;
    }
  }
  scene_options.probe_marker_frames = probe_marker_frames;
  if (mocap_only) {
    fitCameraCads(frames,executableRoot(argv[0]));
    const auto optical_config=args.camera_extrinsics_config.empty()
        ? (std::filesystem::path(executableRoot(argv[0])).parent_path()/"calibration/realsense_optitrack_extrinsics.yaml").string()
        : args.camera_extrinsics_config;
    try { loadCameraOpticalCalibration(optical_config); }
    catch(const std::exception& e) {std::cerr<<"Camera optical calibration: "<<e.what()<<"\n";return 1;}
    for (const auto &camera:camera_cads)
      if (camera.present && (!camera.fit.valid || !camera.error.empty())) calibration_failed=true;
  }
  if (!mocap_only) {
    fitCameraCads(frames,std::filesystem::path(executableRoot(argv[0])).lexically_normal().string());
    loadCameraOpticalCalibration((std::filesystem::path(args.session_dir)/"realsense/optitrack_extrinsics.yaml").string());
    loadSessionCameraMedia(executableRoot(argv[0]));
    printCameraFits();
  }
  if (mocap_only && !phantom_only) {
    const std::optional<Vec3> tracked_marker_centroid_probe =
        meanProbeMarkerCentroidInProbeFrame(frames);
    if (!tracked_marker_centroid_probe) {
      std::cerr << "No tracked probe-marker centroid: diagnostic preview uses the configured transform.\n";
      calibration_failed = probe_fit_failed = true;
    }
    Vec3 cad_marker_centroid{};
    for (const Vec3 &marker : probe_marker_frames) {
      cad_marker_centroid = cad_marker_centroid + marker;
    }
    cad_marker_centroid =
        cad_marker_centroid / static_cast<float>(probe_marker_frames.size());
    // Explicit acceptance limits; marker-offset correction is a separate operation.
    const double probe_fit_rmse_limit_m = args.correct_marker_offsets ? 0.005 : 0.003;
    const auto multi_fit = fitProbeMarkersMultiFrame(probe_marker_frames, frames, probe_fit_rmse_limit_m);
    probe_summary.requested=true;probe_summary.accepted=multi_fit.fit.valid;
    probe_summary.used=multi_fit.used;probe_summary.rejected=multi_fit.rejected;probe_summary.duplicates=multi_fit.duplicates;
    probe_summary.candidate=!multi_fit.fit.valid && multi_fit.preview_fit.valid;
    probe_summary.rmse=multi_fit.fit.valid ? multi_fit.observation_rmse_m :
        (multi_fit.preview_fit.valid ? multi_fit.preview_fit.fit_rmse_m : std::numeric_limits<double>::quiet_NaN());
    summarizeFitMarkers(probe_summary,probe_marker_frames,
        multi_fit.fit.valid ? multi_fit.mean_markers : multi_fit.preview_markers,
        multi_fit.fit.valid ? multi_fit.fit : multi_fit.preview_fit);
    const auto &tracked_probe_markers = multi_fit.mean_markers;
    const auto &probe_marker_fit = multi_fit.fit;
    std::cout << "Multi-frame probe fit: used=" << multi_fit.used
              << ", rejected=" << multi_fit.rejected << ", duplicates=" << multi_fit.duplicates
              << ", complete=" << multi_fit.complete
              << ", invalid/incomplete=" << multi_fit.invalid
              << ", rigid-fit rejected=" << multi_fit.rigid_rejected;
    if (std::isfinite(multi_fit.observation_rmse_m))
      std::cout << ", observation RMSE=" << multi_fit.observation_rmse_m * 1000.0 << " mm";
    else std::cout << ", observation RMSE=N/A";
    std::cout << "\n";
    if (probe_marker_fit.valid) {
      scene_options.probe_stl_rpy_probe = probe_marker_fit.rpy_rad;
      scene_options.probe_stl_offset_probe_m = probe_marker_fit.translation_m;
      scene_options.probe_tip_in_probe_marker =
          rotateEuler(scene_options.probe_active_surface_center_cad_m, probe_marker_fit.rpy_rad) +
          probe_marker_fit.translation_m;
      setProbeTipFromLinearArray(frames, scene_options);
      scene_options.probe_marker_mocap_indices.assign(
          probe_marker_frames.size(), 0);
      for (const auto &[cad_index, mocap_index] : probe_marker_fit.mapping) {
        if (cad_index > 0 &&
            static_cast<size_t>(cad_index) <=
                scene_options.probe_marker_mocap_indices.size()) {
          scene_options.probe_marker_mocap_indices[
              static_cast<size_t>(cad_index - 1)] = mocap_index;
        }
      }
      std::cout << "Mode: " << (probe_only ? "probe" : "both")
                << " | probe " << probe_marker_frames.size()
                << "-marker rigid fit RMSE="
                << probe_marker_fit.fit_rmse_m * 1000.0 << " mm";
      {
        std::cout << " | mapping:";
        for (const auto &[cad_index, mocap_index] : probe_marker_fit.mapping)
          std::cout << " " << cad_index << "->" << mocap_index;
      }
      std::cout << '\n';
      if (args.correct_marker_offsets && args.save_alignment && !calibration_failed) {
        std::string save_message;
        if (!saveCorrectedProbeMarkerFrames(
                scene_options.probe_marker_frames_csv_path,
                probe_marker_frames, tracked_probe_markers, probe_marker_fit,
                save_message, multi_fit.used,
                fit_frames.string())) {
          std::cerr << save_message << "\n";
          return 1;
        }
        std::cout << save_message << "\n";
        const auto original = fit_frames;
        scene_options.probe_marker_frames_csv_path =
            (original.parent_path() / (original.stem().string() + "_corrected.csv")).string();
      }
    } else {
      std::cerr << "Probe calibration failed: requires >=10 accepted distinct frames, with RMSE < "
                << probe_fit_rmse_limit_m * 1000.0 << " mm. "
                << multi_fit.complete << " complete six-marker observations; "
                << multi_fit.rigid_rejected << " rejected by rigid fitting.\n";
      if (std::isfinite(multi_fit.best_frame_rmse_m))
        std::cerr << "Best individual-frame rigid RMSE=" << multi_fit.best_frame_rmse_m * 1000.0 << " mm.\n";
      calibration_failed = probe_fit_failed = true;
      if (multi_fit.preview_fit.valid) {
        scene_options.probe_stl_rpy_probe = multi_fit.preview_fit.rpy_rad;
        scene_options.probe_stl_offset_probe_m = multi_fit.preview_fit.translation_m;
        scene_options.probe_marker_mocap_indices.clear();
        for (const auto &[cad_id, tracked_id] : multi_fit.preview_fit.mapping)
          scene_options.probe_marker_mocap_indices.push_back(tracked_id);
        setProbeTipFromLinearArray(frames, scene_options);
        std::cerr << "Showing best single-frame candidate for diagnosis; this is NOT an accepted multi-frame calibration.\n";
      } else {
        std::cerr << "No fitted candidate available; showing the configured transform for diagnosis.\n";
      }
      std::cerr << "No transform saved. Opening diagnostic viewer.\n";
    }
  } else if (!phantom_only) {
    std::cout << "Probe STL alignment: using saved transform from "
              << args.alignment_config << "\n";
  }
  if (!probe_fit_failed && probe_mesh.valid && scene_options.probe_stl_auto_fit_to_tip) {
    if (args.save_alignment && mocap_only) {
      scene_options.probe_mesh_attach_to_rigid_body = true;
      scene_options.draw_probe_mesh = true;
    }
    const std::optional<Vec3> mean_probe_marker_centroid_probe =
        meanProbeMarkerCentroidInProbeFrame(frames);
    const Vec3 probe_mesh_target_tip =
        meanProbeTipInProbeFrame(frames).value_or(probe_tip_in_probe_marker);
    Vec3 raw_tip =
        rawMeshTipMeters(probe_mesh, scene_options.probe_stl_scale);
    Vec3 raw_center =
        rawMeshCenterMeters(probe_mesh, scene_options.probe_stl_scale);

    if (scene_options.probe_stl_preserve_saved_center) {
      Vec3 saved_cad_center_probe =
          probe_mesh_target_tip +
          rotateEuler(raw_center - raw_tip,
                      scene_options.probe_stl_preferred_rpy_probe);
      if (scene_options.probe_rb_origin_to_cad_center_m) {
        saved_cad_center_probe =
            rotate(probe_tip_frame_world_correction,
                   *scene_options.probe_rb_origin_to_cad_center_m);
      } else if (mean_probe_marker_centroid_probe &&
          scene_options.probe_marker_centroid_to_cad_center_m) {
        saved_cad_center_probe =
            *mean_probe_marker_centroid_probe +
            *scene_options.probe_marker_centroid_to_cad_center_m;
      } else if (mean_probe_marker_centroid_probe) {
        scene_options.probe_marker_centroid_to_cad_center_m =
            saved_cad_center_probe - *mean_probe_marker_centroid_probe;
      }

      scene_options.probe_stl_rpy_probe =
          fitProbeMeshRpyPreservingTipAndCenter(
              raw_tip, raw_center, probe_mesh_target_tip,
              saved_cad_center_probe,
              scene_options.probe_stl_preferred_rpy_probe);
      scene_options.probe_stl_offset_probe_m =
          probe_mesh_target_tip -
          rotateEuler(raw_tip, scene_options.probe_stl_rpy_probe);

      const Vec3 fitted_center =
          rotateEuler(raw_center, scene_options.probe_stl_rpy_probe) +
          scene_options.probe_stl_offset_probe_m;
      const float raw_tip_to_center_m = length(raw_center - raw_tip);
      const float target_tip_to_center_m =
          length(saved_cad_center_probe - probe_mesh_target_tip);
      std::cout << "Probe STL constrained fit:\n"
                << "  tip is fixed exactly to calibrated tip\n"
                << "  STL tip -> CAD-center length [mm]: "
                << raw_tip_to_center_m * 1000.0f << "\n"
                << "  target tip -> CAD-center length [mm]: "
                << target_tip_to_center_m * 1000.0f << "\n"
                << "  RB-origin -> CAD-center error [mm]: "
                << 1000.0f * length(fitted_center - saved_cad_center_probe)
                << "\n";
      if (scene_options.probe_rb_origin_to_cad_center_m) {
        std::cout << "  saved RB-origin -> CAD-center [m]: "
                  << scene_options.probe_rb_origin_to_cad_center_m->x << ", "
                  << scene_options.probe_rb_origin_to_cad_center_m->y << ", "
                  << scene_options.probe_rb_origin_to_cad_center_m->z << "\n";
        std::cout << "  corrected RB-origin -> CAD-center target [m]: "
                  << saved_cad_center_probe.x << ", "
                  << saved_cad_center_probe.y << ", "
                  << saved_cad_center_probe.z << "\n";
      }
      std::cout << "  fitted rpy [rad]: "
                << scene_options.probe_stl_rpy_probe.x << ", "
                << scene_options.probe_stl_rpy_probe.y << ", "
                << scene_options.probe_stl_rpy_probe.z << "\n";
    } else {
      scene_options.probe_stl_offset_probe_m =
          probe_mesh_target_tip -
          rotateEuler(raw_tip, scene_options.probe_stl_rpy_probe);
    }
    if (scene_options.probe_stl_fit_marker_surface_offset) {
      const std::vector<Vec3> probe_markers_probe =
          meanProbeMarkersInProbeFrame(frames);
      Vec3 surface_target_center =
          rotateEuler(raw_center, scene_options.probe_stl_rpy_probe) +
          scene_options.probe_stl_offset_probe_m;
      if (scene_options.probe_rb_origin_to_cad_center_m) {
        surface_target_center =
            rotate(probe_tip_frame_world_correction,
                   *scene_options.probe_rb_origin_to_cad_center_m);
      }
      const ProbeSurfaceFitReport surface_report = fitProbeSurfaceOffset(
          probe_mesh, probe_markers_probe, raw_tip, raw_center,
          probe_mesh_target_tip, surface_target_center, scene_options);
      if (surface_report.valid) {
        std::cout << "Probe STL marker-surface fit:\n"
                  << "  markers=" << surface_report.markers
                  << " sampled_triangles="
                  << surface_report.sampled_triangles << "\n"
                  << "  target marker surface offset [mm]: "
                  << scene_options.probe_stl_marker_surface_offset_m *
                         1000.0f
                  << "\n"
                  << "  yaw-y-only: "
                  << (scene_options.probe_stl_marker_surface_yaw_y_only
                          ? "yes"
                          : "no")
                  << "\n"
                  << "  rotate about STL tip pivot: "
                  << (scene_options
                              .probe_stl_marker_surface_rotate_about_centroid
                          ? "yes"
                          : "no")
                  << "\n"
                  << "  shift after rotation: "
                  << (scene_options
                              .probe_stl_marker_surface_shift_after_rotation
                          ? "yes"
                          : "no")
                  << "\n"
                  << "  mean marker surface distance [mm]: "
                  << surface_report.mean_marker_distance_m * 1000.0
                  << "\n"
                  << "  surface offset error mean/rmse/max [mm]: "
                  << surface_report.mean_surface_error_m * 1000.0 << " / "
                  << surface_report.rmse_surface_error_m * 1000.0 << " / "
                  << surface_report.max_surface_error_m * 1000.0 << "\n"
                  << "  tip error after surface fit [mm]: "
                  << surface_report.tip_error_m * 1000.0 << "\n"
                  << "  CAD-center error after surface fit [mm]: "
                  << surface_report.center_error_m * 1000.0 << "\n";
      } else {
        std::cout << "Probe STL marker-surface fit: no probe markers\n";
      }
    }
    applyManualProbeStlAdjustments(scene_options, raw_tip);
  }

  // Compose the physical sensor mount after the final CAD-to-rigid-body fit.
  Mesh bota_mount_reference_mesh;
  if (scene_options.draw_bota) {
    const std::string bota_stl_path =
        (std::filesystem::path(executableRoot(argv[0])) / "assets" / "bota" /
         "BFT_SENS_M8" / "mounting.STL")
            .string();
    error.clear();
    if (!loadStl(bota_stl_path, bota_mesh, error)) {
      std::cerr << "BOTA mesh: " << error << std::endl;
    }
    const auto cad_mount_path=std::filesystem::path(probe_stl_path).parent_path()/"bota_mount.yaml";
    const bool cad_mount_loaded=loadBotaCadMount(cad_mount_path.string(),bota_mesh,scene_options);
    if (!cad_mount_loaded) {
      // The CAGE display mesh also contains the external shell and the tall
      // OptiTrack marker supports.  Its extremum is therefore not the physical
      // BOTA mounting flange.  For this assembly, place the sensor on the rear
      // face of the inner shell, which keeps it between the inner and external
      // shells.  Other probe meshes retain their existing surface-based mount.
      // Hiding the stand is visual only; preserve the existing Bota mount geometry.
      Mesh complete_probe_mount_mesh;
      std::string mount_geometry_error;
      const Mesh *bota_mount_reference = &probe_mesh;
      if (loadStl(probe_stl_path, complete_probe_mount_mesh, mount_geometry_error))
        bota_mount_reference = &complete_probe_mount_mesh;
      const std::filesystem::path inner_shell_path =
          std::filesystem::path(probe_stl_path).parent_path() /
          "intern_shell.stl";
      if (std::filesystem::exists(inner_shell_path)) {
        std::string inner_shell_error;
        if (loadStl(inner_shell_path.string(), bota_mount_reference_mesh,
                    inner_shell_error)) {
          bota_mount_reference = &bota_mount_reference_mesh;
          std::cout << "BOTA mount reference: " << inner_shell_path << "\n";
        } else {
          std::cerr << "BOTA mount reference: " << inner_shell_error
                    << "; using the complete probe mesh\n";
        }
      }
      const bool mount_on_probe_rear_axis =
          bota_mount_reference == &bota_mount_reference_mesh;
      deriveBotaMountTransform(*bota_mount_reference, bota_mesh,
                              mount_on_probe_rear_axis, scene_options);
    }
    if (bota_mesh.valid) {
      const Vec3 &origin = scene_options.bota_sensor_origin_in_probe_m;
      const Vec3 &centroid = scene_options.bota_mesh_centroid_in_probe_m;
      std::cout << "BOTA geometry in probe frame: origin=[" << origin.x
                << ", " << origin.y << ", " << origin.z
                << "] m, centroid=[" << centroid.x << ", " << centroid.y
                << ", " << centroid.z << "] m\n";
    }
  }

  if (args.correct_marker_offsets && !probe_only && !calibration_failed) {
    MarkerErrorReport before_refit =
        computeMarkerErrorReport(marker_fit_frames, registration_debug,
                                 scene_options);
    if (marker_yaw_fit.valid) {
      before_refit.fitted_yaw_rad = marker_yaw_fit.yaw_rad;
      before_refit.fitted_rpy_rad = marker_yaw_fit.rpy_rad;
    }
    std::cout << "Correcting phantom marker offsets\n";
    printMarkerErrorSummary(before_refit);
    if (refitMarkerPositionOffsets(scene_options, before_refit)) {
      MarkerErrorReport after_refit =
          computeMarkerErrorReport(marker_fit_frames, registration_debug,
                                   scene_options);
      if (marker_yaw_fit.valid) {
        after_refit.fitted_yaw_rad = marker_yaw_fit.yaw_rad;
        after_refit.fitted_rpy_rad = marker_yaw_fit.rpy_rad;
      }
      std::cout << "After correction: ";
      printMarkerErrorSummary(after_refit);
    } else {
      std::cout << "  no matched marker residuals available\n";
    }
  }

  if (args.save_alignment && calibration_failed)
    std::cerr << "SAVE BLOCKED: a requested fit failed; existing calibration files are unchanged.\n";
  if (args.save_alignment && !calibration_failed) {
    const bool have_cameras=std::any_of(camera_cads.begin(),camera_cads.end(),[](const auto &c){return c.present;});
    if (have_cameras) {
      if (args.camera_extrinsics_config.empty())
        args.camera_extrinsics_config = (std::filesystem::path(executableRoot(argv[0])).parent_path()/"calibration/realsense_optitrack_extrinsics.yaml").string();
      if (!saveCameraFits(args.camera_extrinsics_config,executableRoot(argv[0]),args.mocap_only_csv,error)) {
        std::cerr << "Camera calibration save failed: " << error << "\n";
        return 1;
      }
      std::cout << "Saved camera extrinsics: " << args.camera_extrinsics_config << "\n";
    }
    SceneOptions options_to_save = scene_options;
    if (mocap_only || probe_only) {
      options_to_save.draw_transducer_footprint =
          configured_draw_transducer_footprint;
    }
    error.clear();
    if (saveAlignmentConfig(args.alignment_config, options_to_save,
                            phantom_stl_path, probe_stl_path, error)) {
      std::cout << "Saved alignment config: " << args.alignment_config
                << "\n";
    } else {
      std::cerr << error << std::endl;
      return 1;
    }
  }

  if (!mocap_only && args.multi_session_dir.empty())
    applyFixedFpsTimeline(args.session_dir,frames);

  size_t valid_tip_count = 0;
  size_t probe_marker_count = 0;
  size_t robot_base_marker_count = 0;
  size_t phantom_marker_count = 0;
  for (const auto &f : frames) {
    if (f.has_tip_in_phantom) {
      ++valid_tip_count;
    }
    probe_marker_count += f.probe_markers.size();
    robot_base_marker_count += f.robot_base_markers.size();
    phantom_marker_count += f.phantom_markers.size();
  }
  MarkerErrorReport marker_error_report =
      computeMarkerErrorReport(marker_fit_frames, registration_debug,
                               scene_options);
  if (marker_yaw_fit.valid) {
    marker_error_report.fitted_yaw_rad = marker_yaw_fit.yaw_rad;
    marker_error_report.fitted_rpy_rad = marker_yaw_fit.rpy_rad;
  }
  if (mocap_only) {
    if (probe_only) {
      std::cout << "Probe markers: " << probe_marker_count << " samples\n";
      std::cout << "Probe STL alignment: " << probe_marker_frames.size()
                << " CAD marker origins -> tracked probe markers\n";
    } else {
      std::cout << "Phantom markers: " << phantom_marker_count
                << " samples\n";
      printMarkerErrorReport(marker_error_report);
    }
  }
  std::vector<MultiSessionLayer> multi_layers;
  if (!multi_session_dirs.empty()) {
    const std::array<ImVec4, 8> palette{{
        {0.20f, 0.85f, 1.00f, 0.95f}, {1.00f, 0.35f, 0.25f, 0.95f},
        {0.35f, 1.00f, 0.35f, 0.95f}, {0.95f, 0.35f, 1.00f, 0.95f},
        {1.00f, 0.80f, 0.20f, 0.95f}, {0.35f, 0.55f, 1.00f, 0.95f},
        {1.00f, 0.55f, 0.15f, 0.95f}, {0.65f, 1.00f, 0.75f, 0.95f}}};
    size_t color_index = 0;
    for (const std::string &session : multi_session_dirs) {
      if (session == args.session_dir) continue;
      MultiSessionLayer layer;
      std::string layer_error;
      if (!loadMultiSessionLayer(session, executableRoot(argv[0]), layer,
                                 layer_error)) {
        std::cerr << "Multi-session: skipped " << session << ": "
                  << layer_error << "\n";
        continue;
      }
      layer.color = palette[color_index++ % palette.size()];
      std::cout << "Multi-session: loaded " << layer.name << " ("
                << layer.frames.size() << " frames, probe ID "
                << layer.probe_id << ").\n";
      multi_layers.push_back(std::move(layer));
    }
  }

  // Always print diagnostics before opening the viewer.
  {
    if (mocap_only && !probe_only) {
      std::cout << "Mapped marker error before rotation fit:\n";
      printMarkerErrorReport(pre_fit_marker_error_report);
    }
    std::cout << "Loaded frames: " << frames.size() << "\n";
    if (!phantom_only)
      std::cout << "Frames with probe pose: " << valid_tip_count << "\n";
    std::cout << "Frames valid before interpolation: "
              << valid_tip_count_before_interpolation << "\n";
    std::cout << "Frames filled by raw mocap interpolation: "
              << interpolated_frame_count << "\n";
    if (!probe_only) {
      std::cout << "Static phantom reference: "
                << (static_phantom_reference.valid ? "yes" : "no") << "\n";
      std::cout << "Static phantom reference samples used: "
                << static_phantom_reference_used_samples << "\n";
    }
    std::cout << "Static marker fit frames used: "
              << marker_fit_frames.size() << "\n";
    if (!probe_only && static_phantom_reference.valid) {
      std::cout << "Static phantom position [m]: "
                << static_phantom_reference.p.x << ", "
                << static_phantom_reference.p.y << ", "
                << static_phantom_reference.p.z << "\n";
      std::cout << "Static phantom quaternion xyzw: "
                << static_phantom_reference.q.x << ", "
                << static_phantom_reference.q.y << ", "
                << static_phantom_reference.q.z << ", "
                << static_phantom_reference.q.w << "\n";
      int printed_raw_phantom = 0;
      const Quat upright_q =
          quatFromRpy(scene_options.mocap_world_upright_rpy);
      for (const Frame &frame : frames) {
        if (!frame.phantom_world_csv.valid) {
          continue;
        }
        const Vec3 upright_position = rotate(upright_q,
                                             frame.phantom_world_csv.p);
        const Vec3 delta = upright_position - static_phantom_reference.p;
        std::cout << "Phantom RB frame " << frame.frame_index
                  << " upright position [m]: " << upright_position.x << ", "
                  << upright_position.y << ", " << upright_position.z
                  << " delta_static [mm]: "
                  << delta.x * 1000.0f << ", " << delta.y * 1000.0f
                  << ", " << delta.z * 1000.0f << "\n";
        if (++printed_raw_phantom >= 5) {
          break;
        }
      }
    }
    std::cout << "Raw probe pose samples: " << raw_mocap_series.probe.size()
              << "\n";
    std::cout << "Raw phantom pose samples: "
              << raw_mocap_series.phantom.size() << "\n";
    std::cout << "Saved probe rigid-body markers: " << probe_marker_count
              << "\n";
    std::cout << "Saved robot-base rigid-body markers: "
              << robot_base_marker_count << "\n";
    std::cout << "Saved phantom rigid-body markers: " << phantom_marker_count
              << "\n";
    std::cout << "Raw mocap probe-tip samples: " << raw_mocap_trail.size()
              << "\n";
    if (!probe_only) {
      std::cout << "Digital marker samples: " << digital_markers.size() << "\n";
      std::cout << "Centroid alignment applied: "
                << (centroid_alignment_applied ? "yes" : "no") << "\n";
      if (centroid_alignment_applied) {
        std::cout << "Centroid alignment correction [m]: "
                  << centroid_alignment_correction.x << ", "
                  << centroid_alignment_correction.y << ", "
                  << centroid_alignment_correction.z << "\n";
      }
      std::cout << "Marker RPY alignment applied: "
                << (marker_yaw_fit.valid ? "yes" : "no") << "\n";
      if (marker_yaw_fit.valid) {
        std::cout << "Marker RPY correction [rad]: "
                  << marker_yaw_fit.rpy_rad.x << ", "
                  << marker_yaw_fit.rpy_rad.y << ", "
                  << marker_yaw_fit.rpy_rad.z << "\n";
        std::cout << "Marker RPY fit RMSE [m]: " << marker_yaw_fit.rmse_m
                  << "\n";
        std::cout << "Marker RPY fit target pairs: "
                  << marker_yaw_fit.match_count << "\n";
      }
      if (post_yaw_centroid_alignment_applied) {
        std::cout << "Post-fit centroid correction [m]: "
                  << post_yaw_centroid_alignment_correction.x << ", "
                  << post_yaw_centroid_alignment_correction.y << ", "
                  << post_yaw_centroid_alignment_correction.z << "\n";
      }
      if (registration_debug.has_digital_centroid) {
        std::cout << "STL marker centroid in phantom frame [m]: "
                  << registration_debug.digital_centroid.x << ", "
                  << registration_debug.digital_centroid.y << ", "
                  << registration_debug.digital_centroid.z << "\n";
        if (static_phantom_reference.valid) {
          const Vec3 digital_centroid_world =
              transformPoint(static_phantom_reference,
                             registration_debug.digital_centroid);
          std::cout << "STL marker centroid in mocap world [m]: "
                    << digital_centroid_world.x << ", "
                    << digital_centroid_world.y << ", "
                    << digital_centroid_world.z << "\n";
        }
      }
      if (registration_debug.has_digital_plane) {
        std::cout << "STL marker plane x axis: "
                  << registration_debug.digital_axis_x.x << ", "
                  << registration_debug.digital_axis_x.y << ", "
                  << registration_debug.digital_axis_x.z << "\n";
        std::cout << "STL marker plane y axis: "
                  << registration_debug.digital_axis_y.x << ", "
                  << registration_debug.digital_axis_y.y << ", "
                  << registration_debug.digital_axis_y.z << "\n";
        std::cout << "STL marker plane normal z axis: "
                  << registration_debug.digital_axis_z.x << ", "
                  << registration_debug.digital_axis_z.y << ", "
                  << registration_debug.digital_axis_z.z << "\n";
      }
      if (registration_debug.has_mocap_centroid) {
        std::cout << "Mocap marker centroid in phantom frame [m]: "
                  << registration_debug.mocap_centroid_phantom.x << ", "
                  << registration_debug.mocap_centroid_phantom.y << ", "
                  << registration_debug.mocap_centroid_phantom.z << "\n";
        std::cout << "Mocap marker centroid in mocap world [m]: "
                  << registration_debug.mocap_centroid_world.x << ", "
                  << registration_debug.mocap_centroid_world.y << ", "
                  << registration_debug.mocap_centroid_world.z << "\n";
      }
    }
    if (mocap_only && !probe_only) {
      printMarkerErrorReport(marker_error_report);
    }
    if (!probe_only) {
      std::cout << "Phantom STL vertices: " << phantom.vertices.size() << "\n";
      std::cout << "Phantom STL path: " << phantom_stl_path << "\n";
    }
    if (!phantom_only) {
      std::cout << "Probe STL vertices: " << probe_mesh.vertices.size() << "\n";
      std::cout << "Probe STL path: " << probe_stl_path << "\n";
    }
    std::cout << "Probe-only mode: " << (probe_only ? "yes" : "no") << "\n";
    std::cout << "Probe mesh follows: "
              << (scene_options.probe_mesh_attach_to_rigid_body
                      ? "probe rigid body"
                      : "estimated tip")
              << "\n";
    std::cout << "Probe tracking point in rigid-body frame [m]: "
              << probe_tip_in_probe_marker.x << ", "
              << probe_tip_in_probe_marker.y << ", "
              << probe_tip_in_probe_marker.z << "\n";
    std::cout << "Probe rigid-body world-frame RPY correction [rad]: "
              << scene_options.probe_rigid_body_rpy_correction.x << ", "
              << scene_options.probe_rigid_body_rpy_correction.y << ", "
              << scene_options.probe_rigid_body_rpy_correction.z << "\n";
    std::cout << "Probe marker world-frame RPY correction [rad]: "
              << scene_options.probe_marker_world_rpy_correction.x << ", "
              << scene_options.probe_marker_world_rpy_correction.y << ", "
              << scene_options.probe_marker_world_rpy_correction.z << "\n";
    std::cout << "Probe tip axis remap: [" << probe_tip_axis_remap[0] << ", "
              << probe_tip_axis_remap[1] << ", " << probe_tip_axis_remap[2]
              << "]\n";
    const Vec3 remapped_tip_in_probe =
        remapAxes(probe_tip_in_probe_marker, probe_tip_axis_remap);
    const Vec3 corrected_tip_in_probe =
        rotate(probe_tip_in_probe_correction, remapped_tip_in_probe);
    std::cout << "Probe tip in-probe-frame RPY correction [rad]: "
              << scene_options.probe_tip_in_probe_rpy_correction.x << ", "
              << scene_options.probe_tip_in_probe_rpy_correction.y << ", "
              << scene_options.probe_tip_in_probe_rpy_correction.z << "\n";
    std::cout << "Probe tip frame world-frame RPY correction [rad]: "
              << scene_options.probe_tip_frame_world_rpy_correction.x << ", "
              << scene_options.probe_tip_frame_world_rpy_correction.y << ", "
              << scene_options.probe_tip_frame_world_rpy_correction.z << "\n";
    std::cout << "Remapped probe tracking point in rigid-body frame [m]: "
              << remapped_tip_in_probe.x << ", " << remapped_tip_in_probe.y
              << ", " << remapped_tip_in_probe.z << "\n";
    std::cout << "Corrected probe tracking point in rigid-body frame [m]: "
              << corrected_tip_in_probe.x << ", "
              << corrected_tip_in_probe.y << ", "
              << corrected_tip_in_probe.z << "\n";
    for (const Frame &frame : frames) {
      if (!frame.probe_world.valid || !frame.probe_tip_world.valid) {
        continue;
      }
      const Vec3 tracking_point_world =
          transformPoint(frame.probe_world, corrected_tip_in_probe);
      const Vec3 tracking_point_offset =
          tracking_point_world - frame.probe_world.p;
      const Vec3 display_offset =
          frame.probe_tip_world.p - frame.probe_world.p;
      if (frame.probe_tip_world_csv.valid) {
        const Vec3 csv_offset =
            frame.probe_tip_world_csv.p - frame.probe_world.p;
        std::cout << "First CSV probe_tip raw world [m]: "
                  << frame.probe_tip_world_csv.p.x << ", "
                  << frame.probe_tip_world_csv.p.y << ", "
                  << frame.probe_tip_world_csv.p.z << "\n";
        std::cout << "First CSV probe_tip raw RB-origin offset [m]: "
                  << csv_offset.x << ", " << csv_offset.y << ", "
                  << csv_offset.z << "\n";
      }
      std::cout << "First tracking point world [m]: "
                << tracking_point_world.x << ", "
                << tracking_point_world.y << ", "
                << tracking_point_world.z << "\n";
      std::cout << "First display/corrected tip world [m]: "
                << frame.probe_tip_world.p.x << ", "
                << frame.probe_tip_world.p.y << ", "
                << frame.probe_tip_world.p.z << "\n";
      std::cout << "First RB-origin offset tracking point -> display [m]: "
                << tracking_point_offset.x << ", "
                << tracking_point_offset.y << ", "
                << tracking_point_offset.z << " -> "
                << display_offset.x << ", " << display_offset.y << ", "
                << display_offset.z << "\n";
      break;
    }
    std::cout << "Probe mesh offset [m]: "
              << scene_options.probe_stl_offset_probe_m.x << ", "
              << scene_options.probe_stl_offset_probe_m.y << ", "
              << scene_options.probe_stl_offset_probe_m.z << "\n";
    std::cout << "Probe manual tip-pivot RPY [deg]: "
              << scene_options.probe_stl_manual_tip_pivot_rpy_deg.x << ", "
              << scene_options.probe_stl_manual_tip_pivot_rpy_deg.y << ", "
              << scene_options.probe_stl_manual_tip_pivot_rpy_deg.z << "\n";
    std::cout << "Probe manual centroid-frame shift [m]: "
              << scene_options.probe_stl_manual_centroid_shift_m.x << ", "
              << scene_options.probe_stl_manual_centroid_shift_m.y << ", "
              << scene_options.probe_stl_manual_centroid_shift_m.z << "\n";
    std::cout << "Probe mesh scale: "
              << scene_options.probe_stl_scale << "\n";
    std::cout << "STL alignment scale: " << scene_options.stl_scale << "\n";
    std::cout << "STL axis sign: " << scene_options.stl_axis_sign.x << ", "
              << scene_options.stl_axis_sign.y << ", "
              << scene_options.stl_axis_sign.z << "\n";
    std::cout << "STL alignment translation [m]: "
              << scene_options.stl_offset.x << ", "
              << scene_options.stl_offset.y << ", "
              << scene_options.stl_offset.z << "\n";
    std::cout << "STL alignment rpy [rad]: " << scene_options.stl_rpy.x
              << ", " << scene_options.stl_rpy.y << ", "
              << scene_options.stl_rpy.z << "\n";
    std::cout << "Phantom mesh upright correction RPY [rad]: "
              << scene_options.phantom_mesh_rpy_correction.x << ", "
              << scene_options.phantom_mesh_rpy_correction.y << ", "
              << scene_options.phantom_mesh_rpy_correction.z
              << " (mesh only; marker fit unchanged)\n";
    std::cout << std::flush;
    diagnostic_output.finish();
    if (mocap_only) {
      const auto old_flags=std::cout.flags();const auto old_precision=std::cout.precision();
      std::cout<<std::fixed<<std::setprecision(2);
      const double limit=args.correct_marker_offsets ? .005 : .003;
      printFitTerminalSummary(phantom_summary,limit);
      if (probe_summary.requested) std::cout << "Probe model: " << fit_model << "\n";
      printFitTerminalSummary(probe_summary,limit);
      printCameraFits();
      if (args.save_alignment && !calibration_failed && !args.camera_extrinsics_config.empty())
        std::cout << "Camera calibration saved: " << args.camera_extrinsics_config << "\n";
      if (probe_summary.requested)
        std::cout << "Probe CAD: " <<
            (scene_options.probe_marker_frames_csv_path.find("_corrected.csv") != std::string::npos && !args.correct_marker_offsets
                 ? "saved corrected marker geometry" : "original marker geometry")
            << "; rigid alignment fitted to this capture.\n";
      std::cout<<"Verdict: "<<(calibration_failed ? "fit rejected; diagnostic preview, saving blocked." :
          (phantom_summary.ambiguous ? "fit within threshold, but verify phantom marker mapping." : "fit within threshold."))<<"\n";
      if (args.correct_marker_offsets) std::cout<<"Errors reported BEFORE marker corrections; not an independent validation.\n";
      std::cout<<"Calibration: "<<(args.save_alignment && !calibration_failed ? "saved." : "not saved.")<<"\n";
      std::cout.flags(old_flags);std::cout.precision(old_precision);std::cout<<std::flush;
    }
  }

  GLFWwindow *window = nullptr;
  if (!initWindow(window)) {
    std::cerr << "Could not initialize GLFW/GLEW." << std::endl;
    return 1;
  }

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::StyleColorsDark();
  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL3_Init("#version 150");

  GlScene phantom_gl;
  if (phantom.valid && !uploadMeshToGl(phantom, phantom_gl, error)) {
    std::cerr << error << std::endl;
  }
  GlScene probe_gl;
  if (probe_mesh.valid && !uploadMeshToGl(probe_mesh, probe_gl, error)) {
    std::cerr << error << std::endl;
  }
  GlScene bota_gl;
  if (bota_mesh.valid && !uploadMeshToGl(bota_mesh, bota_gl, error)) {
    std::cerr << error << std::endl;
  }

  for (auto &camera : camera_cads) {
    if (camera.fit.valid && camera.mesh.valid && !uploadMeshToGl(camera.mesh,camera.gl,error))
      std::cerr << camera.name << ": " << error << "\n";
  }
  Texture us_texture;
  bool playing = false;
  int current = 0;
  double playback_accumulator = 0.0;
  scene_options.mocap_global_frame = true;
  float yaw = -0.8f;
  float pitch = 0.55f;
  float zoom = 5.5f;
  double last_time = glfwGetTime();

  while (!glfwWindowShouldClose(window)) {
    glfwPollEvents();
    const double now = glfwGetTime();
    const double dt = now - last_time;
    last_time = now;

    if (ImGui::IsKeyPressed(ImGuiKey_Space)) {
      playing = !playing;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) {
      current = std::max(0, current - 1);
      playing = false;
      playback_accumulator = 0.0;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) {
      current = std::min(static_cast<int>(frames.size()) - 1, current + 1);
      playing = false;
      playback_accumulator = 0.0;
    }
    if (playing) {
      playback_accumulator += dt;
      while (playback_accumulator > 0.0 && !frames.empty()) {
        const int next = (current + 1) % static_cast<int>(frames.size());
        double frame_period = 1.0 / 20.0;
        const int64_t t0 = frames[static_cast<size_t>(current)].timestamp_ns;
        const int64_t t1 = frames[static_cast<size_t>(next)].timestamp_ns;
        if (next > current && t0 > 0 && t1 > t0) {
          frame_period = static_cast<double>(t1 - t0) * 1e-9;
        }
        frame_period = std::max(0.001, std::min(1.0, frame_period));
        if (playback_accumulator < frame_period) {
          break;
        }
        playback_accumulator -= frame_period;
        current = next;
      }
    }

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    ImGui::SetNextWindowPos({0.0f, 0.0f});
    int display_w = 0;
    int display_h = 0;
    glfwGetFramebufferSize(window, &display_w, &display_h);
    ImGui::SetNextWindowSize({static_cast<float>(display_w),
                              static_cast<float>(display_h)});
    ImGui::Begin("offline_viewer", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoResize);

    if (calibration_failed) {
      ImGui::TextColored(ImVec4(1.0f,0.3f,0.2f,1.0f),
          "DIAGNOSTIC PREVIEW - FIT FAILED (%s%s). Saving is blocked.",
          phantom_fit_failed ? "phantom " : "", probe_fit_failed ? "probe" : "");
      ImGui::TextWrapped("Shown transforms are diagnostic candidates or configured references, not accepted calibrations. See terminal residuals.");
    }
    if (ImGui::Button(playing ? "Pause" : "Start")) {
      playing = !playing;
      playback_accumulator = 0.0;
    }
    if (multi_session_dirs.empty()) {
      ImGui::SameLine();
      ImGui::Checkbox("smooth trail", &scene_options.smooth_trail);
      ImGui::SameLine();
      ImGui::Checkbox("tip trajectory", &scene_options.draw_tip_trajectory);
      ImGui::SameLine();
      ImGui::Checkbox("centroid trajectory",
                      &scene_options.draw_probe_centroid_trajectory);
      ImGui::SameLine();
      ImGui::Checkbox("phantom mesh", &scene_options.draw_mesh);
      ImGui::SameLine();
      ImGui::Checkbox("probe mesh", &scene_options.draw_probe_mesh);
      drawImageCalibrationToggle(scene_options);
      ImGui::Checkbox("US calibration frame", &scene_options.draw_calibration_frame);
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Show the current image frame: calibrated when enabled, identity at the rigid body otherwise. X red, Y green, Z blue.");
      ImGui::SameLine();
      ImGui::Checkbox("US image plane", &scene_options.draw_image_plane);
      if (!mocap_only && scene_options.draw_calibration_frame && current >= 0 && current < static_cast<int>(frames.size()) &&
          !imagePlaneBasePose(frames[current], scene_options, scene_options.mocap_global_frame).valid)
        ImGui::TextUnformatted("US calibration frame unavailable: missing tracked pose.");
    }
    ImGui::SameLine();
    ImGui::Checkbox("IMU", &scene_options.draw_imu);
    if (ImGui::IsItemHovered()) {
      ImGui::BeginTooltip();
      ImGui::TextUnformatted(scene_options.imu_status.c_str());
      ImGui::TextUnformatted("Show/hide IMU frame and future IMU trajectory");
      ImGui::EndTooltip();
    }
    if (ImGui::SliderInt("##frame_slider", &current, 0,
                         static_cast<int>(frames.size()) - 1)) {
      playback_accumulator = 0.0;
    }

    const Frame &frame = frames[static_cast<size_t>(current)];
    ImGui::Text("Time %.3f s | %s", (frame.timestamp_ns-frames.front().timestamp_ns)*1e-9,
        frame.fixed_fps_view ? "resampled playback" :
        (frame.has_association_time ? "associated timeline" : "legacy/raw timeline"));
    if(frame.fixed_fps_view)
      ImGui::Text("20 fps delivery | source frame %d | %s | source age %.1f ms",
          frame.frame_index,frame.copied_frame?"COPY":"acquired frame",frame.source_age_ms);
    drawRecordedForceGraph(frames, current);
    if (!mocap_only) {
      ImGui::Checkbox("Point cloud (selected camera)",&session_cameras.show_cloud);
      if(session_cameras.show_cloud) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(160.0f);
        ImGui::SliderFloat("Point radius",&session_cameras.point_radius_px,1.0f,8.0f,"%.1f px");
      }
      ImGui::SameLine();
      if(ImGui::Button("Reload camera media")) loadSessionCameraMedia(executableRoot(argv[0]));
      const auto &cloud_camera=camera_cads[session_cameras.selected_camera];
      if(cloud_camera.calibrated_ir.valid) {
        ImGui::Checkbox("Use IR calibration", &session_cameras.use_ir_calibration);
        if(session_cameras.use_ir_calibration)
          ImGui::TextWrapped("%s",cloud_camera.ir_calibration_status.c_str());
      } else {
        session_cameras.use_ir_calibration=false;
        if(session_cameras.show_cloud) ImGui::TextDisabled("%s",cloud_camera.ir_calibration_status.c_str());
      }
      updateSessionCloud(frame.frame_index,quatFromRpy(scene_options.mocap_world_upright_rpy));
      if(session_cameras.show_cloud) {
        ImGui::TextWrapped("%s",session_cameras.cloud_status.c_str());
        if(!frame.image_path.empty() && !cameraPairWithinTolerance(frame.frame_index,session_cameras.selected_camera))
          ImGui::TextColored(ImVec4(1,.7f,.2f,1),"Nearest camera cloud: outside saved timing-quality tolerance");
      }
    }

    if (std::any_of(camera_cads.begin(),camera_cads.end(),[](const auto &c){return c.present;})) {
      ImGui::Checkbox("Camera CADs + marker residuals", &show_camera_cads);
      for (const auto &camera : camera_cads) if (camera.present)
        ImGui::Text("%s: %s | %zu frames | RMSE %.2f mm",camera.name.c_str(),
                    camera.fit.valid ? "fitted" : "rejected",camera.used,camera.observation_rmse*1000);
    }
    // Camera controls are available in fitting, playback and multi-session views.
    int up_axis = view_z_up ? 1 : 0;
    ImGui::SetNextItemWidth(150.0f);
    if (ImGui::Combo("Mocap world up", &up_axis, "Y up\0Z up\0")) {
      view_z_up = up_axis == 1;
      view_pan = {};
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset world view")) {
      yaw = -0.8f; pitch = 0.55f; view_pan = {};
    }
    ImGui::TextUnformatted("Mocap world: left drag orbit, right drag pan, wheel zoom.");
    const char *focus_label = scene_options.focus_camera >= 0
        ? camera_cads[static_cast<size_t>(scene_options.focus_camera)].name.c_str()
        : (scene_options.focus_probe ? "Probe" : "Phantom");
    ImGui::SetNextItemWidth(180.0f);
    if (ImGui::BeginCombo("Camera focus",focus_label)) {
      for (int target=0; target<4; ++target) {
        const int camera=target-2;
        if (camera>=0 && !camera_cads[static_cast<size_t>(camera)].present) continue;
        const char *label=target==0 ? "Phantom" : target==1 ? "Probe"
            : camera_cads[static_cast<size_t>(camera)].name.c_str();
        const bool selected=camera>=0 ? scene_options.focus_camera==camera
            : scene_options.focus_camera<0 && scene_options.focus_probe==(target==1);
        if (ImGui::Selectable(label,selected)) {
          view_pan = {};
          scene_options.focus_camera=camera>=0 ? camera : -1;
          scene_options.focus_probe=target==1;
        }
        if (selected) ImGui::SetItemDefaultFocus();
      }
      ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered())
      ImGui::SetTooltip("Choose the camera orbit target. Rotation and zoom are preserved.");

    if (multi_session_dirs.empty()) {
      ImGui::Checkbox("Marker error vectors", &scene_options.draw_marker_error_vectors);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(180.0f);
      ImGui::SliderFloat("Arrow scale", &scene_options.marker_error_vector_scale, 1.0f, 20.0f, "%.1fx");
      ImGui::TextUnformatted("Current frame: fitted CAD -> measured marker. Labels: true error in mm. Orange: phantom; cyan: probe.");
      if (scene_options.marker_error_vector_scale > 1.0f)
        ImGui::TextUnformatted("Arrow lengths are exaggerated; endpoints are not measured positions. Arrows overlay the mesh.");
    }

    if (!multi_session_dirs.empty()) {
      ImGui::BeginChild("multi_session_controls", ImVec2(285.0f, 0.0f), true);
      ImGui::TextUnformatted("MULTI-SESSION");
      ImGui::Checkbox("phantom mesh", &scene_options.draw_mesh);
      ImGui::Separator();
      const std::string primary_name =
          std::filesystem::path(args.session_dir).filename().string();
      ImGui::PushID("primary_session");
      ImGui::TextColored(ImVec4(1.0f, 0.5f, 0.15f, 1.0f), "%s (video)",
                         primary_name.c_str());
      ImGui::Text("frames: %zu", frames.size());
      ImGui::Checkbox("tip trajectory", &scene_options.draw_tip_trajectory);
      ImGui::Checkbox("centroid trajectory",
                      &scene_options.draw_probe_centroid_trajectory);
      ImGui::Checkbox("smooth", &scene_options.smooth_trail);
      ImGui::Checkbox("markers", &scene_options.draw_registration_markers);
      ImGui::Checkbox("probe", &scene_options.draw_probe_mesh);
      drawImageCalibrationToggle(scene_options);
      ImGui::Checkbox("US calibration frame", &scene_options.draw_calibration_frame);
      ImGui::PopID();
      for (MultiSessionLayer &layer : multi_layers) {
        ImGui::Separator();
        ImGui::PushID(layer.session_dir.c_str());
        ImGui::ColorEdit3("##color", &layer.color.x,
                          ImGuiColorEditFlags_NoInputs |
                              ImGuiColorEditFlags_NoLabel);
        ImGui::SameLine();
        ImGui::Text("%s [ID %s]", layer.name.c_str(), layer.probe_id.c_str());
        ImGui::Text("frames: %zu", layer.frames.size());
        ImGui::Checkbox("visible", &layer.enabled);
        ImGui::Checkbox("tip trajectory", &layer.show_tip);
        ImGui::Checkbox("centroid trajectory", &layer.show_centroid);
        ImGui::Checkbox("smooth", &layer.smooth);
        ImGui::Checkbox("markers", &layer.show_markers);
        ImGui::Checkbox("probe", &layer.show_probe);
        drawImageCalibrationToggle(layer.options);
        ImGui::Checkbox("US calibration frame", &layer.options.draw_calibration_frame);
        ImGui::PopID();
      }
      ImGui::EndChild();
      ImGui::SameLine();
      ImGui::BeginGroup();
    }

    if (!mocap_only) {
      ImGui::Columns(2, "main_columns", true);
    }

    ImGui::BeginChild("left_panel", ImVec2(0, 0), true);
    drawScene(phantom, phantom_gl, probe_mesh.valid ? &probe_mesh : nullptr,
              probe_gl.valid ? &probe_gl : nullptr,
              bota_gl.valid ? &bota_gl : nullptr, frames, raw_mocap_trail,
              registration_debug, current, yaw, pitch, zoom, scene_options,
              multi_session_dirs.empty() ? nullptr : &multi_layers);
    ImGui::EndChild();

    if (!mocap_only) {
      ImGui::NextColumn();

      ImGui::BeginChild("right_panel", ImVec2(0, 0), true);
      const float panel_height=ImGui::GetContentRegionAvail().y;
      ImGui::BeginChild("ultrasound_preview",ImVec2(0,panel_height*.48f),false);
      const std::string image_full_path =
          args.session_dir + "/" + frame.image_path;
      if (!frame.image_path.empty())
        uploadTexture(us_texture, image_full_path, frame.width, frame.height, frame.encoding);
      else
        ImGui::TextWrapped("Clarius disabled - playback follows recorded camera timestamps.");
      if (us_texture.id != 0) {
        const ImVec2 available = ImGui::GetContentRegionAvail();
        const ImVec2 image_size =
            fitImage(available, us_texture.width, us_texture.height);
        ImGui::Image(reinterpret_cast<ImTextureID>(
                         static_cast<intptr_t>(us_texture.id)),
                     image_size);
      }
      ImGui::EndChild();
      ImGui::Separator();
      ImGui::BeginChild("recorded_camera_preview",ImVec2(0,0),false);
      drawSessionCameraPreview(frame.frame_index);
      ImGui::EndChild();
      ImGui::EndChild();

      ImGui::Columns(1);
    }
    if (!multi_session_dirs.empty()) {
      ImGui::EndGroup();
    }
    ImGui::End();

    ImGui::Render();
    glViewport(0, 0, display_w, display_h);
    glDisable(GL_DEPTH_TEST);
    glClearColor(0.08f, 0.09f, 0.10f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(window);
  }

  if (us_texture.id != 0) {
    glDeleteTextures(1, &us_texture.id);
  }
  if(session_cameras.texture.id) glDeleteTextures(1,&session_cameras.texture.id);
  for (auto &camera : camera_cads) cleanupGlScene(camera.gl);
  cleanupGlScene(probe_gl);
  cleanupGlScene(bota_gl);
  cleanupGlScene(phantom_gl);
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwDestroyWindow(window);
  glfwTerminate();
  return 0;
}

int main(int argc, char **argv) {
  try { return runViewer(argc, argv); }
  catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
