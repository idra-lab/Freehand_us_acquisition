#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace clarius_imu {
struct Sample {
  int64_t native_ns = 0;
  int64_t received_ros_ns = 0;
  // gyro, acceleration (g, including gravity), magnetometer (native units).
  std::array<double, 9> vectors{};
  std::array<double, 4> quaternion{{1, 0, 0, 0}}; // w,x,y,z
};

inline bool normalize(std::array<double, 4> &q) {
  double norm = 0;
  for (double v : q) {
    if (!std::isfinite(v)) return false;
    norm += v * v;
  }
  if (!std::isfinite(norm) || norm < 1e-20) return false;
  norm = std::sqrt(norm);
  for (double &v : q) v /= norm;
  return true;
}

// No extrapolation, and no bridging recording pauses / lost sample intervals.
// target_ns uses the native Clarius clock. Both US and IMU use this clock;
// the shared affine map can convert arbitrary ROS targets back to this domain.
inline bool interpolate(const std::vector<Sample> &samples, int64_t target_ns,
                        Sample &out, int64_t &left_ns, int64_t &right_ns,
                        int64_t max_gap_ns = 100000000) {
  auto hi = std::lower_bound(samples.begin(), samples.end(), target_ns,
      [](const Sample &s, int64_t t) { return s.native_ns < t; });
  if (hi == samples.end()) return false;
  auto lo = hi;
  if (hi->native_ns != target_ns) {
    if (hi == samples.begin()) return false;
    lo = hi - 1;
    if (hi->native_ns - lo->native_ns > max_gap_ns) return false;
  }
  left_ns = lo->native_ns;
  right_ns = hi->native_ns;
  const double f = hi == lo ? 0.0 :
      double(target_ns - lo->native_ns) / double(hi->native_ns - lo->native_ns);
  out = *lo;
  out.native_ns = target_ns;
  for (size_t i = 0; i < out.vectors.size(); ++i) {
    if (!std::isfinite(lo->vectors[i]) || !std::isfinite(hi->vectors[i]))
      return false;
    out.vectors[i] = lo->vectors[i] + f * (hi->vectors[i] - lo->vectors[i]);
  }
  auto a = lo->quaternion, b = hi->quaternion;
  if (!normalize(a) || !normalize(b)) return false;
  double dot = 0;
  for (size_t i = 0; i < 4; ++i) dot += a[i] * b[i];
  if (dot < 0) {
    dot = -dot;
    for (double &v : b) v = -v;
  }
  dot = std::max(0.0, std::min(1.0, dot));
  double wa = 1 - f, wb = f;
  if (dot < 0.9995) {
    const double theta = std::acos(dot);
    wa = std::sin((1-f) * theta) / std::sin(theta);
    wb = std::sin(f * theta) / std::sin(theta);
  }
  for (size_t i = 0; i < 4; ++i) out.quaternion[i] = wa*a[i] + wb*b[i];
  return normalize(out.quaternion);
}
} // namespace clarius_imu
