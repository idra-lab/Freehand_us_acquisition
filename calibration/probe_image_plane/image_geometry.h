#pragma once
#include <Eigen/Core>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ProbeImageGeometry {
// Cast's physical position of pixel (0,0), in mm, plus half the span of
// pixel centres. Do not multiply by a speed-of-sound ratio: spacing/origin
// already describe the saved scan-converted image. Older linear recordings
// without Cast origins use the top-centred, pixel-edge geometry convention.
inline Eigen::Vector3d centerFromProbeOriginMm(
    int width, int height, double spacingMm,
    std::optional<std::pair<double,double>> pixelZeroOriginMm = std::nullopt) {
  if (width <= 0 || height <= 0 || !std::isfinite(spacingMm) || spacingMm <= 0)
    throw std::runtime_error("Invalid image dimensions or pixel spacing for calibration transfer");
  if (pixelZeroOriginMm) {
    const auto [x,y] = *pixelZeroOriginMm;
    if (!std::isfinite(x) || !std::isfinite(y))
      throw std::runtime_error("Invalid recorded image origin");
    return {x + (width-1)*spacingMm/2, y + (height-1)*spacingMm/2, 0};
  }
  return {0, height*spacingMm/2, 0};
}
// C_ref maps the reference image centre into the native rigid body.
// Preserve the measured probe-origin transform; change only image geometry.
inline Eigen::Matrix4d transferCenter(const Eigen::Matrix4d& reference,
                                     const Eigen::Vector3d& referenceCenterMm,
                                     const Eigen::Vector3d& targetCenterMm) {
  Eigen::Matrix4d result = reference;
  result.block<3,1>(0,3) += reference.block<3,3>(0,0) * (targetCenterMm-referenceCenterMm);
  return result;
}
}
