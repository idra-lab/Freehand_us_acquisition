#include <librealsense2/rs.h>
#include <librealsense2/rsutil.h>

#include <cstddef>
#include <cstdint>

extern "C" const char *realsense_geometry_api_version() {
  return RS2_API_VERSION_STR;
}

extern "C" int realsense_deproject_and_project(
    const uint16_t *depth, int width, int height, float depth_scale_m,
    const rs2_intrinsics *depth_intrinsics,
    const rs2_extrinsics *depth_to_color,
    const rs2_intrinsics *color_intrinsics, float *xyz,
    float *color_pixels, uint8_t *valid) {
  if (!depth || width <= 0 || height <= 0 || depth_scale_m <= 0.0f ||
      !depth_intrinsics || !depth_to_color || !color_intrinsics || !xyz ||
      !color_pixels || !valid) {
    return -1;
  }

  const std::size_t count =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  for (std::size_t index = 0; index < count; ++index) {
    const uint16_t raw_depth = depth[index];
    valid[index] = raw_depth != 0 ? 1 : 0;
    if (raw_depth == 0) {
      xyz[index * 3 + 0] = 0.0f;
      xyz[index * 3 + 1] = 0.0f;
      xyz[index * 3 + 2] = 0.0f;
      color_pixels[index * 2 + 0] = -1.0f;
      color_pixels[index * 2 + 1] = -1.0f;
      continue;
    }

    const float depth_pixel[2] = {
        static_cast<float>(index % static_cast<std::size_t>(width)),
        static_cast<float>(index / static_cast<std::size_t>(width))};
    float depth_point[3];
    rs2_deproject_pixel_to_point(depth_point, depth_intrinsics, depth_pixel,
                                 raw_depth * depth_scale_m);
    float color_point[3];
    rs2_transform_point_to_point(color_point, depth_to_color, depth_point);
    float color_pixel[2] = {-1.0f, -1.0f};
    if (color_point[2] > 0.0f) {
      rs2_project_point_to_pixel(color_pixel, color_intrinsics, color_point);
    }

    xyz[index * 3 + 0] = depth_point[0];
    xyz[index * 3 + 1] = depth_point[1];
    xyz[index * 3 + 2] = depth_point[2];
    color_pixels[index * 2 + 0] = color_pixel[0];
    color_pixels[index * 2 + 1] = color_pixel[1];
  }
  return 0;
}
