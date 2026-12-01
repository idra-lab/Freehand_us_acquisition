#ifndef CLARIUS_CONFIG_LOADER_HPP
#define CLARIUS_CONFIG_LOADER_HPP

#include <string>

struct StartupProfile {
  std::string image_format = "Uncompressed";
  std::string ros_encoding = "rgba8";
  int output_width_px = 1280;
  int output_height_px = 720;
  bool separate_overlays = false;
  double default_depth_cm = 5.0;
  double default_gain_percent = 50.0;
};

class ConfigLoader {
public:
  bool loadProbeConfig(const std::string &path, std::string *error_message);

  const StartupProfile &startupProfile() const { return startup_profile_; }

  static std::string defaultProbeConfigPath(const std::string &package_name);

private:
  StartupProfile startup_profile_;
};

#endif // CLARIUS_CONFIG_LOADER_HPP
