#include "clarius_wrapper/config_loader.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <yaml-cpp/yaml.h>

namespace {
template <typename T>
void readScalar(const YAML::Node &node, const char *key, T *value) {
  if (node && node[key] && !node[key].IsNull()) {
    *value = node[key].as<T>();
  }
}
} // namespace

bool ConfigLoader::loadProbeConfig(const std::string &path,
                                   std::string *error_message) {
  try {
    const YAML::Node root = YAML::LoadFile(path);
    const YAML::Node startup = root["startup_write_to_sdk"];
    if (!startup) {
      if (error_message) {
        *error_message = "Missing startup_write_to_sdk in " + path;
      }
      return false;
    }

    readScalar(startup, "image_format", &startup_profile_.image_format);
    readScalar(startup, "ros_encoding", &startup_profile_.ros_encoding);
    readScalar(startup, "output_width_px", &startup_profile_.output_width_px);
    readScalar(startup, "output_height_px", &startup_profile_.output_height_px);
    readScalar(startup, "separate_overlays",
               &startup_profile_.separate_overlays);

    const YAML::Node controls = root["interactive_controls"];
    if (controls) {
      const YAML::Node depth = controls["depth_controls"];
      const YAML::Node gain = controls["gain_controls"];
      readScalar(depth, "default_cm", &startup_profile_.default_depth_cm);
      readScalar(gain, "default_percent",
                 &startup_profile_.default_gain_percent);
    }
  } catch (const std::exception &ex) {
    if (error_message) {
      *error_message = ex.what();
    }
    return false;
  }

  return true;
}

std::string ConfigLoader::defaultProbeConfigPath(
    const std::string &package_name) {
  try {
    return ament_index_cpp::get_package_share_directory(package_name) +
           "/config/probe_config.yaml";
  } catch (const std::exception &) {
    return "config/probe_config.yaml";
  }
}
