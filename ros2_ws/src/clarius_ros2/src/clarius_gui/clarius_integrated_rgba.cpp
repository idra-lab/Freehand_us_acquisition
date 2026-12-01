#include "clarius_gui/clarius_imgui_viewer.hpp"
#include "clarius_gui/imgui_viewer_app.hpp"
#include "clarius_wrapper/clarius_wrapper.hpp"

#include <cast/cast.h>
#include <memory>
#include <rclcpp/rclcpp.hpp>

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);

  rclcpp::NodeOptions wrapper_options;
  wrapper_options.use_intra_process_comms(true);
  wrapper_options.allow_undeclared_parameters(true);
  wrapper_options.automatically_declare_parameters_from_overrides(true);

  // The viewer explicitly declares its parameters, so automatic declaration
  // would declare them twice when both nodes share this executable.
  rclcpp::NodeOptions viewer_options;
  viewer_options.use_intra_process_comms(true);

  auto wrapper =
      std::make_shared<ImagePublisher>("image_publisher", wrapper_options);
  if (wrapper->initializeParameters() < 0) {
    RCLCPP_ERROR(wrapper->get_logger(),
                 "Failed to initialize integrated Clarius Cast pipeline");
    rclcpp::shutdown();
    return CUS_FAILURE;
  }
  if (wrapper->createConnection() < 0) {
    RCLCPP_ERROR(wrapper->get_logger(),
                 "Failed to connect integrated Clarius Cast pipeline");
    wrapper->destroyConnection();
    rclcpp::shutdown();
    return CUS_FAILURE;
  }
  wrapper->init();

  auto viewer = std::make_shared<ClariusImguiViewer>(viewer_options);
  RCLCPP_INFO(wrapper->get_logger(),
              "Integrated RGBA pipeline active: Cast, viewer and recorder "
              "share one process with ROS intra-process transport");
  const int result = runClariusImguiViewerApp(viewer, {wrapper});
  wrapper->destroyConnection();
  return result;
}
