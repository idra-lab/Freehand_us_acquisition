#include "clarius_gui/clarius_imgui_viewer.hpp"

#include <rclcpp/rclcpp.hpp>

#include <thread>

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<ClariusImguiViewer>();
  RCLCPP_INFO(node->get_logger(),
              "Headless Clarius dataset recorder is running. Use "
              "/clarius/start_recording and /clarius/stop_recording.");
  // The mocap callback group is created unassigned, so it needs its own
  // executor here too. Without this the group is never spun and no mocap
  // sample would be recorded at all.
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  rclcpp::executors::SingleThreadedExecutor mocap_executor;
  mocap_executor.add_callback_group(node->mocapCallbackGroup(),
                                    node->get_node_base_interface());
  std::thread mocap_spin_thread([&mocap_executor]() { mocap_executor.spin(); });
  rclcpp::executors::SingleThreadedExecutor frame_executor;
  frame_executor.add_callback_group(node->frameCallbackGroup(),
                                    node->get_node_base_interface());
  std::thread frame_spin_thread([&frame_executor]() { frame_executor.spin(); });
  executor.spin();
  mocap_executor.cancel();
  frame_executor.cancel();
  if (mocap_spin_thread.joinable()) mocap_spin_thread.join();
  if (frame_spin_thread.joinable()) frame_spin_thread.join();
  rclcpp::shutdown();
  return 0;
}
