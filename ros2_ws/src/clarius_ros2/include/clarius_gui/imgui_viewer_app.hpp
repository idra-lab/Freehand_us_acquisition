#ifndef CLARIUS_GUI_IMGUI_VIEWER_APP_HPP
#define CLARIUS_GUI_IMGUI_VIEWER_APP_HPP

#include "clarius_gui/clarius_imgui_viewer.hpp"

#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <vector>

int runClariusImguiViewerApp(
    const std::shared_ptr<ClariusImguiViewer> &viewer,
    const std::vector<rclcpp::Node::SharedPtr> &additional_nodes = {});

#endif
