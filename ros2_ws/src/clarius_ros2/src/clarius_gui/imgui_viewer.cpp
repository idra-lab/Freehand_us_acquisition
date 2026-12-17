#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"
#include "imgui.h"

#include "clarius_gui/clarius_imgui_viewer.hpp"
#include "clarius_gui/imgui_viewer_app.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <string>
#include <thread>
#include <vector>

namespace {
struct TextureState {
  GLuint id = 0;
  int width = 0;
  int height = 0;
  std::string encoding;
  std::vector<unsigned char> color_buffer;
};

bool isContiguousImage(const sensor_msgs::msg::Image &msg) {
  size_t expected_step = 0;
  if (msg.encoding == "mono8") {
    expected_step = static_cast<size_t>(msg.width);
  } else if (msg.encoding == "rgba8") {
    expected_step = static_cast<size_t>(msg.width) * 4;
  } else {
    return false;
  }
  return msg.step == expected_step;
}

void destroyTexture(TextureState &texture) {
  if (texture.id != 0) {
    glDeleteTextures(1, &texture.id);
    texture.id = 0;
  }
}

ImVec2 fitImage(const ImVec2 &available, int width, int height) {
  if (width <= 0 || height <= 0 || available.x <= 0.0f ||
      available.y <= 0.0f) {
    return ImVec2(0.0f, 0.0f);
  }

  const float image_aspect =
      static_cast<float>(width) / static_cast<float>(height);
  const float available_aspect = available.x / available.y;
  if (available_aspect > image_aspect) {
    return ImVec2(available.y * image_aspect, available.y);
  }
  return ImVec2(available.x, available.x / image_aspect);
}



bool initGlfwWindow(GLFWwindow *&window,
                    const std::shared_ptr<ClariusImguiViewer> &node) {
  if (!glfwInit()) {
    RCLCPP_ERROR(node->get_logger(), "Failed to initialize GLFW");
    return false;
  }

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);

  window = glfwCreateWindow(1280, 800, "Clarius US", nullptr, nullptr);
  if (!window) {
    RCLCPP_ERROR(node->get_logger(), "Failed to create GLFW window");
    glfwTerminate();
    return false;
  }

  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);

  glewExperimental = GL_TRUE;
  if (glewInit() != GLEW_OK) {
    RCLCPP_ERROR(node->get_logger(), "Failed to initialize GLEW");
    glfwDestroyWindow(window);
    glfwTerminate();
    return false;
  }

  return true;
}

void colorizeMono8(const sensor_msgs::msg::Image &msg,
                   std::vector<unsigned char> &rgba) {
  rgba.resize(static_cast<size_t>(msg.width) * msg.height * 4);
  for (size_t i = 0; i < static_cast<size_t>(msg.width) * msg.height; ++i) {
    const float t = static_cast<float>(msg.data[i]) / 255.0f;
    const float r = std::min(1.0f, std::max(0.0f, 2.0f * t - 0.25f));
    const float g =
        std::min(1.0f, std::max(0.0f, 2.0f - 2.0f * std::abs(t - 0.5f)));
    const float b = std::min(1.0f, std::max(0.0f, 1.25f - 2.0f * t));
    rgba[i * 4 + 0] = static_cast<unsigned char>(r * 255.0f);
    rgba[i * 4 + 1] = static_cast<unsigned char>(g * 255.0f);
    rgba[i * 4 + 2] = static_cast<unsigned char>(b * 255.0f);
    rgba[i * 4 + 3] = msg.data[i] == 0 ? 0 : 165;
  }
}

void uploadFrameTexture(const sensor_msgs::msg::Image &msg,
                        TextureState &texture, bool colorize_mono,
                        const std::shared_ptr<ClariusImguiViewer> &node) {
  const int width = static_cast<int>(msg.width);
  const int height = static_cast<int>(msg.height);
  const std::string desired_encoding =
      (colorize_mono && msg.encoding == "mono8") ? "mono8_colorized"
                                                 : msg.encoding;
  const bool texture_changed =
      texture.id == 0 || texture.width != width || texture.height != height ||
      texture.encoding != desired_encoding;

  if (texture.id == 0) {
    glGenTextures(1, &texture.id);
  }

  glBindTexture(GL_TEXTURE_2D, texture.id);
  if (texture_changed) {
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  }

  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  if (!isContiguousImage(msg)) {
    RCLCPP_WARN_THROTTLE(
        node->get_logger(), *node->get_clock(), 2000,
        "Skipping non-contiguous image in viewer: encoding=%s step=%u width=%u",
        msg.encoding.c_str(), msg.step, msg.width);
    return;
  }

  if (msg.encoding == "mono8") {
    if (colorize_mono) {
      colorizeMono8(msg, texture.color_buffer);
      if (texture_changed) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, nullptr);
      }
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA,
                      GL_UNSIGNED_BYTE, texture.color_buffer.data());
      texture.encoding = "mono8_colorized";
      texture.width = width;
      texture.height = height;
      return;
    }

    const GLint swizzle_mask[] = {GL_RED, GL_RED, GL_RED, GL_ONE};
    if (texture_changed) {
      glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swizzle_mask);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, width, height, 0, GL_RED,
                   GL_UNSIGNED_BYTE, nullptr);
    }
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RED,
                    GL_UNSIGNED_BYTE, msg.data.data());
  } else {
    const GLint swizzle_mask[] = {GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA};
    if (texture_changed) {
      glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swizzle_mask);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA,
                   GL_UNSIGNED_BYTE, nullptr);
    }
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA,
                    GL_UNSIGNED_BYTE, msg.data.data());
  }

  texture.width = width;
  texture.height = height;
  texture.encoding = msg.encoding;
}

void handleRecordingShortcut(GLFWwindow *window,
                             const std::shared_ptr<ClariusImguiViewer> &node) {
  if (!ImGui::GetIO().WantTextInput &&
      glfwGetWindowAttrib(window, GLFW_FOCUSED) &&
      ImGui::IsKeyPressed(ImGuiKey_Space, false)) {
    node->toggleRecording();
  }
}

// Preview owns only the latest message per stream; recording is independent.
class CameraPreview {
 public:
  explicit CameraPreview(const std::shared_ptr<ClariusImguiViewer> &node) {
    enabled_ = node->declare_parameter<bool>("camera_preview_enabled", false);
    first_label_ = node->declare_parameter<bool>("d405", false) ? "D405" : "D415";
    auto ns = node->declare_parameter<std::string>("camera_preview_namespace", "realsense");
    while (!ns.empty() && ns.front() == '/') ns.erase(0, 1);
    while (!ns.empty() && ns.back() == '/') ns.pop_back();
    if (!enabled_) return;
    for (size_t i = 0; i < 4; ++i) {
      const std::string topic = "/" + (ns.empty() ? "" : ns + "/") +
          (i / 2 == 0 ? "d415" : "d435") +
          (i % 2 == 0 ? "/color/image_raw" : "/depth/image_rect_raw");
      subscriptions_[i] = node->create_subscription<sensor_msgs::msg::Image>(
          topic, rclcpp::SensorDataQoS().keep_last(1),
          [this, i](sensor_msgs::msg::Image::ConstSharedPtr msg) {
            std::lock_guard<std::mutex> lock(mutex_);
            frames_[i] = std::move(msg);
            received_[i] = std::chrono::steady_clock::now();
          });
    }
  }

  bool enabled() const { return enabled_; }

  void draw(const std::shared_ptr<ClariusImguiViewer> &node,
            const ImVec2 &position, const ImVec2 &size) {
    if (!enabled_) return;
    ImGui::SetNextWindowPos(position);
    ImGui::SetNextWindowSize(size);
    if (ImGui::Begin("RealSense preview", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings)) {
      ImGui::TextUnformatted("RealSense preview");
      if (ImGui::Checkbox("Depth visualization", &depth_)) {
        for (auto &texture : textures_) destroyTexture(texture);
        last_update_ = {};
      }
      if (depth_) ImGui::TextWrapped("Depth: near = bright, far = dark (0-2 m)");
      const auto now = std::chrono::steady_clock::now();
      const bool update = now - last_update_ >= std::chrono::milliseconds(100);
      const float feed_height = std::max(1.0f,
          (ImGui::GetContentRegionAvail().y - ImGui::GetStyle().ItemSpacing.y) / 2.0f);
      for (size_t camera = 0; camera < 2; ++camera) {
        ImGui::BeginChild(camera == 0 ? "First camera preview" : "D435 preview",
                          ImVec2(0, feed_height), false);
        sensor_msgs::msg::Image::ConstSharedPtr frame;
        std::chrono::steady_clock::time_point received;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          const size_t index = camera * 2 + (depth_ ? 1 : 0);
          frame = frames_[index];
          received = received_[index];
        }
        ImGui::TextUnformatted(camera == 0 ? first_label_ : "D435if");
        if (!frame) {
          ImGui::TextUnformatted("Waiting for camera frames...");
          ImGui::EndChild();
          continue;
        }
        if (now - received > std::chrono::seconds(1))
          ImGui::TextUnformatted("Stale: no recent frames");
        if (update) {
          sensor_msgs::msg::Image small;
          if (makePreview(*frame, small))
            uploadFrameTexture(small, textures_[camera], false, node);
          else {
            destroyTexture(textures_[camera]);
          }
        }
        auto &texture = textures_[camera];
        if (texture.id) {
          const auto size = fitImage(ImGui::GetContentRegionAvail(),
                                     texture.width, texture.height);
          ImGui::Image(reinterpret_cast<void *>(static_cast<intptr_t>(texture.id)), size);
        } else ImGui::TextUnformatted("Unsupported or invalid camera image");
        ImGui::EndChild();
      }
      if (update) last_update_ = now;
    }
    ImGui::End();
  }

  void cleanup() { for (auto &texture : textures_) destroyTexture(texture); }

 private:
  static bool makePreview(const sensor_msgs::msg::Image &src,
                          sensor_msgs::msg::Image &dst) {
    const bool depth = src.encoding == "16UC1" || src.encoding == "mono16";
    const bool rgb = src.encoding == "rgb8" || src.encoding == "bgr8";
    const bool rgba = src.encoding == "rgba8" || src.encoding == "bgra8";
    if ((!depth && !rgb && !rgba) || !src.width || !src.height) return false;
    const size_t channels = depth ? 2 : (rgb ? 3 : 4);
    if (src.step < size_t(src.width) * channels ||
        src.data.size() < size_t(src.step) * src.height) return false;
    const unsigned stride = std::max(1u, (src.width + 319) / 320);
    dst.width = (src.width + stride - 1) / stride;
    dst.height = (src.height + stride - 1) / stride;
    dst.encoding = "rgba8";
    dst.step = dst.width * 4;
    dst.data.resize(size_t(dst.step) * dst.height);
    for (unsigned y = 0; y < dst.height; ++y) {
      for (unsigned x = 0; x < dst.width; ++x) {
        const auto *in = &src.data[size_t(y * stride) * src.step + x * stride * channels];
        auto *out = &dst.data[size_t(y) * dst.step + x * 4];
        if (depth) {
          const unsigned mm = src.is_bigendian ? (unsigned(in[0]) << 8) | in[1]
                                               : (unsigned(in[1]) << 8) | in[0];
          const auto value = static_cast<unsigned char>(mm == 0 ? 0 :
              255 - std::min(254u, mm * 254 / 2000));
          out[0] = out[1] = out[2] = value;
        } else {
          const bool bgr = src.encoding == "bgr8" || src.encoding == "bgra8";
          out[0] = in[bgr ? 2 : 0]; out[1] = in[1]; out[2] = in[bgr ? 0 : 2];
        }
        out[3] = 255;
      }
    }
    return true;
  }
  const char *first_label_ = "D415";
  bool enabled_ = false, depth_ = false;
  std::mutex mutex_;
  std::array<sensor_msgs::msg::Image::ConstSharedPtr, 4> frames_{};
  std::array<std::chrono::steady_clock::time_point, 4> received_{};
  std::array<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr, 4> subscriptions_{};
  std::array<TextureState, 2> textures_{};
  std::chrono::steady_clock::time_point last_update_{};
};

bool show_compensated_force = true;

void drawControls(const std::shared_ptr<ClariusImguiViewer> &node,
                  const ImGuiViewport *viewport, float image_width,
                  float controls_width, float button_height) {
  ImGui::SetNextWindowPos(
      ImVec2(viewport->WorkPos.x + image_width, viewport->WorkPos.y),
      ImGuiCond_Always);
  ImGui::SetNextWindowSize(ImVec2(controls_width, viewport->WorkSize.y),
                           ImGuiCond_Always);
  ImGui::Begin("Recording and force", nullptr,
               ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                   ImGuiWindowFlags_NoCollapse |
                   ImGuiWindowFlags_NoSavedSettings);

  ImGui::Text("Force Sensor");
  ImGui::Checkbox("Gravity-compensated force", &show_compensated_force);
  const auto force = node->forceState(show_compensated_force);
  ImGui::TextWrapped("Frame: %s", force.frame_id.c_str());
  if (show_compensated_force)
    ImGui::TextWrapped("%s", force.compensation_status.c_str());
  ImGui::Text("Status: %s",
              force.has_data ? (force.fresh ? "Receiving" : "Stale")
                             : "Waiting");
  ImGui::Text("Rate: %.1f Hz", force.hz);
  ImGui::Text("Samples: %llu",
              static_cast<unsigned long long>(force.sample_count));
  ImGui::Text("Force N: %.2f %.2f %.2f",
              force.force_x, force.force_y, force.force_z);
  ImGui::Text("Norm: %.2f N", force.force_norm);
  ImGui::Text("Torque Nm: %.3f %.3f %.3f",
              force.torque_x, force.torque_y, force.torque_z);
  ImGui::TextWrapped("Topic: %s", force.topic.c_str());

  ImGui::Separator();
  ImGui::Text("Dataset Recording");
  if (!node->clariusEnabled())
    ImGui::TextWrapped("Clarius disabled - recording cameras, mocap and force only.");
  const bool is_recording =
      node->recorder().status() == DatasetRecorder::Status::Recording;
  const char *record_button =
      is_recording ? "Stop & Save Recording" : "Start Recording";
  if (ImGui::Button(record_button, ImVec2(-1.0f, button_height * 1.15f))) {
    node->toggleRecording();
  }
  ImGui::Text("Session: %s", node->recorder().sessionId().c_str());
  ImGui::Text("Sweep: %s", node->recorder().sweepId().c_str());
  ImGui::Text("Status: %s", node->recorder().statusString().c_str());
  ImGui::Text("Elapsed: %.1f s", node->recorder().elapsedSeconds());
  ImGui::Text("Frames: %llu",
              static_cast<unsigned long long>(node->recorder().savedFrames()));
  ImGui::Text("Dropped: %llu",
              static_cast<unsigned long long>(node->recorder().droppedFrames()));
  ImGui::Text("Force samples: %llu",
              static_cast<unsigned long long>(
                  node->recorder().savedForceSamples()));
  ImGui::Text("Force dropped: %llu",
              static_cast<unsigned long long>(
                  node->recorder().droppedForceSamples()));
  ImGui::Text("Raw: %s", node->recorder().rawStatus().c_str());
  ImGui::TextWrapped("Output: %s", node->recorder().outputFolder().c_str());

  ImGui::End();
}

void drawForcePlot(const std::shared_ptr<ClariusImguiViewer> &node,
                   const ImGuiViewport *viewport, float width, float top) {
  ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x, viewport->WorkPos.y + top));
  ImGui::SetNextWindowSize(ImVec2(width, viewport->WorkSize.y - top));
  ImGui::Begin("Live force", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
               ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings);
  const auto state = node->forceState(show_compensated_force);
  ImGui::Text("Force (N) | %s | sensor frame: %s",
              !state.has_data ? "Waiting for data" : state.fresh ? "Live" : "STALE",
              state.frame_id.empty() ? "unspecified" : state.frame_id.c_str());
  const ImU32 colors[] = {IM_COL32(255, 100, 100, 255),
                         IM_COL32(100, 230, 130, 255), IM_COL32(100, 170, 255, 255)};
  const char *names[] = {"Fx", "Fy", "Fz"};
  for (int c = 0; c < 3; ++c) {
    if (c) ImGui::SameLine();
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(colors[c]), "%s", names[c]);
  }
  const auto samples = node->forcePlotSamples(show_compensated_force);
  const double now = std::chrono::duration<double>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  const ImVec2 origin = ImGui::GetCursorScreenPos();
  const ImVec2 available = ImGui::GetContentRegionAvail();
  if (available.x > 100 && available.y > 65) {
    const ImVec2 a(origin.x + 60, origin.y + 8);
    const ImVec2 b(origin.x + available.x - 15, origin.y + available.y - 38);
    double low = -1, high = 1;
    for (const auto &sample : samples) {
      if (sample.time < now - 30) continue;
      for (double value : sample.components) {
        if (std::isfinite(value)) { low = std::min(low, value); high = std::max(high, value); }
      }
    }
    const double pad = (high - low) * 0.1;
    low -= pad; high += pad;
    auto *draw = ImGui::GetWindowDrawList();
    for (int tick = 0; tick <= 5; ++tick) {
      const float f = tick / 5.0f;
      const float y = b.y - f * (b.y - a.y);
      const float x = a.x + f * (b.x - a.x);
      char label[32];
      snprintf(label, sizeof(label), "%.1f", low + f * (high - low));
      draw->AddText(ImVec2(origin.x, y - 7), IM_COL32_WHITE, label);
      draw->AddLine(ImVec2(a.x, y), ImVec2(b.x, y), IM_COL32(65, 65, 65, 255));
      snprintf(label, sizeof(label), "%.0f", -30.0 + f * 30.0);
      draw->AddText(ImVec2(x - 8, b.y + 4), IM_COL32_WHITE, label);
      draw->AddLine(ImVec2(x, a.y), ImVec2(x, b.y), IM_COL32(65, 65, 65, 255));
    }
    draw->AddText(ImVec2(a.x, b.y + 21), IM_COL32_WHITE, "Time relative to now (s)");
    draw->PushClipRect(a, b, true);
    for (int c = 0; c < 3; ++c) {
      bool have_previous = false;
      ImVec2 previous;
      double previous_time = 0;
      for (const auto &sample : samples) {
        const double value = sample.components[c];
        if (sample.time < now - 30 || !std::isfinite(value)) {
          have_previous = false; continue;
        }
        const ImVec2 point(a.x + (sample.time - now + 30) / 30 * (b.x - a.x),
                           b.y - (value - low) / (high - low) * (b.y - a.y));
        if (have_previous && sample.time - previous_time < 0.5)
          draw->AddLine(previous, point, colors[c], 1.5f);
        previous = point; previous_time = sample.time; have_previous = true;
      }
    }
    draw->PopClipRect();
    ImGui::Dummy(available);
  }
  ImGui::End();
}

void drawImageView(GLFWwindow *window, const ImGuiViewport *viewport,
                   float image_width, float image_height, const TextureState &texture,
                   uint64_t visible_frame_count, ImVec2 &pan_offset,
                   bool is_recording) {
  ImGui::SetNextWindowPos(viewport->WorkPos);
  ImGui::SetNextWindowSize(ImVec2(image_width, image_height));
  ImGui::Begin("Clarius US", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings);

  const float close_size = ImGui::GetFrameHeight();
  ImGui::Text("Clarius US");
  ImGui::SameLine(ImGui::GetWindowWidth() - close_size - 12.0f);
  if (ImGui::Button("X", ImVec2(close_size, close_size))) {
    glfwSetWindowShouldClose(window, GLFW_TRUE);
  }

  ImGui::Separator();
  ImGui::SetWindowFontScale(1.5f);
  ImGui::TextColored(ImVec4(1.0f, 0.15f, 0.15f, 1.0f), "%s",
                     is_recording ? "RECORDING" : "NOT RECORDING");
  ImGui::SetWindowFontScale(1.0f);
  ImGui::Separator();
  ImGui::Text("Frames: %llu",
              static_cast<unsigned long long>(visible_frame_count));
  ImGui::SameLine();
  ImGui::Text("Size: %dx%d", texture.width, texture.height);
  ImGui::SameLine();
  ImGui::Text("Encoding: %s",
              texture.encoding.empty() ? "-" : texture.encoding.c_str());

  ImVec2 available = ImGui::GetContentRegionAvail();
  if (texture.id != 0 && texture.width > 0 && texture.height > 0) {
    const ImVec2 image_size = fitImage(available, texture.width, texture.height);
    const ImVec2 canvas_pos = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##us_pan_canvas", available,
                           ImGuiButtonFlags_MouseButtonLeft);
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
      const ImVec2 delta = ImGui::GetIO().MouseDelta;
      pan_offset.x += delta.x;
      pan_offset.y += delta.y;
    }
    if (ImGui::IsItemHovered() &&
        ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
      pan_offset = ImVec2(0.0f, 0.0f);
    }

    const ImVec2 image_pos(
        canvas_pos.x + (available.x - image_size.x) * 0.5f + pan_offset.x,
        canvas_pos.y + (available.y - image_size.y) * 0.5f + pan_offset.y);
    ImGui::SetCursorScreenPos(image_pos);
    ImGui::Image(reinterpret_cast<void *>(static_cast<intptr_t>(texture.id)),
                 image_size);
  } else {
    ImGui::Dummy(available);
  }

  ImGui::End();
}
} // namespace

int runClariusImguiViewerApp(
    const std::shared_ptr<ClariusImguiViewer> &node,
    const std::vector<rclcpp::Node::SharedPtr> &additional_nodes) {
  CameraPreview camera_preview(node);
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  for (const auto &additional_node : additional_nodes) {
    executor.add_node(additional_node);
  }
  std::thread spin_thread([&executor]() { executor.spin(); });

  // Mocap gets a thread that ultrasound frame handling cannot block. Sharing
  // the executor above cost 86% of a 120 Hz OptiTrack stream, because each
  // frame callback clones and writes a multi-megabyte image while mocap
  // messages expire in a best-effort queue.
  rclcpp::executors::SingleThreadedExecutor mocap_executor;
  mocap_executor.add_callback_group(node->mocapCallbackGroup(),
                                    node->get_node_base_interface());
  std::thread mocap_spin_thread([&mocap_executor]() { mocap_executor.spin(); });

  // Frames get their own thread too, so a deep reliable history is drained
  // instead of overflowing while the shared executor is elsewhere.
  rclcpp::executors::SingleThreadedExecutor frame_executor;
  frame_executor.add_callback_group(node->frameCallbackGroup(),
                                    node->get_node_base_interface());
  std::thread frame_spin_thread([&frame_executor]() { frame_executor.spin(); });

  // All three executors must be stopped on every exit path below.
  const auto stopSpinning = [&]() {
    executor.cancel();
    mocap_executor.cancel();
    frame_executor.cancel();
    if (spin_thread.joinable()) spin_thread.join();
    if (mocap_spin_thread.joinable()) mocap_spin_thread.join();
    if (frame_spin_thread.joinable()) frame_spin_thread.join();
  };

  // Subscribers/executors are running, but create no window until calibration
  // has been successfully persisted. Ctrl-C also exits this startup wait.
  while (rclcpp::ok() && !node->startupTareReady() && !node->startupTareFailed()) {
    RCLCPP_INFO_THROTTLE(node->get_logger(), *node->get_clock(), 3000,
        "[STARTUP TARE] Viewer waiting: keep probe still, unloaded and tracked.");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  if (!rclcpp::ok() || node->startupTareFailed()) {
    stopSpinning();
    return 1;
  }

  GLFWwindow *window = nullptr;
  if (!initGlfwWindow(window, node)) {
    stopSpinning();
    rclcpp::shutdown();
    return 1;
  }

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::StyleColorsDark();
  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL3_Init("#version 150");

  TextureState bmode_texture;
  TextureState overlay_texture;
  uint64_t visible_frame_count = 0;
  ImVec2 main_pan_offset(0.0f, 0.0f);

  while (rclcpp::ok() && !glfwWindowShouldClose(window)) {
    glfwPollEvents();
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
      glfwSetWindowShouldClose(window, GLFW_TRUE);
    }

    ClariusImguiViewer::ViewerFrame bmode_frame;
    if (node->consumeBmodeFrame(bmode_frame) && bmode_frame.image) {
      uploadFrameTexture(*bmode_frame.image, bmode_texture, false, node);
      visible_frame_count = bmode_frame.frame_count;
    }

    ClariusImguiViewer::ViewerFrame overlay_frame;
    if (node->consumeOverlayFrame(overlay_frame) && overlay_frame.image) {
      uploadFrameTexture(*overlay_frame.image, overlay_texture, true, node);
    }

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    const float controls_width = 390.0f;
    const float image_width =
        viewport->WorkSize.x > controls_width + 320.0f
            ? viewport->WorkSize.x - controls_width
            : viewport->WorkSize.x;
    const float button_height = ImGui::GetFrameHeight() * 1.35f;

    handleRecordingShortcut(window, node);
    drawControls(node, viewport, image_width, controls_width, button_height);
    const float image_height = viewport->WorkSize.y * 0.65f;
    const float camera_width = camera_preview.enabled() ? image_width * 0.30f : 0.0f;
    const float bmode_width = image_width - camera_width;
    drawImageView(window, viewport, bmode_width, image_height, bmode_texture,
                  visible_frame_count, main_pan_offset,
                  node->recorder().status() == DatasetRecorder::Status::Recording);
    drawForcePlot(node, viewport, image_width, image_height);
    camera_preview.draw(node,
                        ImVec2(viewport->WorkPos.x + bmode_width, viewport->WorkPos.y),
                        ImVec2(camera_width, image_height));

    ImGui::Render();
    int display_w = 0;
    int display_h = 0;
    glfwGetFramebufferSize(window, &display_w, &display_h);
    glViewport(0, 0, display_w, display_h);
    glClearColor(0.05f, 0.055f, 0.06f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(window);
  }

  camera_preview.cleanup();
  destroyTexture(bmode_texture);
  destroyTexture(overlay_texture);
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();

  glfwDestroyWindow(window);
  glfwTerminate();

  stopSpinning();
  rclcpp::shutdown();
  return 0;
}

#ifndef CLARIUS_IMGUI_VIEWER_NO_MAIN
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<ClariusImguiViewer>();
  return runClariusImguiViewerApp(node);
}
#endif
