#include "clarius_wrapper/clarius_wrapper.hpp"
#include "clarius_wrapper/clarius_wrapper_state.hpp"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <utility>
#include <vector>

namespace {
struct RawDownloadState {
  std::mutex mutex;
  std::condition_variable cv;
  bool availability_done = false;
  bool request_done = false;
  bool read_done = false;
  int availability_result = -1;
  int request_result = -1;
  int read_result = -1;
  std::vector<long long> b_timestamps;
  std::vector<long long> iqrf_timestamps;
  std::string extension;
};

std::mutex raw_sdk_mutex;
RawDownloadState *active_raw_state = nullptr;
constexpr long long kRawRetryWindowNs = 5LL * 1000LL * 1000LL * 1000LL;

bool makeDir(const std::string &path) {
  if (path.empty()) {
    return false;
  }
  return mkdir(path.c_str(), 0775) == 0 || errno == EEXIST;
}

bool makeDirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current += c;
    if (c == '/' && current.size() > 1 && !makeDir(current)) {
      return false;
    }
  }
  return makeDir(path);
}

std::string timestampForFilename() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t time = std::chrono::system_clock::to_time_t(now);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      now.time_since_epoch()) %
                  1000;
  std::tm tm{};
  localtime_r(&time, &tm);
  std::ostringstream out;
  out << std::put_time(&tm, "%Y%m%d_%H%M%S") << "_" << std::setw(3)
      << std::setfill('0') << ms.count();
  return out.str();
}

void RawAvailabilityCallback(int res, int n_b, const long long *b, int n_iqrf,
                             const long long *iqrf) {
  RawDownloadState *state = active_raw_state;
  if (!state) {
    return;
  }

  std::lock_guard<std::mutex> lock(state->mutex);
  state->availability_result = res;
  if (res == CUS_SUCCESS) {
    if (b && n_b > 0) {
      state->b_timestamps.assign(b, b + n_b);
    }
    if (iqrf && n_iqrf > 0) {
      state->iqrf_timestamps.assign(iqrf, iqrf + n_iqrf);
    }
  }
  state->availability_done = true;
  state->cv.notify_all();
}

void RawRequestCallback(int res, const char *extension) {
  RawDownloadState *state = active_raw_state;
  if (!state) {
    return;
  }

  std::lock_guard<std::mutex> lock(state->mutex);
  state->request_result = res;
  state->extension = extension ? extension : "";
  state->request_done = true;
  state->cv.notify_all();
}

void RawReadCallback(int res) {
  RawDownloadState *state = active_raw_state;
  if (!state) {
    return;
  }

  std::lock_guard<std::mutex> lock(state->mutex);
  state->read_result = res;
  state->read_done = true;
  state->cv.notify_all();
}

std::pair<long long, long long>
clampRawRequestToRecentWindow(long long start, long long end,
                              const RawDownloadState &state) {
  long long latest = end;
  for (const auto timestamp : state.b_timestamps) {
    latest = std::max(latest, timestamp);
  }
  for (const auto timestamp : state.iqrf_timestamps) {
    latest = std::max(latest, timestamp);
  }

  const long long retry_end = latest;
  const long long retry_start = std::max(start, retry_end - kRawRetryWindowNs);
  return {retry_start, retry_end};
}

bool requestRawPackage(long long start, long long end, bool lzo,
                       RawDownloadState &state, std::string &message) {
  state.request_done = false;
  state.request_result = -1;
  state.extension.clear();

  if (castRequestRawData(start, end, lzo ? 1 : 0, RawRequestCallback) < 0) {
    message = "castRequestRawData request failed.";
    return false;
  }

  {
    std::unique_lock<std::mutex> lock(state.mutex);
    if (!state.cv.wait_for(lock, std::chrono::seconds(120),
                           [&state]() { return state.request_done; })) {
      message = "Timed out waiting for raw data request.";
      return false;
    }
  }

  if (state.request_result < 0) {
    message = "Raw data request returned an error.";
    return false;
  }
  if (state.request_result == 0) {
    message = "No raw data available for requested interval.";
    return false;
  }

  return true;
}

bool readAndSaveRawPackage(
    const std::string &output_folder, const std::string &name_suffix,
    RawDownloadState &state,
    std::shared_ptr<clarius_ros2::srv::RequestRawData::Response> response,
    const rclcpp::Logger &logger) {
  state.read_done = false;
  state.read_result = -1;

  std::unique_ptr<char, decltype(&std::free)> buffer(
      static_cast<char *>(std::malloc(static_cast<size_t>(state.request_result))),
      &std::free);
  if (!buffer) {
    response->message = "Could not allocate raw data download buffer.";
    return false;
  }

  void *raw_buffer = buffer.get();
  if (castReadRawData(&raw_buffer, RawReadCallback) < 0) {
    response->message = "castReadRawData request failed.";
    return false;
  }

  {
    std::unique_lock<std::mutex> lock(state.mutex);
    if (!state.cv.wait_for(lock, std::chrono::seconds(180),
                           [&state]() { return state.read_done; })) {
      response->message = "Timed out waiting for raw data download.";
      return false;
    }
  }

  if (state.read_result < 0) {
    response->message =
        "Raw data download returned an error: " + std::to_string(state.read_result);
    RCLCPP_ERROR(logger, "%s", response->message.c_str());
    return false;
  }

  std::string extension = state.extension.empty() ? "tar" : state.extension;
  if (!extension.empty() && extension[0] == '.') {
    extension.erase(0, 1);
  }
  const std::string package_path = output_folder + "/raw_data_" +
                                   timestampForFilename() + name_suffix + "." +
                                   extension;
  std::ofstream out(package_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    response->message = "Could not create raw package file.";
    return false;
  }

  int bytes_to_write = state.request_result;
  if (state.read_result > 0) {
    bytes_to_write = state.read_result;
  }
  if (bytes_to_write > state.request_result) {
    RCLCPP_WARN(logger,
                "Raw download callback reported %d bytes, but request "
                "allocated %d bytes. Writing allocated request size.",
                bytes_to_write, state.request_result);
    bytes_to_write = state.request_result;
  }

  out.write(buffer.get(), static_cast<std::streamsize>(bytes_to_write));
  if (!out) {
    response->message = "Could not write raw package file.";
    return false;
  }

  response->package_paths.push_back(package_path);
  response->package_size_bytes_by_path.push_back(bytes_to_write);
  response->package_path = package_path;
  response->extension = extension;
  response->package_size_bytes += bytes_to_write;

  RCLCPP_INFO(logger, "Saved raw package: %s (%d bytes, read_result=%d)",
              package_path.c_str(), bytes_to_write, state.read_result);
  return true;
}
} // namespace

bool ImagePublisher::sendUserFunction(CusUserFunction command, double value,
                                      const std::string &label) {
  const int result = castUserFunction(command, value, nullptr);
  if (result != 0) {
    RCLCPP_ERROR(this->get_logger(), "Clarius command failed: %s",
                 label.c_str());
    return false;
  }
  return true;
}

void ImagePublisher::triggerUserFunction(
    CusUserFunction command, const std::string &label,
    const std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  response->success = sendUserFunction(command, 0.0, label);
  response->message = response->success ? "Command sent: " + label
                                        : "Command failed: " + label;
}

void ImagePublisher::enableFreeze(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
  const std::string req = request->data ? "freeze" : "unfreeze";

  if (freeze_state_known.load() && freeze_state.load() == request->data) {
    response->success = false;
    response->message =
        "Freeze state already set to " + req + ". No action taken.";
    return;
  }

  const auto result = castUserFunction(Freeze, 0, nullptr);
  if (result != 0) {
    response->success = false;
    response->message = "Freeze state failed to change.";
    return;
  }

  response->success = true;
  response->message = "Freeze request sent: " + req + ".";
}

void ImagePublisher::setSeparateOverlays(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
  const int result = castSeparateOverlays(request->data ? 1 : 0);
  if (result != 0) {
    response->success = false;
    response->message = "Failed to set separate overlays.";
    RCLCPP_ERROR(this->get_logger(), "%s", response->message.c_str());
    return;
  }

  separate_overlays_ = request->data;
  response->success = true;
  response->message =
      std::string("Separate overlays ") + (request->data ? "enabled" : "disabled");
}

void ImagePublisher::setBMode(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  triggerUserFunction(BMode, "BMode", response);
}

void ImagePublisher::setStrain(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  triggerUserFunction(Strain, "Strain", response);
}

void ImagePublisher::depthInc(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  triggerUserFunction(DepthInc, "DepthInc", response);
}

void ImagePublisher::depthDec(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  triggerUserFunction(DepthDec, "DepthDec", response);
}

void ImagePublisher::gainInc(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  triggerUserFunction(GainInc, "GainInc", response);
}

void ImagePublisher::gainDec(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  triggerUserFunction(GainDec, "GainDec", response);
}

void ImagePublisher::autoGain(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;
  triggerUserFunction(AutoGain, "AutoGain", response);
}

void ImagePublisher::setDepthCm(
    const std::shared_ptr<clarius_ros2::srv::SetFloat64::Request> request,
    std::shared_ptr<clarius_ros2::srv::SetFloat64::Response> response) {
  response->success = sendUserFunction(SetDepth, request->value, "SetDepth");
  response->message =
      response->success ? "Depth set to " + std::to_string(request->value) +
                              " cm"
                        : "Failed to set depth";
}

void ImagePublisher::setGainPercent(
    const std::shared_ptr<clarius_ros2::srv::SetFloat64::Request> request,
    std::shared_ptr<clarius_ros2::srv::SetFloat64::Response> response) {
  response->success = sendUserFunction(SetGain, request->value, "SetGain");
  response->message =
      response->success ? "Gain set to " + std::to_string(request->value) + "%"
                        : "Failed to set gain";
}

void ImagePublisher::resetDefaults(
    const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  (void)request;

  bool ok = true;
  ok = sendUserFunction(BMode, 0.0, "Reset:BMode") && ok;
  ok = sendUserFunction(SetDepth, default_depth_cm_, "Reset:SetDepth") && ok;
  ok = sendUserFunction(SetGain, default_gain_percent_, "Reset:SetGain") && ok;
  if (castSeparateOverlays(separate_overlays_ ? 1 : 0) != 0) {
    RCLCPP_ERROR(this->get_logger(), "Reset: failed to set separate overlays");
    ok = false;
  }

  response->success = ok;
  response->message =
      ok ? "Defaults reset" : "One or more default reset commands failed";
}

void ImagePublisher::requestRawData(
    const std::shared_ptr<clarius_ros2::srv::RequestRawData::Request> request,
    std::shared_ptr<clarius_ros2::srv::RequestRawData::Response> response) {
  RCLCPP_INFO(this->get_logger(),
              "Raw data check requested: start_ts=%lld end_ts=%lld",
              static_cast<long long>(request->start_timestamp_ns),
              static_cast<long long>(request->end_timestamp_ns));

  response->success = false;
  response->raw_available = false;
  response->package_size_bytes = 0;
  response->b_timestamp_count = 0;
  response->iqrf_timestamp_count = 0;

  if (request->output_folder.empty()) {
    response->message = "Raw output folder is empty.";
    return;
  }
  if (!makeDirs(request->output_folder)) {
    response->message = "Could not create raw output folder.";
    return;
  }

  std::lock_guard<std::mutex> sdk_lock(raw_sdk_mutex);
  RawDownloadState state;
  active_raw_state = &state;

  if (request->freeze_before_request &&
      freeze_state_known.load(std::memory_order_relaxed) &&
      !freeze_state.load(std::memory_order_relaxed)) {
    if (castUserFunction(Freeze, 0, nullptr) != 0) {
      active_raw_state = nullptr;
      response->message = "Failed to freeze probe before raw request.";
      return;
    }

    const auto wait_start = std::chrono::steady_clock::now();
    while ((!freeze_state_known.load(std::memory_order_relaxed) ||
            !freeze_state.load(std::memory_order_relaxed)) &&
           std::chrono::steady_clock::now() - wait_start <
               std::chrono::seconds(8)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    if (!freeze_state_known.load(std::memory_order_relaxed) ||
        !freeze_state.load(std::memory_order_relaxed)) {
      RCLCPP_WARN(this->get_logger(),
                  "Probe did not confirm frozen state before raw request. "
                  "Continuing to raw availability anyway; if the probe is not "
                  "actually frozen, the SDK should report no raw data or an "
                  "availability/request error.");
    }
  }
  if (request->freeze_before_request &&
      !freeze_state_known.load(std::memory_order_relaxed)) {
    RCLCPP_WARN(this->get_logger(),
                "Freeze state is unknown before raw request. Not toggling "
                "Freeze because the Clarius SDK command is a toggle; assuming "
                "the probe was manually frozen in the Clarius app.");
  }

  if (castRawDataAvailability(RawAvailabilityCallback) < 0) {
    active_raw_state = nullptr;
    response->message = "castRawDataAvailability request failed.";
    return;
  }

  {
    std::unique_lock<std::mutex> lock(state.mutex);
    if (!state.cv.wait_for(lock, std::chrono::seconds(8),
                           [&state]() { return state.availability_done; })) {
      active_raw_state = nullptr;
      response->message = "Timed out waiting for raw data availability.";
      return;
    }
  }

  response->b_timestamp_count =
      static_cast<int32_t>(state.b_timestamps.size());
  response->iqrf_timestamp_count =
      static_cast<int32_t>(state.iqrf_timestamps.size());

  RCLCPP_INFO(this->get_logger(),
              "Raw availability: result=%d, b/envelope timestamps=%d, "
              "iq/rf timestamps=%d",
              state.availability_result, response->b_timestamp_count,
              response->iqrf_timestamp_count);

  if (state.availability_result != CUS_SUCCESS) {
    active_raw_state = nullptr;
    response->message = "Raw data availability returned an error.";
    return;
  }

  if (state.b_timestamps.empty() && state.iqrf_timestamps.empty()) {
    active_raw_state = nullptr;
    response->success = true;
    response->raw_available = false;
    response->message = "No raw data buffered on probe.";
    RCLCPP_WARN(this->get_logger(),
                "No raw data buffered on probe. In the Clarius app/Research "
                "tools, enable Buffer; enable RF for RF raw, leave RF off for "
                "IQ + envelope.");
    return;
  }

  std::string raw_request_message;
  if (!requestRawPackage(request->start_timestamp_ns, request->end_timestamp_ns,
                         request->lzo, state, raw_request_message)) {
    if (request->start_timestamp_ns == 0 && request->end_timestamp_ns == 0) {
      if (request->lzo) {
        RCLCPP_WARN(this->get_logger(),
                    "%s Retrying full current-buffer raw request without LZO "
                    "compression.",
                    raw_request_message.c_str());
        if (requestRawPackage(request->start_timestamp_ns,
                              request->end_timestamp_ns, false, state,
                              raw_request_message)) {
          if (!readAndSaveRawPackage(request->output_folder, "_uncompressed",
                                     state, response, this->get_logger())) {
            active_raw_state = nullptr;
            return;
          }

          active_raw_state = nullptr;
          response->success = true;
          response->raw_available = true;
          response->message =
              "Raw package saved without LZO compression after compressed "
              "request failed.";
          return;
        }
      }

      active_raw_state = nullptr;
      response->success = false;
      response->raw_available = false;
      response->message =
          raw_request_message +
          " Raw timestamps were available, but the SDK rejected the full "
          "current-buffer raw request.";
      RCLCPP_WARN(this->get_logger(), "%s", response->message.c_str());
      return;
    }

    RCLCPP_WARN(this->get_logger(),
                "%s Retrying raw request on recent %.1f s rolling-buffer "
                "window.",
                raw_request_message.c_str(), kRawRetryWindowNs / 1.0e9);

    const auto [retry_start, retry_end] = clampRawRequestToRecentWindow(
        request->start_timestamp_ns, request->end_timestamp_ns, state);
    if (requestRawPackage(retry_start, retry_end, request->lzo, state,
                          raw_request_message)) {
      readAndSaveRawPackage(request->output_folder, "_recent_5s", state,
                            response, this->get_logger());
    }

    active_raw_state = nullptr;
    if (response->package_paths.empty()) {
      active_raw_state = nullptr;
      response->success = raw_request_message ==
                          "No raw data available for requested interval.";
      response->raw_available = false;
      response->message = raw_request_message;
      return;
    }
    response->success = true;
    response->raw_available = true;
    response->message = "Raw packages saved in chunks.";
    return;
  }

  if (!readAndSaveRawPackage(request->output_folder, "", state, response,
                             this->get_logger())) {
    active_raw_state = nullptr;
    return;
  }

  active_raw_state = nullptr;
  response->success = true;
  response->raw_available = true;
  response->message = "Raw package saved.";
}
