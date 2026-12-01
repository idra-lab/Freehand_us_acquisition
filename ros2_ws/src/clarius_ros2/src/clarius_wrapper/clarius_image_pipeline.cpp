#include "clarius_wrapper/clarius_wrapper.hpp"
#include "clarius_wrapper/clarius_wrapper_state.hpp"

#include <atomic>
#include <chrono>
#include <thread>

ImgContext imgContext;
ImuContext imuContext;
std::atomic<uint64_t> received_frame_count{0};
std::atomic<uint64_t> dropped_frame_count{0};
std::atomic<uint64_t> frozen_ignored_frame_count{0};
std::atomic<bool> queue_frames{false};
std::atomic<size_t> max_frame_queue_size{300};
std::atomic<bool> freeze_state{true};
std::atomic<bool> freeze_state_known{false};
std::atomic<int> expected_bits_per_pixel{8};
std::atomic<double> configured_speed_of_sound_m_s{0.0};
std::atomic<int> probe_info_version{-1};
std::atomic<int> probe_info_elements{-1};
std::atomic<int> probe_info_pitch_um{-1};
std::atomic<int> probe_info_radius_mm{-1};
std::atomic<int> probe_info_center_frequency_raw{-1};

// castProbeInfo is retried until the probe answers, but never from the image
// callback and never on the Cast SDK's threads.
//
// A failing castProbeInfo blocks for about five seconds. Calling it per frame
// while it kept failing throttled the whole pipeline to one frame every 5.00 s:
// measured on output/session_20260807_113628_536, where 29 frames were captured
// in 137 s while the Clarius timestamps kept advancing at a healthy 30 fps.
//
// So the retry lives on its own detached thread with a long delay between
// attempts, and gives up rather than probing forever. Failure only costs the
// probe description in session.json; it must never cost frames.
void startProbeInfoCapture() {
  std::thread([]() {
    for (int attempt = 0; attempt < 12; ++attempt) {
      if (probe_info_elements.load(std::memory_order_relaxed) >= 0) return;
      CusProbeInfo info;
      if (castProbeInfo(&info) == CUS_SUCCESS && info.elements > 0) {
        probe_info_version.store(info.version, std::memory_order_relaxed);
        probe_info_pitch_um.store(info.pitch, std::memory_order_relaxed);
        probe_info_radius_mm.store(info.radius, std::memory_order_relaxed);
        probe_info_center_frequency_raw.store(info.frequency,
                                             std::memory_order_relaxed);
        // Stored last: every reader gates on this field, so it must not become
        // visible before the values it vouches for.
        probe_info_elements.store(info.elements, std::memory_order_release);
        RCLCPP_INFO(rclcpp::get_logger("clarius_wrapper"),
                    "Probe info captured on attempt %d: version=%d elements=%d "
                    "pitch=%d um radius=%d mm centerFrequency=%d (raw, unit unconfirmed)",
                    attempt + 1, info.version, info.elements, info.pitch,
                    info.radius, info.frequency);
        return;
      }
      std::this_thread::sleep_for(std::chrono::seconds(5));
    }
    RCLCPP_WARN(rclcpp::get_logger("clarius_wrapper"),
                "castProbeInfo never answered; session.json will report the "
                "probe description as unknown. Acquisition is unaffected.");
  }).detach();
}
std::atomic<bool> imu_first_sample_seen{false};
std::atomic<uint64_t> pure_caster_frame_count{0};
std::atomic<long long> pure_caster_first_timestamp_ns{0};
std::atomic<long long> pure_caster_last_timestamp_ns{0};
std::atomic<uint64_t> pure_caster_over_50ms_count{0};
std::atomic<uint64_t> pure_caster_over_80ms_count{0};
std::atomic<long long> pure_caster_max_gap_ns{0};
std::atomic<double> pure_caster_reported_fps{0.0};
std::string configured_ros_encoding{"mono8"};
std::mutex imgMutex;
std::mutex imuMutex;

void PureCasterImageFn(const void *newImage, const CusProcessedImageInfo *nfo,
                       int npos, const CusPosInfo *pos) {
  (void)npos;
  (void)pos;
  if (!newImage || !nfo) {
    return;
  }

  long long expected_first = 0;
  pure_caster_first_timestamp_ns.compare_exchange_strong(
      expected_first, nfo->tm, std::memory_order_relaxed);
  const long long previous = pure_caster_last_timestamp_ns.exchange(
      nfo->tm, std::memory_order_relaxed);
  if (previous > 0 && nfo->tm > previous) {
    const long long gap = nfo->tm - previous;
    if (gap > 50000000LL) {
      pure_caster_over_50ms_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (gap > 80000000LL) {
      pure_caster_over_80ms_count.fetch_add(1, std::memory_order_relaxed);
    }
    long long current_max =
        pure_caster_max_gap_ns.load(std::memory_order_relaxed);
    while (gap > current_max &&
           !pure_caster_max_gap_ns.compare_exchange_weak(
               current_max, gap, std::memory_order_relaxed)) {
    }
  }
  pure_caster_reported_fps.store(nfo->fps, std::memory_order_relaxed);
  pure_caster_frame_count.fetch_add(1, std::memory_order_relaxed);
}

void StoreImageFn(const void *newImage, const CusProcessedImageInfo *nfo,
                  int npos, const CusPosInfo *pos) {
  // Capture the host arrival time before format checks and, most importantly,
  // before cloning the multi-megabyte Cast buffer.  This is still a network
  // arrival timestamp rather than the physical transmit time; the recorder
  // combines it with nfo->tm to remove callback/network jitter offline.
  const rclcpp::Time callback_entry_timestamp =
      rclcpp::Clock(RCL_SYSTEM_TIME).now();
  (void)npos;
  (void)pos;

  if (!newImage || !nfo) {
    return;
  }

  if (freeze_state_known.load(std::memory_order_relaxed) &&
      freeze_state.load(std::memory_order_relaxed)) {
    frozen_ignored_frame_count.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  const int expected_bpp =
      expected_bits_per_pixel.load(std::memory_order_relaxed);
  if (nfo->bitsPerPixel != expected_bpp) {
    dropped_frame_count.fetch_add(1, std::memory_order_relaxed);
    RCLCPP_WARN_THROTTLE(
        rclcpp::get_logger("clarius_wrapper"), *rclcpp::Clock::make_shared(),
        2000,
        "Skipping Clarius image format: expected %d bits per pixel for %s, "
        "received %d bits per pixel",
        expected_bpp, configured_ros_encoding.c_str(), nfo->bitsPerPixel);
    return;
  }

  ImageFrame frame;
  if (configured_ros_encoding == "mono8") {
    cv::Mat received_image(nfo->height, nfo->width, CV_8UC1,
                           const_cast<void *>(newImage));
    frame.us_image = received_image.clone();
    frame.channels = 1;
  } else if (configured_ros_encoding == "rgba8") {
    cv::Mat received_image(nfo->height, nfo->width, CV_8UC4,
                           const_cast<void *>(newImage));
    // Keep the Cast callback close to the official caster: only retain the
    // SDK buffer before it becomes invalid. Channel conversion is performed
    // by the ROS worker after the callback has returned.
    frame.us_image = received_image.clone();
    frame.convert_bgra_to_rgba_before_publish = true;
    frame.channels = 4;
  } else {
    dropped_frame_count.fetch_add(1, std::memory_order_relaxed);
    RCLCPP_ERROR_THROTTLE(
        rclcpp::get_logger("clarius_wrapper"), *rclcpp::Clock::make_shared(),
        2000, "Configured ROS encoding is not supported: %s",
        configured_ros_encoding.c_str());
    return;
  }

  frame.ros_timestamp = callback_entry_timestamp;
  frame.clarius_timestamp_ns = nfo->tm;
  frame.clarius_fps = nfo->fps;
  frame.width = nfo->width;
  frame.height = nfo->height;
  frame.bits_per_pixel = nfo->bitsPerPixel;
  frame.image_size = nfo->imageSize;
  frame.format = static_cast<int>(nfo->format);
  frame.overlay = nfo->overlay;
  frame.microns_per_pixel = nfo->micronsPerPixel;
  frame.origin_x_microns = nfo->originX;
  frame.origin_y_microns = nfo->originY;
  frame.angle = nfo->angle;
  for (int i = 0; i < CUS_MAXTGC; ++i) {
    frame.tgc_depth_mm[i] = nfo->tgc[i].depth;
    frame.tgc_gain_db[i] = nfo->tgc[i].gain;
  }
  frame.encoding = configured_ros_encoding;

  std::lock_guard<std::mutex> lock(imgMutex);
  if (queue_frames.load(std::memory_order_relaxed)) {
    const size_t queue_size =
        max_frame_queue_size.load(std::memory_order_relaxed);
    if (queue_size > 0 && imgContext.frame_queue.size() >= queue_size) {
      imgContext.frame_queue.pop_front();
      dropped_frame_count.fetch_add(1, std::memory_order_relaxed);
    }
    imgContext.frame_queue.push_back(frame);
  } else {
    imgContext.latest_frame = frame;
  }

  imgContext.new_image_received = true;
  received_frame_count.fetch_add(1, std::memory_order_relaxed);
}

void FreezeCallbackFn(int val) {
  const bool previous_known = freeze_state_known.load(std::memory_order_relaxed);
  const bool previous_state = freeze_state.load(std::memory_order_relaxed);
  const bool current_state = val != 0;

  freeze_state.store(current_state, std::memory_order_relaxed);
  freeze_state_known.store(true, std::memory_order_relaxed);

  if (!previous_known || previous_state != current_state) {
    RCLCPP_INFO(rclcpp::get_logger("clarius_wrapper"),
                "Clarius state: %s", current_state ? "FROZEN" : "IMAGING");
  }
}

void ImuDataCallbackFn(const CusPosInfo *pos) {
  const auto received_ros_time = rclcpp::Clock(RCL_SYSTEM_TIME).now();
  if (!pos) {
    return;
  }

  bool expected = false;
  if (imu_first_sample_seen.compare_exchange_strong(expected, true,
                                                    std::memory_order_relaxed)) {
    RCLCPP_INFO(rclcpp::get_logger("clarius_wrapper"),
                "IMU stream active: first sample received "
                "(ts=%lld, gyro=[%.3f %.3f %.3f], accel=[%.3f %.3f %.3f])",
                pos->tm, pos->gx, pos->gy, pos->gz, pos->ax, pos->ay,
                pos->az);
  }

  ImuSample sample;
  sample.ros_timestamp = received_ros_time;
  sample.clarius_timestamp_ns = pos->tm;
  sample.gx = pos->gx;
  sample.gy = pos->gy;
  sample.gz = pos->gz;
  sample.ax = pos->ax;
  sample.ay = pos->ay;
  sample.az = pos->az;
  sample.mx = pos->mx;
  sample.my = pos->my;
  sample.mz = pos->mz;
  sample.qw = pos->qw;
  sample.qx = pos->qx;
  sample.qy = pos->qy;
  sample.qz = pos->qz;

  std::lock_guard<std::mutex> lock(imuMutex);
  constexpr size_t max_imu_queue_size = 2000;
  if (imuContext.sample_queue.size() >= max_imu_queue_size) {
    imuContext.sample_queue.pop_front();
  }
  imuContext.sample_queue.push_back(sample);
}

void ImagePublisher::publishUSImage() {
  ImageFrame frame;

  {
    std::lock_guard<std::mutex> lock(imgMutex);
    if (!imgContext.new_image_received) {
      return;
    }

    if (queue_frames.load(std::memory_order_relaxed)) {
      if (imgContext.frame_queue.empty()) {
        imgContext.new_image_received = false;
        return;
      }
      frame = imgContext.frame_queue.front();
      imgContext.frame_queue.pop_front();
      imgContext.new_image_received = !imgContext.frame_queue.empty();
    } else {
      frame = imgContext.latest_frame;
      imgContext.new_image_received = false;
    }
  }

  if (frame.us_image.empty()) {
    RCLCPP_WARN_ONCE(this->get_logger(), "No image received yet");
    return;
  }

  if (frame.convert_bgra_to_rgba_before_publish) {
    cv::Mat rgba;
    cv::cvtColor(frame.us_image, rgba, cv::COLOR_BGRA2RGBA);
    frame.us_image = std::move(rgba);
    frame.convert_bgra_to_rgba_before_publish = false;
  }

  auto image_msg =
      cv_bridge::CvImage(std_msgs::msg::Header(), frame.encoding,
                         frame.us_image)
          .toImageMsg();
  image_msg->header.frame_id = frame_id_;
  image_msg->header.stamp = frame.ros_timestamp;

  clarius_ros2::msg::ClariusFrameMetadata metadata_msg;
  metadata_msg.header = image_msg->header;
  metadata_msg.clarius_timestamp_ns = frame.clarius_timestamp_ns;
  metadata_msg.fps = frame.clarius_fps;
  metadata_msg.width = frame.width;
  metadata_msg.height = frame.height;
  metadata_msg.bits_per_pixel = frame.bits_per_pixel;
  metadata_msg.image_size = frame.image_size;
  metadata_msg.format = frame.format;
  metadata_msg.overlay = frame.overlay;
  metadata_msg.microns_per_pixel = frame.microns_per_pixel;
  metadata_msg.pixel_spacing_mm = frame.microns_per_pixel / 1000.0;
  metadata_msg.speed_of_sound_m_s =
      configured_speed_of_sound_m_s.load(std::memory_order_relaxed);
  metadata_msg.origin_x_microns = frame.origin_x_microns;
  metadata_msg.origin_y_microns = frame.origin_y_microns;
  metadata_msg.angle = frame.angle;
  metadata_msg.encoding = frame.encoding;
  metadata_msg.probe_version = probe_info_version.load(std::memory_order_relaxed);
  metadata_msg.probe_elements = probe_info_elements.load(std::memory_order_relaxed);
  metadata_msg.probe_pitch_um = probe_info_pitch_um.load(std::memory_order_relaxed);
  metadata_msg.probe_radius_mm = probe_info_radius_mm.load(std::memory_order_relaxed);
  metadata_msg.probe_center_frequency_raw =
      probe_info_center_frequency_raw.load(std::memory_order_relaxed);
  for (int i = 0; i < CUS_MAXTGC; ++i) {
    metadata_msg.tgc_depth_mm[i] = frame.tgc_depth_mm[i];
    metadata_msg.tgc_gain_db[i] = frame.tgc_gain_db[i];
  }
  // The atomic frame is the authoritative dataset transport. Image and
  // metadata share one DDS sample and therefore cannot be reordered or paired
  // with neighboring frames by the recorder.
  // Keep the legacy topics available for generic ROS image tools, but avoid a
  // second large image serialization when nobody subscribes to them.
  if (us_image_publisher_.getNumSubscribers() > 0) {
    us_image_publisher_.publish(*image_msg);
  }
  if (frame_metadata_publisher_->get_subscription_count() > 0) {
    frame_metadata_publisher_->publish(metadata_msg);
  }

  clarius_ros2::msg::ClariusFrame atomic_frame;
  atomic_frame.image = std::move(*image_msg);
  atomic_frame.metadata = std::move(metadata_msg);
  frame_publisher_->publish(atomic_frame);

  ++published_frame_count_;
  last_clarius_reported_fps_ = frame.clarius_fps;
  last_frame_width_ = frame.width;
  last_frame_height_ = frame.height;
  last_clarius_timestamp_ns_ = frame.clarius_timestamp_ns;
  logFps(frame);
}

void ImagePublisher::reportPureCasterStats() {
  const uint64_t frames =
      pure_caster_frame_count.load(std::memory_order_relaxed);
  const long long first =
      pure_caster_first_timestamp_ns.load(std::memory_order_relaxed);
  const long long last =
      pure_caster_last_timestamp_ns.load(std::memory_order_relaxed);
  const double span_seconds =
      last > first ? static_cast<double>(last - first) / 1.0e9 : 0.0;
  const double effective_fps =
      span_seconds > 0.0 && frames > 1
          ? static_cast<double>(frames - 1) / span_seconds
          : 0.0;
  RCLCPP_INFO(
      this->get_logger(),
      "PURE CASTER - callbacks=%llu, span=%.3f s, effective=%.3f fps, "
      "Clarius reported=%.3f fps, gaps>50ms=%llu, gaps>80ms=%llu, "
      "max_gap=%.3f ms",
      static_cast<unsigned long long>(frames), span_seconds, effective_fps,
      pure_caster_reported_fps.load(std::memory_order_relaxed),
      static_cast<unsigned long long>(
          pure_caster_over_50ms_count.load(std::memory_order_relaxed)),
      static_cast<unsigned long long>(
          pure_caster_over_80ms_count.load(std::memory_order_relaxed)),
      static_cast<double>(
          pure_caster_max_gap_ns.load(std::memory_order_relaxed)) /
          1.0e6);
}

void ImagePublisher::logFps(const ImageFrame &frame) {
  const auto now = this->now();
  const double elapsed = (now - last_fps_log_time_).seconds();
  if (elapsed < 2.0) {
    return;
  }

  const uint64_t received_frames =
      received_frame_count.load(std::memory_order_relaxed);
  const double received_fps =
      static_cast<double>(received_frames - last_received_frame_count_) /
      elapsed;
  const double published_fps =
      static_cast<double>(published_frame_count_ -
                          last_published_frame_count_) /
      elapsed;

  RCLCPP_INFO(this->get_logger(),
              "FPS - Clarius received: %.1f, ROS published: %.1f, dropped: "
              "%llu, Clarius reported: %.1f (%dx%d, ts=%lld)",
              received_fps, published_fps,
              static_cast<unsigned long long>(
                  dropped_frame_count.load(std::memory_order_relaxed)),
              frame.clarius_fps, frame.width, frame.height,
              frame.clarius_timestamp_ns);

  last_received_frame_count_ = received_frames;
  last_published_frame_count_ = published_frame_count_;
  last_fps_log_time_ = now;
}

void ImagePublisher::publishFpsStatus() {
  const auto now = this->now();
  const double elapsed = (now - last_fps_status_time_).seconds();
  if (elapsed <= 0.0) {
    return;
  }

  const uint64_t received_frames =
      received_frame_count.load(std::memory_order_relaxed);
  last_received_fps_ =
      static_cast<double>(received_frames - last_status_received_frame_count_) /
      elapsed;
  last_published_fps_ =
      static_cast<double>(published_frame_count_ -
                          last_status_published_frame_count_) /
      elapsed;

  std_msgs::msg::Float32 fps_msg;
  fps_msg.data = static_cast<float>(last_published_fps_);
  fps_publisher_->publish(fps_msg);

  last_status_received_frame_count_ = received_frames;
  last_status_published_frame_count_ = published_frame_count_;
  last_fps_status_time_ = now;
}

void ImagePublisher::publishFreezeState() {
  std_msgs::msg::Bool freeze_msg;
  freeze_msg.data = freeze_state.load(std::memory_order_relaxed);
  freeze_state_publisher_->publish(freeze_msg);

  std_msgs::msg::Bool known_msg;
  known_msg.data = freeze_state_known.load(std::memory_order_relaxed);
  freeze_state_known_publisher_->publish(known_msg);
}

void ImagePublisher::publishStatus() {
  std_msgs::msg::String status_msg;
  status_msg.data =
      "connected; received_fps=" + std::to_string(last_received_fps_) +
      "; published_fps=" + std::to_string(last_published_fps_) +
      "; clarius_reported_fps=" + std::to_string(last_clarius_reported_fps_) +
      "; dropped_frames=" +
      std::to_string(dropped_frame_count.load(std::memory_order_relaxed)) +
      "; received_frame_count=" +
      std::to_string(received_frame_count.load(std::memory_order_relaxed)) +
      "; published_frame_count=" + std::to_string(published_frame_count_) +
      "; frozen_ignored_frame_count=" +
      std::to_string(frozen_ignored_frame_count.load(std::memory_order_relaxed)) +
      "; frame_buffer_mode=" +
      (queue_frames.load(std::memory_order_relaxed) ? "queue" : "latest") +
      "; frame_queue_size=" +
      std::to_string(max_frame_queue_size.load(std::memory_order_relaxed)) +
      "; frame_size=" + std::to_string(last_frame_width_) + "x" +
      std::to_string(last_frame_height_) +
      "; clarius_timestamp_ns=" + std::to_string(last_clarius_timestamp_ns_) +
      "; freeze_state_known=" +
      (freeze_state_known.load(std::memory_order_relaxed) ? "true" : "false") +
      "; freeze_state=" +
      (freeze_state.load(std::memory_order_relaxed) ? "true" : "false");
  status_publisher_->publish(status_msg);
}

void ImagePublisher::publishImuData() {
  std::deque<ImuSample> samples;
  {
    std::lock_guard<std::mutex> lock(imuMutex);
    samples.swap(imuContext.sample_queue);
  }

  for (const auto &sample : samples) {
    clarius_ros2::msg::ClariusImuData msg;
    msg.header.stamp = sample.ros_timestamp;
    msg.header.frame_id = "clarius_imu";
    msg.clarius_timestamp_ns = sample.clarius_timestamp_ns;
    msg.gx = sample.gx;
    msg.gy = sample.gy;
    msg.gz = sample.gz;
    msg.ax = sample.ax;
    msg.ay = sample.ay;
    msg.az = sample.az;
    msg.mx = sample.mx;
    msg.my = sample.my;
    msg.mz = sample.mz;
    msg.qw = sample.qw;
    msg.qx = sample.qx;
    msg.qy = sample.qy;
    msg.qz = sample.qz;
    imu_publisher_->publish(msg);
  }
}
