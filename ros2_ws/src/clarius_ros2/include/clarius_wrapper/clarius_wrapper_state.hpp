#ifndef CLARIUS_WRAPPER_STATE_HPP
#define CLARIUS_WRAPPER_STATE_HPP

#include "clarius_wrapper/clarius_wrapper.hpp"

#include <atomic>
#include <mutex>
#include <string>

extern std::atomic<uint64_t> received_frame_count;
extern std::atomic<uint64_t> dropped_frame_count;
extern std::atomic<uint64_t> frozen_ignored_frame_count;
extern std::atomic<bool> queue_frames;
extern std::atomic<size_t> max_frame_queue_size;
extern std::atomic<bool> freeze_state;
extern std::atomic<bool> freeze_state_known;
extern std::atomic<int> expected_bits_per_pixel;
extern std::atomic<double> configured_speed_of_sound_m_s;
// castProbeInfo, captured once on connect. It is the only probe state the Cast
// API can read back, so it is kept for every frame rather than logged and
// discarded. -1 means castProbeInfo has not answered yet.
extern std::atomic<int> probe_info_version;
extern std::atomic<int> probe_info_elements;
extern std::atomic<int> probe_info_pitch_um;
extern std::atomic<int> probe_info_radius_mm;
extern std::atomic<int> probe_info_center_frequency_raw;
// Starts a detached retry thread; never blocks the caller.
void startProbeInfoCapture();
extern std::string configured_ros_encoding;
extern std::mutex imgMutex;
extern std::mutex imuMutex;

#endif // CLARIUS_WRAPPER_STATE_HPP
