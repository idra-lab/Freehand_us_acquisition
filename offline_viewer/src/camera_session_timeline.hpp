// Included after the common CSV helpers. No recorded files are rewritten.
bool sessionWithoutClarius(const std::string &session) {
  const auto path = std::filesystem::path(session)/"session.json";
  if (!std::filesystem::exists(path)) return false;
  const auto metadata = YAML::LoadFile(path.string());
  return metadata["clarius_enabled"] && !metadata["clarius_enabled"].as<bool>();
}

struct CameraTimelineSample {
  int camera = 0;
  int64_t stamp = 0;
  std::string path;
};

std::vector<CameraTimelineSample> loadCameraTimeline(const std::string &session) {
  std::ifstream input(std::filesystem::path(session)/"realsense/pointclouds/all_frames.csv");
  std::string line;
  if (!std::getline(input,line))
    throw std::runtime_error("Session without Clarius: generate point clouds with --all-depth-frames first");
  const auto header = headerMap(splitCsvLine(line));
  std::vector<CameraTimelineSample> samples;
  while (std::getline(input,line)) {
    if (line.empty()) continue;
    const auto row = splitCsvLine(line);
    const auto camera = getField(row,header,"camera");
    if (camera != "d415" && camera != "d435") continue;
    const int64_t stamp = toInt64(getField(row,header,"depth_timestamp_ns"));
    const auto path = getField(row,header,"path");
    if (stamp <= 0 || path.empty()) continue;
    samples.push_back({camera == "d435",stamp,path});
  }
  std::stable_sort(samples.begin(),samples.end(),[](const auto &a,const auto &b) {
    return a.stamp < b.stamp;
  });
  if (samples.empty()) throw std::runtime_error("Session without Clarius: no depth frames in all_frames.csv");
  return samples;
}

std::vector<int64_t> cameraTimelineStamps(const std::vector<CameraTimelineSample> &samples) {
  std::vector<int64_t> stamps;
  for (const auto &sample:samples)
    if (stamps.empty() || stamps.back()!=sample.stamp) stamps.push_back(sample.stamp);
  return stamps;
}

bool loadCameraSessionFrames(const std::string &session,std::map<int,Frame> &frames,
                             std::string &error) {
  try {
    const auto stamps = cameraTimelineStamps(loadCameraTimeline(session));
    for (size_t i=0;i<stamps.size();++i) {
      Frame frame;
      frame.frame_index=static_cast<int>(i);
      frame.timestamp_ns=frame.host_timestamp_ns=stamps[i];
      frame.has_association_time=true;
      frames[frame.frame_index]=frame;
    }
    std::cout << "Clarius disabled: " << frames.size() << " playback timestamps from recorded depth frames\n";
    return true;
  } catch (const std::exception &e) { error=e.what(); return false; }
}
