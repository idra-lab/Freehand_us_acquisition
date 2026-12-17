void applyFixedFpsTimeline(const std::string &session,std::vector<Frame> &frames) {
  if (sessionWithoutClarius(session)) return;
  std::ifstream in(std::filesystem::path(session)/"synchronization/fixed_fps_20.csv");
  if(!in) return;
  std::string line;
  if(!std::getline(in,line)) throw std::runtime_error("Empty fixed-fps timeline");
  const auto header=headerMap(splitCsvLine(line));
  std::map<int,const Frame*> source;
  for(const auto &frame:frames) source[frame.frame_index]=&frame;
  std::vector<Frame> output;int64_t previous=0;
  while(std::getline(in,line)) {
    const auto row=splitCsvLine(line);
    const int id=toInt(getField(row,header,"source_frame_index"),-1);
    const int64_t stamp=toInt64(getField(row,header,"timestamp_ns"));
    if(!source.count(id) || stamp<=0 || (previous && stamp-previous!=50000000LL))
      throw std::runtime_error("Invalid fixed-fps timeline; inspect source mapping");
    Frame frame=*source.at(id);
    frame.timestamp_ns=stamp;frame.fixed_fps_view=true;
    frame.copied_frame=toInt(getField(row,header,"is_duplicate"))!=0;
    frame.source_age_ms=toFloat(getField(row,header,"source_age_ms"));
    output.push_back(std::move(frame));previous=stamp;
  }
  if(output.empty()) throw std::runtime_error("Empty fixed-fps timeline");
  std::cout<<"Fixed 20 fps delivery: "<<output.size()<<" frames from "<<frames.size()<<" original frames\n";
  frames=std::move(output);
}

// Included by main.cpp after the shared pose, CSV and camera-fit helpers.
struct CameraPreviewEntry {
  std::array<std::array<std::string, 2>, 2> images;
  std::array<std::string, 2> clouds;
  std::array<std::array<bool,2>,2> image_valid{};
  std::array<std::array<float,2>,2> image_dt_ms{{
      {{NAN,NAN}},{{NAN,NAN}}}};
  std::array<int64_t, 2> depth_stamps{};
};
struct ColoredCloudPoint { Vec3 world; ImU32 color; };
struct SessionCameras {
  std::map<int, CameraPreviewEntry> entries;
  std::array<std::vector<RawPoseSample>, 2> poses;
  std::string session, preview_root, cloud_path, cloud_status;
  std::vector<ColoredCloudPoint> cloud;
  bool show_cloud = false;
  bool use_ir_calibration = false;
  bool cached_ir_calibration = false;
  int cached_cloud_camera = -1;
  float point_radius_px = 3.0f;
  bool show_nearest_preview = false;
  int selected_camera = 0, selected_stream = 0;
  float depth_range_m = 2.0f;
  Texture texture;
};
SessionCameras session_cameras;

void loadSessionCameraMedia(const std::string &root);

void loadSessionCameraObservations(const std::string &session,
                                   std::vector<Frame> &frames, const std::string &root) {
  session_cameras = SessionCameras{};
  session_cameras.session = session;
  loadSessionCameraMedia(root);
  const auto mapping_path = std::filesystem::path(session)/"realsense/camera_mapping.json";
  if (!std::filesystem::exists(mapping_path)) return;
  const auto mapping = YAML::LoadFile(mapping_path.string());
  for (size_t c=0; c<2; ++c) {
    const std::string key = c==0 ? "d415" : "d435";
    if (!mapping[key]) continue;
    const auto id = mapping[key].as<std::string>();
    std::string error;
    auto &poses = session_cameras.poses[c];
    std::string mocap_source=session;
    poses = loadRawMocapSeries(session,id,"",error).probe;
    if(poses.empty() && std::filesystem::exists(std::filesystem::path(session_cameras.preview_root)/"mocap/rigid_bodies_raw.csv")) {
      mocap_source=session_cameras.preview_root;
      error.clear();
      poses=loadRawMocapSeries(mocap_source,id,"",error).probe;
    }
    if (!error.empty()) std::cerr << key << ": " << error << '\n';
    std::ifstream input(std::filesystem::path(mocap_source)/"mocap/rigid_body_markers_raw.csv");
    std::string line;
    std::getline(input,line);
    const auto header=headerMap(splitCsvLine(line));
    std::map<int64_t, RawMarkerSample> samples;
    while (std::getline(input,line)) {
      const auto row=splitCsvLine(line);
      if (getField(row,header,"rigid_body_name")!=id) continue;
      const auto stamp=toInt64(getField(row,header,"msg_stamp_sec"))*1000000000LL+
                       toInt64(getField(row,header,"msg_stamp_nanosec"));
      auto &sample=samples[stamp]; sample.timestamp_ns=stamp;
      TrackedMarker marker;
      marker.index=toInt(getField(row,header,"marker_index"));
      marker.world={toFloat(getField(row,header,"x")),toFloat(getField(row,header,"y")),toFloat(getField(row,header,"z"))};
      sample.markers.push_back(marker);
    }
    std::vector<RawMarkerSample> markers;
    for (auto &[stamp,sample]:samples) markers.push_back(std::move(sample));
    size_t valid=0;
    for (auto &frame:frames) {
      auto &obs=frame.cameras[c]; obs.rigid_body_name=id;
      const auto *sample=nearestMarkerSample(markers,frame.timestamp_ns,50000000LL);
      // Keep fit markers and pose at the same recorded timestamp.
      const auto stamp=sample ? sample->timestamp_ns : frame.timestamp_ns;
      if (interpolatePoseAt(poses,stamp,100000000LL,obs.world)) {
        ++valid;
        if (sample) obs.markers=sample->markers;
      }
    }
    std::cout << key << " playback camera poses: " << valid << '/' << frames.size() << '\n';
  }
}

void loadSessionCameraMedia(const std::string &root) {
  auto &state=session_cameras;
  state.entries.clear(); state.cloud_path.clear(); state.cloud.clear();
  loadCameraOpticalCalibration((std::filesystem::path(state.session)/"realsense/optitrack_extrinsics.yaml").string());
  if(!camera_cads[state.selected_camera].calibrated_ir.valid) state.use_ir_calibration=false;
  auto preview=std::filesystem::path(state.session)/"realsense/camera_preview";
  if (!std::filesystem::exists(preview/"frames.csv"))
    preview=std::filesystem::path(root)/"cache"/std::filesystem::path(state.session).filename()/"camera_preview";
  state.preview_root=preview.string();
  if (std::filesystem::exists(preview/"source.json")) {
    const auto source=YAML::LoadFile((preview/"source.json").string());
    if (std::filesystem::weakly_canonical(source["session"].as<std::string>()) !=
        std::filesystem::weakly_canonical(state.session))
      throw std::runtime_error("Camera preview cache belongs to another session");
    state.depth_range_m=source["depth_range_m"].as<float>(2.f);
  }
  auto read=[&](const std::filesystem::path &path,auto callback) {
    std::ifstream in(path); std::string line;
    if (!std::getline(in,line)) return;
    const auto header=headerMap(splitCsvLine(line));
    while(std::getline(in,line)) {
      const auto row=splitCsvLine(line);
      const int index=toInt(getField(row,header,"frame_index"),-1);
      if(index>=0) callback(state.entries[index],row,header);
    }
  };
  read(preview/"frames.csv",[&](auto &entry,const auto &row,const auto &header) {
    const auto camera=getField(row,header,"camera"),stream=getField(row,header,"stream");
    if((camera!="d415" && camera!="d435") || (stream!="color" && stream!="depth")) return;
    entry.images[camera=="d435"][stream=="depth"]=(preview/getField(row,header,"path")).string();
  });
  read(std::filesystem::path(state.session)/"synchronization/realsense_by_frame.csv",
       [&](auto &entry,const auto &row,const auto &header) {
    for(int c=0;c<2;++c) {
      const std::string prefix=c==0?"d415":"d435";
      for(int stream=0;stream<2;++stream) {
        const std::string key=prefix+(stream==0?"_color":"_depth");
        entry.image_valid[c][stream]=getField(row,header,key+"_association_valid")=="1" &&
            getField(row,header,"dataset_valid")=="1";
        entry.image_dt_ms[c][stream]=toFloat(getField(row,header,key+"_dt_ms"),NAN);
      }
      // Timing quality and frame availability are separate: retain the nearest
      // depth timestamp even when its US association exceeds the quality limit.
      if(getField(row,header,"dataset_valid")=="1")
        entry.depth_stamps[c]=toInt64(getField(row,header,prefix+"_depth_timestamp_ns"));
    }
  });
  read(std::filesystem::path(state.session)/"synchronization/pointcloud_by_frame.csv",
       [&](auto &entry,const auto &row,const auto &header) {
    const auto camera=getField(row,header,"camera");
    if(camera!="d415" && camera!="d435") return;
    const int c=camera=="d435";
    if(getField(row,header,"pointcloud_valid")!="1" ||
       getField(row,header,"frame_id")!=(camera+"_depth_optical_frame") || !entry.depth_stamps[c]) return;
    entry.clouds[c]=(std::filesystem::path(state.session)/getField(row,header,"path")).string();
  });
  if (sessionWithoutClarius(state.session)) {
    // Use the same deterministic union of depth timestamps as the playback frames.
    // Each camera retains its own exposure time for tracked mount composition.
    state.entries.clear();
    const auto samples=loadCameraTimeline(state.session);
    const auto stamps=cameraTimelineStamps(samples);
    std::array<std::vector<CameraTimelineSample>,2> by_camera;
    for (const auto &sample:samples) by_camera[sample.camera].push_back(sample);
    for (size_t i=0;i<stamps.size();++i) {
      auto &entry=state.entries[static_cast<int>(i)];
      for (int c=0;c<2;++c) {
        const CameraTimelineSample *best=nullptr;
        const auto &camera_samples=by_camera[c];
        auto upper=std::lower_bound(camera_samples.begin(),camera_samples.end(),stamps[i],
            [](const auto &sample,int64_t stamp) { return sample.stamp<stamp; });
        if (upper!=camera_samples.end()) best=&*upper;
        if (upper!=camera_samples.begin()) {
          const auto &lower=*std::prev(upper);
          if (!best || stamps[i]-lower.stamp<=best->stamp-stamps[i]) best=&lower;
        }
        if (best && std::llabs(best->stamp-stamps[i])>50000000LL) best=nullptr;
        if (!best) continue;
        entry.depth_stamps[c]=best->stamp;
        entry.clouds[c]=(std::filesystem::path(state.session)/best->path).string();
      }
    }
  }
  size_t images=0,clouds=0;
  for(const auto &[index,entry]:state.entries) for(int c=0;c<2;++c) {
    for(const auto &path:entry.images[c]) images+=!path.empty();
    clouds+=!entry.clouds[c].empty();
  }
  std::cout << "Camera playback: " << images << " preview associations (timing validity preserved), " << clouds << " cloud associations\n";
}

// Read exactly the binary XYZ/RGB format emitted by generate_session_pointclouds.
std::vector<ColoredCloudPoint> readPlaybackCloud(const std::string &path,
                                                const Pose &optical_world) {
  if (std::filesystem::path(path).extension() == ".npz") {
    const auto cloud = readNpzCloud(path);
    std::vector<ColoredCloudPoint> points;
    const size_t count = cloud.xyz.size()/3;
    const size_t stride = std::max(size_t(1),(count+29999)/30000);
    for (size_t i=0; i<count; i+=stride) {
      const auto *xyz = cloud.xyz.data()+3*i;
      const auto *rgb = cloud.rgb.data()+3*i;
      if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]) || xyz[2]<=0) continue;
      points.push_back({transformPoint(optical_world,{xyz[0],xyz[1],xyz[2]}),IM_COL32(rgb[0],rgb[1],rgb[2],255)});
    }
    return points;
  }
  std::ifstream in(path,std::ios::binary);
  std::string line,format; size_t count=0;
  if(!std::getline(in,line) || line!="ply") throw std::runtime_error("Invalid PLY file");
  std::vector<std::string> properties;
  bool ended=false;
  while(std::getline(in,line)) {
    if(line=="end_header") { ended=true; break; }
    if(line.rfind("format ",0)==0) format=line;
    if(line.rfind("element vertex ",0)==0) count=std::stoull(line.substr(15));
    else if(line.rfind("element ",0)==0) throw std::runtime_error("Unsupported PLY element");
    if(line.rfind("property ",0)==0) properties.push_back(line);
  }
  const bool colored=properties.size()==6;
  if(!ended || format!="format binary_little_endian 1.0" ||
     (properties!=std::vector<std::string>{"property float x","property float y","property float z"} &&
     properties!=std::vector<std::string>{"property float x","property float y","property float z",
       "property uchar red","property uchar green","property uchar blue"}) || count>10000000)
    throw std::runtime_error("Unsupported point cloud format; use generate_session_pointclouds");
  std::vector<ColoredCloudPoint> points;
  const size_t stride=std::max(size_t(1),(count+29999)/30000);
  for(size_t i=0;i<count;++i) {
    float xyz[3]; unsigned char rgb[3]={200,200,200};
    in.read(reinterpret_cast<char*>(xyz),12); if(colored) in.read(reinterpret_cast<char*>(rgb),3);
    if(!in) throw std::runtime_error("Truncated point cloud");
    if(i%stride || !std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]) || xyz[2]<=0) continue;
    points.push_back({transformPoint(optical_world,{xyz[0],xyz[1],xyz[2]}),IM_COL32(rgb[0],rgb[1],rgb[2],255)});
  }
  return points;
}

void updateSessionCloud(int frame_index,const Quat &upright) {
  auto &state=session_cameras;
  if(!state.show_cloud) { state.cloud.clear(); state.cloud_path.clear(); return; }
  const auto found=state.entries.find(frame_index);
  const int c=state.selected_camera;
  const std::string path=found==state.entries.end()?"":found->second.clouds[c];
  if(path.empty()) {
    state.cloud.clear();state.cloud_path.clear();
    state.cloud_status=found!=state.entries.end() && !found->second.depth_stamps[c]
        ? "No recorded depth timestamp for this ultrasound frame."
        : "No generated point cloud for this frame. Generate clouds, then Reload camera media.";
    return;
  }
  const bool ir=state.use_ir_calibration && camera_cads[c].calibrated_ir.valid;
  if(path==state.cloud_path && state.cached_ir_calibration==ir && state.cached_cloud_camera==c) return;
  state.cached_ir_calibration=ir;state.cached_cloud_camera=c;
  state.cloud_path=path;state.cloud.clear();
  const auto &calibration=ir ? camera_cads[c].calibrated_ir : camera_cads[c].calibrated_optical;
  const bool in_world=ir ? camera_cads[c].ir_in_world : camera_cads[c].optical_in_world;
  // Marker-bound calibrations always use the recorded pose at the depth timestamp.
  Pose rb{};
  if(!calibration.valid || (!in_world && !rb.valid && !interpolatePoseAt(state.poses[c],found->second.depth_stamps[c],100000000LL,rb))) {
    state.cloud_status="Point cloud unavailable: missing saved optical calibration or camera tracking at depth timestamp.";
    return;
  }
  Pose optical;optical.valid=true;
  if(in_world) optical=calibration;
  else { optical.p=transformPoint(rb,calibration.p);optical.q=multiply(rb.q,calibration.q); }
  reexpressPoseInRotatedWorld(optical,upright);
  try {
    state.cloud=readPlaybackCloud(path,optical);
    state.cloud_status=std::string(ir ? "IR calibration: " : camera_cads[c].nominal_optical ? "CAD marker fit + nominal D405 optics: " : "RGB calibration: ")+std::to_string(state.cloud.size())+" displayed points (maximum 30,000; full cloud stays on disk)";
  } catch(const std::exception &e) { state.cloud_status=e.what(); }
}

bool cameraPairWithinTolerance(int frame_index,int camera) {
  const auto it=session_cameras.entries.find(frame_index);
  return it!=session_cameras.entries.end() && it->second.image_valid[camera][0] && it->second.image_valid[camera][1];
}

void drawSessionCameraPreview(int frame_index) {
  auto &state=session_cameras;
  ImGui::SetNextItemWidth(110);
  ImGui::Combo("Camera",&state.selected_camera,first_camera_is_d405 ? "D405\0D435if\0" : "D415\0D435if\0");
  ImGui::SameLine();ImGui::SetNextItemWidth(110);
  ImGui::Combo("View",&state.selected_stream,"RGB\0Depth map\0");
  if(state.selected_stream==1)
    ImGui::Text("Depth: blue near, red far (0–%.1f m); black = no depth",state.depth_range_m);
  const auto found=state.entries.find(frame_index);
  const std::string path=found==state.entries.end()?"":found->second.images[state.selected_camera][state.selected_stream];
  ImGui::Checkbox("Show nearest preview when unsynchronized",&state.show_nearest_preview);
  if(found!=state.entries.end()) {
    const bool valid=found->second.image_valid[state.selected_camera][state.selected_stream];
    const float delta=found->second.image_dt_ms[state.selected_camera][state.selected_stream];
    if(valid) ImGui::Text("Synchronized: camera - ultrasound = %+.1f ms",delta);
    else {
      ImGui::TextColored(ImVec4(1,.7f,.2f,1),"NOT SYNCHRONIZED: camera - ultrasound = %+.1f ms",delta);
      ImGui::TextWrapped("Nearest recorded frame; outside the timing-quality tolerance. Original timestamps are preserved.");
      if(!state.show_nearest_preview) return;
    }
  }
  if(path.empty()) {
    ImGui::TextWrapped("No exported camera image for this frame. Run export_session_camera_preview.py, then Reload camera media.");
    return;
  }
  uploadTexture(state.texture,path,0,0,"png");
  // Never show a stale previous frame when an image cannot be loaded.
  if(state.texture.id && state.texture.path==path) {
    const auto size=fitImage(ImGui::GetContentRegionAvail(),state.texture.width,state.texture.height);
    if(size.x>0 && size.y>0)
      ImGui::Image(reinterpret_cast<ImTextureID>(static_cast<intptr_t>(state.texture.id)),size);
  } else ImGui::TextUnformatted("Camera image could not be loaded.");
}
