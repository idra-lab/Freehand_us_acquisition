#include "Core.h"
#include <cmath>
#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <sys/file.h>
#include <sys/prctl.h>
#include <unistd.h>
#ifdef WITH_HARDWARE
#include <NatNetClient.h>
#include <cast.h>
#endif
using namespace streaming;
namespace {
volatile sig_atomic_t quit = 0;
void signalHandler(int) { quit = 1; }
struct State {
  std::atomic<uint64_t> images{0}, poses{0}, imageNs{0}, poseNs{0}, imageArrival{0}, poseArrival{0},
      natFrame{0}, rawTicks{0};
  std::atomic<bool> valid{false}, castConnected{false}, natConnected{false}, clockError{false};
  std::mutex mutex;
  std::string error;
  void fail(const std::string &s) {
    std::lock_guard<std::mutex> lock(mutex);
    error = s.substr(0, 300);
  }
  std::string errorText() {
    std::lock_guard<std::mutex> lock(mutex);
    return error;
  }
};
std::string escape(const std::string &s) {
  std::string out;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\')
      out += '\\';
    if (c >= 32)
      out += c;
  }
  return out;
}
#ifdef WITH_HARDWARE
struct Hardware {
  const Settings &cfg;
  State &state;
  Sender &images;
  Sender &poses;
  NatNetClient nat;
  std::atomic<bool> stop{false};
  std::thread castThread, natThread;
  static Hardware *instance;
  Hardware(const Settings &c, State &s, Sender &i, Sender &p)
      : cfg(c), state(s), images(i), poses(p) {
    instance = this;
    castThread = std::thread([this] { castLoop(); });
    natThread = std::thread([this] { natLoop(); });
  }
  ~Hardware() {
    stop = true;
    if (castThread.joinable())
      castThread.join();
    if (natThread.joinable())
      natThread.join();
    instance = nullptr;
  }
  void wait(int ms) {
    for (int n = 0; n < ms && !stop; n += 20)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  static void processed(const void *data, const CusProcessedImageInfo *info, int,
                        const CusPosInfo *) noexcept {
    auto *self = instance;
    if (!self || self->stop || !data || !info)
      return;
    auto &s = self->state;
    try {
      if (info->overlay)
        return;
      if (info->format != Uncompressed8Bit || info->bitsPerPixel != 8 || info->width <= 0 ||
          info->height <= 0 || info->width > 4096 || info->height > 4096 ||
          info->imageSize != info->width * info->height || info->tm <= 0)
        throw std::runtime_error("Unsupported or malformed Cast B-mode frame");
      uint64_t ns = info->tm;
      if (s.imageNs && ns <= s.imageNs) {
        s.clockError = true;
        throw std::runtime_error("Clarius acquisition clock regressed; restart "
                                 "after checking device clock");
      }
      auto *begin = static_cast<const uint8_t *>(data);
      Bytes pixels(begin, begin + info->imageSize);
      self->images.submit(image(self->cfg.str("image_name"), ns, info->width, info->height,
                                info->micronsPerPixel, info->originX, info->originY, pixels));
      s.imageNs = ns;
      s.imageArrival = steadyNs();
      ++s.images;
    } catch (const std::exception &e) {
      s.fail(e.what());
    } catch (...) {
      s.fail("Cast callback failed");
    }
  }
  static void connected(int imagePort, int, int match) {
    if (instance) {
      instance->state.castConnected = imagePort > 0 && match == 0;
      if (imagePort <= 0 || match != 0)
        instance->state.fail("Cast connection failed or SDK/app versions differ");
    }
  }
  static void error(const char *s) {
    if (instance)
      instance->state.fail(s ? s : "Cast error");
  }
  void castLoop() {
    try {
      auto key = cfg.str("cast_key_directory");
      std::filesystem::create_directories(key);
      auto params = castDefaultInitParams();
      params.storeDir = key.c_str();
      params.width = cfg.integer("output_width");
      params.height = cfg.integer("output_height");
      params.newProcessedImageFn = processed;
      params.errorFn = error;
      if (castInit(&params) < 0) {
        state.fail("Cast initialization failed");
        return;
      }
      if (castSetFormat(Uncompressed8Bit) < 0 || castSeparateOverlays(1) < 0) {
        state.fail("Cast mono8/overlay configuration failed");
        castDestroy();
        return;
      }
      bool attempted = false;
      while (!stop) {
        bool connectedNow = castIsConnected() == 1;
        state.castConnected = connectedNow;
        if (!connectedNow && (!attempted || cfg.flag("reconnect"))) {
          attempted = true;
          if (castConnect(cfg.str("clarius_host").c_str(), cfg.integer("clarius_port"), "research",
                          connected) < 0)
            state.fail("Cast connect failed; check app Cast endpoint");
        }
        wait(cfg.integer("reconnect_ms"));
      }
      castDisconnect(nullptr);
      castDestroy();
      state.castConnected = false;
    } catch (const std::exception &e) {
      state.fail(e.what());
    }
  }
  static void NATNET_CALLCONV frame(sFrameOfMocapData *f, void *ctx) noexcept {
    auto &self = *static_cast<Hardware *>(ctx);
    if (self.stop || !f)
      return;
    auto &s = self.state;
    s.natFrame = steadyNs();
    s.natConnected = true;
    try {
      s.rawTicks = f->CameraMidExposureTimestamp;
      if (!f->CameraMidExposureTimestamp)
        throw std::runtime_error("NatNet camera exposure timestamp "
                                 "unavailable; no arrival-time fallback");
      // NatNet's synchronized host clock measures age from camera exposure, not
      // network arrival.
      uint64_t now = unixNs();
      double latency = self.nat.SecondsSinceHostTimestamp(f->CameraMidExposureTimestamp);
      if (!std::isfinite(latency) || latency < 0 || latency > self.cfg.integer("stale_ms") / 1000.)
        throw std::runtime_error("NatNet exposure clock unavailable or frame stale");
      uint64_t ns = now - uint64_t(std::llround(latency * 1e9));
      if (s.poseNs && ns <= s.poseNs) {
        s.clockError = true;
        throw std::runtime_error("NatNet mapped clock regressed");
      }
      for (int i = 0; i < f->nRigidBodies; ++i) {
        auto &rb = f->RigidBodies[i];
        if (rb.ID != self.cfg.integer("rigid_body_id"))
          continue;
        if (!(rb.params & 1))
          break;
        self.poses.submit(transform(self.cfg.str("tracking_name"), ns, {rb.x, rb.y, rb.z},
                                    {rb.qx, rb.qy, rb.qz, rb.qw}));
        s.poseNs = ns;
        s.poseArrival = steadyNs();
        s.valid = true;
        ++s.poses;
        return;
      }
      s.valid = false;
      self.poses.clear();
    } catch (const std::exception &e) {
      s.valid = false;
      self.poses.clear();
      s.fail(e.what());
    } catch (...) {
      s.valid = false;
      self.poses.clear();
      s.fail("NatNet callback failed");
    }
  }
  void natLoop() {
    nat.SetFrameReceivedCallback(frame, this);
    bool attempted = false;
    while (!stop) {
      if (!attempted || cfg.flag("reconnect")) {
        attempted = true;
        sNatNetClientConnectParams p{};
        p.connectionType =
            cfg.flag("multicast") ? ConnectionType_Multicast : ConnectionType_Unicast;
        p.serverAddress = cfg.str("motive_host").c_str();
        p.localAddress =
            cfg.str("local_address").empty() ? nullptr : cfg.str("local_address").c_str();
        p.multicastAddress = cfg.str("multicast_address").c_str();
        p.serverCommandPort = cfg.integer("command_port");
        p.serverDataPort = cfg.integer("data_port");
        if (nat.Connect(p) == ErrorCode_OK) {
          auto connectedAt = steadyNs();
          while (!stop) {
            auto last = std::max(connectedAt, state.natFrame.load());
            if (steadyNs() - last > uint64_t(std::max(2000, cfg.integer("stale_ms"))) * 1000000)
              break;
            wait(50);
          }
        } else
          state.fail("Motive unavailable; enable NatNet streaming and verify "
                     "network settings");
        nat.Disconnect();
        state.natConnected = false;
        state.valid = false;
        poses.clear();
      }
      wait(cfg.integer("reconnect_ms"));
    }
    nat.SetFrameReceivedCallback(nullptr, nullptr);
  }
};
Hardware *Hardware::instance = nullptr;
#endif
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc != 3 || std::string(argv[1]) != "--config") {
      std::cerr << "Usage: clarius_optitrack_bridge --config settings.ini\n";
      return 2;
    }
    Settings cfg;
    cfg.load(argv[2]);
    if (!cfg.flag("synthetic") &&
        (cfg.str("clarius_host").empty() || cfg.str("motive_host").empty() ||
         cfg.str("cast_key_directory").empty()))
      throw std::runtime_error("Configure Clarius/Motive addresses and Cast key directory first");
    std::string lockPath = std::string(argv[2]) + ".lock";
    int lock = open(lockPath.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) < 0)
      throw std::runtime_error("Another bridge owns this configuration, or lock is not writable");
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);
    auto parent = getppid();
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() != parent)
      return 1;
    Sender images(cfg.integer("image_port"), cfg.integer("reconnect_ms"), cfg.integer("stale_ms"),
                  cfg.flag("reconnect"));
    Sender poses(cfg.integer("tracking_port"), cfg.integer("reconnect_ms"), cfg.integer("stale_ms"),
                 cfg.flag("reconnect"));
    State s;
#ifdef WITH_HARDWARE
    std::unique_ptr<Hardware> hardware;
    if (!cfg.flag("synthetic"))
      hardware = std::make_unique<Hardware>(cfg, s, images, poses);
#else
    if (!cfg.flag("synthetic"))
      throw std::runtime_error("Built without Cast/NatNet; rebuild WITH_HARDWARE=ON");
#endif
    auto start = steadyNs(), lastReport = start, nextImage = start, nextPose = start;
    uint64_t prevImages = 0, prevPoses = 0;
    while (!quit) {
      auto now = steadyNs();
      if (cfg.flag("synthetic")) {
        s.castConnected = true;
        s.natConnected = true;
        if (now >= nextImage) {
          auto ns = unixNs();
          int w = cfg.integer("output_width"), h = cfg.integer("output_height");
          Bytes p(size_t(w) * h);
          for (size_t i = 0; i < p.size(); ++i)
            p[i] = (i + s.images) % 256;
          images.submit(image(cfg.str("image_name"), ns, w, h, 200, 10000, 2000, p));
          s.imageNs = ns;
          s.imageArrival = now;
          ++s.images;
          nextImage = now + 33333333;
        }
        if (now >= nextPose) {
          bool valid = ((now - start) / 1000000000) % 6 != 4;
          s.valid = valid;
          s.natFrame = now;
          if (valid) {
            auto ns = unixNs();
            poses.submit(transform(cfg.str("tracking_name"), ns, {.1, .2, .3}, {0, 0, 0, 1}));
            s.poseNs = ns;
            s.poseArrival = now;
            ++s.poses;
          } else
            poses.clear();
          nextPose = now + 8333333;
        }
      }
      if (now - s.poseArrival > uint64_t(cfg.integer("stale_ms")) * 1000000) {
        s.valid = false;
        poses.clear();
      }
      if (now - lastReport >= 100000000) {
        double dt = (now - lastReport) / 1e9;
        auto ni = s.images.load(), np = s.poses.load();
        bool imageFresh =
            s.imageArrival && now - s.imageArrival < uint64_t(cfg.integer("stale_ms")) * 1000000;
        bool trackFresh =
            s.natFrame && now - s.natFrame < uint64_t(cfg.integer("stale_ms")) * 1000000;
        double skew = std::abs(double(s.imageNs.load()) - double(s.poseNs.load())) / 1e6;
        bool clockVerified = cfg.flag("synthetic") || cfg.flag("clarius_unix_clock_verified");
        bool epochPlausible =
            s.imageNs && std::abs(double(unixNs()) - double(s.imageNs.load())) < 2e9;
        std::string sync = !clockVerified            ? "UNVERIFIED Clarius clock"
                           : s.clockError            ? "CLOCK ERROR"
                           : !epochPlausible         ? "CLOCK DOMAIN MISMATCH"
                           : !imageFresh || !s.valid ? "WAITING for fresh data"
                           : skew > cfg.number("sync_tolerance_ms")
                               ? "TIMESTAMP GAP"
                               : "Comparable clocks (latest sample gap only)";
        std::cout << "{\"clarius\":\""
                  << (imageFresh        ? "Streaming"
                      : s.castConnected ? "Connected; waiting for B-mode"
                                        : "Disconnected")
                  << "\",\"optitrack\":\""
                  << (trackFresh       ? "Streaming"
                      : s.natConnected ? "Connected; waiting for frames"
                                       : "Disconnected")
                  << "\",\"image_fps\":" << (ni - prevImages) / dt
                  << ",\"tracking_fps\":" << (np - prevPoses) / dt
                  << ",\"valid\":" << (s.valid ? "true" : "false")
                  << ",\"igtl\":" << (images.connected && poses.connected ? "true" : "false")
                  << ",\"sync\":\"" << sync << "\",\"latest_gap_ms\":" << skew << ",\"image_ns\":\""
                  << s.imageNs << "\",\"tracking_ns\":\"" << s.poseNs
                  << "\",\"natnet_raw_ticks\":\"" << s.rawTicks
                  << "\",\"dropped_images\":" << images.dropped
                  << ",\"dropped_poses\":" << poses.dropped << ",\"error\":\""
                  << escape(s.errorText()) << "\"}" << std::endl;
        lastReport = now;
        prevImages = ni;
        prevPoses = np;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
#ifdef WITH_HARDWARE
    hardware.reset();
#endif
    images.stop();
    poses.stop();
    ::close(lock);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
