#include "Core.h"
#include <algorithm>
#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace streaming {
uint64_t unixNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}
uint64_t steadyNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
Settings::Settings()
    : values{{"clarius_host", ""},
             {"clarius_port", "5828"},
             {"cast_key_directory", ""},
             {"output_width", "640"},
             {"output_height", "480"},
             {"motive_host", ""},
             {"local_address", ""},
             {"multicast_address", "239.255.42.99"},
             {"multicast", "false"},
             {"command_port", "1510"},
             {"data_port", "1511"},
             {"rigid_body_id", "1"},
             {"image_port", "18944"},
             {"tracking_port", "18945"},
             {"image_name", "Clarius_US"},
             {"tracking_name", "OptiTrack_Probe"},
             {"sync_tolerance_ms", "30"},
             {"reconnect_ms", "1000"},
             {"stale_ms", "250"},
             {"reconnect", "true"},
             {"clarius_unix_clock_verified", "false"},
             {"synthetic", "false"}} {}
const std::string &Settings::str(const std::string &k) const { return values.at(k); }
int Settings::integer(const std::string &k) const {
  size_t n;
  int v = std::stoi(str(k), &n);
  if (n != str(k).size())
    throw std::invalid_argument(k);
  return v;
}
double Settings::number(const std::string &k) const {
  size_t n;
  double v = std::stod(str(k), &n);
  if (n != str(k).size() || !std::isfinite(v))
    throw std::invalid_argument(k);
  return v;
}
bool Settings::flag(const std::string &k) const {
  if (str(k) == "true")
    return true;
  if (str(k) == "false")
    return false;
  throw std::invalid_argument(k + ": expected true or false");
}
void Settings::load(const std::string &path) {
  std::ifstream f(path);
  if (!f)
    throw std::runtime_error("Cannot open settings: " + path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#' || line[0] == '[')
      continue;
    auto i = line.find('=');
    if (i == std::string::npos)
      throw std::runtime_error("Malformed setting");
    auto k = line.substr(0, i);
    if (!values.count(k))
      throw std::runtime_error("Unknown setting: " + k);
    values[k] = line.substr(i + 1);
  }
  validate();
}
void Settings::save(const std::string &path) const {
  validate();
  std::filesystem::path p(path);
  if (!p.parent_path().empty())
    std::filesystem::create_directories(p.parent_path());
  auto temp = path + ".tmp";
  {
    std::ofstream f(temp);
    if (!f)
      throw std::runtime_error("Cannot write settings");
    for (auto &[k, v] : values)
      f << k << '=' << v << '\n';
    f.flush();
    if (!f)
      throw std::runtime_error("Settings write failed");
  }
  std::filesystem::rename(temp, path);
}
void Settings::validate() const {
  for (auto &[k, v] : values)
    if (v.find_first_of("\r\n") != std::string::npos)
      throw std::invalid_argument(k);
  for (auto k : {"clarius_port", "command_port", "data_port", "image_port", "tracking_port"})
    if (integer(k) < 1 || integer(k) > 65535)
      throw std::invalid_argument(k);
  if (integer("image_port") == integer("tracking_port"))
    throw std::invalid_argument("Ports must differ");
  for (auto k : {"output_width", "output_height"})
    if (integer(k) < 1 || integer(k) > 4096)
      throw std::invalid_argument(k);
  for (auto k : {"reconnect_ms", "stale_ms"})
    if (integer(k) < 50 || integer(k) > 60000)
      throw std::invalid_argument(k);
  if (integer("rigid_body_id") < 0 || number("sync_tolerance_ms") <= 0 ||
      number("sync_tolerance_ms") > 10000)
    throw std::invalid_argument("Invalid ID or tolerance");
  for (auto k : {"multicast", "synthetic", "reconnect", "clarius_unix_clock_verified"})
    flag(k);
  for (auto k : {"clarius_host", "motive_host", "local_address", "multicast_address"}) {
    in_addr a{};
    if (!str(k).empty() && inet_pton(AF_INET, str(k).c_str(), &a) != 1)
      throw std::invalid_argument(std::string(k) + ": expected IPv4 address");
  }
  for (auto k : {"image_name", "tracking_name"}) {
    auto &v = str(k);
    if (v.empty() || v.size() > 20 || !std::all_of(v.begin(), v.end(), [](unsigned char c) {
          return std::isalnum(c) || c == '_';
        }))
      throw std::invalid_argument(std::string(k) + ": use 1-20 ASCII letters/digits/underscores");
  }
  if (str("image_name") == str("tracking_name"))
    throw std::invalid_argument("Stream names must differ");
}
static void u16(Bytes &b, size_t p, uint16_t v) {
  b[p] = v >> 8;
  b[p + 1] = v;
}
static void u64(Bytes &b, size_t p, uint64_t v) {
  for (int i = 7; i >= 0; --i) {
    b[p + i] = v;
    v >>= 8;
  }
}
static void f32(Bytes &b, size_t p, double value) {
  float v = value;
  if (!std::isfinite(v))
    throw std::invalid_argument("Nonfinite geometry");
  uint32_t u;
  std::memcpy(&u, &v, 4);
  for (int i = 3; i >= 0; --i) {
    b[p + i] = u;
    u >>= 8;
  }
}
uint64_t crc64(const uint8_t *p, size_t n) {
  static const auto table = [] {
    std::array<uint64_t, 256> t{};
    for (size_t i = 0; i < 256; ++i) {
      uint64_t c = i << 56;
      for (int j = 0; j < 8; ++j)
        c = (c << 1) ^ ((c >> 63) ? 0x42F0E1EBA9EA3693ULL : 0);
      t[i] = c;
    }
    return t;
  }();
  uint64_t c = 0;
  for (size_t i = 0; i < n; ++i)
    c = table[(c >> 56) ^ p[i]] ^ (c << 8);
  return c;
}
uint64_t timestamp(uint64_t ns) {
  if (ns / 1000000000ULL > 0xffffffffULL)
    throw std::invalid_argument("Timestamp exceeds IGTL epoch range");
  return ((ns / 1000000000ULL) << 32) | (((ns % 1000000000ULL) << 32) / 1000000000ULL);
}
Bytes message(const std::string &type, const std::string &name, uint64_t ns, const Bytes &body) {
  if (type.size() > 12 || name.empty() || name.size() > 20)
    throw std::invalid_argument("Invalid IGTL name/type");
  Bytes b(58);
  u16(b, 0, 1);
  std::copy(type.begin(), type.end(), b.begin() + 2);
  std::copy(name.begin(), name.end(), b.begin() + 14);
  u64(b, 34, timestamp(ns));
  u64(b, 42, body.size());
  u64(b, 50, crc64(body.data(), body.size()));
  b.insert(b.end(), body.begin(), body.end());
  return b;
}
Bytes image(const std::string &name, uint64_t ns, int w, int h, double microns, double ox,
            double oy, const Bytes &pixels) {
  if (w < 1 || h < 1 || w > 65535 || h > 65535 || pixels.size() != size_t(w) * h ||
      !std::isfinite(microns) || microns <= 0)
    throw std::invalid_argument("Invalid image metadata");
  Bytes b(72);
  u16(b, 0, 1);
  b[2] = 1;
  b[3] = 3;
  b[4] = 2;
  b[5] = 2;
  u16(b, 6, w);
  u16(b, 8, h);
  u16(b, 10, 1);
  double s = microns / 1000.;
  f32(b, 12, s);
  f32(b, 28, s);
  // Unit normal only for a single 2D slice; not a measured elevational
  // thickness.
  f32(b, 44, 1);
  f32(b, 48, (w - 1) * s / 2 - ox / 1000.);
  f32(b, 52, (h - 1) * s / 2 - oy / 1000.);
  u16(b, 66, w);
  u16(b, 68, h);
  u16(b, 70, 1);
  b.insert(b.end(), pixels.begin(), pixels.end());
  return message("IMAGE", name, ns, b);
}
Bytes transform(const std::string &name, uint64_t ns, const std::array<double, 3> &t,
                const std::array<double, 4> &q) {
  double n = 0;
  for (auto v : q)
    n += v * v;
  if (!std::isfinite(n) || n < 1e-12)
    throw std::invalid_argument("Invalid quaternion");
  double x = q[0] / sqrt(n), y = q[1] / sqrt(n), z = q[2] / sqrt(n), w = q[3] / sqrt(n);
  std::array<double, 12> m{
      1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 2 * (x * y - z * w),
      1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 2 * (x * z + y * w), 2 * (y * z - x * w),
      1 - 2 * (x * x + y * y), t[0] * 1000,         t[1] * 1000,         t[2] * 1000};
  Bytes b(48);
  for (size_t i = 0; i < m.size(); ++i)
    f32(b, i * 4, m[i]);
  return message("TRANSFORM", name, ns, b);
}
Sender::Sender(int port, int retry, int age, bool reconnect)
    : port_(port), retryMs_(retry), maxAgeMs_(age), reconnect_(reconnect),
      thread_([this] { run(); }) {}
Sender::~Sender() { stop(); }
void Sender::submit(Bytes b) {
  std::lock_guard<std::mutex> l(mutex_);
  if (pending_)
    ++dropped;
  pending_ = Pending{std::move(b), steadyNs()};
  cv_.notify_one();
}
void Sender::clear() {
  std::lock_guard<std::mutex> l(mutex_);
  pending_.reset();
}
void Sender::stop() {
  stopping_ = true;
  cv_.notify_all();
  if (thread_.joinable())
    thread_.join();
}
void Sender::run() {
  int fd = -1;
  auto close = [&] {
    connected = false;
    if (fd >= 0) {
      ::shutdown(fd, SHUT_RDWR);
      ::close(fd);
      fd = -1;
    }
  };
  bool attempted = false;
  while (!stopping_) {
    if (fd < 0) {
      if (attempted && !reconnect_) {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait_for(lock, std::chrono::milliseconds(50), [&] { return stopping_.load(); });
        continue;
      }
      attempted = true;
      fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
      if (fd < 0)
        break;
      sockaddr_in a{};
      a.sin_family = AF_INET;
      a.sin_port = htons(port_);
      a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      int ret = ::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof(a));
      pollfd p{fd, POLLOUT, 0};
      int err = 0;
      socklen_t sz = sizeof(err);
      bool ok = ret == 0 || (errno == EINPROGRESS && ::poll(&p, 1, 100) > 0 &&
                             getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &sz) == 0 && err == 0);
      if (!ok) {
        close();
        std::unique_lock<std::mutex> l(mutex_);
        cv_.wait_for(l, std::chrono::milliseconds(retryMs_), [&] { return stopping_.load(); });
        continue;
      }
      connected = true;
    }
    std::optional<Pending> item;
    {
      std::unique_lock<std::mutex> l(mutex_);
      cv_.wait_for(l, std::chrono::milliseconds(50),
                   [&] { return stopping_ || pending_.has_value(); });
      item = std::move(pending_);
      pending_.reset();
    }
    if (!item) {
      pollfd p{fd, POLLIN, 0};
      if (::poll(&p, 1, 0) > 0) {
        char c;
        auto n = recv(fd, &c, 1, MSG_PEEK);
        if (n == 0 || (n < 0 && errno != EAGAIN))
          close();
      }
      continue;
    }
    if (steadyNs() - item->queued > uint64_t(maxAgeMs_) * 1000000) {
      ++dropped;
      continue;
    }
    size_t offset = 0;
    auto deadline = steadyNs() + 100000000;
    while (offset < item->data.size() && !stopping_) {
      auto n = ::send(fd, item->data.data() + offset, item->data.size() - offset, MSG_NOSIGNAL);
      if (n > 0) {
        offset += n;
        continue;
      }
      if (n < 0 && errno == EINTR)
        continue;
      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && steadyNs() < deadline) {
        pollfd p{fd, POLLOUT, 0};
        ::poll(&p, 1, 10);
        continue;
      }
      break;
    }
    if (offset == item->data.size())
      ++sent;
    else {
      ++dropped;
      close();
    }
  }
  close();
}
} // namespace streaming
