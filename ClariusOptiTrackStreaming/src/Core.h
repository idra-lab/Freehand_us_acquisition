#pragma once
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace streaming {
using Bytes = std::vector<uint8_t>;
uint64_t unixNs();
uint64_t steadyNs();
struct Settings {
  std::map<std::string, std::string> values;
  Settings();
  void load(const std::string &file);
  void save(const std::string &file) const;
  const std::string &str(const std::string &key) const;
  int integer(const std::string &key) const;
  double number(const std::string &key) const;
  bool flag(const std::string &key) const;
  void validate() const;
};
uint64_t crc64(const uint8_t *data, size_t size);
uint64_t timestamp(uint64_t nanoseconds);
Bytes message(const std::string &type, const std::string &name, uint64_t ns, const Bytes &body);
// Pixel origin is top-left. Center position uses Clarius origin in micrometres.
Bytes image(const std::string &name, uint64_t ns, int width, int height, double microns,
            double originX, double originY, const Bytes &mono8);
Bytes transform(const std::string &name, uint64_t ns, const std::array<double, 3> &metres,
                const std::array<double, 4> &xyzw);

// Each producer owns an independent mailbox; overwrite oldest pending frame.
// The worker is the only socket owner; connect/send are bounded and
// interruptible.
class Sender {
public:
  Sender(int port, int retryMs, int maxAgeMs, bool reconnect = true);
  ~Sender();
  Sender(const Sender &) = delete;
  void submit(Bytes data);
  void clear();
  void stop();
  std::atomic<bool> connected{false};
  std::atomic<uint64_t> sent{0}, dropped{0};

private:
  void run();
  int port_, retryMs_, maxAgeMs_;
  bool reconnect_;
  std::atomic<bool> stopping_{false};
  std::mutex mutex_;
  std::condition_variable cv_;
  struct Pending {
    Bytes data;
    uint64_t queued;
  };
  std::optional<Pending> pending_;
  std::thread thread_;
};
} // namespace streaming
