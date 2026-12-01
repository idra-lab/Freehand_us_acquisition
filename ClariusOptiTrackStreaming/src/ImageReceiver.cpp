#include "Streams.h"
#include <ImFusion/Base/MemImage.h>
#include <ImFusion/Base/SharedImage.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstring>
#include <cmath>
namespace streaming {
namespace {
uint16_t u16(const uint8_t *p) { return (uint16_t(p[0]) << 8) | p[1]; }
uint64_t u64(const uint8_t *p) {
  uint64_t v = 0;
  for (int n = 0; n < 8; ++n)
    v = (v << 8) | p[n];
  return v;
}
double f32(const uint8_t *p) {
  uint32_t v = 0;
  for (int n = 0; n < 4; ++n)
    v = (v << 8) | p[n];
  float f;
  std::memcpy(&f, &v, 4);
  if (!std::isfinite(f))
    throw std::runtime_error("Invalid IMAGE geometry");
  return f;
}
} // namespace
UltrasoundStream::UltrasoundStream(int port, const std::string &name)
    : ImageStream(name), deviceName_(name), port_(port) {
  setModality(ImFusion::Data::ULTRASOUND);
}
UltrasoundStream::~UltrasoundStream() {
  stop();
  close();
}
bool UltrasoundStream::openImpl() {
  server_ = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (server_ < 0)
    return false;
  int yes = 1;
  setsockopt(server_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port_);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(server_, reinterpret_cast<sockaddr *>(&a), sizeof(a)) < 0 || listen(server_, 1) < 0) {
    ::close(server_);
    server_ = -1;
    return false;
  }
  return true;
}
void UltrasoundStream::disconnectClient() {
  if (client_ >= 0) {
    shutdown(client_, SHUT_RDWR);
    ::close(client_);
    client_ = -1;
  }
  packet_.clear();
  expected_ = 58;
  partialSince_ = 0;
}
bool UltrasoundStream::stopImpl() {
  disconnectClient();
  return true;
}
bool UltrasoundStream::closeImpl() {
  disconnectClient();
  if (server_ >= 0) {
    ::close(server_);
    server_ = -1;
  }
  return true;
}
std::optional<ImFusion::Stream::WorkContinuation> UltrasoundStream::doWork() {
  auto next = WorkContinuation{std::chrono::system_clock::now() + std::chrono::milliseconds(2)};
  if (client_ < 0) {
    client_ = accept4(server_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
    return next;
  }
  if (partialSince_ && steadyNs() - partialSince_ > 1000000000) {
    ++rejected;
    disconnectClient();
    return next;
  }
  // Limit work per iteration so stop/close transitions cannot be starved.
  size_t budget = 1024 * 1024;
  std::array<uint8_t, 65536> buffer;
  try {
    while (budget) {
      auto count = std::min({buffer.size(), expected_ - packet_.size(), budget});
      auto n = recv(client_, buffer.data(), count, 0);
      if (n == 0) {
        disconnectClient();
        break;
      }
      if (n < 0) {
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
          disconnectClient();
        break;
      }
      if (packet_.empty())
        partialSince_ = steadyNs();
      packet_.insert(packet_.end(), buffer.begin(), buffer.begin() + n);
      budget -= n;
      if (packet_.size() != expected_)
        continue;
      if (expected_ == 58) {
        uint64_t size = u64(packet_.data() + 42);
        if (u16(packet_.data()) != 1 || size < 72 || size > 72 + 4096ULL * 4096)
          throw std::runtime_error("Invalid IMAGE message size");
        expected_ = 58 + size;
      } else {
        publishPacket();
        packet_.clear();
        expected_ = 58;
        partialSince_ = 0;
      }
    }
  } catch (const std::exception &) {
    ++rejected;
    disconnectClient();
  }
  return next;
}
void UltrasoundStream::publishPacket() {
  auto *h = packet_.data();
  auto *b = h + 58;
  if (std::string(reinterpret_cast<const char *>(h + 2),
                  strnlen(reinterpret_cast<const char *>(h + 2), 12)) != "IMAGE" ||
      std::string(reinterpret_cast<const char *>(h + 14),
                  strnlen(reinterpret_cast<const char *>(h + 14), 20)) != deviceName_)
    throw std::runtime_error("Unexpected IMAGE device");
  if (crc64(b, packet_.size() - 58) != u64(h + 50))
    throw std::runtime_error("IMAGE CRC mismatch");
  int width = u16(b + 6), height = u16(b + 8);
  if (u16(b) != 1 || b[2] != 1 || b[3] != 3 || (b[4] != 1 && b[4] != 2) || b[5] != 2 || width < 1 ||
      height < 1 || width > 4096 || height > 4096 || u16(b + 10) != 1 || u16(b + 60) ||
      u16(b + 62) || u16(b + 64) || u16(b + 66) != width || u16(b + 68) != height ||
      u16(b + 70) != 1 || packet_.size() != 130 + size_t(width) * height)
    throw std::runtime_error("Unsupported IMAGE format");
  ImFusion::ImageDescriptor descriptor(ImFusion::PixelType::UByte, width, height);
  descriptor.isMetric = true;
  ImFusion::mat4 matrix = ImFusion::mat4::Identity();
  for (int col = 0; col < 3; ++col) {
    ImFusion::vec3 axis;
    for (int row = 0; row < 3; ++row)
      axis[row] = f32(b + 12 + 12 * col + 4 * row);
    double spacing = axis.norm();
    if (spacing <= 0)
      throw std::runtime_error("Invalid IMAGE spacing");
    descriptor.spacing[col] = spacing;
    matrix.block<3, 1>(0, col) = axis / spacing;
  }
  if (std::abs(matrix.block<3, 3>(0, 0).determinant() - 1) > 1e-4 ||
      !(matrix.block<3, 3>(0, 0).transpose() * matrix.block<3, 3>(0, 0))
           .isApprox(ImFusion::mat3::Identity(), 1e-4))
    throw std::runtime_error("Invalid IMAGE orientation");
  for (int row = 0; row < 3; ++row)
    matrix(row, 3) = f32(b + 48 + 4 * row);
  auto frame = std::make_unique<ImFusion::SharedImage>(descriptor);
  std::memcpy(frame->mem()->data(), b + 72, size_t(width) * height);
  // SharedImage coordinates are centered; IGTL supplies the image center in mm.
  frame->setMatrixToWorld(matrix);
  auto data = std::make_shared<ImFusion::ImageStreamData>(this, std::move(frame));
  uint64_t stamp = u64(h + 34);
  data->setTimestampDevice((stamp >> 32) * 1000 +
                           ((stamp & 0xffffffffULL) * 1000 + (1ULL << 31)) / (1ULL << 32));
  data->setTimestampArrival(std::chrono::system_clock::now());
  signalStreamData.emitSignal(data);
}
} // namespace streaming
