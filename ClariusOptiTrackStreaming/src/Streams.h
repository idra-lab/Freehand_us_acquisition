#pragma once
#include "Core.h"
#include <ImFusion/Stream/IGTL/IgtlImageStream.h>
#include <ImFusion/Stream/IGTL/IgtlTrackingStream.h>
#include <ImFusion/Stream/TrackingStreamData.h>
namespace streaming {
// ImFusion 4.5's IgtlImageStream discards IMAGE center/orientation. This receiver
// implements the bridge's lossless mono8 IMAGE subset and preserves geometry.
class UltrasoundStream : public ImFusion::ImageStream {
public:
  UltrasoundStream(int port, const std::string &name);
  ~UltrasoundStream() override;
  std::atomic<uint64_t> rejected{0};

protected:
  bool workerThreadRequiresOpenGl() const override { return false; }
  bool openImpl() override;
  bool closeImpl() override;
  bool startImpl() override { return true; }
  bool stopImpl() override;
  std::optional<WorkContinuation> doWork() override;

private:
  void disconnectClient();
  void publishPacket();
  std::string deviceName_;
  int port_, server_ = -1, client_ = -1;
  Bytes packet_;
  size_t expected_ = 58;
  uint64_t partialSince_ = 0;
};
class ProbeStream : public ImFusion::IGTL::IgtlTrackingStream {
public:
  ProbeStream(ImFusion::IGTL::Connection &c, const std::string &name)
      : IgtlTrackingStream(c, name) {
    connection_ =
        signalStreamData.connect([this](std::shared_ptr<const ImFusion::StreamData> data) {
          auto t = dynamic_cast<const ImFusion::TrackingStreamData *>(data.get());
          if (t)
            for (auto &i : t->instruments())
              if (i.active) {
                lastValid_ = steadyNs();
                break;
              }
        });
  }
  ~ProbeStream() override {
    stop();
    close();
    connection_->disconnect();
  }
  void checkFreshness(int timeoutMs) {
    if (steadyNs() - lastValid_ > uint64_t(timeoutMs) * 1000000)
      invalidate();
  }
  void invalidate() {
    std::vector<ImFusion::TrackingInstrument> invalid;
    {
      std::lock_guard<std::mutex> lock(m_lastDataMtx);
      bool changed = false;
      for (auto &i : m_lastData) {
        if (i.active)
          changed = true;
        i.active = false;
        i.quality = 0.;
      }
      if (!changed)
        return;
      invalid = m_lastData;
    }
    // Retain acquisition timestamp; this is an invalidation, not a new
    // measurement.
    auto data = std::make_shared<ImFusion::TrackingStreamData>(this, std::move(invalid));
    data->setTimestampArrival(std::chrono::system_clock::now());
    signalStreamData.emitSignal(data);
  }

private:
  std::shared_ptr<ImFusion::SignalConnection> connection_;
  std::atomic<uint64_t> lastValid_{0};
};
} // namespace streaming
