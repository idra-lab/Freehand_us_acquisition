#include "Core.h"
#include "Streams.h"
#include <ImFusion/Base/DataModel.h>
#include <ImFusion/Base/ImFusionLibPlugin.h>
#include <ImFusion/GUI/AlgorithmController.h>
#include <ImFusion/GUI/MainWindowBase.h>
#include <ImFusion/Stream/IGTL/Connection.h>
#include <QDialog>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QProcess>
#include <QPushButton>
#include <QScrollArea>
#include <QStandardPaths>
#include <QTcpServer>
#include <QTimer>
#include <QVBoxLayout>
#include <dlfcn.h>
#include <filesystem>
using namespace ImFusion;
namespace streaming {
class StreamingAlgorithm : public Algorithm {
public:
  static bool createCompatible(const DataList &, Algorithm **out = nullptr) {
    if (out)
      *out = new StreamingAlgorithm;
    return true;
  }
  void compute() override {}
};
class StreamingController : public QWidget, public AlgorithmController {
public:
  explicit StreamingController(StreamingAlgorithm *a) : AlgorithmController(a) {}
  ~StreamingController() override {
    if (timer_)
      timer_->stop();
    stop();
    if (process_.state() != QProcess::NotRunning) {
      process_.terminate();
      if (!process_.waitForFinished(1500)) {
        process_.kill();
        process_.waitForFinished(1000);
      }
    }
    if (removal_)
      removal_->disconnect();
    removeStreams();
  }

protected:
  void init() override {
    cfgPath_ = (QStandardPaths::writableLocation(QStandardPaths::AppConfigLocation) +
                "/ClariusOptiTrackStreaming/settings.ini")
                   .toStdString();
    cfg_.values["cast_key_directory"] =
        (QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) +
         "/ClariusOptiTrackStreaming/cast")
            .toStdString();
    auto *layout = new QVBoxLayout(this);
    auto *title = new QLabel("Clarius + OptiTrack Streaming");
    layout->addWidget(title);
    status_ = new QLabel("Disconnected");
    status_->setWordWrap(true);
    layout->addWidget(status_);
    start_ = new QPushButton("Start Streaming");
    stop_ = new QPushButton("Stop Streaming");
    advanced_ = new QPushButton("Advanced Settings");
    layout->addWidget(start_);
    layout->addWidget(stop_);
    layout->addWidget(advanced_);
    stop_->setEnabled(false);
    try {
      if (std::filesystem::exists(cfgPath_))
        cfg_.load(cfgPath_);
      else {
        auto preset = std::filesystem::path(bridgePath()).parent_path() / "default.ini";
        if (std::filesystem::exists(preset))
          cfg_.load(preset.string());
        cfg_.save(cfgPath_);
      }
    } catch (const std::exception &e) {
      status_->setText(e.what());
    }
    QObject::connect(start_, &QPushButton::clicked, this, [this] { start(); });
    QObject::connect(stop_, &QPushButton::clicked, this, [this] { stop(); });
    QObject::connect(advanced_, &QPushButton::clicked, this, [this] { settings(); });
    QObject::connect(&process_, &QProcess::readyReadStandardOutput, this, [this] { readStatus(); });
    QObject::connect(&process_, &QProcess::readyReadStandardError, this, [this] {
      error_ = QString::fromUtf8(process_.readAllStandardError()).right(1000);
    });
    QObject::connect(&process_, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this,
                     [this](int code, QProcess::ExitStatus) {
                       bool unexpected = running_;
                       stop();
                       start_->setEnabled(true);
                       advanced_->setEnabled(true);
                       if (unexpected)
                         status_->setText(QString("Bridge stopped (%1): %2").arg(code).arg(error_));
                     });
    QObject::connect(&process_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) {
      if (e == QProcess::FailedToStart) {
        stop();
        status_->setText("Bridge could not start: " + process_.errorString());
      }
    });
    timer_ = new QTimer(this);
    timer_->setInterval(50);
    QObject::connect(timer_, &QTimer::timeout, this, [this] {
      if(running_ && trackingConnection_ && cfg_.flag("reconnect") &&
         trackingConnection_->status()==IGTL::Connection::DISCONNECTED &&
         steadyNs()-lastReconnect_>uint64_t(cfg_.integer("reconnect_ms"))*1000000) {
        lastReconnect_=steadyNs();
        trackingConnection_->closeConnection();
        trackingConnection_->openConnection();
      }
      if (tracking_)
        tracking_->checkFreshness(cfg_.integer("stale_ms"));
      if (running_ && lastStatus_ && steadyNs() - lastStatus_ > 1000000000) {
        if (tracking_)
          tracking_->invalidate();
        status_->setText("Bridge diagnostics timeout; tracking invalid");
      }
    });
    timer_->start();
    removal_ = m_main->dataModel()->signalDataAboutToBeRemoved.connect(this, [this](Data *d) {
      if (d == image_ || d == tracking_) {
        stop();
        if (d == image_)
          image_ = nullptr;
        if (d == tracking_)
          tracking_ = nullptr;
      }
    });
  }

private:
  Settings cfg_;
  std::string cfgPath_;
  QProcess process_;
  QByteArray pending_;
  QString error_;
  bool running_ = false;
  uint64_t lastStatus_ = 0, lastReconnect_ = 0;
  QLabel *status_ = nullptr;
  QPushButton *start_ = nullptr, *stop_ = nullptr, *advanced_ = nullptr;
  QTimer *timer_ = nullptr;
  UltrasoundStream *image_ = nullptr;
  ProbeStream *tracking_ = nullptr;
  std::unique_ptr<IGTL::Connection> trackingConnection_;
  std::shared_ptr<SignalConnection> removal_;
  static std::string bridgePath() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void *>(&bridgePath), &info))
      throw std::runtime_error("Cannot locate plugin directory");
    return (std::filesystem::path(info.dli_fname).parent_path() / "clarius_optitrack_bridge")
        .string();
  }
  void removeStreams() {
    if (!m_main)
      return;
    auto *model = m_main->dataModel();
    auto *i = image_;
    auto *t = tracking_;
    image_ = nullptr;
    tracking_ = nullptr;
    if (i && model->contains(i))
      model->remove(i);
    if (t && model->contains(t))
      model->remove(t);

    trackingConnection_.reset();
  }
  void start() {
    if (running_ || process_.state() != QProcess::NotRunning)
      return;
    try {
      cfg_.load(cfgPath_);
      error_.clear();
      pending_.clear();
      if (!cfg_.flag("synthetic") &&
          (cfg_.str("clarius_host").empty() || cfg_.str("motive_host").empty()))
        throw std::runtime_error("Set Clarius and Motive addresses in Advanced Settings");
      if (!std::filesystem::exists(bridgePath()))
        throw std::runtime_error("Bridge executable is missing beside the plugin library");
      if (!image_ || !tracking_) {
        removeStreams();
        auto *model = m_main->dataModel();
        if (model->get(cfg_.str("image_name")) || model->get(cfg_.str("tracking_name")))
          throw std::runtime_error("These stream names already exist. Stop the other plugin "
                                   "instance or choose distinct names.");
        // Refuse to steal connections from another application. Actual listener
        // status is checked below.
        QTcpServer imageProbe, trackingProbe;
        if (!imageProbe.listen(QHostAddress::LocalHost, cfg_.integer("image_port")) ||
            !trackingProbe.listen(QHostAddress::LocalHost, cfg_.integer("tracking_port")))
          throw std::runtime_error("An OpenIGTLink port is already in use");
        imageProbe.close();
        trackingProbe.close();
        trackingConnection_ = std::make_unique<IGTL::Connection>(
            "OptiTrack bridge connection", "127.0.0.1", cfg_.integer("tracking_port"), true, true,
            false); // Plugin serializes reconnect with Start/Stop.
        auto i = std::make_unique<UltrasoundStream>(cfg_.integer("image_port"), cfg_.str("image_name"));
        i->setModality(Data::ULTRASOUND);
        image_ = i.get();
        if (!model->add(std::move(i))) {
          image_ = nullptr;
          throw std::runtime_error("Cannot add ImageStream");
        }
        auto t = std::make_unique<ProbeStream>(*trackingConnection_, cfg_.str("tracking_name"));
        tracking_ = t.get();
        if (!model->add(std::move(t))) {
          tracking_ = nullptr;
          throw std::runtime_error("Cannot add TrackingStream");
        }
      }

      trackingConnection_->openConnection();
      if (!image_->open() || !tracking_->open() || !image_->start() || !tracking_->start())
        throw std::runtime_error("Could not start ImFusion streams");
      running_ = true;
      lastStatus_ = steadyNs();
      start_->setEnabled(false);
      advanced_->setEnabled(false);
      stop_->setEnabled(true);
      status_->setText(cfg_.flag("synthetic") ? "SYNTHETIC TEST — starting"
                                              : "Connecting to Clarius and Motive...");
      process_.setProgram(QString::fromStdString(bridgePath()));
      process_.setArguments({"--config", QString::fromStdString(cfgPath_)});
      process_.start();
    } catch (const std::exception &e) {
      stop();
      status_->setText(e.what());
    }
  }
  void stop() {
    running_ = false;
    if (tracking_) {
      tracking_->stop();
      tracking_->invalidate();
      tracking_->close();
    }
    if (image_) {
      image_->stop();
      image_->close();
    }

    // The vendor listener does not reuse a port in TIME_WAIT. Let the bridge
    // close its peer first; the finished callback calls stop() again to release
    // the listener after the child has exited. Reconnect is disabled while stopping.
    if (trackingConnection_ && process_.state() == QProcess::NotRunning)
      trackingConnection_->closeConnection();
    if (process_.state() != QProcess::NotRunning) {
      process_.terminate();
      QTimer::singleShot(2500, this, [this] {
        if (!running_ && process_.state() != QProcess::NotRunning)
          process_.kill();
      });
    }
    if (start_) {
      start_->setEnabled(process_.state() == QProcess::NotRunning);
      advanced_->setEnabled(process_.state() == QProcess::NotRunning);
      stop_->setEnabled(false);
      status_->setText("Stopped");
    }
  }
  void readStatus() {
    pending_ += process_.readAllStandardOutput();
    if (pending_.size() > 65536)
      pending_ = pending_.right(65536);
    int newline;
    while ((newline = pending_.indexOf('\n')) >= 0) {
      auto line = pending_.left(newline);
      pending_.remove(0, newline + 1);
      auto doc = QJsonDocument::fromJson(line);
      if (!doc.isObject())
        continue;
      auto o = doc.object();
      if (!o.contains("valid"))
        continue;
      lastStatus_ = steadyNs();
      if (!o["valid"].toBool() && tracking_)
        tracking_->invalidate();
      if (!running_)
        continue;
      status_->setText(QString("%1Clarius: %2\nOptiTrack: %3\nOpenIGTLink: %4\nUltrasound "
                               "FPS: %5\nTracking FPS: %6\nTracking valid: %7\nSync: "
                               "%8\nLatest sample gap: %9 ms\n%10")
                           .arg(cfg_.flag("synthetic") ? "SYNTHETIC TEST\n" : "")
                           .arg(o["clarius"].toString())
                           .arg(o["optitrack"].toString())
                           .arg(o["igtl"].toBool() ? "Connected" : "Disconnected")
                           .arg(o["image_fps"].toDouble(), 0, 'f', 1)
                           .arg(o["tracking_fps"].toDouble(), 0, 'f', 1)
                           .arg(o["valid"].toBool() ? "Yes" : "No")
                           .arg(o["sync"].toString())
                           .arg(o["latest_gap_ms"].toDouble(), 0, 'f', 1)
                           .arg(o["error"].toString()));
    }
  }
  void settings() {
    if (running_)
      return;
    QDialog dialog(this);
    dialog.setWindowTitle("Advanced Settings");
    auto *layout = new QVBoxLayout(&dialog);
    auto *help = new QLabel("Initial setup: Clarius Cast endpoint, Motive NatNet endpoint and "
                            "rigid body ID.\nUse synthetic=true only for testing. Keep "
                            "clarius_unix_clock_verified=false until independently verified.\nStop "
                            "other applications that own the Clarius Cast connection.");
    help->setWordWrap(true);
    layout->addWidget(help);
    auto *content = new QWidget;
    auto *form = new QFormLayout(content);
    std::map<std::string, QLineEdit *> fields;
    for (auto &[k, v] : cfg_.values) {
      auto *input = new QLineEdit(QString::fromStdString(v));
      fields[k] = input;
      form->addRow(QString::fromStdString(k), input);
    }
    auto *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setWidget(content);
    layout->addWidget(scroll);
    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Save | QDialogButtonBox::Cancel);
    layout->addWidget(buttons);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, [&] {
      try {
        Settings candidate;
        for (auto &[k, input] : fields)
          candidate.values[k] = input->text().toStdString();
        candidate.validate();
        candidate.save(cfgPath_);
        removeStreams();
        cfg_ = candidate;
        dialog.accept();
      } catch (const std::exception &e) {
        QMessageBox::warning(&dialog, "Invalid settings", e.what());
      }
    });
    dialog.resize(650, 650);
    dialog.exec();
  }
};
class Algorithms : public AlgorithmFactory {
public:
  Algorithms() : AlgorithmFactory("ClariusOptiTrackStreaming") {
    registerAlgorithm<StreamingAlgorithm>("ClariusOptiTrackStreaming",
                                          "Streaming;Clarius + OptiTrack Streaming");
  }
};
class Controllers : public AlgorithmControllerFactory {
public:
  Controllers() : AlgorithmControllerFactory("ClariusOptiTrackStreaming") {}
  AlgorithmController *create(Algorithm *a) const override {
    if (auto *s = dynamic_cast<StreamingAlgorithm *>(a))
      return new StreamingController(s);
    return nullptr;
  }
};
class Plugin : public ImFusionLibPlugin {
public:
  static const char *id() { return "Research.ClariusOptiTrackStreaming"; }
  std::string author() const override { return "ClariusOptiTrackStreaming contributors"; }
  std::string description() const override { return "Clarius + OptiTrack Streaming"; }
  std::vector<std::string> dependencies() const override { return {}; }

protected:
  Status init() override {
    registerFactories(std::make_unique<Algorithms>(), std::make_unique<Controllers>(), nullptr);
    return Status::Success;
  }
};
} // namespace streaming
IMFUSION_REGISTER_PLUGIN(streaming::Plugin, "0.1.0")
