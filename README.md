# Dataset acquisition: Ultrasound Screening

This guide covers the main steps for calibrating the probe and cameras, recording a session with Clarius, OptiTrack, RealSense and Bota, reviewing it, and converting it to LeRobot. The tested platform is Ubuntu 24.04 with ROS 2 Jazzy and Clarius Cast SDK 12.2.4 for the PAL HD3 probe. Run commands from the repository root unless stated otherwise. References below to the `dataset_acquisition` root mean this same directory, regardless of its local name.

Clone the repository together with its pinned external dependencies:

```bash
git clone --recurse-submodules https://github.com/idra-lab/Freehand_us_acquisition.git
cd Freehand_us_acquisition
```

For an existing checkout, run `git submodule update --init --recursive`. The unchanged `mocap_msgs`, `librealsense`, and `open-h-embodiment` dependencies are submodules. Modified components are included directly; their upstream URLs and baseline commits are recorded in `vendor_sources.json`.

## Active modules

| Component | Location / role |
| --- | --- |
| Clarius recording | `ros2_ws/src/clarius_ros2` |
| RealSense cameras | `ros2_ws/src/realsense_dual_camera` |
| Bota force sensor | `ros2_ws/src/bota_ft_sensor_driver` |
| OptiTrack driver | `ros2_ws/src/mocap4ros2_optitrack` |
| RGB and IR hand-eye calibration | `handeye_jazzy_ws` |
| ImFusion plugin Clarius calibration | `ClariusOptiTrackStreaming` |
| Marker fitting and Session viewer | `offline_viewer` |
| LeRobot conversion | `LeRobot_data_conversion` |

### OptiTrack module

Define the rigid bodies and their IDs in **Motive** first.

**Build and install the ROS packages** after cloning the repository.

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install \
  --packages-up-to mocap4r2_optitrack_driver mocap_sample_logger
source install/local_setup.bash
cd ..
```
Its installed launch file loads the NatNet configuration in `ros2_ws/src/mocap4ros2_optitrack/mocap4r2_optitrack_driver/config/mocap4r2_optitrack_driver_params.yaml` (Motive `192.168.1.4`, local interface IP `192.168.1.50`). 

If necessary configure a subnet on the corresponding ethernet

```bash
sudo ip addr add 192.168.1.50/24 dev eno1
```

**Terminal 1 — start the driver:**

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/local_setup.bash
ros2 launch mocap4r2_optitrack_driver optitrack2.launch.py
```

**Terminal 2 — activate it:**

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/local_setup.bash
ros2 lifecycle set /mocap4r2_optitrack_driver_node activate
```

Check the output with `ros2 topic hz /rigid_bodies` or `ros2 topic echo /rigid_bodies --once` from the second terminal.

The current Rigid Body mapping is:

| ID | Rigid body |
| --- | --- |
| **1** | Phantom |
| **2** | PAL HD3 probe |
| **10** | D435if camera |
| **11** | D415 camera |
| **12** | Hand-eye ArUco target |

This module is build upon https://github.com/Hydran00/mocap4ros2_optitrack

### Clarius ROS module

`clarius_ros2` is a ROS 2 wrapper and ImGui viewer for Clarius ultrasound probes through the Clarius Cast SDK. Developed for real-time streaming and dataset acquisition with a **PAL HD3** probe, it was tested on Ubuntu 24.04 with ROS 2 Jazzy and Cast SDK 12.2.4 (x86_64).

**Build and install the ROS package** from the `dataset_acquisition` root. `--packages-up-to` also builds its dependencies in the workspace:

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-up-to clarius_ros2
source install/local_setup.bash
cd ..
```

**Clarius app and network setup:** connect the probe, Clarius app device, and acquisition computer to the same network. In the app, open the **Research/Cast** connection information 

<img src="assets/indicators.png" width="50%">

and copy the displayed IP address and port into `ros2_ws/src/clarius_ros2/launch/us_stream.launch.py`:

```python
{"ip_address": "x.x.x.x"},
{"port": xxxx},
```

Enable the IMU stream there to receive and save IMU samples; 
<img src="assets/features.jpeg" width="50%">

### Force Sensor module

The Bota force/torque sensor uses the `rokubimini_ethercat` ROS 2 driver and its build upon this repo https://github.com/idra-lab/bota_ft_sensor_driver. Build it and its workspace dependencies from the `dataset_acquisition` root:

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src/bota_ft_sensor_driver --ignore-src -r -y
colcon build --symlink-install --packages-up-to rokubimini_ethercat
source install/local_setup.bash
cd ..
```

Identify the Ethernet interface connected to the sensor:

```bash
ip -br link
```

**Start the driver** in a dedicated terminal from the repository root, replacing `enx6c1ff7c1db75` with the corresponding interface:

```bash
sudo -E bash ros2_ws/src/bota_ft_sensor_driver/ft.sh --100 \
  ethercat_bus:=enx6c1ff7c1db75
```
The `--100` profile sets the EtherCAT/ROS cycle to 100 Hz with FIR enabled,and SINC filter size 512. 

## Full acquisition

Open separate terminals from the repository root. Start OptiTrack first, then the Bota driver.

Then start Clarius with its GUI and camera recording:

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/local_setup.bash
source ros2_ws/install/setup.bash
ros2 launch clarius_ros2 us_stream.launch.py \
  start_bota:=true \
  force_startup_tare:=true \
  force_startup_tare_samples:=200 \
  mono:=true \
  use_gui:=true \
  speed_of_sound_m_s:=1450 \
  camera_mode:=record \
  camera_initial_reset:=true \
  camera_auto_pointclouds:=false \
  mocap_rigid_bodies_topic:=/rigid_bodies
```

| Launch argument | Meaning in this command |
| --- | --- |
| `start_bota:=true` | Expect force data from the separately started Bota driver. This launch does not start the EtherCAT driver. |
| `force_startup_tare:=true` | Reset the Bota wrench and measure the remaining bias before opening the viewer, while retaining the calibrated payload gravity model. |
| `force_startup_tare_samples:=200` | Collect at least 200 samples after settling for the startup tare (about two seconds at 100 Hz). |
| `mono:=true` | Request 8-bit grayscale ultrasound images directly from the Clarius SDK. |
| `use_gui:=true` | Start the live ImGui ultrasound viewer. |
| `speed_of_sound_m_s:=1450` | Request 1450 m/s from Cast after connecting; the Research feature must be available in the Clarius app. |
| `camera_mode:=record` | Start the RealSense cameras and save their streams with each session. |
| `camera_initial_reset:=true` | Reset each RealSense camera before opening it. |
| `camera_auto_pointclouds:=false` | Skip automatic offline point-cloud generation when camera recording closes; generate clouds later if needed. |
| `mocap_rigid_bodies_topic:=/rigid_bodies` | Read and record OptiTrack rigid bodies from this ROS topic. |

To record with the L7 probe and the RealSense D405 together, run:

```bash
ros2 launch clarius_ros2 us_stream.launch.py camera_mode:=record l7:=true d405:=true
```

Use `l7:=true` to select the L7 probe geometry and `d405:=true` to use the D405 in the `d415` recording slot. Either option can be used independently. The D405 is detected automatically. To select a specific unit, pass `d405_serial_no:=<serial>`.

To launch the cameras separately:

```bash
ros2 launch realsense_dual_camera dual_cameras.launch.py d405:=true
```

For the configured startup force tare, leave the probe **still, unloaded, and visible to OptiTrack**; start the Bota driver before launching the GUI. The viewer will be open automatically after finish the operation, then **freeze the probe, press Space to arm recording, and unfreeze**. 

 Generate the point clouds offline if camera_auto_pointclouds was set to false

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/local_setup.bash
ros2 run realsense_dual_camera generate_session_pointclouds "$SESSION_DIR"
```
 then open the viewer:
```bash
./offline_viewer/build/offline_viewer --session "$SESSION_DIR"
```
<img src="assets/viewer.png" width="100%">

## LeRobot conversion

The convertor needs the  packages in `LeRobot_data_conversion/requirements.txt`. The repository also includes the Open-H format validator under `third_party/open-h-embodiment`.

Create the environment from the repository root

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv-openh
source .venv-openh/bin/activate
python -m pip install -r LeRobot_data_conversion/requirements.txt
```

To convert the full acquisition and validate automatically run:

```bash
python LeRobot_data_conversion/session_to_lerobot.py "$SESSION_DIR" \
  --quality recorded \
  --output "$OUTPUT_DIR" \
  --task "Perform a freehand ultrasound sweep across the breast phantom" \
  --validate
```

To render a contact annotation video, pass the exported LeRobot session directory and the destination MP4:

```bash
python3 LeRobot_data_conversion/render_contact_video.py "$OUTPUT_DIR" contact.mp4
```

### LeRobot annotator

The annotator is a separate web application under `third_party/lerobot-annotate`. From the `dataset_acquisition` root, set it up once:

```bash
python3 -m venv .venv-lerobot-annotate
.venv-lerobot-annotate/bin/python -m pip install -r third_party/lerobot-annotate/backend/requirements.txt
```

Then start it from the repository root:

```bash
./run_lerobot_annotate.sh
```

Open `http://localhost:7860` in your browser. The launcher uses `.venv-lerobot-annotate`. In the UI, connect the local LeRobot export directory, select an episode, add labeled time segments, save, and export the annotations (automatically saved in meta/lerobot_annotations.json).

<img src="assets/annotator.png" width="90%">

# Calibrations

## 1. Probe image plane calibration in ImFusion

`ClariusOptiTrackStreaming` is a native ImFusion 4.5 plugin. Its independent Clarius Cast + NatNet bridge sends ultrasound and probe tracking to ImFusion over OpenIGTLink.

The build requires Linux, CMake 3.20 or newer, C++17, pthreads, Qt 5.15 development files, ImFusion SDK 4.5 with Stream/LiveUS modules, the Clarius Cast SDK, and the Linux NatNet SDK.The SDK sources used by this workspace are under `ros2_ws/src/`.

From the `dataset_acquisition` root:

```bash
cd ClariusOptiTrackStreaming
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCAST_ROOT=../ros2_ws/src/clarius_ros2 \
  -DNATNET_ROOT=../ros2_ws/src/mocap4ros2_optitrack/mocap4r2_optitrack_driver/NatNetSDK
cmake --build build -j4
python3 install.py
cd ..
```

The installer places the plugin in a user-local directory and creates the **ImFusion Suite — Clarius + OptiTrack** application launcher. To launch from a terminal, set `IMFUSION_PLUGIN_DIR` to the installed plugin directory and ensure the ImFusion Suite executable is on `PATH`:

```bash
IMFUSION_PLUGIN_PATH="$IMFUSION_PLUGIN_DIR" ImFusionSuite
```
Check the addresses against the current workstation before streaming:

| Setting | Initial value |
| --- | --- |
| Clarius Cast | `10.160.50.119:5828` |
| Motive NatNet | `192.168.1.4`, command/data ports `1510/1511` |
| Local network interface | `192.168.1.50` |
| NatNet mode | Unicast |
| Probe rigid body ID | `2` |
| Ultrasound output | `1280 × 720` |
| IGTL image/tracking ports | `18944 / 18945` |

In ImFusion, open **Streaming → Clarius + OptiTrack Streaming**, review **Advanced Settings**, then click **Start Streaming**. Select both streams and open the **Ultrasound Calibration Wizard**. Follow the Wizard, then copy the resulting calibration into `calibration/probe_image_plane/palhd3/image_to_rigid_body.json`. This is the active probe image-plane calibration used by the pipeline.

## 2. OptiTrack marker fitting

Build `mocap_sample_logger` with the `colcon build --packages-up-to mocap4r2_optitrack_driver mocap_sample_logger` command in the **OptiTrack module** section.

```bash
cmake -S offline_viewer -B offline_viewer/build -DCMAKE_BUILD_TYPE=Release
cmake --build offline_viewer/build -j4
```

Start and activate the OptiTrack driver as above. Keep the phantom, probe, and any selected camera mounts still with their markers visible while the logger captures 1,000 complete samples:

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/local_setup.bash
ros2 run mocap_sample_logger mocap_sample_logger --ros-args \
  -p capture_samples:=1000 \
  -p d415_rigid_body_name:=11 \
  -p d435_rigid_body_name:=10 \
  -p csv_path:="$PWD/optitrack_pal_final_samples.csv"
```

The probe and phantom IDs default to `2` and `1`. The camera flags explicitly select the current D415 (`11`) and D435if (`10`) rigid bodies, add their poses and markers to the CSV, and update `calibration/cameras/optitrack_camera_mapping.json` for the viewer. 

Here the markers positions: 
<div style="display: flex; gap: 1%;">
  <img src="assets/d435if.png" width="49%" alt="D435if">
  <img src="assets/d415.png" width="49%" alt="D415">
</div>
<div style="display: flex; gap: 1%;">
  <img src="assets/probe.png" width="49%" alt="Sonda">
  <img src="assets/phantom.png" width="49%" alt="Phantom">
</div>


Visually inspect the probe and phantom fit before saving:

```bash
./offline_viewer/build/offline_viewer --mocap-only "$PWD/optitrack_pal_final_samples.csv"
```

<img src="assets/fitting.png" width="100%" alt="Phantom">

To save the automatic marker fit, run:

```bash
./offline_viewer/build/offline_viewer --mocap-only "$PWD/optitrack_pal_final_samples.csv" --save
```

This updates `offline_viewer/config/phantom_alignment.yaml` with the fitted probe/phantom alignment used by subsequent acquisitions. If the CSV includes the D415 and D435if rigid bodies, it also updates their CAD mounting estimates in `calibration/realsense_optitrack_extrinsics.yaml`.

Additional flags for marker fitting:

- `--mocap-only FILE.csv`: load the OptiTrack sample file for fitting
- `--probe-only`: fit and display the probe without the phantom. Cannot be combined with `--phantom-only`
- `--phantom-only`: fit and display the phantom without the probe
- `--l7` selects the L7 geometry for marker fitting with `--mocap-only`. Session playback reads the probe model from the recording.
- `--d405` selects the D405 as the first camera in the mocap viewer.
- `--camera-only d405`, `--camera-only d415`, or `--camera-only d435` fits the selected camera mount from the mocap CSV. Add `--save` to save the fit.
- `--correct-markers-offset`: refit marker centers from the capture before saving, accounting for mounting error as an offset of the marker centers

## 3. RealSense camera handeye calibration

Identify the physical D415 and D435if serial numbers before acquisition:

```bash
rs-enumerate-devices | grep -E 'Name|Serial Number'
```

Camera serial defaults are defined in `ros2_ws/src/clarius_ros2/launch/us_stream.launch.py` (currently D415: `217122061604`; D435if: `250122073492`) and `ros2_ws/src/realsense_dual_camera/launch/dual_cameras.launch.py`. If a camera is replaced, update the relevant default or pass its new serial as a launch argument, then recalibrate it.


This workspace extends [easy_handeye2](https://github.com/Hydran00/easy_handeye2) with infrared calibration.

Create a environment: 

```bash
source /opt/ros/jazzy/setup.bash
sudo apt install python3-venv python3-colcon-common-extensions \
  python3-opencv python3-numpy python3-yaml \
  ros-jazzy-cv-bridge ros-jazzy-rqt-gui-py ros-jazzy-python-qt-binding
python3 -m venv --system-site-packages handeye_jazzy_ws/.venv
handeye_jazzy_ws/.venv/bin/python -m pip install \
  transforms3d==0.4.2 pyrealsense2==2.59.2.11152
```

Build the hand-eye workspace after installing its dependencies:

```bash
source handeye_jazzy_ws/activate.bash
cd handeye_jazzy_ws
python -m colcon build --symlink-install
cd ..
```


In another termina remember to activate the optitrack module.

Then start RGB calibration for the selected camera:

```bash
source handeye_jazzy_ws/activate.bash
ros2 launch optitrack_handeye d415.launch.py
# Or, for D435if:
ros2 launch optitrack_handeye d435.launch.py
```

To calibrate the left infrared camera, use `calibration_sensor:=ir` with the corresponding camera launch (the default is `rgb`), for example:

```bash
source handeye_jazzy_ws/activate.bash
ros2 launch optitrack_handeye d435.launch.py \
  calibration_sensor:=ir
```

<img src="assets/aruco.png" width="50%">


The defaults are ArUco `DICT_4X4_50`, aruco marker ID `2`, black-square side `0.13 m`, and target rigid-body ID `12`.

For **RGB**, easy_handeye2 saves samples and a `<model>_optitrack_probe2.calib` result under `~/.ros2/easy_handeye2/{samples,calibrations}`. After **Save**, the bridge writes the serial-specific `calibration/cameras/camera_mount_<serial>.json` and updates that camera's entry in `calibration/realsense_optitrack_extrinsics.yaml`.

For **left IR**, it saves samples and a separate `<model>_optitrack_probe2_ir.calib` result in the same user directory (for example, `d435_optitrack_probe2_ir.calib`). After **Save**, the bridge writes `calibration/cameras/camera_ir_mount_<serial>.json`.

For either sensor, after **Save** the bridge collects 200 fresh, stable OptiTrack poses of the **camera's marker body** and combines them with the hand-eye result to express the camera-to-marker-body transform. It associates that transform with the detected camera serial according to `calibration/cameras/optitrack_camera_mapping.json`.







### D405 on the D415 marker body

The raised D405 assembly uses the D415 marker body (currently OptiTrack ID 11).
Keep the ROS and dataset slot named `d415` for synchronized recordings. The
session extrinsics identify the physical camera as `d405` and record its serial.
The D435if retains its own slot and calibration.

```bash
# RGB calibration (default)
ros2 launch optitrack_handeye d405.launch.py

# Infrared calibration
ros2 launch optitrack_handeye d405.launch.py calibration_sensor:=ir
```

Run the calibration launches separately from acquisition. Device discovery selects
one D405, or set `d405_serial_no` for acquisition and `serial_no` for hand-eye.
The hand-eye target defaults to body 12, while the camera uses the D415 body mapping.
The acquisition saves the connected unit's factory camera geometry. Before hand-eye,
a saved D405 marker fit locates the camera in OptiTrack using the factory optical TF.
Without a saved fit, the session records factory-only status and the viewer can
estimate placement from its recorded camera markers and nominal CAD optical origin.

```bash
./offline_viewer/build/offline_viewer --mocap-only "$CSV" --camera-only d405 --save
./offline_viewer/build/offline_viewer --mocap-only "$CSV" --d405
./offline_viewer/build/offline_viewer --session "$SESSION_DIR"
```

Use a CSV collected with the raised D405 assembly and the regular D415 body column.
The first command saves the D405 fit under its own key. New recordings select the
D405 CAD automatically on playback. Older D415 sessions keep their original CAD.
