# Freehand Breast US - README

## 📋 At a Glance

Freehand breast ultrasound acquisition on a SunNuclear Breast phantom, with synchronized B-mode images, tracked probe poses, force measurements, RGB-D data, and IMU measurements.

## 📖 Dataset Overview

The dataset includes five clinical and five non-clinical operators, each performing six ultrasound examinations. Each examination consists of a systematic whole-breast sweep, following a screening protocol, with targeted inspection of suspected lesions.

| | |
| :--- | :--- |
| **Total Hours** | 5 hrs |
| **Total Trajectories** | 60 |
| **Data Type** | Phantom / Table-Top |
| **License** | OpenMDW-1.1 |
| **Version** | 1.0 |


## 🎯 Tasks & Domain

### Domain

- [ ] **Surgical Robotics**
- [x] **Ultrasound Robotics**
- [ ] **Other Healthcare Robotics**

### Demonstrated Skills

- Radial and antiradial sweeps
- Probe fanning and tilting
- Probe–tissue contact establishment
- Contact force adjustment
- Additional clinician annotations

## 🔬 Data Collection Details



### Collection Method

- [ ] **Human Teleoperation**
- [ ] **Programmatic/State-Machine**
- [ ] **AI Policy / Autonomous**
- [x] **Other**: freehand tracked ultrasound

### Operator Details

| | Description |
| :--- | :--- |
| **Operator Count** | 10 |
| **Operator Skill Level** | Non-clinical and clinical operators |
| **Collection Period** | 2026-11-01 to 2027-01-31 |

### Recovery Demonstrations

No

## 💡 Diversity Dimensions

- Lighting Conditions: Ambient lighting may vary throughout the day

- Spatial Layout: Detecting different lesions inside the phantom

- Task Execution: Operators may adopt different sweeping patterns, probe orientations, scanning speeds, and contact forces


## 🛠️ Equipment & Setup



### Robotic Platform(s)

None

### Sensors & Cameras

| Type | Model/Details |
| :--- | :--- |
| **Primary Camera** | PALHD3 linear array, Ultrasound, B-mode, 1280×720 @ 29 fps , 10Mhz |
| **Room/3rd Person Camera** | RealSense D415 and D435if, RGB-D, 1280 × 720 @ 29 fps |
| **Force/Torque Sensor** | BOTA SensONE 100 Hz |
| **Other** | OptiTrack MOTIVE 2.2.0 120 Hz; Clarius ST LSM6DS0 accelerometer/gyroscope and ST LIS2MDL magnetometer |

## 🎯 Action & State Space Representation

The dataset is obtained using tracked freehand acquisitions on the phantom using OptiTrack. State is the current measured probe pose; action is the next measured pose, used as a target, not a recorded robot command. Both are expressed in the OptiTrack world frame.

### Action Space Representation

action: [x, y, z, qx, qy, qz, qw, gripper]
- x, y, z: Absolute position of the tracked probe rigid-body origin
  in the OptiTrack world frame (meters).
- qx, qy, qz, qw: Absolute orientation of the probe rigid body
  relative to the OptiTrack world frame, as a quaternion (xyzw).
- gripper: always 0; not applicable, no physical gripper.


### State Space Representation

observation.state: [x_m, y_m, z_m, qx, qy, qz, qw, gripper]
- x_m, y_m, z_m: Measured position of the tracked probe rigid-body
  origin in the OptiTrack world frame (meters).
- qx, qy, qz, qw: Measured probe rigid-body orientation relative
  to the OptiTrack world frame, as a quaternion (xyzw).
- gripper: always 0; not applicable, no physical gripper.

### 📋 Standardized Representations

Primary Action & State Layout
action / observation.state: 
- Absolute tracked probe rigid-body pose in the OptiTrack world frame: [x_m, y_m, z_m, qx, qy, qz, qw, 0]

Recommended Auxiliary Fields:
- observation.meta.joint_positions: Not applicable to this freehand setup; omitted.

## ⏱️ Data Synchronization Approach

Data are acquired on the same workstation and temporally aligned using ROS system time. Ultrasound frames serve as the temporal reference for associating sensor measurements. During LeRobot export, the ultrasound frame’s host ROS timestamp is preserved in observation.meta.host_stamp_ns (int64, Unix-epoch nanoseconds).
- Clarius: Native Cast API timestamps mapped to ROS system time using host callback-reception timestamps
- OptiTrack: ROS message header.stamp assigned by the driver
- Force sensor: ROS message header.stamp assigned by the host at the BOTA EtherCAT read
- RealSense: RGB-D frames recorded in rosbag2; image message header.stamp fields are used for temporal association

Temporal association accounts for the sensors’ different sampling rates. OptiTrack poses are interpolated at ultrasound association times using samples within a ±50 ms time window. Force measurements are aggregated within a ±10 ms window, while RealSense frames are associated by nearest timestamp with a default tolerance of ±25 ms.

During LeRobot export, these pre-associated observation bundles are selected on a regular time grid without further sensor interpolation, preserving source timestamps, temporal offsets, and validity flags.

## 👥 Attribution & Contact

| | |
| :--- | :--- |
| **Dataset Lead** | Edoardo Lamon, Antonella Rech, Davide Nardi, Luca Beber |
| **Institution** | University of Trento |
| **Contact Email** | edoardo.lamon@unitn.it, antonella.rech@unitn.it, davide.nardi-1@unitn.it, luca.beber@unitn.it |
| **Citation (BibTeX)** | @misc{[Freehand_Breast_US],  author = {[Edoardo Lamon, Antonella Rech, Davide Nardi, Luca Beber]},  title = {[Freehand_Breast_US]},  year = {2026},  publisher = {Open-H-Embodiment},  note = {}}|
