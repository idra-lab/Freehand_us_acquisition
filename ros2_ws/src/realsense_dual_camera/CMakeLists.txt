cmake_minimum_required(VERSION 3.8)
project(realsense_dual_camera)

find_package(ament_cmake REQUIRED)
find_package(realsense2 REQUIRED)

add_library(realsense_pointcloud_geometry SHARED
  src/realsense_pointcloud_geometry.cpp
)
target_link_libraries(realsense_pointcloud_geometry
  realsense2::realsense2
)

option(POINTCLOUD_CUDA "Build optional CUDA pinhole geometry backend" OFF)
if(POINTCLOUD_CUDA)
  enable_language(CUDA)
  add_library(realsense_pointcloud_geometry_cuda SHARED src/realsense_pointcloud_geometry_cuda.cu)
  target_link_libraries(realsense_pointcloud_geometry_cuda realsense2::realsense2)
  # Match the CPU's separate multiply/add operations; do not use fast math.
  target_compile_options(realsense_pointcloud_geometry_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  install(TARGETS realsense_pointcloud_geometry_cuda LIBRARY DESTINATION lib)
endif()

install(DIRECTORY launch config models
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/snapshot_factory_calibration.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME snapshot_factory_calibration
)

install(PROGRAMS
  scripts/estimate_optitrack_camera_extrinsics.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME estimate_optitrack_camera_extrinsics
)

install(PROGRAMS
  scripts/realsense_session_recorder.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME realsense_session_recorder
)

install(PROGRAMS
  scripts/associate_realsense_to_clarius.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME associate_realsense_to_clarius
)

install(PROGRAMS
  scripts/generate_session_pointclouds.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME generate_session_pointclouds
)

install(TARGETS realsense_pointcloud_geometry
  LIBRARY DESTINATION lib
)

install(FILES scripts/camera_mount_calibration.py DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS scripts/finalize_session_cameras.py
  DESTINATION lib/${PROJECT_NAME} RENAME finalize_session_cameras)
install(PROGRAMS scripts/export_session_camera_preview.py
  DESTINATION lib/${PROJECT_NAME} RENAME export_session_camera_preview)
# Keep importable modules beside the ROS executable entry points.
install(FILES scripts/associate_realsense_to_clarius.py
  scripts/generate_session_pointclouds.py scripts/export_session_camera_preview.py
  scripts/finalize_session_cameras.py DESTINATION lib/${PROJECT_NAME})
ament_package()
