cmake_minimum_required(VERSION 3.8)
project(clarius_ros2)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rokubimini_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(mocap4r2_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(xacro REQUIRED)
find_package(glfw3 REQUIRED)
find_package(GLEW REQUIRED)
set(OpenGL_GL_PREFERENCE GLVND)
find_package(OpenGL REQUIRED)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ClariusFrame.msg"
  "msg/ClariusFrameMetadata.msg"
  "msg/ClariusImuData.msg"
  "srv/RequestRawData.srv"
  "srv/SetFloat64.srv"
  DEPENDENCIES std_msgs sensor_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

set(CAST_LIBRARY ${CMAKE_CURRENT_SOURCE_DIR}/lib/cast/libcast.so)
if(TARGET yaml-cpp::yaml-cpp)
  set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(YAML_CPP_TARGET yaml-cpp)
endif()

add_executable(clarius_wrapper
  src/clarius_wrapper/clarius_cast_controls.cpp
  src/clarius_wrapper/clarius_image_pipeline.cpp
  src/clarius_wrapper/clarius_wrapper.cpp
  src/config_loader.cpp
)
add_executable(contact_detector src/contact_detector/contact_detector.cpp)
add_library(imgui STATIC
  third_party/imgui/imgui.cpp
  third_party/imgui/imgui_draw.cpp
  third_party/imgui/imgui_tables.cpp
  third_party/imgui/imgui_widgets.cpp
  third_party/imgui/backends/imgui_impl_glfw.cpp
  third_party/imgui/backends/imgui_impl_opengl3.cpp
)
add_executable(clarius_imgui_viewer
  src/clarius_gui/clarius_imgui_viewer.cpp
  src/clarius_gui/dataset_recorder.cpp
  src/clarius_gui/imgui_viewer.cpp
)
add_executable(clarius_dataset_recorder
  src/clarius_gui/clarius_imgui_viewer.cpp
  src/clarius_gui/dataset_recorder.cpp
  src/clarius_gui/dataset_recorder_node.cpp
)
add_executable(clarius_integrated_rgba
  src/clarius_wrapper/clarius_cast_controls.cpp
  src/clarius_wrapper/clarius_image_pipeline.cpp
  src/clarius_wrapper/clarius_wrapper.cpp
  src/config_loader.cpp
  src/clarius_gui/clarius_imgui_viewer.cpp
  src/clarius_gui/dataset_recorder.cpp
  src/clarius_gui/imgui_viewer.cpp
  src/clarius_gui/clarius_integrated_rgba.cpp
)
target_compile_definitions(clarius_integrated_rgba PRIVATE
  CLARIUS_WRAPPER_NO_MAIN
  CLARIUS_IMGUI_VIEWER_NO_MAIN
)

target_include_directories(clarius_wrapper PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_include_directories(contact_detector PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(imgui PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui/backends
)
target_include_directories(clarius_imgui_viewer PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui
)
target_include_directories(clarius_dataset_recorder PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(clarius_integrated_rgba PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui
  ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(clarius_wrapper
  ${CAST_LIBRARY}
  ${OpenCV_LIBS}
  ${YAML_CPP_TARGET}
  ${cpp_typesupport_target}
)
target_link_libraries(imgui PUBLIC
  glfw
  OpenGL::GL
)
target_link_libraries(clarius_imgui_viewer
  imgui
  glfw
  GLEW::GLEW
  OpenGL::GL
  ${YAML_CPP_TARGET}
  ${cpp_typesupport_target}
)
target_link_libraries(clarius_dataset_recorder
  ${YAML_CPP_TARGET}
  ${cpp_typesupport_target}
)
target_link_libraries(clarius_integrated_rgba
  ${CAST_LIBRARY}
  ${OpenCV_LIBS}
  ${YAML_CPP_TARGET}
  ${cpp_typesupport_target}
  imgui
  glfw
  GLEW::GLEW
  OpenGL::GL
)

if(UNIX AND NOT APPLE)
  set_target_properties(clarius_wrapper PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/lib/cast"
    INSTALL_RPATH "$ORIGIN"
  )
  set_target_properties(clarius_integrated_rgba PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/lib/cast"
    INSTALL_RPATH "$ORIGIN"
  )
endif()

ament_target_dependencies(clarius_wrapper
  rclcpp
  sensor_msgs
  std_srvs
  std_msgs
  cv_bridge
  image_transport
  ament_index_cpp
)
ament_target_dependencies(contact_detector
  rclcpp
  geometry_msgs
  sensor_msgs
  std_srvs
)
ament_target_dependencies(clarius_imgui_viewer
  rokubimini_msgs
  rclcpp
  geometry_msgs
  sensor_msgs
  std_msgs
  mocap4r2_msgs
  std_srvs
  tf2
  ament_index_cpp
)
ament_target_dependencies(clarius_dataset_recorder
  rokubimini_msgs
  rclcpp
  geometry_msgs
  sensor_msgs
  std_msgs
  mocap4r2_msgs
  std_srvs
  tf2
  ament_index_cpp
)
ament_target_dependencies(clarius_integrated_rgba
  rokubimini_msgs
  rclcpp
  geometry_msgs
  sensor_msgs
  mocap4r2_msgs
  std_srvs
  std_msgs
  tf2
  cv_bridge
  image_transport
  ament_index_cpp
)

install(TARGETS clarius_wrapper 
  DESTINATION lib/${PROJECT_NAME}
)
install(FILES ${CAST_LIBRARY}
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS contact_detector 
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS clarius_imgui_viewer
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS clarius_dataset_recorder
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS clarius_integrated_rgba
  DESTINATION lib/${PROJECT_NAME}
)
install(PROGRAMS
  scripts/resample_clarius_imu.py
  scripts/export_clarius_imu_geometry.py
  scripts/contact_labels.py
  scripts/postprocess_frame_quality.py
  scripts/report_force_calibration.py
  scripts/snapshot_session_calibration.py
  scripts/adapt_session_image_plane.py
  scripts/record_bota_wrench_txt.py
  scripts/make_fixed_fps.py
  scripts/make_probe_video.py
  scripts/view_standalone_chain.sh
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)
install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)
install(DIRECTORY meshes
  DESTINATION share/${PROJECT_NAME}
)
install(DIRECTORY urdf
  DESTINATION share/${PROJECT_NAME}
)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
