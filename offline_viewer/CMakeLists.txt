cmake_minimum_required(VERSION 3.16)
project(offline_viewer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenGL REQUIRED)
find_package(PNG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(MINIZIP REQUIRED IMPORTED_TARGET minizip)
find_package(glfw3 REQUIRED)
find_package(GLEW REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)

set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui")

add_library(imgui STATIC
  "${IMGUI_DIR}/imgui.cpp"
  "${IMGUI_DIR}/imgui_draw.cpp"
  "${IMGUI_DIR}/imgui_tables.cpp"
  "${IMGUI_DIR}/imgui_widgets.cpp"
  "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
  "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
)

target_include_directories(imgui PUBLIC
  "${IMGUI_DIR}"
  "${IMGUI_DIR}/backends"
)

target_link_libraries(imgui PUBLIC glfw OpenGL::GL)

add_executable(offline_viewer src/main.cpp)

target_include_directories(offline_viewer PRIVATE
  "${IMGUI_DIR}"
  "${IMGUI_DIR}/backends"
)

target_link_libraries(offline_viewer PRIVATE
  PNG::PNG
  PkgConfig::MINIZIP
  Eigen3::Eigen
  yaml-cpp
  imgui
  glfw
  GLEW::GLEW
  OpenGL::GL
)

