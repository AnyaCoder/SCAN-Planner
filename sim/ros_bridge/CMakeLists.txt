cmake_minimum_required(VERSION 3.8)
project(sim_bridge)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

add_compile_options(-Wall -Wextra -Wpedantic)
add_executable(virtual_scan_sensor src/virtual_scan_sensor.cpp)
ament_target_dependencies(virtual_scan_sensor
  geometry_msgs
  nav_msgs
  rclcpp
  sensor_msgs
  tf2_ros
)

install(TARGETS virtual_scan_sensor DESTINATION lib/${PROJECT_NAME})
ament_package()
