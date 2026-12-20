cmake_minimum_required(VERSION 3.8)
project(lio_sc_pgo)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(GTSAM REQUIRED)
find_package(GTSAM_UNSTABLE QUIET)
find_library(GTSAM_UNSTABLE_LIBRARY
  NAMES gtsam_unstable
  HINTS "${GTSAM_INCLUDE_DIR}/../lib" /usr/local/lib)
if(NOT GTSAM_UNSTABLE_LIBRARY AND TARGET gtsam_unstable)
  set(GTSAM_UNSTABLE_LIBRARY gtsam_unstable)
endif()
if(NOT GTSAM_UNSTABLE_LIBRARY)
  message(FATAL_ERROR
    "GTSAM was found, but its gtsam_unstable library is missing")
endif()
find_package(geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters registration)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

add_library(sc_pgo_core
  src/Scancontext.cpp)
target_include_directories(sc_pgo_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS})
ament_target_dependencies(sc_pgo_core Eigen3)
target_link_libraries(sc_pgo_core
  ${PCL_LIBRARIES})

add_executable(lio_sc_pgo_node src/pgo_node.cpp)
target_include_directories(lio_sc_pgo_node PRIVATE
  ${PCL_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR})
target_link_libraries(lio_sc_pgo_node
  sc_pgo_core
  gtsam
  ${GTSAM_UNSTABLE_LIBRARY}
  ${PCL_LIBRARIES})
if(UNIX)
  # GTSAM depends on libmetis-gtsam from the same non-system prefix. DT_RPATH
  # is inherited by transitive libraries; RUNPATH is not.
  target_link_options(lio_sc_pgo_node PRIVATE "-Wl,--disable-new-dtags")
endif()
ament_target_dependencies(lio_sc_pgo_node
  geometry_msgs
  message_filters
  nav_msgs
  pcl_conversions
  rclcpp
  sensor_msgs
  std_msgs
  visualization_msgs)

install(TARGETS lio_sc_pgo_node
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch include
  DESTINATION share/${PROJECT_NAME})

ament_package()
