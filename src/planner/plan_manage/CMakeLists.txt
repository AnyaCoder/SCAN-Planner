cmake_minimum_required(VERSION 3.8)
project(scan_planner)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_AUTOMOC ON)
add_compile_options(-Wall -Wextra -Wpedantic)
option(
  SCAN_BUILD_VISUAL_TOOLS
  "Build RViz approval panel and YOLO overlay tools"
  ON
)

find_package(ament_cmake REQUIRED)
find_package(bspline_opt REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(path_searching REQUIRED)
find_package(plan_env REQUIRED)
find_package(rclcpp REQUIRED)
find_package(scan_planner_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(traj_utils REQUIRED)
find_package(uniform_bspline REQUIRED)
find_package(visualization_msgs REQUIRED)

if(SCAN_BUILD_VISUAL_TOOLS)
  find_package(CURL REQUIRED)
  find_package(jsoncpp REQUIRED)
  find_package(OpenCV REQUIRED)
  find_package(pluginlib REQUIRED)
  find_package(Qt5 REQUIRED COMPONENTS Network Widgets)
  find_package(rviz_common REQUIRED)
  find_package(rviz_rendering REQUIRED)
endif()

set(scan_planner_node_dependencies
  bspline_opt geometry_msgs nav_msgs path_searching plan_env rclcpp
  scan_planner_msgs sensor_msgs std_msgs traj_utils visualization_msgs)

add_executable(scan_planner_node
  src/scan_planner_node.cpp
  src/scan_replan_fsm.cpp
  src/planner_manager.cpp)
target_include_directories(scan_planner_node PRIVATE include)
ament_target_dependencies(scan_planner_node ${scan_planner_node_dependencies})
target_link_libraries(scan_planner_node Eigen3::Eigen)

if(SCAN_BUILD_VISUAL_TOOLS)
  add_executable(yolo_overlay_node src/yolo_overlay_node.cpp)
  ament_target_dependencies(yolo_overlay_node rclcpp sensor_msgs)
  target_include_directories(yolo_overlay_node PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(yolo_overlay_node
    CURL::libcurl jsoncpp_lib ${OpenCV_LIBRARIES})

  add_library(vlm_approval_panel SHARED
    src/vlm_approval_panel.cpp
    src/vlm_approval_panel_jev.cpp
    include/plan_manage/vlm_approval_panel.hpp)
  target_include_directories(vlm_approval_panel PRIVATE
    include ${OpenCV_INCLUDE_DIRS})
  ament_target_dependencies(vlm_approval_panel
    rclcpp rviz_common sensor_msgs std_msgs jsoncpp)
  target_link_libraries(vlm_approval_panel
    Qt5::Network Qt5::Widgets jsoncpp_lib ${OpenCV_LIBRARIES})

  add_library(screen_goal_tool SHARED
    src/screen_goal_tool.cpp
    include/plan_manage/screen_goal_tool.hpp)
  target_include_directories(screen_goal_tool PRIVATE include)
  ament_target_dependencies(screen_goal_tool
    geometry_msgs nav_msgs pluginlib rclcpp rviz_common rviz_rendering sensor_msgs)
  target_link_libraries(screen_goal_tool Qt5::Widgets)
  pluginlib_export_plugin_description_file(rviz_common
    plugins_description.xml)
endif()

add_executable(open_loop_controller src/open_loop_controller.cpp)
target_include_directories(open_loop_controller PRIVATE include)
ament_target_dependencies(open_loop_controller
  nav_msgs rclcpp scan_planner_msgs tf2 tf2_geometry_msgs)
target_link_libraries(open_loop_controller
  Eigen3::Eigen uniform_bspline::uniform_bspline)

add_executable(closed_loop_controller src/closed_loop_controller.cpp)
target_include_directories(closed_loop_controller PRIVATE include)
ament_target_dependencies(closed_loop_controller
  geometry_msgs nav_msgs rclcpp scan_planner_msgs std_msgs
  tf2 tf2_geometry_msgs)
target_link_libraries(closed_loop_controller
  Eigen3::Eigen uniform_bspline::uniform_bspline)

add_executable(go2_kinematic_sim src/go2_kinematic_sim.cpp)
target_include_directories(go2_kinematic_sim PRIVATE include)
ament_target_dependencies(go2_kinematic_sim
  geometry_msgs nav_msgs rclcpp std_msgs tf2 tf2_geometry_msgs tf2_ros)
target_link_libraries(go2_kinematic_sim Eigen3::Eigen)

add_executable(go2_gait_publisher src/go2_gait_publisher.cpp)
target_include_directories(go2_gait_publisher PRIVATE include)
ament_target_dependencies(go2_gait_publisher
  nav_msgs rclcpp sensor_msgs)

install(TARGETS
  scan_planner_node open_loop_controller closed_loop_controller
  go2_kinematic_sim go2_gait_publisher
  DESTINATION lib/${PROJECT_NAME})
if(SCAN_BUILD_VISUAL_TOOLS)
  install(TARGETS yolo_overlay_node DESTINATION lib/${PROJECT_NAME})
  install(TARGETS vlm_approval_panel LIBRARY DESTINATION lib)
  install(TARGETS screen_goal_tool LIBRARY DESTINATION lib)
endif()
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME} OPTIONAL)
install(FILES launch/default.rviz launch/default_real.rviz
  DESTINATION share/${PROJECT_NAME}/rviz OPTIONAL)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../ProFocus")
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../../../ProFocus/
    DESTINATION share/${PROJECT_NAME}/ProFocus
    PATTERN "__pycache__" EXCLUDE
    PATTERN ".gitignore" EXCLUDE)
endif()
install(PROGRAMS
  scripts/clicked_waypoint_recorder.py
  scripts/mission_manager.py
  scripts/mission_state.py
  scripts/vlm_camera.py
  scripts/vlm_common.py
  scripts/vlm_ground_projection.py
  scripts/vlm_pixel_shadow.py
  DESTINATION lib/${PROJECT_NAME} OPTIONAL)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  add_launch_test(test/test_planner_startup.py TIMEOUT 30)
  add_launch_test(test/test_waypoint_parameters.py TIMEOUT 30)
  add_launch_test(test/test_cautious_mode.py TIMEOUT 60)
  ament_add_gtest(test_motion_limits test/test_motion_limits.cpp)
  if(TARGET test_motion_limits)
    target_include_directories(test_motion_limits PRIVATE include)
    target_link_libraries(test_motion_limits Eigen3::Eigen)
  endif()
  ament_add_gtest(
    test_terrain_trajectory test/test_terrain_trajectory.cpp)
  if(TARGET test_terrain_trajectory)
    target_include_directories(test_terrain_trajectory PRIVATE include)
  endif()
  ament_add_pytest_test(test_vlm_common test/test_vlm_common.py)
  ament_add_pytest_test(
    test_vlm_topdown_projection
    test/test_vlm_topdown_projection.py
  )
endif()

ament_package()
