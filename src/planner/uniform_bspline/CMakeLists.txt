cmake_minimum_required(VERSION 3.8)
project(uniform_bspline)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(uniform_bspline src/uniform_bspline.cpp)
target_include_directories(uniform_bspline PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(uniform_bspline PUBLIC Eigen3::Eigen)

install(TARGETS uniform_bspline EXPORT export_uniform_bspline
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(export_uniform_bspline HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_uniform_bspline test/test_uniform_bspline.cpp)
  if(TARGET test_uniform_bspline)
    target_link_libraries(test_uniform_bspline uniform_bspline)
  endif()
endif()

ament_package()
