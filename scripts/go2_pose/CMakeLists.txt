cmake_minimum_required(VERSION 3.16)
project(go2_pose LANGUAGES CXX)

if(GO2_SDK_SOURCE)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    add_subdirectory("${GO2_SDK_SOURCE}" unitree_sdk2)
else()
    find_package(unitree_sdk2 REQUIRED)
endif()

add_executable(go2_pose go2_pose.cpp)
target_compile_features(go2_pose PRIVATE cxx_std_17)
target_compile_options(go2_pose PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(go2_pose PRIVATE unitree_sdk2)
