cmake_minimum_required(VERSION 3.22)
project(grid41 LANGUAGES C CXX)

# Separate offline executable. This target never enters the actor or simulator build.
set(MERGE_SIM_CLI OFF)
set(MERGE_SIM_PYTHON OFF)
set(MERGE_SIM_PHYSX ON CACHE BOOL "Native Classic physics" FORCE)
set(BUILD_TESTING OFF)
set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
add_subdirectory("${ROOT}" engine EXCLUDE_FROM_ALL)
add_executable(grid41-teacher main.cpp)
target_include_directories(grid41-teacher PRIVATE "${ROOT}/src")
target_link_libraries(grid41-teacher PRIVATE merge_sim_core nlohmann_json::nlohmann_json)
