cmake_minimum_required(VERSION 3.22)
project(classic_mass LANGUAGES C CXX)

# Separate offline executable. This target never enters the actor or simulator build.
set(MERGE_SIM_CLI OFF)
set(MERGE_SIM_PYTHON OFF)
set(MERGE_SIM_PHYSX OFF)
set(BUILD_TESTING OFF)
set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
add_subdirectory("${ROOT}" engine EXCLUDE_FROM_ALL)
add_executable(classic-mass main.cpp)
target_include_directories(classic-mass PRIVATE "${ROOT}/src")
target_link_libraries(classic-mass PRIVATE merge_sim_core)
