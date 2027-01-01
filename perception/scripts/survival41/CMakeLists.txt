cmake_minimum_required(VERSION 3.22)
project(survival41 LANGUAGES C CXX)

# Standalone offline experiment. Keep the frozen two/four-ply build independent.
add_subdirectory(../grid41 common EXCLUDE_FROM_ALL)
add_executable(survival41 main.cpp)
target_include_directories(survival41 PRIVATE ../grid41 ../../../src)
target_link_libraries(survival41 PRIVATE merge_sim_core nlohmann_json::nlohmann_json)
