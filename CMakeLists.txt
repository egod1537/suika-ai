cmake_minimum_required(VERSION 3.22)
project(merge_sim VERSION 0.1.0 LANGUAGES C CXX)

include(FetchContent)
include(CTest)
option(MERGE_SIM_PYTHON "Build the Python extension" OFF)
option(MERGE_SIM_CLI "Build the standalone simulator" ON)
option(MERGE_SIM_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer (GNU/Clang)" OFF)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(MERGE_SIM_SANITIZE)
    if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "MERGE_SIM_SANITIZE requires GCC or Clang with the GNU driver")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

set(BOX2D_DOUBLE_PRECISION OFF CACHE BOOL "" FORCE)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
set(MERGE_SIM_BOX2D_VERSION 3.2.0)
FetchContent_Declare(box2d
    URL https://codeload.github.com/erincatto/box2d/tar.gz/178495ba35695aefe9c321e569d2277f06db3b90
    URL_HASH SHA256=f226d0684c46d06ddbc947c2ab33758cb220eca6624549778250e94f845097c9)
FetchContent_Declare(nlohmann_json
    URL https://codeload.github.com/nlohmann/json/tar.gz/9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03
    URL_HASH SHA256=0dbc5e40a01ff142e7e68c03e85247a4dcede2f592d12d3677dee3664d17975a)
FetchContent_MakeAvailable(box2d nlohmann_json)
include(cmake/Box2DSnapshot.cmake)
merge_sim_fix_box2d_snapshot()
find_package(Threads REQUIRED)

file(GLOB_RECURSE sim_sources CONFIGURE_DEPENDS include/*.hpp src/*.cpp src/*.hpp)
set(build_inputs "")
set(build_sources "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Box2DSnapshot.cmake" ${sim_sources})
foreach(source IN LISTS build_sources)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    file(READ "${source}" source_text)
    string(REPLACE "\r\n" "\n" source_text "${source_text}")
    string(SHA256 source_hash "${source_text}")
    string(APPEND build_inputs "${source_hash}")
endforeach()
set(build_environment "${CMAKE_SYSTEM_NAME};${CMAKE_SYSTEM_PROCESSOR};${CMAKE_OSX_ARCHITECTURES};${CMAKE_GENERATOR_PLATFORM};${CMAKE_CXX_STANDARD}")
foreach(language IN ITEMS C CXX)
    list(APPEND build_environment "${CMAKE_${language}_COMPILER_ID}" "${CMAKE_${language}_COMPILER_VERSION}"
        "${CMAKE_${language}_FLAGS}" "${CMAKE_${language}_FLAGS_DEBUG}" "${CMAKE_${language}_FLAGS_RELEASE}"
        "${CMAKE_${language}_FLAGS_RELWITHDEBINFO}" "${CMAKE_${language}_FLAGS_MINSIZEREL}")
endforeach()
string(SHA256 MERGE_SIM_BUILD_ID
    "${build_inputs};${build_environment};${BOX2D_DISABLE_SIMD};${MERGE_SIM_SANITIZE}")

add_library(merge_sim_core STATIC ${sim_sources})
target_compile_features(merge_sim_core PUBLIC cxx_std_17)
target_include_directories(merge_sim_core PUBLIC include PRIVATE src)
target_link_libraries(merge_sim_core PRIVATE box2d::box2d nlohmann_json::nlohmann_json Threads::Threads)
target_compile_definitions(merge_sim_core PRIVATE
    MERGE_SIM_ENGINE="${MERGE_SIM_BOX2D_VERSION}"
    MERGE_SIM_VERSION="${PROJECT_VERSION}"
    MERGE_SIM_BUILD="${MERGE_SIM_BUILD_ID}-$<CONFIG>"
    MERGE_SIM_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
if(MSVC)
    target_compile_options(merge_sim_core PRIVATE /W4 /fp:precise)
else()
    target_compile_options(merge_sim_core PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

if(MERGE_SIM_CLI)
    add_executable(merge-sim src_cli/main.cpp)
    target_link_libraries(merge-sim PRIVATE merge_sim_core nlohmann_json::nlohmann_json)
    if(WIN32)
        target_link_libraries(merge-sim PRIVATE psapi)
    endif()
endif()
if(BUILD_TESTING)
    add_executable(merge_sim_tests tests/cpp/test_sim.cpp)
    target_include_directories(merge_sim_tests PRIVATE src)
    target_link_libraries(merge_sim_tests PRIVATE merge_sim_core box2d::box2d nlohmann_json::nlohmann_json)
    add_test(NAME merge_sim_cpp COMMAND merge_sim_tests "${CMAKE_CURRENT_SOURCE_DIR}/configs/default.json")
endif()
if(MERGE_SIM_PYTHON)
    find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 3.0.1 EXACT CONFIG REQUIRED)
    pybind11_add_module(_core NO_EXTRAS bindings/module.cpp)
    target_link_libraries(_core PRIVATE merge_sim_core)
    install(TARGETS _core LIBRARY DESTINATION merge_sim RUNTIME DESTINATION merge_sim)
    install(FILES configs/default.json DESTINATION merge_sim)
endif()
