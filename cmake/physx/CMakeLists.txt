# Consume the SDK's own CPU source lists without its sample build, Packman
# downloads, GPU runtime, or top-level changes to compiler flags.
set(PHYSX_ROOT_DIR "${physx_sdk_SOURCE_DIR}/physx")
set(PXSHARED_PATH "${physx_sdk_SOURCE_DIR}/pxshared")
set(PROJECT_CMAKE_FILES_DIR source/compiler/cmake)
set(PX_GENERATE_STATIC_LIBRARIES ON)
set(PHYSX_LIBTYPE_DEFS PX_PHYSX_STATIC_LIB)
if(MSVC)
    set(TARGET_BUILD_PLATFORM windows)
    set(RESOURCE_LIBPATH_SUFFIX x64)
    set(PHYSX_WINDOWS_COMPILE_DEFS WIN32 WIN64 _CRT_SECURE_NO_DEPRECATE _WINSOCK_DEPRECATED_NO_WARNINGS)
    add_compile_options(/MP4 /W0 /fp:precise)
elseif(APPLE)
    set(TARGET_BUILD_PLATFORM mac)
else()
    set(TARGET_BUILD_PLATFORM linux)
endif()
if(NOT MSVC)
    add_compile_options(-fno-strict-aliasing -ffp-contract=off -w)
    add_compile_definitions($<$<CONFIG:Debug>:_DEBUG>)
endif()
add_compile_definitions(PX_PHYSX_STATIC_LIB PX_SUPPORT_PVD=0 PX_NVTX=0)
include_directories(SYSTEM "${PXSHARED_PATH}/include")
foreach(component PhysXFoundation LowLevel LowLevelAABB LowLevelDynamics
                  SceneQuery SimulationController PhysXTask PhysXPvdSDK PhysXCommon PhysX)
    include("${PHYSX_ROOT_DIR}/${PROJECT_CMAKE_FILES_DIR}/${component}.cmake")
endforeach()

# Apple Clang checks the immediate in both branches of the SDK splat
# templates at instantiation. Limit the unused low-half operand to one bit.
# Selected lanes 0/1 and the existing high-half path for 2/3 are unchanged.
# A VFS overlay keeps the hash-pinned source tree and its relative includes intact.
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set(neon "${PHYSX_ROOT_DIR}/source/foundation/include/unix/neon/PsUnixNeonInlineAoS.h")
    file(READ "${neon}" header)
    foreach(type IN ITEMS f32 u32)
        set(low "vdupq_lane_${type}(vget_low_${type}(a), index)")
        string(FIND "${header}" "${low}" offset)
        if(offset EQUAL -1)
            message(FATAL_ERROR "Unexpected PhysX NEON splat implementation")
        endif()
        string(REPLACE "${low}" "vdupq_lane_${type}(vget_low_${type}(a), (index & 1))" header "${header}")
    endforeach()
    set(fixed "${CMAKE_CURRENT_BINARY_DIR}/PsUnixNeonInlineAoS.h")
    set(overlay "${CMAKE_CURRENT_BINARY_DIR}/arm64.json")
    file(GENERATE OUTPUT "${fixed}" CONTENT "${header}")
    file(GENERATE OUTPUT "${overlay}" CONTENT
        "{\"version\":0,\"use-external-names\":false,\"roots\":[{\"type\":\"file\",\"name\":\"${neon}\",\"external-contents\":\"${fixed}\"}]}")
    foreach(component PhysXFoundation LowLevel LowLevelAABB LowLevelDynamics
                      SceneQuery SimulationController PhysXTask PhysXPvdSDK PhysXCommon PhysX)
        target_compile_options(${component} PRIVATE -ivfsoverlay "${overlay}")
    endforeach()
endif()
