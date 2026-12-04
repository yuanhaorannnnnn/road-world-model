cmake_minimum_required(VERSION 3.16)
project(roadworld_physx LANGUAGES CXX)

set(COMMON ${PHYSX_ROOT_DIR}/snippets/snippetvehiclecommon)
add_library(roadworld_physx SHARED
    vehicle.cpp
    ${COMMON}/base/Base.cpp
    ${COMMON}/directdrivetrain/DirectDrivetrain.cpp
    ${COMMON}/physxintegration/PhysXIntegration.cpp
)
target_compile_features(roadworld_physx PRIVATE cxx_std_17)
target_compile_definitions(roadworld_physx PRIVATE PX_PHYSX_STATIC_LIB)
target_include_directories(roadworld_physx SYSTEM PRIVATE ${PHYSX_ROOT_DIR}/include ${COMMON})
target_compile_options(roadworld_physx PRIVATE -fvisibility=hidden)
target_link_directories(roadworld_physx PRIVATE ${PHYSX_LIB_DIR})
target_link_libraries(roadworld_physx PRIVATE
    -Wl,--start-group
    PhysXVehicle2_static PhysXExtensions_static PhysXCooking_static PhysX_static
    PhysXPvdSDK_static PhysXCommon_static PhysXFoundation_static
    -Wl,--end-group pthread dl
)
target_link_options(roadworld_physx PRIVATE -Wl,--exclude-libs,ALL -Wl,--no-undefined)
