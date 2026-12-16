cmake_minimum_required(VERSION 3.24)
project(roadworld_vision LANGUAGES CXX CUDA)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED COMPONENTS OpenGL EGL)
if(NOT VISION_KEY)
    message(FATAL_ERROR "Run python -m tools.build_vision")
endif()

pybind11_add_module(_roadworld_vision NO_EXTRAS
    module.cpp context.cpp raster.cpp image.cu points.cu reprojection.cu contact.cu gaussian.cu skin.cu)
set_source_files_properties(module.cpp PROPERTIES COMPILE_DEFINITIONS "RW_VISION_KEY=\"${VISION_KEY}\"")
set_target_properties(_roadworld_vision PROPERTIES
    CXX_STANDARD 17 CUDA_STANDARD 17 CUDA_RUNTIME_LIBRARY Shared
    BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
target_compile_options(_roadworld_vision PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(_roadworld_vision PRIVATE CUDA::cudart CUDA::nvjpeg OpenGL::OpenGL OpenGL::EGL)
