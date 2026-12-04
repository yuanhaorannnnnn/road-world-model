#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
deps="$repo/.deps"
sdk_version=107.3-physx-5.6.1
sdk_revision=5ca9f472105a90d70d957c243cb0ef36fe251a9f
source="$deps/PhysX"
sdk="$source/physx"
sdk_build="$deps/physx-sdk-build"
native_build="$deps/roadworld-physx-build"
jobs=${ROADWORLD_PHYSX_JOBS:-8}
cc=${ROADWORLD_PHYSX_CC:-clang-18}
cxx=${ROADWORLD_PHYSX_CXX:-clang++-18}

mkdir -p "$deps"
if [[ ! -d "$source/.git" ]]; then
    git clone --depth 1 --branch "$sdk_version" https://github.com/NVIDIA-Omniverse/PhysX.git "$source"
fi
if [[ $(git -C "$source" rev-parse HEAD) != "$sdk_revision" ]]; then
    printf 'PhysX must use the pinned revision %s at %s\n' "$sdk_revision" "$source" >&2
    exit 1
fi

cmake -S "$sdk/compiler/public" -B "$sdk_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=release -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" \
    -DPHYSX_ROOT_DIR="$sdk" -DTARGET_BUILD_PLATFORM=linux \
    -DPX_OUTPUT_LIB_DIR="$sdk_build" -DPX_OUTPUT_BIN_DIR="$sdk_build" \
    -DPX_GENERATE_STATIC_LIBRARIES=ON -DPX_GENERATE_GPU_PROJECTS=OFF \
    -DPX_BUILDSNIPPETS=OFF -DPX_BUILDPVDRUNTIME=OFF
cmake --build "$sdk_build" --target PhysXVehicle2 PhysXExtensions PhysXCooking -j "$jobs"

cmake -S "$repo/native/physics" -B "$native_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$cxx" \
    -DPHYSX_ROOT_DIR="$sdk" -DPHYSX_LIB_DIR="$sdk_build/bin/linux.$(uname -m)/release"
cmake --build "$native_build" -j "$jobs"
printf 'Built %s\n' "$native_build/libroadworld_physx.so"
