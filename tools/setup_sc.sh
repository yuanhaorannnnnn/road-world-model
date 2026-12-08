#!/usr/bin/env bash
# Build the StreetCrafter inference environment. The service does not compile on first use.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/sc_runtime_env.sh"
checkout=${ROADWORLD_SC_ROOT:-"$root/.deps/street_crafter"}
sc_revision=8f365f6a53e49a7afc645fa4847a8aad59c5fc9c
knn_revision=86710c2d4b46680c02301765dd79e465819c8f19
dr_revision=253ac4fcea7de5f396371124af597e6cc957bfae
conda_bin=${CONDA_EXE:-conda}
configure_sc_process

if [[ -z ${ROADWORLD_SC_ROOT:-} && ! -d "$checkout" && -d "$root/../street_crafter/.git" ]]; then
    checkout="$root/../street_crafter"
fi
if [[ ! -d "$checkout" ]]; then
    git clone https://github.com/zju3dv/street_crafter.git "$checkout"
    git -C "$checkout" checkout --detach "$sc_revision"
fi
if [[ "$(git -C "$checkout" rev-parse HEAD)" != "$sc_revision" ]]; then
    echo "Expected StreetCrafter $sc_revision at $checkout. Point ROADWORLD_SC_ROOT at a matching checkout." >&2
    exit 1
fi
checkout=$(cd "$checkout" && pwd -P)
if [[ ! -d "$sc_env/conda-meta" ]]; then
    "$conda_bin" env create --prefix "$sc_env" --file "$root/environment.yml"
elif ! "$sc_env/bin/python" -c 'import sys,torch,gsplat; assert sys.version_info[:2] == (3,10) and torch.__version__.split("+")[0] == "2.4.0" and torch.version.cuda == "11.8" and gsplat.__version__.split("+")[0] == "1.4.0"' 2>/dev/null; then
    "$conda_bin" env update --prefix "$sc_env" --file "$root/environment.yml"
fi
sc_env=$(cd "$sc_env" && pwd -P)
python_bin="$sc_env/bin/python"
"$root/tools/install_sc_python.sh" "$python_bin"
site=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$checkout" > "$site/roadworld_streetcrafter.pth"

# Rebuild extensions only when the inference wheels are missing or incompatible.
if ! "$python_bin" -c 'import torch, nvdiffrast, nvdiffrast.torch; from simple_knn._C import distCUDA2; assert nvdiffrast.__version__ == "0.4.0"' 2>/dev/null; then
    export CUDA_HOME="$sc_env"
    export PATH="$sc_env/bin:$PATH"
    export MAX_JOBS=${MAX_JOBS:-4}
    export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-$("$python_bin" -c 'import torch; print(".".join(map(str, torch.cuda.get_device_capability())))')}
    if [[ ! -x "$sc_env/bin/nvcc" || ! -f "$sc_env/include/cusolverDn.h" ]]; then
        cuda_repo=https://conda.anaconda.org/nvidia/label/cuda-11.8.0/linux-64
        "$conda_bin" install --yes --no-deps --prefix "$sc_env" \
            "$cuda_repo/cuda-nvcc-11.8.89-0.tar.bz2" "$cuda_repo/cuda-cudart-dev-11.8.89-0.tar.bz2" \
            "$cuda_repo/cuda-cccl-11.8.89-0.tar.bz2" "$cuda_repo/cuda-driver-dev-11.8.89-0.tar.bz2" \
            "$cuda_repo/libcusparse-dev-11.7.5.86-0.tar.bz2" "$cuda_repo/libcusolver-dev-11.4.1.48-0.tar.bz2" \
            "$cuda_repo/libcublas-dev-11.11.3.6-0.tar.bz2" "$cuda_repo/libcurand-dev-10.3.0.86-0.tar.bz2"
    fi
    if [[ -z ${CXX:-} ]]; then
        if command -v g++-11 >/dev/null; then
            CXX=$(command -v g++-11)
        else
            compiler="$root/.deps/sc-build-compiler"
            if [[ ! -x "$compiler/bin/x86_64-conda-linux-gnu-g++" ]]; then
                "$conda_bin" create --yes --prefix "$compiler" --override-channels --channel conda-forge 'gxx_linux-64=11'
            fi
            CXX="$compiler/bin/x86_64-conda-linux-gnu-g++"
        fi
    fi
    export CXX
    export CC=${CC:-$CXX}
    export NVCC_CCBIN="$CXX"
    # PyTorch's extension builder takes host C++/CUDA and SM settings from the build environment.
    "$python_bin" -m pip install --no-deps --no-build-isolation \
        "simple_knn @ git+https://gitlab.inria.fr/bkerbl/simple-knn.git@$knn_revision" \
        "nvdiffrast @ git+https://github.com/NVlabs/nvdiffrast.git@$dr_revision"
fi
# Use the upstream ASAM XML generator in the scene-editor exchange service.
if ! "$python_bin" -c 'from importlib.metadata import version; assert version("scenariogeneration") == "0.16.3"' 2>/dev/null; then
    "$python_bin" -m pip install 'scenariogeneration==0.16.3'
fi
# Validate the upstream import chain and its precompiled GPU cubemap operation.
"$python_bin" - --config "$root/roadworld/sc_inference.yaml" <<'PY'
import torch
import gsplat
import gsplat.csrc
import _nvdiffrast_c
import nvdiffrast.torch as dr
from simple_knn._C import distCUDA2
from street_gaussian.models.street_gaussian_renderer import StreetGaussianRenderer
from street_gaussian.models.sky_cubemap import SkyCubeMap

assert gsplat.__version__.split("+")[0] == "1.4.0", gsplat.__version__
faces = torch.zeros(1, 6, 2, 2, 3, device="cuda")
faces[:, 0, :, :, 0] = 1
dirs = torch.tensor([[[[1.,0.,0.],[-1.,0.,0.]]]], device="cuda")
result = dr.texture(faces, dirs, filter_mode="linear", boundary_mode="cube")
torch.testing.assert_close(result, torch.tensor([[[[1.,0.,0.],[0.,0.,0.]]]], device="cuda"))
print("StreetCrafter CUDA cube sampling verified on", torch.cuda.get_device_name())
PY
