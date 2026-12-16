"""Build and atomically install the native camera for the current Python ABI."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from roadworld.gpu.driver import BINARY, BUILD, NATIVE, source_key


def build(arch="native", jobs=3):
    if not re.fullmatch(r"native|\d{2,3}(?:;\d{2,3})*", arch) or not 1 <= jobs <= 16:
        raise ValueError("use a CUDA architecture such as 89 and a positive build parallelism up to 16")
    try:
        from pybind11 import get_cmake_dir
    except ImportError as e:
        raise RuntimeError("Install pybind11 in this Python environment first.") from e
    key = source_key()
    BUILD.mkdir(exist_ok=True, parents=True)
    work = BUILD / "build"
    compiler = os.environ.get("CUDACXX") or shutil.which("nvcc")
    if compiler is None:
        raise RuntimeError("CUDA compiler not found. Set CUDACXX to your nvcc executable.")
    subprocess.run(
        [
            "cmake",
            "-S",
            str(NATIVE),
            "-B",
            str(work),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DPython_EXECUTABLE=" + sys.executable,
            "-Dpybind11_DIR=" + get_cmake_dir(),
            "-DCMAKE_CUDA_ARCHITECTURES=" + arch,
            "-DCMAKE_CUDA_COMPILER=" + compiler,
            "-DVISION_KEY=" + key,
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(work), "-j", str(jobs)], check=True)
    result = work / BINARY.name
    if source_key() != key:
        raise RuntimeError("Sources changed while building the camera")
    with TemporaryDirectory(dir=BUILD) as dest:
        tmp = Path(dest) / BINARY.name
        shutil.copy2(result, tmp)
        os.replace(tmp, BINARY)
    print(BINARY, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="native", help="CUDA architectures, e.g. 89 or '86;89'")
    parser.add_argument("--jobs", type=int, default=3)
    opts = parser.parse_args()
    build(opts.arch, opts.jobs)
