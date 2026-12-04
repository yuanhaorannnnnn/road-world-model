#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
python_bin=${ROADWORLD_PYTHON:-"$root/.deps/camera-env/bin/python"}
if [[ ! -x "$python_bin" ]]; then
    echo "找不到项目 Conda 环境。请先按 README 安装，或用 ROADWORLD_PYTHON 指向已安装依赖的环境。" >&2
    exit 1
fi
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=${ROADWORLD_BLAS_THREADS:-1}
export OMP_NUM_THREADS=${ROADWORLD_CPU_THREADS:-2}
cpu_list=${ROADWORLD_CPUSET:-}
if [[ -z "$cpu_list" && -s "$root/.runtime/cpuset" ]]; then
    read -r cpu_list < "$root/.runtime/cpuset"
fi
runner=()
if [[ -n "$cpu_list" ]]; then
    runner=(taskset -c "$cpu_list")
fi
exec "${runner[@]}" "$python_bin" -m roadworld.api --host 127.0.0.1 --port 8927 --camera-width 768 "$@"
