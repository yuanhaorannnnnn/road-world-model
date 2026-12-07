#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/tools/sc_runtime_env.sh"
cd "$root"
python_bin=${ROADWORLD_PYTHON:-"$sc_env/bin/python"}
if [[ ! -x "$python_bin" ]]; then
    echo "找不到 SC 渲染环境。请先运行 tools/setup_sc.sh，或用 ROADWORLD_PYTHON 指向已安装 SC 依赖的环境。" >&2
    exit 1
fi
configure_sc_process
export OPENBLAS_NUM_THREADS=${ROADWORLD_BLAS_THREADS:-1}
export OMP_NUM_THREADS=${ROADWORLD_CPU_THREADS:-2}
exec "$python_bin" -m roadworld.api --host 127.0.0.1 --port 8927 --camera-width 768 "$@"
