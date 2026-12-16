#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/tools/sc_runtime_env.sh"
cd "$root"
configure_task_environment
python_bin=${ROADWORLD_PYTHON:-"$sc_env/bin/python"}
if [[ ! -x "$python_bin" ]]; then
    echo "未找到 Roadworld 环境。请按 README 配置 GPU 运行环境和 ROADWORLD_PYTHON。" >&2
    exit 1
fi
configure_sc_process
export OPENBLAS_NUM_THREADS=${ROADWORLD_BLAS_THREADS:-1}
export OMP_NUM_THREADS=${ROADWORLD_CPU_THREADS:-2}
exec "$python_bin" -m roadworld.api --host 127.0.0.1 --port 8927 "$@"
