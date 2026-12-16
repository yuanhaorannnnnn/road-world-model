# Sourced by setup_sc.sh and drive.sh so dependencies and service use the same CPU set.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
sc_env=${ROADWORLD_SC_ENV:-"$root/.deps/sc-env"}

configure_sc_process() {
    export PYTHONNOUSERSITE=1
    local cpu_list=${ROADWORLD_CPUSET:-}
    if [[ -z "$cpu_list" && -s "$root/.runtime/cpuset" ]]; then
        read -r cpu_list < "$root/.runtime/cpuset"
    fi
    if [[ -n "$cpu_list" ]]; then
        taskset -pc "$cpu_list" "$$" >/dev/null
    fi
}

# Built-in task cameras share the GPU implementation. The interpreter controls
# available import/training tools, never a fallback renderer.
configure_task_environment() {
    if [[ "${ROADWORLD_PORTABLE_SPLATS:-}" == 1 ]]; then
        printf '%s\n' 'CPU 任务相机已停用。请取消 ROADWORLD_PORTABLE_SPLATS=1 并使用 NVIDIA GPU。' >&2
        return 2
    fi
    if [[ -z "${ROADWORLD_PYTHON:-}" ]]; then
        if [[ -z "${ROADWORLD_SC_ENV:-}" && -x "$root/.deps/gsplat-env/bin/python" ]]; then
            export ROADWORLD_PYTHON="$root/.deps/gsplat-env/bin/python"
            export ROADWORLD_PORTABLE_SPLATS=cuda
        elif [[ -x "$sc_env/bin/python" ]]; then
            export ROADWORLD_PYTHON="$sc_env/bin/python"
        elif [[ -x "$root/.venv/bin/python" ]]; then
            export ROADWORLD_PYTHON="$root/.venv/bin/python"
        fi
    fi
    export PYTHONUTF8=1
}
