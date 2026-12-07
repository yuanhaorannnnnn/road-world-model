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
