#!/usr/bin/env bash
# Trusted local library. Only the explicitly selected primary world is eagerly activated.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
# Delegate before configuring Studio's Python environment or building assets.
with_models=false
studio_args=()
for arg in "$@"; do
    if [[ "$arg" == --with-models ]]; then
        with_models=true
    else
        studio_args+=("$arg")
    fi
done
if [[ "$with_models" == true ]]; then
    exec python3 tools/studio_models.py --studio ./studio.sh -- "${studio_args[@]}"
fi

worlds=${ROADWORLD_LIBRARY:-assets/generated/worlds}
evidence=${ROADWORLD_EVIDENCE:-assets/generated/evidence}
appearance=${ROADWORLD_APPEARANCE:-assets/generated/appearance}
returns=${ROADWORLD_RETURNS:-}
traffic=${ROADWORLD_TRAFFIC:-}
objects=${ROADWORLD_OBJECTS:-}
layers=${ROADWORLD_LAYERS:-}
example=${1:-}
if [[ "$example" == --cpu ]]; then
    printf '%s\n' 'CPU 任务相机已停用。去掉 --cpu 后启动 GPU 工作台。离线档案可用核验工具读取。' >&2
    exit 2
elif [[ "$example" == --gsplat ]]; then
    # Existing standalone launchers may keep their explicit training choice.
    export ROADWORLD_PORTABLE_SPLATS=cuda
    shift
    example=${1:-}
fi
source tools/sc_runtime_env.sh
configure_task_environment
if [[ "$example" == --sample || "$example" == --lab ]]; then
    shift
    # Isolate the redistributable fixture even on machines with private packages.
    worlds=assets/generated/examples
    sample="$worlds/test-range"
    curve="$worlds/blue-curve"
    lab=assets/generated/lab
    reference="$lab/worlds/arc-bay"
    if [[ ! -f "$sample/manifest.json" || ! -f "$curve/manifest.json" || ( "$example" == --lab && ! -f "$reference/manifest.json" ) ]]; then
        configure_sc_process
        sample_python="${ROADWORLD_PYTHON:-$sc_env/bin/python}"
        if [[ ! -x "$sample_python" ]]; then
            printf '%s\n' '未找到 Python 环境。按 README 安装 requirements-cpu.txt 并设置 ROADWORLD_PYTHON。' >&2
            exit 1
        fi
        if [[ ! -f "$sample/manifest.json" ]]; then
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$sample_python" tools/build_sample_world.py --out "$sample"
        fi
        if [[ ! -f "$curve/manifest.json" ]]; then
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$sample_python" tools/build_sample_world.py --curve --out "$curve"
        fi
        if [[ "$example" == --lab && ! -f "$reference/manifest.json" ]]; then
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$sample_python" tools/build_reference_world.py --root "$lab"
        fi
    fi
    evidence="$sample/evidence"
    appearance="$sample/appearance"
    returns=
    traffic=
    objects=
    layers=
    if [[ "$example" == --lab ]]; then
        sample="$reference"
        if [[ -d "$lab/layers" ]]; then layers="$lab/layers";fi
        evidence="$lab/evidence"
        appearance="$lab/appearance"
        # Only this synthetic exercise is exposed to the local browser.
        # Real calibration kits are opened from the user's file picker.
        rig="$lab/inputs/arc-bay/checks.json"
        if [[ -s "$rig" ]]; then
            if [[ -s "$lab/inputs/arc-bay/survey.json" ]]; then
                set -- --capture-example "$lab/inputs/arc-bay" "$@"
            fi
            configure_sc_process
            sample_python="${ROADWORLD_PYTHON:-$sc_env/bin/python}"
            kit=".artifacts/lab-marking/$(sha256sum "$rig" | cut -d' ' -f1).zip"
            if OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$sample_python" tools/prepare_marks.py \
              --world "$reference" --rig "$rig" \
              --fit axis-9,axis-37,axis-65,axis-93 --check offset-9,offset-37,offset-65,offset-93 \
              --out "$kit" >/dev/null; then
                set -- --mark-example "$kit" "$@"
            else
                printf '%s\n' '演示图像包未准备好，保留手动打开入口。' >&2
            fi
            returns="$lab/returns"
            version=$(sha256sum "$sample/manifest.json" | cut -d' ' -f1)
            if [[ ! -f "$returns/$version/index.json" && -s "$lab/inputs/arc-bay/road.npz" ]]; then
                if ! "$sample_python" tools/prepare_returns.py --world "$sample" \
                  --source "$lab/inputs/arc-bay/road.npz" --out "$returns" >/dev/null; then
                    printf '%s\n' '演示原始点未准备好，仍可直接检查渲染深度。' >&2
                fi
            fi
        fi
    fi
    set -- --road "$sample" --recordings-dir .artifacts/sample-recordings "$@"
elif [[ -n "${ROADWORLD_PRIMARY:-}" ]];then
    set -- --road "$ROADWORLD_PRIMARY" "$@"
elif [[ -z "${ROADWORLD_LIBRARY:-}" && -f assets/waymo002-v1/manifest.json ]];then
    # Preserve the existing default installation. User libraries select their
    # own first package and never import this local capture implicitly.
    include=true
    for arg in "$@";do
        case "$arg" in --worlds-dir|--worlds-dir=*|--road|--road=*) include=false;; esac
    done
    if [[ "$include" == true ]];then
        set -- --road assets/waymo002-v1 "$@"
    fi
fi
mkdir -p "$worlds"
build_mode=session
# An explicit save is available only in Studio's own writable project library.
# Standalone/external and bundled sample catalogs are session-only by default.
if [[ "$worlds" == "assets/generated/worlds" && -z "${ROADWORLD_LIBRARY:-}" ]];then
    build_mode=library
    for arg in "$@"; do
        case "$arg" in --worlds-dir|--worlds-dir=*) build_mode=session;; esac
    done
    if [[ "$build_mode" == library && -z "$returns" && -d assets/generated/returns ]]; then
        returns=assets/generated/returns
    fi
    if [[ "$build_mode" == library && -z "$traffic" && -d assets/generated/traffic ]]; then
        traffic=assets/generated/traffic
    fi
    if [[ "$build_mode" == library && -z "$objects" && -d assets/generated/objects ]]; then
        objects=assets/generated/objects
    fi
    if [[ "$build_mode" == library && -z "$layers" ]]; then
        if [[ -d assets/generated/lab/layers ]]; then set -- --layers-dir assets/generated/lab/layers "$@";fi
        if [[ -d assets/generated/layers ]]; then layers=assets/generated/layers;fi
    fi
fi
if [[ "$example" == --lab || ( "$build_mode" == library && -z "${ROADWORLD_PRIMARY:-}" ) ]]; then
    # Bundled synthetic examples never become the destination of a save.
    # The standalone sample and explicitly supplied libraries remain isolated.
    show_gallery=true
    for arg in "$@"; do
        case "$arg" in --worlds-dir|--worlds-dir=*|--gallery-dir|--gallery-dir=*) show_gallery=false;; esac
    done
    if [[ "$show_gallery" == true ]]; then
        if [[ -d assets/generated/landscapes ]]; then set -- --gallery-dir assets/generated/landscapes "$@"; fi
        # Local municipal sources never enter the distributable lab or sample.
        if [[ "$example" != --lab && -d assets/generated/districts ]]; then
            set -- --gallery-dir assets/generated/districts "$@"
        fi
    fi
fi
if [[ -n "$layers" ]]; then set -- --layers-dir "$layers" "$@"; fi
if [[ -n "$objects" ]]; then set -- --objects-dir "$objects" "$@"; fi
if [[ -n "$returns" ]]; then set -- --returns-dir "$returns" "$@"; fi
if [[ -n "$traffic" ]]; then set -- --traffic-dir "$traffic" "$@"; fi
needs_build=0
for file in web/preview/{viewer,geometry,surfels,observation,survey,visible-surface,fleet,actor,scenery,scenery-shader,district}.js web/preview/district/*.mjs web/preview/{build,observation-data,surface}.mjs web/preview/package{,-lock}.json; do
    for target in web/preview/{viewer,observation,survey,actor,district,offline}.bundle.js; do
        if [[ ! -s "$target" || "$file" -nt "$target" ]]; then needs_build=1; fi
    done
done
if [[ ! -d web/preview/chunks || "$needs_build" == 1 ]]; then
    if [[ -x web/preview/node_modules/.bin/esbuild ]]; then
        npm run build --prefix web/preview
    else
        printf '%s\n' '三维组件尚未构建。运行 npm ci --prefix web/preview && npm run build --prefix web/preview。' >&2
    fi
fi
exec ./drive.sh --build-mode "$build_mode" --worlds-dir "$worlds" --evidence-dir "$evidence" --appearance-dir "$appearance" "$@"
