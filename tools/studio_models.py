"""Run staged loopback policies alongside Studio. Use --dry-run to inspect the launch plan."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
LOGS = ROOT / ".artifacts/logs/models"
PAIRED = ("driving_vision.onnx", "driving_policy.onnx")
# Keep port offsets stable even if earlier releases are absent.
CATALOG = (
    ("openpilot-v0-10-0", "openpilot v0.10.0", "0.10.0", "openpilot/v0.10.0", "openpilot_policy", PAIRED),
    ("openpilot-v0-11-0", "openpilot v0.11.0", "0.11.0", "openpilot/v0.11.0", "openpilot_policy", PAIRED),
    ("openpilot-v1-0-big", "openpilot v1.0-big", "1.0-big", "openpilot/v1.0-big", "openpilot_policy",
     ("big_driving_supercombo.onnx",)),
    ("tfv5", "TransFuser++ TFv5", "0030", "tfv5", "tfv5_policy", ("model_0030_0.pth", "config.json")),
)


def studio_port(args):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--port", type=int, default=8927)  # drive.sh overrides roadworld.api
    port = parser.parse_known_args(args)[0].port
    if not 1 <= port <= 65535:
        parser.error("invalid Studio --port")
    return port


def launch_plan(options, forwarded):
    python = options.python.expanduser().absolute()  # preserve the virtualenv's symlink
    root = options.models_root.expanduser().absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"Adapter Python missing or not executable: {python}. Set --python or ROADWORLD_ADAPTER_PYTHON.")
    if not 1 <= options.base_port <= 65536 - len(CATALOG):
        raise ValueError("Choose --base-port in 1..65532 for four consecutive adapter ports.")
    port = studio_port(forwarded)
    models, skipped, endpoints = [], [], []
    for offset, (key, name, version, subdir, module, files) in enumerate(CATALOG):
        directory = root / subdir
        missing = [f for f in files if not (directory / f).is_file()]
        if missing:
            print(f"Skipping {key}: missing {', '.join(missing)} in {directory}", file=sys.stderr)
            skipped.append(dict(id=key, directory=str(directory), missing=missing))
            continue
        adapter_port = options.base_port + offset
        if adapter_port == port:
            raise ValueError(f"Studio and {key} share port {port}. Change --port or --base-port.")
        endpoint = f"http://{HOST}:{adapter_port}/step"
        endpoints.extend(["--model-endpoint", endpoint])
        payload = dict(id=key, name=name, version=version, kind="http_external", endpoint=endpoint,
                       timeout_ms=1500, sensors=["camera", "lidar"] if key == "tfv5" else ["camera"])
        cmd = [str(python), "-m", f"tools.adapters.{module}", "--host", HOST, "--port", str(adapter_port),
               "--model-dir", str(directory), "--version", version, "--device", options.device]
        models.append(dict(id=key, port=adapter_port, command=cmd, registration=payload,
                           log=str(LOGS / f"{key}.log")))
    if not models:
        raise ValueError(f"No complete models in {root}. Stage model files or set --models-root / ROADWORLD_MODELS_DIR.")

    # studio.sh consumes these positional switches before forwarding options to drive.sh.
    switches = ("--gsplat", "--sample", "--lab")
    prefix = [flag for flag in switches if flag in forwarded]
    rest = [arg for arg in forwarded if arg not in switches]
    return dict(models=models, skipped=skipped, endpoint_args=endpoints, studio_port=port,
                studio_command=[options.studio, *prefix, *rest, *endpoints])


def check_port(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, port))
        except OSError as error:
            raise RuntimeError(f"{HOST}:{port} unavailable ({error}). Change --base-port or --port.") from error


def listening(port):
    try:
        with socket.create_connection((HOST, port), timeout=0.2):
            return True
    except OSError:
        return False


def adapter_error(model, reason):
    with open(model["log"], "rb") as log:
        log.seek(max(0, os.fstat(log.fileno()).st_size - 4096))
        tail = log.read().decode(errors="replace")
    return RuntimeError(f"{model['id']} {reason}. Log: {model['log']}\n{tail}")


def register(opener, host, payload):
    request = Request(f"http://{host}/api/models/register", json.dumps(payload).encode(),
                      {"Host": host, "Content-Type": "application/json"})
    try:
        with opener.open(request, timeout=5) as response:
            if response.status not in (200, 201):
                raise RuntimeError(f"Unexpected registration status: {response.status}")
    except HTTPError as error:
        with error:
            if error.code != 409:
                raise RuntimeError(f"Cannot register {payload['id']}: {error} {error.read(512)!r}") from error
    print(f"Studio: {payload['id']} registered at {payload['endpoint']}", file=sys.stderr)


def shutdown(children, received):
    # Each launcher owns a separate process group, including any build/worker descendants.
    def send(sig):
        for child in reversed(children):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass

    def wait(seconds):
        deadline = time.monotonic() + seconds
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                break

    if received == signal.SIGINT:
        send(signal.SIGINT)
        wait(0.25)
    send(signal.SIGTERM)
    wait(3)
    send(signal.SIGKILL)  # also cover surviving workers whose parent has exited
    for child in children:
        child.wait()


def supervise(plan):
    for model in plan["models"]:
        check_port(model["port"])
    check_port(plan["studio_port"])
    LOGS.mkdir(parents=True, exist_ok=True)
    children, adapters = [], []
    studio = None
    received = None

    # Only latch the signal here: never interrupt Popen before recording its child.
    def stop(signum, frame):
        nonlocal received
        received = signum

    def check_startup():
        if received:
            raise SystemExit(128 + received)
        for model, child in adapters:
            if child.poll() is not None:
                raise adapter_error(model, f"exited during startup ({child.returncode})")
        if studio is not None and studio.poll() is not None:
            raise RuntimeError(f"Studio exited before registration ({studio.returncode})")

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for model in plan["models"]:
            check_startup()
            print(f"Starting {model['id']} on {HOST}:{model['port']}. Log: {model['log']}", file=sys.stderr)
            with open(model["log"], "wb") as log:
                child = subprocess.Popen(model["command"], cwd=ROOT, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                children.append(child)
            adapters.append((model, child))
        deadline = time.monotonic() + 180
        for model, _ in adapters:
            while not listening(model["port"]):
                check_startup()
                if time.monotonic() >= deadline:
                    raise adapter_error(model, "timed out")
                time.sleep(0.2)

        check_startup()
        studio = subprocess.Popen(plan["studio_command"], cwd=ROOT, start_new_session=True)
        children.append(studio)
        opener = build_opener(ProxyHandler({}))
        host = f"{HOST}:{plan['studio_port']}"
        deadline = time.monotonic() + 180
        while True:
            check_startup()
            try:
                with opener.open(f"http://{host}/api/models", timeout=1) as response:
                    if response.status == 200:
                        break
            except HTTPError as error:
                error.close()
                if error.code < 500:
                    raise
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Timed out waiting for Studio at {host}")
            time.sleep(0.2)
        for model, _ in adapters:
            check_startup()
            register(opener, host, model["registration"])

        while not received and studio.poll() is None:
            for model, child in adapters.copy():
                if child.poll() is not None:
                    print(f"Warning: {model['id']} exited ({child.returncode}). Log: {model['log']}", file=sys.stderr)
                    # Retire the group now. Its PID may be reused during a long Studio session.
                    shutdown([child], None)
                    children.remove(child)
                    adapters.remove((model, child))
            time.sleep(0.5)
        if received:
            return 128 + received
        return studio.returncode if studio.returncode >= 0 else 128 - studio.returncode
    finally:
        shutdown(children, received)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--studio", default="./studio.sh")
    parser.add_argument("--models-root", type=Path, default=os.getenv("ROADWORLD_MODELS_DIR", ROOT / ".artifacts/models"))
    parser.add_argument("--python", type=Path, default=os.getenv("ROADWORLD_ADAPTER_PYTHON", ROOT / ".deps/adapters-env/bin/python"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default=os.getenv("ROADWORLD_MODEL_DEVICE", "cuda"))
    parser.add_argument("--base-port", type=int, default=18901, help="first adapter port (default 18901)")
    parser.add_argument("--dry-run", action="store_true")
    args = list(sys.argv[1:] if argv is None else argv)
    if "--" in args:  # studio.sh users can also supply supervisor options after --with-models
        args.remove("--")
    options, forwarded = parser.parse_known_args(args)
    if "--lab" in forwarded and "--sample" in forwarded:
        parser.error("Choose either --lab or --sample")
    if "--cpu" in forwarded:
        parser.error("CPU 任务相机已停用。去掉 --cpu 后启动 GPU 工作台。")
    if options.device not in ("cuda", "cpu"):
        parser.error("ROADWORLD_MODEL_DEVICE must be cuda or cpu")
    try:
        plan = launch_plan(options, forwarded)
        if options.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        return supervise(plan)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"Studio models: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
