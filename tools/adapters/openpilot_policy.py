"""openpilot paired and recurrent ONNX inference on one front camera. Simulation only."""
from base64 import b64decode
from collections import OrderedDict
import ctypes
from io import BytesIO
from pathlib import Path
import pickle

import numpy as np

if __package__:
    from .common import rgb, serve, speed, track
else:
    from common import rgb, serve, speed, track


def desire_vector(navigation) -> np.ndarray:
    vector = np.zeros(8, np.float32)
    index = {"LEFT": 1, "RIGHT": 2, "CHANGELANELEFT": 3, "CHANGELANERIGHT": 4}.get(
        (navigation or {}).get("command")
    )
    if index is not None:
        vector[index] = 1.0
    return vector


class _Slices(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) != ("builtins", "slice"):
            raise ValueError("unexpected ONNX metadata object")
        return slice


_CUDA_PRELOADED = False


def _preload_cuda():
    import onnxruntime as ort

    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(cuda=True, cudnn=True)
        except Exception:
            try:
                ort.preload_dlls(cuda=True, cudnn=False)
            except Exception:
                pass
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        for so in sorted(torch_lib.glob("libcudnn*.so.9")):
            try:
                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
    except Exception:
        pass
    _CUDA_PRELOADED = True


def _load(path, device):
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        _preload_cuda()
        providers.insert(0, "CUDAExecutionProvider")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    net = ort.InferenceSession(str(path), opts, providers=providers)
    if net.get_providers()[0] != providers[0]:
        raise ValueError("requested inference provider unavailable")
    meta = net.get_modelmeta().custom_metadata_map
    slices = _Slices(BytesIO(b64decode("".join(meta["output_slices"].split()), validate=True))).load()
    if type(slices) is not dict or not all(type(s) is slice for s in slices.values()):
        raise ValueError("invalid output slices")
    return net, slices, meta["model_checkpoint"]


def yuv420(image):
    import cv2

    # loadyuv.cl orders the four luma phases by column, then U and V.
    data = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2YUV_I420)
    y = data[:256]
    return np.stack(
        (y[::2, ::2], y[1::2, ::2], y[::2, 1::2], y[1::2, 1::2], *data[256:].reshape(2, 128, 256))
    )


class OpenPilotPolicy:
    def __init__(self, model_dir, *, device="cpu"):
        root = Path(model_dir)
        combo = root / "big_driving_supercombo.onnx"
        self.recurrent = combo.is_file()
        if self.recurrent:
            self.policy, self.ps, checkpoint = _load(combo, device)
            self.checkpoints = dict(supercombo=checkpoint)
            self.queues = {x.name: x for x in self.policy.get_inputs() if x.name.startswith("state_")}
            if set(self.queues) != {"state_img_q", "state_desire_q", "state_feat_q"}:
                raise ValueError("unsupported supercombo state inputs")
        else:
            self.vision, self.vs, vision_id = _load(root / "driving_vision.onnx", device)
            self.policy, self.ps, policy_id = _load(root / "driving_policy.onnx", device)
            self.checkpoints = dict(vision=vision_id, policy=policy_id)
            names = {x.name for x in self.policy.get_inputs()}
            self.desire = "desire_pulse" if "desire_pulse" in names else "desire"
            if names != {self.desire, "features_buffer", "traffic_convention"}:
                raise ValueError("unsupported openpilot policy inputs")
        self.streams = OrderedDict()
        self.reset()

    def reset(self):
        self.streams.clear()
        self.features_buffer = np.zeros((1, 25, 512), np.float16)
        self.plan = self.action = None

    def step(self, observation, *, session_id=None):
        key = (session_id, observation.get("session_id"), observation.get("run_id"))
        ms = round(observation["time_s"] * 1000)
        v = speed(observation)
        frame = yuv420(rgb(observation, (512, 256)))
        previous = self.streams.pop(key, None)
        history = previous[1] if previous and ms > previous[0] else {}
        if self.recurrent:
            values, state = self._supercombo(frame, history, observation.get("navigation"))
        else:
            values, state = self._paired(frame, history, ms, observation.get("navigation"))
        # Keep one tracker for comparisons. Preserve the raw action head without
        # assuming its four values are Roadworld wheel and pedal commands.
        if "action" in self.ps:
            self.action = values[self.ps["action"]].copy()
        means, _ = values[self.ps["plan"]].reshape(2, 33, 15)
        self.plan = means
        # 625 ms is index 8 in t[i] = 10*(i/32)^2. Use predicted yaw and yaw rate
        # when the exported model has no independent curvature head.
        if "desired_curvature" in self.ps:
            curvature = float(values[self.ps["desired_curvature"]][0])
        else:
            curvature = (2 * float(means[8, 11]) / 0.625 - float(means[0, 14])) / max(v, 2.0)
        accel = float(means[8, 6]) + (float(means[8, 3]) - v) / 2
        # openpilot desired curvature has opposite sign to left-positive wheel steer.
        command = track(-curvature, accel)
        self.streams[key] = (ms, state)
        if len(self.streams) > 32:
            self.streams.popitem(last=False)
        return command

    def _supercombo(self, frame, history, navigation=None):
        if not history:
            history = {
                name: np.zeros(x.shape, np.uint8 if x.type == "tensor(uint8)" else np.float32)
                for name, x in self.queues.items()
            }
        inputs = dict(
            history,
            new_img=np.stack((frame, frame)),
            desire=desire_vector(navigation),
            traffic_convention=np.array([[1, 0]], np.float32),
            action_t=np.full((1, 2), 0.625, np.float32),
        )
        outputs = ["outputs", *("next_" + name for name in self.queues)]
        values, *states = self.policy.run(outputs, inputs)
        return values[0], dict(zip(self.queues, states, strict=True))

    def _paired(self, frame, history, ms, navigation=None):
        # At 10 Hz the 5 Hz context has two phases. Select by clock, not call count.
        old = history.get(ms - 200)
        pair = np.concatenate((old[0] if old else np.zeros_like(frame), frame))[None]
        # No wide calibration or second camera available. Explicit duplicate.
        features = self.vision.run(None, {"img": pair, "big_img": pair})[0][
            :, self.vs["hidden_state"]
        ].copy()
        history[ms] = (frame, features)
        self.features_buffer.fill(0)
        for i in range(25):
            sample = history.get(ms - 200 * i)
            if sample:
                self.features_buffer[0, 24 - i] = sample[1][0]
        desire = np.zeros((1, 25, 8), np.float16)
        if self.desire == "desire_pulse":
            desire[:, -1, :] = desire_vector(navigation)
        else:
            desire[:, :, :] = desire_vector(navigation)
        inputs = {
            self.desire: desire,
            "traffic_convention": np.array([[1, 0]], np.float16),
            "features_buffer": self.features_buffer,
        }
        values = self.policy.run(None, inputs)[0][0].astype(np.float32)
        return values, {
            t: (f if ms - t < 200 else None, h) for t, (f, h) in history.items() if ms - t < 4800
        }

    __call__ = step


if __name__ == "__main__":
    serve(OpenPilotPolicy)
