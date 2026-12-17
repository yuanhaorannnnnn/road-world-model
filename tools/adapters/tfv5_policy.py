"""Inference-only SimonGer TFv5 all_towns. No CARLA, training heads or downloads."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .common import rgb, serve, speed, track
else:
    from common import rgb, serve, speed, track


def command_onehot(navigation) -> list[float]:
    commands = ("LEFT", "RIGHT", "STRAIGHT", "LANEFOLLOW", "CHANGELANELEFT", "CHANGELANERIGHT")
    command = (navigation or {}).get("command", "LANEFOLLOW")
    return [float(command == name) for name in commands]


def target_point_carla(navigation, default_x) -> list[float]:
    target = (navigation or {}).get("target_point_m")
    if target is None:
        return [float(default_x), 0.0]
    return [float(target[0]), -float(target[1])]


def histogram(scan, c):
    """Roadworld polar preview -> CARLA vehicle axes (+y right), low/high bins."""
    if scan is None:
        return np.zeros((2, c.lidar_resolution_height, c.lidar_resolution_width), np.float32)
    hit = np.asarray(scan["status"]) == "hit"
    r, a, e = (np.asarray(scan[k], dtype=float)[hit] for k in ("ranges_m", "azimuth_rad", "elevation_rad"))
    z = 1.95 + r * np.sin(e)
    xy = np.stack((np.cos(a), -np.sin(a)), axis=1) * (r * np.cos(e))[:, None]
    low = z <= c.lidar_split_height

    def plane(mask):
        counts = np.histogram2d(
            *xy[mask & (z < c.max_height_lidar)].T,
            bins=(c.lidar_resolution_width, c.lidar_resolution_height),
            range=((c.min_x, c.max_x), (c.min_y, c.max_y)),
        )[0]
        return np.minimum(counts.T / c.hist_max_per_pixel, 1.0)

    return np.stack((plane(low), plane(~low))).astype(np.float32)


def position(x):
    _, d, h, w = x.shape
    scale = 10000 ** (torch.arange(0, d // 2, 2, device=x.device, dtype=x.dtype) * 2 / d)
    grid = torch.ones((1, h, w), device=x.device)

    def encode(axis, n):
        angle = (grid.cumsum(axis) / (n + 1e-6) * math.tau).unsqueeze(-1) / scale
        return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(-2)

    return torch.cat((encode(1, h), encode(2, w)), dim=-1).permute(0, 3, 1, 2)


class Planner(nn.Module):
    """Single-frame RegNet variant of carla_garage/team_code/{transfuser,model}.py."""

    def __init__(self, c, state):
        import timm

        super().__init__()
        self.c = c
        self.image_shape = (c.img_vert_anchors, c.img_horz_anchors)
        self.scan_shape = (c.lidar_vert_anchors, c.lidar_horz_anchors)

        # Match only the inference graph. Require *every* weight on its path.
        def load(name, module):
            prefix = name + "."
            module.load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}, strict=True
            )
            return module

        def encoder(name, architecture, channels):
            return load(
                "backbone." + name,
                timm.create_model(architecture, features_only=True, in_chans=channels, pretrained=False),
            )

        self.image = encoder("image_encoder", c.image_architecture, 3)
        self.scan = encoder("lidar_encoder", c.lidar_architecture, 1 + int(c.use_ground_plane))
        # Keep checkpoint names for the four fusion stages.
        self.fusion = nn.ParameterDict(
            {
                k.replace(".", "_"): v
                for k, v in state.items()
                if k.startswith(
                    (
                        "backbone.transformers.",
                        "backbone.img_channel_to_lidar.",
                        "backbone.lidar_channel_to_img.",
                    )
                )
            }
        )
        d = c.gru_input_size
        self.change = load("change_channel", nn.Conv2d(self.scan.feature_info.channels()[-1], d, 1))
        self.velocity = load("velocity_normalization", nn.BatchNorm1d(1, affine=False))
        self.extra = load(
            "extra_sensor_encoder",
            nn.Sequential(nn.Linear(7, 128), nn.ReLU(), nn.Linear(128, d), nn.ReLU()),
        )
        self.register_buffer("extra_pos", state["extra_sensor_pos_embed"])
        self.register_buffer("queries", state["checkpoint_query"])
        decoder = nn.TransformerDecoderLayer(d, c.num_decoder_heads, batch_first=True, activation=nn.GELU())
        self.join = load(
            "join", nn.TransformerDecoder(decoder, c.num_transformer_decoder_layers, nn.LayerNorm(d))
        )
        self.speed = load(
            "target_speed_network",
            nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, len(c.target_speeds))),
        )
        self.origin = load("checkpoint_decoder.encoder", nn.Linear(2, c.gru_hidden_size))
        self.gru = load("checkpoint_decoder.gru", nn.GRU(d, c.gru_hidden_size, batch_first=True))
        self.delta = load("checkpoint_decoder.decoder", nn.Linear(c.gru_hidden_size, 2))

    def fuse(self, i, image, scan):
        def param(name):
            return self.fusion[("backbone." + name).replace(".", "_")]

        def conv(x, layer):
            return F.conv2d(x, param(f"{layer}.{i}.weight"), param(f"{layer}.{i}.bias"))

        prefix = f"transformers.{i}."

        def affine(op, x, name):
            return op(x, param(prefix + name + ".weight"), param(prefix + name + ".bias"))

        def norm(x, name):
            return affine(lambda t, w, b: F.layer_norm(t, t.shape[-1:], w, b), x, name)

        a = F.adaptive_avg_pool2d(image, self.image_shape)
        b = conv(F.adaptive_avg_pool2d(scan, self.scan_shape), "lidar_channel_to_img")
        n = a.size(2) * a.size(3)
        x = torch.cat((a.flatten(2), b.flatten(2)), 2).transpose(1, 2).contiguous() + param(
            prefix + "pos_emb"
        )
        for j in range(self.c.n_layer):
            block = f"blocks.{j}."
            qkv = norm(x, block + "ln1")

            def head(key):
                proj = affine(F.linear, qkv, block + "attn." + key)
                return proj.unflatten(-1, (self.c.n_head, -1)).transpose(1, 2)

            att = F.scaled_dot_product_attention(head("query"), head("key"), head("value"))
            x = x + affine(F.linear, att.transpose(1, 2).flatten(2), block + "attn.proj")
            hidden = affine(F.linear, norm(x, block + "ln2"), block + "mlp.0")
            x = x + affine(F.linear, F.relu(hidden), block + "mlp.2")
        y = norm(x, "ln_f").transpose(1, 2)

        def residual(base, t):
            return base + F.interpolate(t, size=base.shape[-2:], mode="bilinear", align_corners=False)

        return (
            residual(image, y[:, :, :n].reshape_as(a).contiguous()),
            residual(scan, conv(y[:, :, n:].reshape_as(b).contiguous(), "img_channel_to_lidar")),
        )

    def forward(self, image, scan, v, command=None, target_point=None):
        mean = image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        image = self.image.stem((image / 255 - mean) / std)
        scan = self.scan.stem(scan)
        for i in range(4):
            stage = f"s{i+1}"
            image, scan = self.fuse(i, self.image[stage](image), self.scan[stage](scan))
        x = self.change(scan)
        features = (x + position(x)).flatten(2)
        if command is None:
            command = command_onehot(None)
        if target_point is None:
            target_point = target_point_carla(None, self.c.tf_first_checkpoint_distance)
        extra = self.extra(torch.cat((self.velocity(v), v.new_tensor([command])), 1)) + self.extra_pos
        memory = torch.cat((features, extra.unsqueeze(-1)), 2).transpose(1, 2)
        tokens = self.join(self.queries, memory)
        initial = self.origin(v.new_tensor([target_point])).unsqueeze(0)
        points, _ = self.gru(tokens[:, :-1], initial)
        return self.delta(points).cumsum(1), self.speed(tokens[:, -1])


class TFv5Policy:
    def __init__(self, model_dir, *, device="cpu"):
        root = Path(model_dir)
        self.c = SimpleNamespace(**json.loads((root / "config.json").read_bytes()))
        self.device = device
        state = torch.load(root / "model_0030_0.pth", map_location="cpu", weights_only=True)
        self.net = Planner(self.c, state).eval().to(device)

    @torch.inference_mode()
    def step(self, observation, *, session_id=None):
        c = self.c
        v = speed(observation)
        frame = rgb(observation, (c.camera_width, c.camera_height))
        left = (c.camera_width - c.cropped_width) // 2
        image = np.array(frame.crop((left, 0, left + c.cropped_width, c.cropped_height)))
        bev = histogram(observation["lidar"], c)
        navigation = observation.get("navigation")
        points, logits = self.net(
            torch.as_tensor(image, device=self.device, dtype=torch.float32)
            .permute(2, 0, 1)[None]
            .contiguous(),
            torch.as_tensor(bev if c.use_ground_plane else bev[1:], device=self.device)[None],
            torch.tensor([[v]], device=self.device),
            command=command_onehot(navigation),
            target_point=target_point_carla(navigation, c.tf_first_checkpoint_distance),
        )
        self.checkpoints = points[0].cpu().numpy()
        self.target_speed = float(logits[0].softmax(0).cpu().numpy() @ np.array(c.target_speeds))
        x, y = map(float, self.checkpoints[2])
        # Pure pursuit of checkpoint 3. CARLA right becomes Roadworld left.
        return track(-2 * y / max(x * x + y * y, 1.0), (self.target_speed - v) / 2)

    __call__ = step


if __name__ == "__main__":
    serve(TFv5Policy)
