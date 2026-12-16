"""Optional single-process 3D Gaussian optimisation for a calibrated road.

Use this module from the isolated training worker. Runtime loading does not
depend on optimizer classes. Training files are never accepted over HTTP.
"""

from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache
import json
from math import cos, pi
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from .photographs import COLOR_ONLY, exposure, inspect_source, seeds, verify_source
from .appearance import SKY, STATIC
from .scene import file_sha256

SH_ZERO = 0.28209479177387814
METHOD = "roadworld.surface-splat.v3"
DIRECT_METHOD = "roadworld.surface-splat.torch-sky.v1"


class FitPaused(Exception):
    """The last completed optimizer step has been saved."""


@contextmanager
def atomic(path):
    path = Path(path)
    pending = path.with_name("." + path.name + "-" + uuid4().hex)
    try:
        yield pending
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def save_json(path, value):
    with atomic(path) as pending:
        pending.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def _to_device(array):
    import torch

    return torch.tensor(array, device="cuda", dtype=torch.float32)


def _sky_color(cam):
    sums = np.zeros(3, dtype=np.float64)
    size = 0
    for i, view in enumerate(cam.views):
        rgb = cam.pixels[i, : view["height"] : 8, ::8]
        sky = cam.layers[i, : view["height"] : 8, ::8] == SKY
        sums += rgb[sky].sum(0)
        size += int(sky.sum())
    return sums / max(size, 1) / 255.0 if size else None


def _initialize(cam, recipe, notify):
    import torch

    surface = seeds(cam, recipe, notify)
    center = _to_device(surface["xyz"])
    scale = _to_device(surface["scale"]).log()
    n = len(center)
    model = dict(
        xyz=center.clone(),
        scaling=scale.clone(),
        rotation=_to_device(surface["rotation"]),
        opacity=center.new_full((n, 1), 1.5),
        feature_dc=(_to_device(surface["color"])[:, None, :] - 0.5) / SH_ZERO,
        feature_rest=center.new_zeros((n, (recipe.degree + 1) ** 2 - 1, 3)),
    )
    sky = _sky_color(cam)
    if sky is not None:
        side = max(64, min(512, recipe.width // 2))
        model["sky"] = torch.logit(_to_device(sky), eps=0.02).expand(6, side, side, 3).contiguous()
    return model, center, scale


def _observation(cam, i, width, has_sky):
    import torch

    rgb, layer, depth, k = exposure(cam, i, width)
    h, w = layer.shape
    static = _to_device(layer == STATIC)
    sky = _to_device(layer == SKY)
    # Dynamic, unsupported and partially masked borders have zero loss weight.
    weak = _to_device(layer == COLOR_ONLY)
    observed = static + sky + (0.55 * weak if has_sky else 0.0)
    observed = observed / observed.sum().clamp_min(1)
    pose = cam.poses[i]
    rays = None
    if has_sky:
        op = _to_device(pose[:3, :3] @ np.linalg.inv(k))
        u, v = torch.meshgrid(
            torch.arange(w, device="cuda", dtype=torch.float32) + 0.5,
            torch.arange(h, device="cuda", dtype=torch.float32) + 0.5,
            indexing="xy",
        )
        rays = (torch.stack([u, v, torch.ones_like(u)], -1) @ op.T).contiguous()
    return (
        _to_device(rgb) / 255.0,
        static,
        weak,
        observed,
        _to_device(np.where(layer == STATIC, depth, 1)),
        _to_device(np.linalg.inv(pose))[None],
        _to_device(k)[None],
        rays,
    )


def _forward(model, observation, degree, *, direct=False):
    import torch
    from gsplat.rendering import rasterization

    target, static, weak, weight, z, view, k, rays = observation
    h, w = static.shape
    sh = torch.cat([model["feature_dc"], model["feature_rest"]], dim=1)
    image, coverage, _ = rasterization(
        model["xyz"],
        model["rotation"],
        model["scaling"].exp(),
        model["opacity"][:, 0].sigmoid(),
        sh,
        view,
        k,
        w,
        h,
        near_plane=0.1,
        far_plane=1000.0,
        packed=False,
        sh_degree=degree,
        render_mode="RGB+ED",
        rasterize_mode="classic",
    )
    rgb = image[0, :, :, :3]
    alpha = coverage[0, :, :, 0]
    if "sky" in model:
        if direct:
            from .gsplat_camera import cube_faces, sample_sky

            sky = sample_sky(cube_faces(model["sky"].sigmoid()), rays)
        else:
            import nvdiffrast.torch as dr

            sky = dr.texture(
                model["sky"][None].sigmoid(), rays[None], filter_mode="linear", boundary_mode="cube"
            )[0]
        rgb = rgb + (1 - alpha[:, :, None]) * sky
        # A colour-only observation supervises only the directional backdrop.
        # Its hypothetical distance must not place a foreground object.
        rgb = torch.where(weak[:, :, None].bool(), sky, rgb)
    # Optical z from measured support is a soft prior, never a new label in a hole.
    depth = torch.abs(image[0, :, :, 3] - z) / z.clamp_min(0.5)
    color = (rgb - target).abs().mean(2)
    residual = (alpha - static).abs() * (1 - weak)
    errors = torch.stack((color, residual, static * depth.clamp(max=0.5)), dim=0)
    mae, opacity, optical = (errors * weight).sum((1, 2))
    return mae + 0.09 * opacity + 0.14 * optical, torch.stack((mae, opacity, optical))


def _optimize_setup(model):
    import torch

    rates = dict(
        xyz=0.0015,
        scaling=0.014,
        rotation=0.002,
        opacity=0.042,
        feature_dc=0.023,
        feature_rest=0.003,
        sky=0.034,
    )
    groups = []
    for name, tensor in model.items():
        if tensor.numel():
            tensor.requires_grad_(True)
            groups.append(dict(params=[tensor], lr=rates[name], base=rates[name], name=name))
    return torch.optim.Adam(groups, eps=1.0e-12, fused=True)


def _bound(model, center, initial):
    import torch

    # Keep visual refinement local to the sampled metric geometry.
    with torch.no_grad():
        delta = initial[:, :1].exp() * 0.85
        model["xyz"].clamp_(center - delta, center + delta)
        model["scaling"].clamp_(initial - 1.6, initial + 1.0)
        model["opacity"].clamp_(-8, 8)
        model["rotation"].copy_(torch.nn.functional.normalize(model["rotation"], dim=1))


def _export(model, out):
    import torch
    from .gaussian import background_state

    state = {k: v.detach().cpu().contiguous() for k, v in model.items() if k != "sky"}
    state["semantic"] = state["xyz"].new_empty((len(state["xyz"]), 0))
    fitted = {"background": state}
    if "sky" in model:
        fitted["sky_cubemap"] = {"params": {"sky_cube_map": model["sky"].detach().cpu()}}
    with atomic(out) as pending:
        torch.save(fitted, pending)
        background_state(pending, "street_crafter")


def _order(views, seed, steps):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(views) for _ in range((steps + views - 1) // views)])[:steps]


def train(
    package,
    directory,
    output,
    recipe,
    *,
    resume=False,
    notify=lambda *args: None,
    paused=lambda: False,
    duty=0.25,
    memory_fraction=0.23,
    checkpoint_every=400,
    direct=False,
):
    """Fit locally from versioned observations. Resume requires the identical recipe and all input hashes."""
    import cv2
    import torch

    if (
        not 0 < duty <= 1
        or not 0 < memory_fraction <= 1
        or type(checkpoint_every) is not int
        or checkpoint_every < 1
    ):
        raise ValueError("check GPU budget and checkpoint interval")
    if not torch.cuda.is_available():
        raise RuntimeError("3D Gaussian fitting requires CUDA")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    torch.manual_seed(recipe.seed)
    output = Path(output)
    resume_file = output / "resume.pt"
    result = output / "background.pt"
    if result.exists() or (output / "fit.json").exists():
        raise FileExistsError("completed output is immutable")
    if resume:
        if not resume_file.is_file():
            raise FileNotFoundError("no saved optimizer state")
    else:
        output.mkdir(parents=True, exist_ok=False)
    notify("verify", 0, 1)
    cam, source = inspect_source(package, directory)
    # Sky sampling differs at cube edges. A paused state cannot migrate to
    # another optimizer objective merely because the next environment differs.
    identity = dict(method=DIRECT_METHOD if direct else METHOD, recipe=asdict(recipe), source=source)
    notify("verify", 1, 1)
    start = time.monotonic()
    curve = []
    step = 0
    if resume:
        saved = torch.load(resume_file, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("resume needs identical calibration, observations, world and recipe")
        step = saved["step"]
        curve = saved["curve"]
        model = {k: t.detach().cuda() for k, t in saved["parameters"].items()}
        center, scale = saved["center"].cuda(), saved["scale"].cuda()
        optimizer = _optimize_setup(model)
        optimizer.load_state_dict(saved["optimizer"])
        del saved
    else:
        save_json(output / "request.json", identity)
        model, center, scale = _initialize(cam, recipe, notify)
        optimizer = _optimize_setup(model)

    def checkpoint():
        with atomic(resume_file) as p:
            torch.save(
                dict(
                    identity=identity,
                    parameters=model,
                    center=center,
                    scale=scale,
                    optimizer=optimizer.state_dict(),
                    step=step,
                    curve=curve,
                ),
                p,
            )

    order = _order(len(cam.views), recipe.seed, recipe.steps)
    cache_size = min(len(cam.views), max(1, int(256 * 2**20 / (recipe.width**2 * 42))))
    observe = lru_cache(maxsize=cache_size)(
        lambda index, width: _observation(cam, index, width, "sky" in model)
    )
    notify("fit", step, recipe.steps)
    interval = max(1, min(25, recipe.steps // 20))
    try:
        while step < recipe.steps:
            if paused():
                checkpoint()
                raise FitPaused()
            width = min(cam.layers.shape[2], recipe.width)
            if step < recipe.steps // 4:
                width = max(96, width // 2)
            observation = observe(int(order[step]), width)
            tick = time.monotonic()
            for group in optimizer.param_groups:
                group["lr"] = group["base"] * (0.16 + 0.84 * (0.5 + 0.5 * cos(pi * step / recipe.steps)))
            optimizer.zero_grad(set_to_none=True)
            loss, series = _forward(model, observation, recipe.degree, direct=direct)
            loss.backward()
            optimizer.step()
            _bound(model, center, scale)
            torch.cuda.synchronize()
            step += 1
            if step == 1 or step % interval == 0 or step == recipe.steps:
                errors = series.detach().cpu().tolist()
                if not np.isfinite(errors).all():
                    raise ValueError("nonfinite training loss")
                curve.append(
                    dict(
                        step=step,
                        frame=cam.views[int(order[step - 1])]["frame"],
                        width=width,
                        mae=errors[0] * 255,
                        opacity=errors[1],
                        relative_z_clipped=errors[2],
                    )
                )
                notify("fit", step, recipe.steps)
            # Synchronous batches put an upper bound on occupied time for this job.
            # This is a cooperative duty budget, not a machine-wide GPU reservation.
            time.sleep(min(2.0, (time.monotonic() - tick) * (1 / duty - 1)))
            if step % checkpoint_every == 0 and step < recipe.steps:
                checkpoint()
    finally:
        observe.cache_clear()
    notify("export", 0, 1)
    verify_source(package, cam, source)
    _export(model, result)
    binding = dict(
        schema="roadworld.gaussian-binding.v1",
        world=source["world"],
        version=source["version"],
        checkpoint_sha256=file_sha256(result),
        checkpoint_format="street_crafter",
        world_from_gaussian=np.eye(4).tolist(),
        basis="Surface-seeded fit in calibrated world coordinates",
    )
    save_json(output / "binding.json", binding)
    import gsplat

    report = dict(
        schema="roadworld.fit.v1",
        **identity,
        curve=curve,
        primitives=len(center),
        sky="learned" if "sky" in model else "absent",
        checkpoint_sha256=binding["checkpoint_sha256"],
        environment=dict(
            torch=str(torch.__version__),
            gsplat=str(gsplat.__version__),
            cuda=str(torch.version.cuda),
            device=torch.cuda.get_device_name(0),
        ),
        segment=dict(
            seconds=time.monotonic() - start,
            resumed=resume,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            duty=duty,
            memory_fraction=memory_fraction,
        ),
    )
    save_json(output / "fit.json", report)
    resume_file.unlink(missing_ok=True)
    notify("export", 1, 1)
    return report
