"""Offline RGB-only completion. The compositor owns the write mask and provenance."""

from dataclasses import dataclass
import importlib.util
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from roadworld.novel_view import _continue

SCHEMA = "roadworld.generative-repair.v1"
WRITABLE_PROVENANCE = (0, 3)
LOCKED_PROVENANCE = (1, 2, 4)
COMPLETION_CODE = 3
VALID_PROVENANCE = (0, 1, 2, 3, 4)


def _check_rgb(rgb, shape=None):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or not rgb.size
        or rgb.dtype != np.uint8
        or (shape is not None and rgb.shape != shape)
    ):
        raise ValueError("expected matching non-empty HxWx3 uint8 RGB")


def _check_prov(prov, shape):
    if (
        not isinstance(prov, np.ndarray)
        or prov.shape != shape
        or prov.dtype != np.uint8
        or prov.max() > VALID_PROVENANCE[-1]
    ):
        raise ValueError("expected matching HxW uint8 provenance in 0..4")


def _check_mask(mask, shape):
    if not isinstance(mask, np.ndarray) or mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError("expected matching HxW bool mask")


def verify_provenance_lock(
    before_rgb, after_rgb, before_prov, after_prov, *, allowed_write=WRITABLE_PROVENANCE, mask=None
) -> dict:
    """Reconstruct authority from the original codes. A mask can only narrow it."""
    _check_rgb(before_rgb)
    _check_rgb(after_rgb, before_rgb.shape)
    shape = before_rgb.shape[:2]
    _check_prov(before_prov, shape)
    _check_prov(after_prov, shape)
    if not set(allowed_write).issubset(WRITABLE_PROVENANCE):
        raise ValueError("allowed_write cannot unlock measured or actor pixels")
    writable = np.isin(before_prov, allowed_write)
    if mask is not None:
        _check_mask(mask, shape)
        writable &= mask
    locked = ~writable
    diff = np.abs(after_rgb.astype(np.int16) - before_rgb).max(axis=-1)
    rgb_changed = diff != 0
    prov_changed = after_prov != before_prov
    illegal = (rgb_changed | prov_changed) & (locked | (after_prov != COMPLETION_CODE))
    return dict(
        ok=not illegal.any(),
        locked_pixels=int(locked.sum()),
        locked_changed_rgb=int((locked & rgb_changed).sum()),
        locked_changed_prov=int((locked & prov_changed).sum()),
        writable_pixels=int(writable.sum()),
        writable_changed_rgb=int((writable & rgb_changed).sum()),
        illegal_writes=int(illegal.sum()),
        max_locked_abs_diff=int(diff[locked].max(initial=0)),
    )


@dataclass(frozen=True)
class RepairResult:
    rgb: np.ndarray
    provenance: np.ndarray
    writable_mask: np.ndarray
    changed_mask: np.ndarray
    backend: str
    license_notice: str | None
    audit: dict


class RepairBackend(Protocol):
    name: str
    license_notice: str | None

    def predict(
        self, rgb: np.ndarray, writable_mask: np.ndarray, *, reference_rgb: np.ndarray | None = None, **kwargs
    ) -> np.ndarray: ...


class PushPullBackend:
    name = "pushpull"
    license_notice = None

    def predict(self, rgb, writable_mask, *, reference_rgb=None, **kwargs):
        return _continue(rgb, ~writable_mask)


@dataclass
class TeleaBackend:
    radius: float = 3.0
    name = "telea"
    license_notice = None

    def predict(self, rgb, writable_mask, *, reference_rgb=None, **kwargs):
        return cv2.inpaint(rgb, writable_mask.astype(np.uint8) * 255, self.radius, cv2.INPAINT_TELEA)


def _inward_ramp(mask, radius):
    # First writable pixel is distance one. Smoothstep reaches full weight
    # beyond the boundary band. A full-frame hole has no boundary.
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("boundary width must be finite and positive")
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if radius <= 1:
        return (distance > radius).astype(np.float32)
    t = np.clip((distance - 1) / (radius - 1), 0, 1)
    return t * t * (3 - 2 * t)


def _blend(edge, interior, weight):
    return np.rint(edge + (interior.astype(np.float32) - edge) * weight[:, None]).astype(np.uint8)


@dataclass
class HybridBoundaryBackend:
    # Boundary band and Telea neighbourhood are independent.
    radius: float = 4.0
    name = "hybrid_pushpull_telea"
    license_notice = None

    def predict(self, rgb, writable_mask, *, reference_rgb=None, **kwargs):
        weight = _inward_ramp(writable_mask, self.radius)
        band = writable_mask & (weight < 1)
        out = PushPullBackend().predict(rgb, writable_mask)
        if band.any():
            telea = TeleaBackend().predict(rgb, writable_mask)
            out[band] = _blend(telea[band], out[band], weight[band])
        return out


@dataclass
class DifixRefBackend:
    """Load only a trusted, locally staged Difix checkout, including its Python code."""

    model_dir: str | Path | None = None
    device: str = "cuda"
    dtype: str = "float16"
    prompt: str = "remove degradation"
    timestep: int = 199
    pre_fill: str | None = "pushpull"
    max_side: int | None = None
    name = "difix_ref"
    license_notice = "NVIDIA non-commercial / R&D license (nvidia/difix_ref; SD-Turbo terms)"
    _pipe = None

    def load(self):
        if self._pipe is not None:
            return self._pipe
        if not self.model_dir:
            raise FileNotFoundError("difix_ref needs model_dir pointing to local nvidia/difix_ref weights")
        directory = Path(self.model_dir).expanduser().resolve()
        source = directory / "pipeline_difix.py"
        if not source.is_file():
            raise FileNotFoundError(f"missing local Difix pipeline: {source}")
        try:
            import torch

            spec = importlib.util.spec_from_file_location("pipeline_difix", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            pipe = module.DifixPipeline.from_pretrained(
                str(directory),
                local_files_only=True,
                trust_remote_code=True,
                torch_dtype=getattr(torch, self.dtype),
            )
            pipe.to(self.device)
        except ImportError as exc:
            raise RuntimeError(
                f"difix_ref requires compatible torch, diffusers and transformers: {exc}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"cannot load local difix_ref weights at {directory}: {exc}") from exc
        self._pipe = pipe
        return pipe

    def predict(self, rgb, writable_mask, *, reference_rgb=None, seed=None, **kwargs):
        pipe = self.load()
        h, w = rgb.shape[:2]
        if self.pre_fill == "pushpull":
            holes = writable_mask & (rgb == 0).all(axis=-1)
            if holes.any():
                rgb = PushPullBackend().predict(rgb, holes)
        elif self.pre_fill not in (None, "none"):
            raise ValueError("pre_fill must be pushpull or None")

        scale = 1.0
        if self.max_side is not None:
            if self.max_side < 8:
                raise ValueError("max_side must be at least 8")
            scale = min(1.0, (self.max_side // 8 * 8) / max(h, w))
        width, height = max(1, round(w * scale)), max(1, round(h * scale))

        def prepare(array):
            if array.shape[:2] != (height, width):
                array = cv2.resize(array, (width, height), interpolation=cv2.INTER_AREA)
            padded = cv2.copyMakeBorder(array, 0, -height % 8, 0, -width % 8, cv2.BORDER_REPLICATE)
            return Image.fromarray(padded)

        image = prepare(rgb)
        ref = prepare(reference_rgb) if reference_rgb is not None else None
        options = {}
        if seed is not None:
            # Match VAE sampling across aligned, blank and shifted comparisons.
            import torch

            options["generator"] = torch.Generator(device=self.device).manual_seed(seed)
        prediction = (
            pipe(
                prompt=self.prompt,
                image=image,
                ref_image=ref,
                num_inference_steps=1,
                timesteps=[self.timestep],
                guidance_scale=0.0,
                **options,
            )
            .images[0]
            .convert("RGB")
        )
        if prediction.size != image.size:
            raise RuntimeError(f"unexpected Difix output size: {prediction.size}, expected {image.size}")
        cropped = prediction.crop((0, 0, width, height))
        if scale < 1:
            cropped = cropped.resize((w, h), Image.Resampling.BICUBIC)
        return np.array(cropped)


BACKENDS = {cls.name: cls for cls in (PushPullBackend, TeleaBackend, HybridBoundaryBackend, DifixRefBackend)}


def get_backend(name, **kwargs) -> RepairBackend:
    if name not in BACKENDS:
        raise ValueError(f"unknown repair backend {name!r}, choose from {', '.join(BACKENDS)}")
    return BACKENDS[name](**kwargs)


def apply_repair(
    rgb, provenance, backend: RepairBackend, *, reference_rgb=None, mask=None, feather_px=0, **backend_kwargs
) -> RepairResult:
    _check_rgb(rgb)
    _check_prov(provenance, rgb.shape[:2])
    if reference_rgb is not None:
        _check_rgb(reference_rgb)
    if not np.isfinite(feather_px) or feather_px < 0:
        raise ValueError("feather_px must be finite and nonnegative")
    writable = np.isin(provenance, WRITABLE_PROVENANCE)
    if mask is not None:
        _check_mask(mask, provenance.shape)
        writable &= mask
    out, codes = rgb.copy(), provenance.copy()
    if writable.any():
        pred = backend.predict(
            rgb.copy(),
            writable.copy(),
            reference_rgb=None if reference_rgb is None else reference_rgb.copy(),
            **backend_kwargs,
        )
        _check_rgb(pred, rgb.shape)
        out[writable] = pred[writable]
        if feather_px > 0:
            weight = _inward_ramp(writable, feather_px + 1)
            band = writable & (weight < 1)
            if band.any():
                edge = PushPullBackend().predict(rgb, writable)
                out[band] = _blend(edge[band], pred[band], weight[band])
        codes[writable] = COMPLETION_CODE
    audit = verify_provenance_lock(rgb, out, provenance, codes, mask=mask)
    if not audit["ok"]:
        raise RuntimeError(f"repair violated pixel provenance lock: {audit}")
    return RepairResult(
        out, codes, writable, (out != rgb).any(axis=-1), backend.name, backend.license_notice, audit
    )


def psnr_from_mse(mse):
    return 99.0 if mse == 0 else min(99.0, float(10 * np.log10(255**2 / mse)))


def _ssim(rgb, reference, mask):
    """Gaussian RGB SSIM on the bounding box, sampling only writable centres."""
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    box = np.s_[y : y + h, x : x + w]
    a, b = rgb[box].astype(np.float64), reference[box].astype(np.float64)

    def mean(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    ma, mb = mean(a), mean(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    luminance = (2 * ma * mb + c1) / (ma**2 + mb**2 + c1)
    structure = (2 * (mean(a * b) - ma * mb) + c2) / (mean(a * a) - ma**2 + mean(b * b) - mb**2 + c2)
    return float(np.clip((luminance * structure)[mask[box]].mean(), -1, 1))


def _gradients(images, inside, outside):
    """Count each horizontal or vertical crossing once, regardless of orientation."""
    sums = np.zeros(3, dtype=np.float64)
    pairs = 0
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        crossing = (inside[a] & outside[b]) | (outside[a] & inside[b])
        pairs += int(crossing.sum())
        for i, rgb in enumerate(images):
            sums[i] += np.abs(rgb[a][crossing].astype(np.int16) - rgb[b][crossing]).sum()
    before, after, reference = (sums / (3 * pairs)).tolist() if pairs else (None, None, None)
    return dict(
        border_pixels=pairs, before_grad_mean=before, after_grad_mean=after, reference_grad_mean=reference
    )


def evaluate_repair(before_rgb, result, reference_rgb, *, before_prov, eval_mask=None) -> dict:
    """Restrict error scoring without weakening or moving the actual lock boundary."""
    _check_rgb(before_rgb)
    _check_rgb(reference_rgb, before_rgb.shape)
    writable = result.writable_mask
    _check_mask(writable, before_rgb.shape[:2])
    audit = verify_provenance_lock(before_rgb, result.rgb, before_prov, result.provenance, mask=writable)
    if audit["writable_pixels"] != int(writable.sum()):
        raise ValueError("result claims write permission over locked codes")
    score = writable
    if eval_mask is not None:
        _check_mask(eval_mask, writable.shape)
        score = writable & eval_mask
    metrics = dict(pixels=int(score.sum()), mae=None, rmse=None, psnr=None, ssim=None)
    if score.any():
        error = result.rgb[score].astype(np.float64) - reference_rgb[score]
        mse = float(np.mean(error**2))
        metrics.update(
            mae=float(np.mean(np.abs(error))),
            rmse=float(np.sqrt(mse)),
            psnr=psnr_from_mse(mse),
            ssim=_ssim(result.rgb, reference_rgb, score),
        )
    locked = dict(
        pixels=audit["locked_pixels"],
        changed_rgb=audit["locked_changed_rgb"],
        changed_prov=audit["locked_changed_prov"],
        max_abs_diff=audit["max_locked_abs_diff"],
    )
    images = before_rgb, result.rgb, reference_rgb
    report = dict(writable=metrics, locked=locked, seam=_gradients(images, writable, ~writable))
    actors = before_prov == 4
    if actors.any():
        report["actor_boundary"] = dict(
            pixels=int(actors.sum()),
            changed_rgb=int((before_rgb[actors] != result.rgb[actors]).any(axis=-1).sum()),
            **_gradients(images, writable, actors),
        )
    return report


def select_pseudo_views(
    frames, *, min_hole_fraction=0.01, max_hole_fraction=0.65, min_baseline_m=0.5, max_views=24
) -> list[int]:
    """Return input indices in order. baseline_m is distance to the nearest source view."""
    selected = []
    for i, frame in enumerate(frames):
        if len(selected) >= max_views:
            break
        fraction, baseline = frame["hole_fraction"], frame["baseline_m"]
        if (
            min_hole_fraction <= fraction <= max_hole_fraction
            and np.isfinite(baseline)
            and baseline >= min_baseline_m
        ):
            selected.append(i)
    return selected
