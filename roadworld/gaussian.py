"""CPU checks shared by registration and background preview export."""

from math import isqrt


def background_state(path, encoding):
    """Read a trusted local inference package without importing a CUDA renderer."""
    import torch

    if encoding not in ("street_gaussians", "street_crafter"):
        raise ValueError("unsupported Gaussian checkpoint format")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "sky" in state or not isinstance(state.get("background"), dict):
        raise ValueError("expected background and optional sky cubemap")
    background = state["background"]

    def checked(name, value, *shape):
        if (
            not torch.is_tensor(value)
            or value.dtype != torch.float32
            or value.ndim != len(shape)
            or any(n is not None and n != actual for n, actual in zip(shape, value.shape))
            or not torch.isfinite(value).all().item()
        ):
            raise ValueError("invalid Gaussian tensor: " + name)
        return value

    xyz = checked("xyz", background.get("xyz"), None, 3)
    n = len(xyz)
    if not n:
        raise ValueError("empty Gaussian background")
    checked("feature_dc", background.get("feature_dc"), n, 1, 3)
    coeffs = 1 + checked("feature_rest", background.get("feature_rest"), n, None, 3).shape[1]
    if isqrt(coeffs) ** 2 != coeffs or coeffs > 16:
        raise ValueError("expected spherical harmonic degree 0 through 3")
    checked("opacity", background.get("opacity"), n, 1)
    checked("semantic", background.get("semantic"), n, None)
    scale = checked("scaling", background.get("scaling"), n, 3).exp()
    if not torch.isfinite(scale).all().item() or torch.any(scale <= 0).item():
        raise ValueError("invalid Gaussian scale")
    rotation = checked("rotation", background.get("rotation"), n, 4)
    norms = torch.linalg.vector_norm(rotation, dim=1)
    if torch.any(norms <= 0).item() or not torch.isfinite(norms).all().item():
        raise ValueError("invalid Gaussian orientation")
    if "sky_cubemap" in state:
        cube = state["sky_cubemap"].get("params", {}).get("sky_cube_map")
        checked("sky_cube_map", cube, 6, None, None, 3)
        if cube.shape[1] != cube.shape[2] or not cube.shape[1]:
            raise ValueError("expected six square sky faces")
    return state


def export_field(state, folder, encoding):
    """Export the full static PLY and the exact LDR cube used by both runtimes."""
    import numpy as np
    from PIL import Image
    from plyfile import PlyData, PlyElement

    bg = state["background"]
    xyz = bg["xyz"].detach().numpy()
    n = len(xyz)
    if xyz.shape != (n, 3) or not n or not np.isfinite(xyz).all():
        raise ValueError("invalid Gaussian centres")
    channels = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "nx": 0, "ny": 0, "nz": 0}
    for field, prefix in (
        ("feature_dc", "f_dc_"),
        ("feature_rest", "f_rest_"),
        ("opacity", "opacity"),
        ("scaling", "scale_"),
        ("rotation", "rot_"),
    ):
        values = bg[field].detach().numpy()
        if field.startswith("feature_"):
            values = values.transpose(0, 2, 1).reshape(n, -1)
        if values.ndim != 2 or len(values) != n or not np.isfinite(values).all():
            raise ValueError(f"invalid background {field}")
        for j in range(values.shape[1]):
            channels[prefix if field == "opacity" else prefix + str(j)] = values[:, j]
    full = np.empty(n, dtype=[(key, "<f4") for key in channels])
    for key, values in channels.items():
        full[key] = values
    PlyData([PlyElement.describe(full, "vertex")], byte_order="<").write(folder / "background.ply")
    del full

    sky = state.get("sky_cubemap", {}).get("params", {}).get("sky_cube_map")
    if sky is not None:
        if sky.ndim != 4 or sky.shape[0] != 6 or sky.shape[1] != sky.shape[2] or sky.shape[-1] != 3:
            raise ValueError("invalid sky cubemap")
        if encoding == "street_crafter":
            sky = sky.sigmoid()
        for i, face in enumerate(sky.detach().numpy()):
            im = Image.fromarray(np.rint(face.clip(0, 1) * 255).astype("u1"))
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            im.save(folder / f"sky{i}.png")
    return n


def fit_camera_factory(checkpoint, *, direct):
    """Prepare a renderer once, then use each exposure's own intrinsics.

    For direct fits, measure the actual portable field including 8-bit sky
    quantization. The checkpoint comes only from the local training worker.
    """
    if direct:
        from functools import partial
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from .cpu_gaussian import Cloud
        from .gsplat_camera import DirectCamera

        state = background_state(checkpoint, "street_crafter")
        with TemporaryDirectory(prefix="roadworld-verify-") as tmp:
            folder = Path(tmp)
            count = export_field(state, folder, "street_crafter")
            model = Cloud.read({p.name: p for p in folder.iterdir()}, count)
        return partial(DirectCamera, model)

    import numpy as np
    from .camera import GaussianCamera

    def open_sc(config):
        return GaussianCamera(
            checkpoint, dict(config, model_from_world=np.eye(4), checkpoint_format="street_crafter")
        )

    return open_sc
