"""Load an inference-only StreetCrafter scene using the upstream model classes."""

from pathlib import Path
from threading import Lock
import math
import sys


# SC initializes its config by parsing argv on import; renderer defaults are bound
# at class definition, and model constructors read their flags from that config.
_init_lock = Lock()


def load_scene(checkpoint, checkpoint_format, capture_source):
    import torch

    with _init_lock, torch.inference_mode():
        if "street_gaussian.config" not in sys.modules:
            saved_argv = sys.argv
            try:
                config_path = Path(__file__).with_name("sc_inference.yaml")
                sys.argv = [saved_argv[0], "--config", str(config_path), "workspace", str(checkpoint.parent)]
                from street_gaussian.config import cfg
            finally:
                sys.argv = saved_argv
        else:
            from street_gaussian.config import cfg
        if cfg.mode != "novel_view" or not cfg.render.use_gsplat or cfg.render.antialiasing:
            raise RuntimeError("The active StreetCrafter config does not match roadworld/sc_inference.yaml")

        from street_gaussian.models.street_gaussian_model import StreetGaussianModel
        from street_gaussian.models.street_gaussian_renderer import StreetGaussianRenderer
        from street_gaussian.utils.camera_utils import Camera

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "sky" in state:
            raise ValueError("This camera supports background scenes with a cubemap or no sky; found Gaussian sky weights")
        bg = state["background"]
        coefficients = bg["feature_dc"].shape[1] + bg["feature_rest"].shape[1]
        degree = math.isqrt(coefficients) - 1
        if (degree + 1) ** 2 != coefficients or not 0 <= degree <= 3:
            raise ValueError(f"Unsupported number of background SH coefficients: {coefficients}")

        # SC scene bounds affect training/densification; in inference they simply
        # describe the supplied cloud. No dataset images/poses are loaded here.
        xyz = bg["xyz"]
        low, high = xyz.amin(dim=0), xyz.amax(dim=0)
        metadata = dict(scene_center=((low + high) / 2).numpy(),
                        scene_radius=float(torch.linalg.vector_norm(high - low) / 2),
                        camera_tracklets=None, camera_timestamps={}, obj_meta={})
        cube = state.get("sky_cubemap", {}).get("params", {}).get("sky_cube_map")
        if cube is not None:
            if cube.ndim != 4 or cube.shape[0] != 6 or cube.shape[1] != cube.shape[2] or cube.shape[-1] != 3:
                raise ValueError("Invalid cubemap shape in the scene checkpoint")
            if checkpoint_format == "street_gaussians":
                # SG stores colors, whereas SC's SkyCubeMap samples sigmoid(logits).
                # Saturated SG texels are mapped to finite logits within one float epsilon.
                state["sky_cubemap"]["params"]["sky_cube_map"] = torch.logit(cube, eps=torch.finfo(cube.dtype).eps)

        timeline = None
        actor_keys = []
        if capture_source is not None:
            if checkpoint_format != "street_gaussians":
                raise ValueError("Recorded track import requires a Street Gaussians Waymo checkpoint")
            from .camera_tracks import CaptureTimeline
            actor_keys = [key for key in state if key.startswith("obj_")]
            timeline = CaptureTimeline(capture_source, actor_keys, state["actor_pose"]["params"])
            metadata.update(timeline.metadata)

        # Only these constructor settings depend on the checkpoint. The renderer's
        # global inference settings stay fixed across scenes.
        options = [(cfg.model.gaussian, "sh_degree", degree),
                   (cfg.model.nsg, "include_obj", timeline is not None),
                   (cfg.model.nsg, "include_cube_map", cube is not None)]
        if cube is not None:
            options.append((cfg.model.sky, "resolution", cube.shape[1]))
        if actor_keys:
            options.append((cfg.model.gaussian, "fourier_dim", state[actor_keys[0]]["feature_dc"].shape[1]))
        previous = [(node, key, node[key]) for node, key, _ in options]
        try:
            for node, key, value in options:
                node[key] = value
            model = StreetGaussianModel(metadata)
            # Upstream stores the supplied Gaussian tensors as-is. Move only the
            # scene layers being used; legacy optimizers never enter GPU memory.
            for name in model.model_name_id:
                state[name] = {key: value.cuda() for key, value in state[name].items()
                               if key in ("xyz", "feature_dc", "feature_rest", "scaling", "rotation", "opacity", "semantic")}
            model.load_state_dict(state)
            model.eval()
        finally:
            for node, key, value in previous:
                node[key] = value
        return model, StreetGaussianRenderer(), Camera, timeline
