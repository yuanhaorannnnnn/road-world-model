from importlib.util import find_spec

import numpy as np
import pytest

from roadworld.camera import GaussianCamera

torch = pytest.importorskip("torch", reason="GPU-only Gaussian camera test needs Torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SC renders with CUDA")
@pytest.mark.skipif(find_spec("street_gaussian") is None, reason="optional StreetCrafter runtime")
def test_legacy_colors_and_native_logits_reach_the_same_sky(tmp_path):
    colors = torch.tensor([0.1, 0.4, 0.9])
    cube = colors.expand(6, 8, 8, 3).contiguous()
    background = {
        "xyz": torch.tensor([[0., 0., 4.], [0., 0., 5.]]),
        "feature_dc": torch.zeros(2, 1, 3), "feature_rest": torch.zeros(2, 0, 3),
        "scaling": torch.full((2, 3), -2.), "rotation": torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1),
        "opacity": torch.ones(2, 1), "semantic": torch.empty(2, 0),
    }
    calibration = dict(width=32, height=32, K=[[24, 0, 16], [0, 24, 16], [0, 0, 1]],
                       model_from_world=np.eye(4), ego_from_camera=np.eye(4))
    frames = []
    for encoding, values in (("street_gaussians", cube), ("street_crafter", torch.logit(cube))):
        path = tmp_path / f"{encoding}.pth"
        torch.save({"background": background, "sky_cubemap": {"params": {"sky_cube_map": values}}}, path)
        camera = GaussianCamera(path, dict(calibration, checkpoint_format=encoding))
        frame = camera.draw(np.eye(4), 0)
        assert frame.alpha[0, 0] == 0
        np.testing.assert_allclose(frame.rgb[0, 0], colors.numpy() * 255, atol=0.51)
        frames.append(frame)
    np.testing.assert_array_equal(frames[0].rgb, frames[1].rgb)
    np.testing.assert_array_equal(frames[0].alpha, frames[1].alpha)
    np.testing.assert_equal(frames[0].depth_z_m, frames[1].depth_z_m)
