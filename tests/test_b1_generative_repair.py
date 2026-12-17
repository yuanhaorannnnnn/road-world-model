import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import roadworld.generative_repair as repair
from tools.repair_generative import conditioning_image, read_frame, stopping_criteria


class Hostile:
    name = "hostile"
    license_notice = None

    def predict(self, rgb, writable_mask, *, reference_rgb=None):
        rgb[:] = 255 - rgb
        writable_mask[:] = True
        if reference_rgb is not None:
            reference_rgb[:] = 0
        return rgb


def scene():
    y, x = np.mgrid[:64, :96]
    target = np.stack((60 + x, 60 + y, 80 + x), axis=-1).astype(np.uint8)
    target[:, 46:49] = 232
    prov = np.ones(target.shape[:2], np.uint8)
    prov[:, 60:] = 2
    prov[16:48, 24:48] = 0
    prov[16:48, 48:72] = 3
    prov[32:42, 72:78] = 4
    rgb = target.copy()
    rgb[np.isin(prov, [0, 3])] = 0
    return rgb, prov, target


@pytest.mark.parametrize("feather", [0, 4])
@pytest.mark.parametrize("restricted", [True, False])
def test_hostile_backend_and_submask(feather, restricted):
    rgb, prov, _ = scene()
    original = rgb.copy()
    mask = np.indices(prov.shape)[0] > 29 if restricted else None
    writable = np.isin(prov, (0, 3))
    if restricted:
        writable &= mask
    result = repair.apply_repair(rgb, prov, Hostile(), mask=mask, reference_rgb=rgb, feather_px=feather)
    assert np.array_equal(rgb, original)
    assert np.array_equal(result.writable_mask, writable)
    assert np.array_equal(result.rgb[~writable], rgb[~writable])
    assert np.array_equal(result.provenance[~writable], prov[~writable])
    assert (result.provenance[writable] == 3).all()
    assert np.array_equal(result.changed_mask, (result.rgb != rgb).any(axis=-1))
    assert result.audit["ok"] and result.audit["locked_changed_rgb"] == 0
    assert result.audit["locked_pixels"] == int((~writable).sum())
    if feather:
        assert (result.rgb[35, 24] < 255).all()
        assert (result.rgb[35, 36] == 255).all()
    else:
        assert np.array_equal(result.changed_mask, writable)
        assert np.array_equal(result.rgb[writable], 255 - rgb[writable])


@pytest.mark.parametrize("code", [1, 2, 4])
def test_verifier_single_bit_even_with_permissive_mask(code):
    rgb, prov, _ = scene()
    out = rgb.copy()
    y, x = np.argwhere(prov == code)[0]
    out[y, x, 1] ^= 1
    audit = repair.verify_provenance_lock(rgb, out, prov, prov, mask=np.ones_like(prov, bool))
    assert not audit["ok"]
    assert audit["locked_changed_rgb"] == audit["illegal_writes"] == audit["max_locked_abs_diff"] == 1


@pytest.mark.parametrize("old,new", [(0, 1), (3, 2), (3, 4), (1, 3), (4, 0), (2, 1)])
def test_provenance_only_violation(old, new):
    rgb, prov, _ = scene()
    after = prov.copy()
    after[tuple(np.argwhere(prov == old)[0])] = new
    audit = repair.verify_provenance_lock(rgb, rgb, prov, after)
    assert not audit["ok"] and audit["illegal_writes"] == 1
    assert audit["locked_changed_prov"] == int(old in (1, 2, 4))


def test_modified_rgb_requires_completion_and_authority():
    rgb, prov, target = scene()
    audit = repair.verify_provenance_lock(rgb, target, prov, prov)
    assert not audit["ok"] and audit["illegal_writes"] == (prov == 0).sum()
    completed = np.where(prov == 0, 3, prov).astype(np.uint8)
    audit = repair.verify_provenance_lock(rgb, target, prov, completed, mask=prov == 0)
    assert not audit["ok"] and audit["locked_changed_rgb"] == (prov == 3).sum()
    with pytest.raises(ValueError):
        repair.verify_provenance_lock(rgb, target, prov, completed, allowed_write=(0, 1, 3))


def test_invalid_arrays_and_backend_fail_closed(monkeypatch):
    rgb, prov, _ = scene()
    bad = prov.copy()
    bad[0, 0] = 5
    for invalid in [bad, prov[:-1], prov.astype(float)]:
        with pytest.raises(ValueError):
            repair.verify_provenance_lock(rgb, rgb, prov, invalid)
        with pytest.raises(ValueError):
            repair.apply_repair(rgb, invalid, Hostile())
    for invalid in [rgb[:-1], rgb.astype(np.float32), rgb[:, :, 0]]:
        with pytest.raises(ValueError):
            repair.verify_provenance_lock(rgb, invalid, prov, prov)
    with pytest.raises(ValueError):
        repair.apply_repair(rgb, prov, Hostile(), mask=prov)
    with pytest.raises(ValueError):
        repair.apply_repair(rgb, prov, SimpleNamespace(predict=lambda *a, **k: rgb.astype(float)))
    monkeypatch.setattr(repair, "verify_provenance_lock", lambda *a, **k: {"ok": False})
    with pytest.raises(RuntimeError, match="lock"):
        repair.apply_repair(rgb, prov, Hostile())


def test_empty_mask_returns_independent_copies_without_loading_model():
    rgb, prov, target = scene()
    result = repair.apply_repair(rgb, prov, repair.DifixRefBackend(), mask=np.zeros_like(prov, bool))
    for a, b in [(result.rgb, rgb), (result.provenance, prov)]:
        assert np.array_equal(a, b) and not np.shares_memory(a, b)
    assert result.audit["ok"] and not result.changed_mask.any()
    report = repair.evaluate_repair(rgb, result, target, before_prov=prov)
    assert report["writable"] == dict(pixels=0, mae=None, rmse=None, psnr=None, ssim=None)
    assert report["seam"]["border_pixels"] == 0
    json.dumps(report, allow_nan=False)


def test_actor_gradients_and_scoring_subset():
    prov = np.array([[4, 0, 2], [4, 3, 1]], np.uint8)
    rgb = np.repeat(np.array([[15, 0, 30], [15, 0, 30]], np.uint8)[..., None], 3, axis=2)
    result = repair.apply_repair(rgb, prov, Hostile())
    target = rgb.copy()
    target[0, 1] = 255
    report = repair.evaluate_repair(rgb, result, target, before_prov=prov, eval_mask=prov == 0)
    assert report["actor_boundary"] == dict(
        pixels=2,
        changed_rgb=0,
        border_pixels=2,
        before_grad_mean=15,
        after_grad_mean=240,
        reference_grad_mean=127.5,
    )
    assert report["seam"]["border_pixels"] == 4
    assert report["seam"]["before_grad_mean"] == 22.5
    assert report["seam"]["after_grad_mean"] == 232.5
    assert report["writable"] == dict(pixels=1, mae=0, rmse=0, psnr=99, ssim=1)


@pytest.mark.parametrize("name", ["pushpull", "telea", "hybrid_pushpull_telea"])
def test_cpu_backends(name):
    rgb, prov, target = scene()
    result = repair.apply_repair(rgb, prov, repair.get_backend(name))
    assert result.rgb.dtype == np.uint8 and result.rgb.shape == rgb.shape
    assert repair.verify_provenance_lock(rgb, result.rgb, prov, result.provenance)["ok"]
    assert np.array_equal(result.rgb, repair.apply_repair(rgb, prov, repair.get_backend(name)).rgb)
    report = repair.evaluate_repair(rgb, result, target, before_prov=prov)
    assert 0 < report["writable"]["mae"] < target[result.writable_mask].mean()
    assert report["actor_boundary"]["changed_rgb"] == 0
    if name == "hybrid_pushpull_telea":
        push = repair.PushPullBackend().predict(rgb, result.writable_mask)
        telea = repair.TeleaBackend().predict(rgb, result.writable_mask)
        assert np.array_equal(result.rgb[32, 40], push[32, 40])
        assert np.array_equal(result.rgb[32, 24], telea[32, 24])


def test_difix_local_pipeline_roundtrip(tmp_path, monkeypatch):
    calls = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, path, **options):
            calls.append((path, options))
            return cls()

        def to(self, device):
            calls.append(device)

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(images=[kwargs["image"]])

    def generator(device):
        return SimpleNamespace(manual_seed=lambda seed: (device, seed))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="fp16", Generator=generator))
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(DifixPipeline=Pipeline))
    backend = repair.get_backend("difix_ref", model_dir=tmp_path)
    assert not calls and "NVIDIA non-commercial / R&D" in backend.license_notice
    (tmp_path / "pipeline_difix.py").write_text("from diffusers import DifixPipeline\n")
    rgb = np.full((371, 643, 3), 104, np.uint8)
    rgb[11:20, 27:34] = 0
    rgb[21, 33] = 42
    mask = np.zeros(rgb.shape[:2], bool)
    mask[11:22, 27:34] = True
    ref = np.full_like(rgb, 223)
    out = backend.predict(rgb, mask, reference_rgb=ref)
    assert calls[0] == (
        str(tmp_path),
        dict(torch_dtype="fp16", local_files_only=True, trust_remote_code=True),
    )
    assert calls[1] == "cuda"
    params = calls[2]
    assert params["image"].size == params["ref_image"].size == (648, 376)
    assert np.all(np.array(params["ref_image"]) == 223)
    assert params["prompt"] == "remove degradation" and params["timesteps"] == [199]
    assert params["num_inference_steps"] == 1 and params["guidance_scale"] == 0.0
    assert out.shape == rgb.shape and out.dtype == np.uint8 and out[mask].min() > 0
    assert (out[21, 33] == 42).all() and np.array_equal(out[~mask], rgb[~mask])
    backend.max_side = 320
    backend.pre_fill = None
    assert backend.predict(rgb, mask, seed=17).shape == rgb.shape
    assert len(calls) == 4 and calls[-1]["ref_image"] is None
    assert calls[-1]["image"].size == (320, 192)
    assert calls[-1]["generator"] == ("cuda", 17)


def test_difix_missing_weights_or_dependencies(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="model_dir"):
        repair.DifixRefBackend().load()
    with pytest.raises(FileNotFoundError, match="pipeline_difix"):
        repair.DifixRefBackend(model_dir=tmp_path).load()
    (tmp_path / "pipeline_difix.py").write_text("import diffusers\n")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers", None)
    with pytest.raises(RuntimeError, match="diffusers"):
        repair.DifixRefBackend(model_dir=tmp_path).load()


def test_select_pseudo_views():
    frames = [
        dict(hole_fraction=f, baseline_m=b)
        for f, b in [(0, 2), (0.009, 2), (0.01, 0.5), (0.65, 3), (0.651, 1), (0.4, 0.49), (0.33, 2)]
    ]
    assert repair.select_pseudo_views(frames) == [2, 3, 6]
    assert repair.select_pseudo_views(frames, min_baseline_m=1, max_views=1) == [3]
    assert repair.select_pseudo_views(frames, max_views=0) == []


def test_repair44_support_and_reference_controls(tmp_path):
    rgb, prov, target = scene()
    mask = np.isin(prov, (0, 3))
    support = prov == 3
    for name, a in [
        ("input", rgb),
        ("reference", target),
        ("projected", target),
        ("mask", mask),
        ("support", support),
    ]:
        Image.fromarray(a).save(tmp_path / f"{name}.png")
    restored, truth, codes, write = read_frame(tmp_path)
    assert np.all(codes[support] == 2) and np.array_equal(restored[support], target[support])
    assert np.array_equal(
        repair.apply_repair(restored, codes, Hostile(), mask=write).changed_mask, mask & ~support
    )
    assert not conditioning_image(tmp_path, truth, "blank_ref")[0].any()
    shifted, _ = conditioning_image(tmp_path, truth, "shifted_ref")
    assert np.array_equal(shifted[:, 32:], target[:, :-32]) and not shifted[:, :32].any()
    assert np.array_equal(truth, target)


def test_stopping_criteria():
    report = dict(
        pooled=dict(locked=dict(changed_rgb=0, changed_prov=0), writable=dict(mae=4)),
        frames=[dict(seam_regression=False)],
    )
    assert stopping_criteria(report, 5)["default_enable_allowed"]
    assert stopping_criteria(report, None)["beats_pushpull_mae"] is None
    report["frames"][0]["seam_regression"] = True
    assert not stopping_criteria(report, 5)["default_enable_allowed"]
    report["pooled"]["locked"]["changed_prov"] = 1
    assert not stopping_criteria(report, 5)["locked_intact"]


def test_cli_smoke(tmp_path):
    rgb, prov, target = scene()
    suite, out = tmp_path / "suite", tmp_path / "report"
    for i in range(2):
        directory = suite / str(i)
        directory.mkdir(parents=True)
        mask = np.indices(prov.shape)[1] >= i * 50
        for name, a in [("input", rgb), ("reference", target), ("provenance", prov), ("mask", mask)]:
            Image.fromarray(a).save(directory / f"{name}.png")
    cli = Path(__file__).resolve().parents[1] / "tools" / "repair_generative.py"
    subprocess.run(
        [
            sys.executable,
            str(cli),
            "--suite-dir",
            str(suite),
            "--out",
            str(out),
            "--save-panels",
            "--max-frames",
            "2",
            "--negative-control",
            "blank_ref",
        ],
        check=True,
    )
    summary = json.loads((out / "summary.json").read_text(), parse_constant=pytest.fail)
    assert summary["schema"] == "roadworld.generative-repair-eval.v1"
    assert summary["frame_count"] == 2 and summary["negative_control"] == "blank_ref"
    assert len(summary["backends"]) == 3
    for report in summary["backends"].values():
        assert report["locked_intact"] and not report["seam_regression"]
        scores = [f["writable"] for f in report["frames"]]
        mean = np.average([s["mae"] for s in scores], weights=[s["pixels"] for s in scores])
        assert report["pooled"]["writable"]["mae"] == pytest.approx(mean)
        assert report["pooled"]["actor_boundary"]["changed_rgb"] == 0
        for f in report["frames"]:
            assert f["audit"]["ok"] and f["black_void"]
            with Image.open(out / f["panel"]) as panel:
                assert panel.size == (5 * rgb.shape[1], rgb.shape[0])
    assert not summary["backends"]["pushpull"]["default_enable_allowed"]


def test_nonblack_seam_regression_blocks_default(tmp_path, monkeypatch):
    from tools.repair_generative import run

    monkeypatch.setitem(repair.BACKENDS, "hostile", Hostile)

    suite = tmp_path / "suite"
    suite.mkdir()
    rgb = np.full((12, 16, 3), 128, np.uint8)
    prov = np.ones(rgb.shape[:2], np.uint8)
    prov[2:-2, 2:-2] = 3
    target = rgb.copy()
    target[prov == 3] = 127
    for name, a in [("input", rgb), ("reference", target), ("source", prov)]:
        Image.fromarray(a).save(suite / f"{name}.png")
    args = SimpleNamespace(
        suite_dir=suite,
        out=tmp_path / "out",
        max_frames=None,
        backends="pushpull,hostile",
        max_side=None,
        negative_control=None,
        feather_px=0,
        save_panels=False,
    )
    reports = json.loads(run(args).read_text())["backends"]
    assert not reports["pushpull"]["seam_regression"]
    assert reports["hostile"]["beats_pushpull_mae"]
    assert reports["hostile"]["seam_regression"] and not reports["hostile"]["default_enable_allowed"]
