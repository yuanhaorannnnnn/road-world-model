"""Create a new v1 world binding a local Gaussian checkpoint to a measured road.

The explicit transform is operator-provided, never estimated from the filenames.
The original road and the checkpoint stay untouched. The new package references
the local checkpoint by path and SHA-256. Its location is not an HTTP input.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.camera import _rigid_transform
from roadworld.engines import _check_road_files, _check_world_metadata
from roadworld.gaussian import background_state
from roadworld.scene import file_sha256


def validate_binding(spec, world, version, checkpoint_digest):
    if not isinstance(spec, dict) or spec.get("schema") != "roadworld.gaussian-binding.v1":
        raise ValueError("expected roadworld.gaussian-binding.v1")
    if set(spec) != {
        "schema",
        "world",
        "version",
        "checkpoint_sha256",
        "checkpoint_format",
        "world_from_gaussian",
        "basis",
    }:
        raise ValueError("expected world, version, checkpoint digest, format, world_from_gaussian and basis")
    if spec["world"] != world or spec["version"] != version:
        raise ValueError("binding and source road differ")
    if spec["checkpoint_sha256"] != checkpoint_digest:
        raise ValueError("checkpoint digest mismatch")
    if spec["checkpoint_format"] not in ("street_gaussians", "street_crafter"):
        raise ValueError("specify the sky encoding of the supplied checkpoint")
    basis = spec["basis"]
    if not isinstance(basis, str) or not basis.strip() or not basis.isprintable() or len(basis) > 512:
        raise ValueError("describe the basis for the alignment")
    transform = np.asarray(spec["world_from_gaussian"])
    if transform.dtype.kind not in "fiu":
        raise ValueError("expected numeric world_from_gaussian")
    return _rigid_transform(transform, "world_from_gaussian")


def bind(world, checkpoint, binding, out, ident, title=None, *, fit=None):
    world = world.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if out.resolve().is_relative_to(world):
        raise ValueError("create the new package outside the source world")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", ident):
        raise ValueError("invalid world ID")
    raw = (world / "manifest.json").read_bytes()
    version = sha256(raw).hexdigest()
    original = json.loads(raw)
    _check_world_metadata(original)
    if original["schema_version"] != 1 or ident == original["id"]:
        raise ValueError("select a v1 source package and a different ID")
    files = _check_road_files(world, original)
    spec_bytes = binding.read_bytes()
    spec = json.loads(spec_bytes)
    digest = file_sha256(checkpoint)
    transform = validate_binding(spec, original["id"], version, digest)
    state = background_state(checkpoint, spec["checkpoint_format"])
    count = len(state["background"]["xyz"])
    del state
    output = dict(original)
    output.update(id=ident, title=title or ident)
    output["rgb"] = dict(
        renderer="streetcrafter",
        source_camera_id=original["rgb"]["source_camera_id"],
        checkpoint=str(checkpoint),
        checkpoint_sha256=digest,
        checkpoint_format=spec["checkpoint_format"],
        independent_reference=False,
        validity="Operator-supplied rigid alignment; accuracy unverified",
    )
    output["gaussian_binding"] = dict(
        parent=original["id"],
        parent_version=version,
        basis=spec["basis"],
        binding_sha256=sha256(spec_bytes).hexdigest(),
        background_count=count,
    )
    if fit is not None:
        report = json.loads(fit.read_bytes())
        source = report["source"]
        if (
            report.get("schema") != "roadworld.fit.v1"
            or report["checkpoint_sha256"] != digest
            or source["world"] != original["id"]
            or source["version"] != version
            or report["primitives"] != count
            or not np.array_equal(transform, np.eye(4))
            or spec["checkpoint_format"] != "street_crafter"
            or not re.fullmatch("[a-f0-9]{64}", source["appearance"])
        ):
            raise ValueError("calibrated guide, fit and checkpoint differ")
        output["rgb"].update(
            renderer="layered",
            guide=dict(appearance=source["appearance"], fit_sha256=file_sha256(fit)),
            validity="Calibrated colour guide plus fitted visual model. Depth from the guide only.",
        )
        output["gaussian_binding"]["method"] = report["method"]
    _check_world_metadata(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".register-") as temp:
        work = Path(temp) / "package"
        work.mkdir()
        for name in files:
            if (
                Path(name).is_absolute()
                or ".." in Path(name).parts
                or Path(name).as_posix() in (".", "manifest.json")
            ):
                raise ValueError("expected relative derived files")
            dst = work / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with (world / name).open("rb") as incoming, dst.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
        _check_road_files(work, original)
        calibration = work / output["calibration"]
        rig = json.loads(calibration.read_text(encoding="utf-8"))
        rig["world_from_gaussian"] = transform.tolist()
        calibration.write_text(
            json.dumps(rig, allow_nan=False, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        output["derived_sha256"] = {**files, output["calibration"]: file_sha256(calibration)}
        _check_road_files(work, output)
        if digest != file_sha256(checkpoint) or version != file_sha256(world / "manifest.json"):
            raise ValueError("source files changed during registration")
        (work / "manifest.json").write_text(
            json.dumps(output, allow_nan=False, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        work.rename(out)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--title")
    parser.add_argument(
        "--fit", type=Path, help="Fit report for layered rendering with the original calibrated guide"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("assets/generated/worlds") / args.id
    doc = bind(args.world, args.checkpoint, args.binding, out, args.id, args.title, fit=args.fit)
    print(out, doc["id"], file_sha256(out / "manifest.json"), doc["gaussian_binding"])


if __name__ == "__main__":
    main()
