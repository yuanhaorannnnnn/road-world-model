"""Rebuild a local Studio receipt in a new directory and check its exact identity."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.point_import import MAX_UPLOAD, construct, specification
from roadworld.protocol import RequestError
from roadworld.worlds import read_package


def rebuild(record, output, npz=None):
    if record.get("schema") != "roadworld.build.v1":
        raise ValueError("expected a roadworld.build.v1 receipt")
    spec = specification(record["spec"])
    if ("design" in spec) != (npz is None):
        raise ValueError(
            "an imported receipt needs its original --npz, a parametric design needs no point file"
        )
    if output.exists() or output.is_symlink():
        raise FileExistsError("use a new output folder")
    if npz is not None and npz.stat().st_size > MAX_UPLOAD:
        raise ValueError("original file exceeds the local import limit")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rebuild-") as tmp:
        package = Path(tmp) / "package"
        inputs = construct(package, spec, npz.read_bytes() if npz is not None else b"")
        if inputs != record["inputs"]:
            raise ValueError("input digest or dimensions differ")
        world = read_package(package, None)
        if world.version != record["version"] or world.manifest["evidence"] != record["evidence"]:
            raise ValueError("rebuilt world or evidence differs from the recorded version")
        files = world.manifest["derived_sha256"]
        if output.exists() or output.is_symlink():
            raise FileExistsError("output already exists")
        package.rename(output)
        return dict(id=world.key, version=world.version, inputs=inputs, derived_sha256=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--npz", type=Path, help="original metric file for an imported world")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        spec = json.loads(args.record.read_bytes())
        print(json.dumps(rebuild(spec, args.out, args.npz), allow_nan=False))
    except (KeyError, TypeError, ValueError, AttributeError, RequestError, OSError) as error:
        parser.exit(1, f"Rebuild failed: {error}\n")


if __name__ == "__main__":
    main()
