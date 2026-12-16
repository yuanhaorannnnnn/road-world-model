"""Build one local metric district from reviewed, versioned derivatives.

Use separate outputs for street, buildings and survey. The three commands
have no mutual dependencies. Combine the reviewed outputs into a new folder
before composing visits, rendering or packing. No web client, daemon, GPU
or external authoring tool is launched by this command. See docs/district.md.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

SCHEMA = "roadworld.local-district.v1"
COMPONENTS = ("street", "buildings", "survey")


def _distinct(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate plan entry {key}")
        obj[key] = val
    return obj


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_distinct)


def _log(status):
    print(status, flush=True, file=sys.stderr)


def _digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


class Plan:
    """Deliberately local, trusted spatial data. Never execute plan contents."""

    def __init__(self, path):
        path = Path(path).resolve(strict=True)
        self.base = path.parent
        raw = path.read_bytes()
        self.data = json.loads(raw, object_pairs_hook=_distinct)
        self.fingerprint = sha256(raw).hexdigest()
        if (
            not isinstance(self.data, dict)
            or self.data.get("schema") != SCHEMA
            or self.data.get("adapter") != "zurich-lake"
            or not isinstance(self.data.get("inputs"), dict)
        ):
            raise ValueError("Expected a supported district plan")
        if type(self.data.get("roof_profiles", False)) is not bool:
            raise ValueError("Expected a boolean roof_profiles option")
        self.key = self.data["id"]
        if not isinstance(self.key, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", self.key):
            raise ValueError("Expected a local world ID")
        for label in ("title", "credit"):
            if not isinstance(self.data.get(label), str) or not self.data[label].strip():
                raise ValueError(f"Expected {label}")

    def local(self, name, *, folder=True):
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or ":" in name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError("Expected a relative path in the plan workspace")
        path = (self.base / name).resolve(strict=True)
        if not path.is_relative_to(self.base) or not (path.is_dir() if folder else path.is_file()):
            raise ValueError(f"Invalid local input {name}")
        return path

    def __call__(self, key, *, folder=True):
        if key not in self.data["inputs"]:
            raise ValueError(f"Missing {key} in district plan")
        return self.local(self.data["inputs"][key], folder=folder)

    def cycles(self, *, geometry=None):
        digest = self.data.get("cycle_models_sha256")
        if (digest is None) != ("cycle_models" not in self.data["inputs"]):
            raise ValueError("Expected both cycle_models and cycle_models_sha256")
        if geometry is not None:
            src = geometry / "cycle-parking.json"
            if src.is_symlink() or src.exists() != (digest is not None):
                raise ValueError("Parking layer and plan disagree")
            if digest is not None and _read(src)["templates_sha256"] != digest:
                raise ValueError("Different templates in the combined street")
        if digest is None:
            return None
        models = self("cycle_models", folder=False)
        if _digest(models) != digest:
            raise ValueError("Changed parking models")
        return models

    def diagnostics(self):
        folder = self("diagnostics")
        pieces = (folder / "roof-profiles.npz", folder / "roof-crossings.npz", folder / "roof-views")
        required = self.data.get("roof_profiles", False)
        for piece in pieces:
            if piece.is_symlink() or required != piece.exists():
                raise ValueError("Roof observations disagree with the district plan")
        return folder

    def site(self):
        from tools.corridor.zurich import Site, ORIGIN

        return Site(self("site")), ORIGIN.copy()

    def photos(self):
        result = []
        for row in self.data["plates"]:
            path = self.local(row["file"], folder=False)
            if _digest(path) != row["sha256"]:
                raise ValueError(f"Changed plate {row['id']}")
            result.append(dict(row, file=path))
        if not result:
            raise ValueError("Missing reviewed plates")
        return result


@contextmanager
def destination(folder):
    folder = Path(folder)
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".district-step-") as tmp:
        stage = Path(tmp) / "verified"
        yield stage
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        stage.rename(folder)


def _tree(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("A component must not contain symbolic links")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Expected regular component asset")
        files[path.relative_to(folder).as_posix()] = _digest(path)
    return files


def _component(plan, key, dest, fn):
    dest.mkdir()
    folder = dest / "contents"
    folder.mkdir()
    info = fn(plan, folder, _log)
    files = _tree(folder)
    if not files:
        raise ValueError(f"Empty layer {key}")
    report = dict(
        schema="roadworld.district-component.v1",
        id=plan.key,
        component=key,
        plan_sha256=plan.fingerprint,
        files=files,
    )
    (dest / "receipt.json").write_text(json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n")
    return dict(step=key, files=len(files), summary=info)


def _collect(plan, dest):
    dest.mkdir()
    total = 0
    for key in COMPONENTS:
        source = plan(key)
        report = _read(source / "receipt.json")
        if (
            report["schema"] != "roadworld.district-component.v1"
            or report["id"] != plan.key
            or report["component"] != key
            or report["plan_sha256"] != plan.fingerprint
        ):
            raise ValueError(f"Different plan for component {key}")
        folder = source / "contents"
        if (
            folder.is_symlink()
            or not folder.is_dir()
            or not report["files"]
            or _tree(folder) != report["files"]
        ):
            raise ValueError(f"Changed component {key}")
        for path, digest in report["files"].items():
            to = dest / path
            if to.exists():
                raise ValueError(f"Asset collision {path}")
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / path, to)
            if _digest(to) != digest:
                raise ValueError(f"Changed asset during copy {path}")
            total += 1
    return dict(step="combine", files=total)


def _pack(plan, dest, expected):
    from tools.corridor.compile_world import compile_district, shore_chapters

    plan.cycles(geometry=plan("geometry"))
    site, origin = plan.site()
    version = compile_district(
        dest,
        site,
        origin,
        world_id=plan.key,
        title=plan.data["title"],
        label=plan.data["credit"],
        chapters=shore_chapters(site),
        geometry=plan("geometry"),
        returns=plan("returns"),
        trial=plan("trial"),
        runs=[plan("traverse"), plan("repeat")],
        pair=plan("pair"),
        photos=plan.photos(),
        quality=plan("quality"),
        paint=plan("paint"),
        diagnostics=plan.diagnostics(),
        inspection=plan("inspection"),
        elevations=(plan("visits"), plan("models")),
        structure_views=plan("cameras", folder=False),
        materials=plan("materials"),
        progress=lambda item: _log(str(item)[:290]),
    )
    if expected and version != expected:
        raise ValueError(f"District digest differs from the expected version. Rebuilt {version}")
    return dict(step="package", version=version, id=plan.key)


def assemble(plan, part, output, *, expected=None):
    if expected is not None and (part != "package" or not re.fullmatch("[a-f0-9]{64}", expected)):
        raise ValueError("--expect needs a complete district digest and the package step")
    with destination(output) as dest:
        if part == "package":
            info = _pack(plan, dest, expected)
        elif part == "combine":
            info = _collect(plan, dest)
        elif part == "projections":
            from tools.corridor.register import project

            site, origin = plan.site()
            index = project(site, origin, plan("geometry"), dest)
            info = dict(step=part, elevations=len(index["items"]))
        elif part in COMPONENTS or part == "diagnostics":
            from tools.corridor import rebuild

            actions = dict(street=rebuild.street, buildings=rebuild.buildings, survey=rebuild.survey)
            if part == "diagnostics":
                info = rebuild.diagnostics(plan, dest, _log)
            else:
                info = _component(plan, part, dest, actions[part])
        else:
            raise ValueError("Unknown build step")
    return dict(info, plan_sha256=plan.fingerprint, output=str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=(*COMPONENTS, "combine", "projections", "diagnostics", "package"))
    parser.add_argument("plan", type=Path, help="trusted local JSON. Relative paths start beside the plan")
    parser.add_argument("--out", type=Path, required=True, help="new destination, never replaced")
    parser.add_argument("--expect", help="install the package only on exact version match")
    opts = parser.parse_args()
    print(
        json.dumps(assemble(Plan(opts.plan), opts.part, opts.out, expected=opts.expect), ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
