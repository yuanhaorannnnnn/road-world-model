"""Recompute a geometric line-crossing record from an exported local trial."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.crossings import crossing_report
from roadworld.evidence import read_evidence
from roadworld.worlds import read_package


def verify(folder, report_path, alignment_path, check=None):
    world = read_package(folder.resolve(), None)
    lines = read_evidence(alignment_path, world, "alignment")
    report = json.loads(report_path.read_bytes())
    result = crossing_report(world, report, lines)
    if check and json.loads(check.read_bytes()) != result:
        raise ValueError("record not reproduced by these marking observations and trajectory samples")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--check", type=Path, help="compare the full result with this exported JSON")
    parser.add_argument("--out", type=Path, help="write the entire result to a new file")
    a = parser.parse_args()
    try:
        result = verify(a.world, a.report, a.alignment, a.check)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with a.out.open("x", encoding="utf-8") as target:
                json.dump(result, target, indent=2, allow_nan=False)
        print(
            json.dumps(
                dict(
                    world=result["world"],
                    version=result["version"],
                    lines=list(result["lines"]),
                    samples=result["samples"],
                    record_checked=bool(a.check),
                )
            )
        )
    except (KeyError, OSError, TypeError, AttributeError, ValueError) as e:
        parser.exit(1, f"Cannot verify crossing report: {e}\n")


if __name__ == "__main__":
    main()
