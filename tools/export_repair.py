"""Export a bounded, local-only repair comparison. Contains review imagery."""

import argparse
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadworld.repair_archive import export_repair  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--parent", type=Path, help="matching original actor fit")
    p.add_argument("--out", type=Path, required=True, help="new local .zip, never published")
    p.add_argument("--views", help="zero-based row numbers in display order, e.g. 0,2")
    args = p.parse_args()
    views = None
    if args.views is not None:
        if not re.fullmatch(r"[0-9]{1,3}(,[0-9]{1,3}){0,63}", args.views):
            p.error("expected 0,2 or other comma-separated view indices")
        views = [int(k) for k in args.views.split(",")]
    try:
        result = export_repair(args.result, args.out, parent=args.parent, views=views)
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, BadZipFile) as exc:
        p.error(str(exc))
    print(
        json.dumps(
            dict(
                kind=result["kind"],
                views=[v["index"] for v in result["views"]],
                bytes=args.out.stat().st_size,
                repair=result["scores"]["repair"],
                warning=result["warning"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
