"""Propose and replay local RGB-only repairs of an existing rigid fit."""

from argparse import ArgumentParser
import json
import sys
from pathlib import Path

from roadworld.actor_repair import audit_repair, repair


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="matching actor.json directory")
    parser.add_argument("--run", type=Path, required=True, help="original trained run")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--regions", type=Path, help="roadworld.actor-defects.v1 JSON, fit crops only")
    action.add_argument("--detect", action="store_true", help="diagnostic only, no model export")
    action.add_argument("--audit", type=Path, help="replay an existing candidate against originals")
    parser.add_argument("--out", type=Path, help="new candidate folder")
    parser.add_argument(
        "--estimator",
        choices=("mean", "single"),
        help="marked boxes only: equal-weight RGB estimate (default), or one consensus sample",
    )
    parser.add_argument(
        "--conservative",
        action="store_true",
        help="with --detect only, check temporal witnesses and reject ambiguous pixels",
    )
    args = parser.parse_args()
    if args.conservative and not args.detect:
        parser.error("--conservative requires --detect")
    if args.estimator and not args.regions:
        parser.error("--estimator requires --regions")
    if args.audit:
        if args.out:
            parser.error("--audit is read-only; omit --out")
        report = audit_repair(args.capture, args.run, args.audit)
    else:
        if not args.out:
            parser.error("choose a new --out folder")
        regions = None
        if args.regions:
            regions = json.loads(args.regions.read_text(encoding="utf-8"))
            if not isinstance(regions, dict):
                parser.error("expected a defect manifest, not an automatic scan")
        estimator = "guarded" if args.conservative else args.estimator
        report = repair(args.capture, args.run, args.out, regions=regions, estimator=estimator)
    info = report["repair"]
    if info["warning"]:
        print(info["warning"], file=sys.stderr)
    print(
        json.dumps(
            dict(
                sha256=report["sha256"],
                after=report["summary"]["guided"],
                **{
                    k: info[k]
                    for k in (
                        "parent_sha256",
                        "mode",
                        "estimator",
                        "colour_source",
                        "one_available",
                        "conflicting",
                        "warning",
                        "requested",
                        "supported",
                        "changed",
                        "rejected",
                        "before",
                        "provenance_sha256",
                    )
                },
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
