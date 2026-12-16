"""Train time-shared, rigid 3D Gaussian appearance or audit an existing local run."""

from argparse import ArgumentParser
from pathlib import Path
import json
from roadworld.actor_fit import train, check_run


def main():
    p = ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--capture", type=Path)
    g.add_argument("--audit", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--budget", type=int, default=6000)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    if a.audit:
        result = check_run(a.audit)
    else:
        if not a.out:
            p.error("--out is required for training")

        def progress(i, total, loss):
            if i == 1 or i % 8 == 0 or i == total:
                print(f"{i}/{total}  {loss:.6f}", flush=True)

        result = train(a.capture, a.out, budget=a.budget, steps=a.steps, seed=a.seed, notify=progress)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
