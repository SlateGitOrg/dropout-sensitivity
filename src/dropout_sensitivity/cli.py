"""Command line: ``dropout-sensitivity analyse --seed 4 --m 50``."""

from __future__ import annotations

import argparse
import sys

from .report import analyse, format_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dropout-sensitivity",
        description="Sensitivity analysis of a simulated diabetes trial to its dropouts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("analyse", help="completers, LOCF, MAR-MI, J2R and the tipping delta")
    run.add_argument("--seed", type=int, default=4, help="simulation and imputation seed")
    run.add_argument("--m", type=int, default=50, help="number of imputations")
    run.add_argument("--mechanism", choices=("mar", "mnar"), default="mnar")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.m < 2:
        print("error: --m must be at least 2", file=sys.stderr)
        return 2
    print(format_report(analyse(args.seed, args.m, args.mechanism)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
