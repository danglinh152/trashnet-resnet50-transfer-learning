"""Bước 2: train 5 phương pháp (Scratch, LP, Partial FT, Full FT, LoRA) × tỉ lệ dữ liệu × seed. Chạy lại được khi bị ngắt."""

import argparse

import _bootstrap  # noqa: F401

from wastecmp.config import add_config_args, load_config
from wastecmp.train import run_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--methods", nargs="+", default=None, help="Subset of: scratch lp partial full lora")
    parser.add_argument("--fractions", nargs="+", type=float, default=None, help="e.g. 1.0 0.1")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    run_experiments(cfg, methods=args.methods, fractions=args.fractions, seeds=args.seeds)


if __name__ == "__main__":
    main()
