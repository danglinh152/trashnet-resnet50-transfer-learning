"""Bước 4: thống kê, giả thuyết, bảng, hình và outputs/analysis/RESULTS.md."""

import argparse

import _bootstrap  # noqa: F401

from wastecmp.config import add_config_args, load_config
from wastecmp.analysis import analyze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    analyze(cfg)


if __name__ == "__main__":
    main()
