"""Bước 1: tải TrashNet, loại ảnh trùng, chia 70/15/15 và tạo các tập con 10/25/50/100% của tập train."""

import argparse

import _bootstrap  # noqa: F401

from wastecmp.config import add_config_args, load_config
from wastecmp.data import build_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--force", action="store_true", help="Rebuild the split")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    build_splits(cfg, force=args.force)


if __name__ == "__main__":
    main()
