"""Bước 3: lưới Grad-CAM của các phương pháp trên cùng ảnh test."""

import argparse

import _bootstrap  # noqa: F401

from wastecmp.config import add_config_args, load_config
from wastecmp.gradcam import make_gradcam


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    make_gradcam(cfg)


if __name__ == "__main__":
    main()
