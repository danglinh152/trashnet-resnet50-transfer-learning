"""Demo Gradio: tải ảnh lên, xem dự đoán và bản đồ Grad-CAM của 5 phương pháp (cần checkpoint model.pt).

    python scripts/demo.py --config configs/colab.yaml --share     # trên Colab: tạo link công khai tạm thời
    python scripts/demo.py                                          # trên máy: mở http://127.0.0.1:7860
"""

import argparse

import _bootstrap  # noqa: F401

from wastecmp.config import add_config_args, load_config
from wastecmp.demo import launch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--share", action="store_true", help="Tạo link công khai *.gradio.live (dùng trên Colab)")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", default=None, help="Ví dụ 0.0.0.0 để máy khác trong mạng LAN truy cập")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    launch(cfg, share=args.share, server_port=args.port, server_name=args.host)


if __name__ == "__main__":
    main()
