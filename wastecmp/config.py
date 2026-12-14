"""Load the YAML configuration (with optional ``_base_`` inheritance) and apply overrides."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"


class Config(dict):
    """A dict whose keys can also be read as attributes (``cfg.finetune.lr_head``)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - mirrors normal attribute errors
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self))


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    base_name = raw.pop("_base_", None)
    if base_name:
        base_path = (path.parent / base_name).resolve()
        raw = _deep_merge(_read_yaml(base_path), raw)
    return raw


def apply_override(raw: dict, item: str) -> None:
    """Apply one ``section.key=value`` override; the value is parsed as YAML."""
    key, sep, value = item.partition("=")
    if not sep or not key:
        raise ValueError(f"Override must look like section.key=value, got {item!r}")
    node = raw
    parts = key.strip().split(".")
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = yaml.safe_load(value)


def load_config(path: Optional[str | Path] = None, overrides: Iterable[str] = ()) -> Config:
    raw = _read_yaml(Path(path) if path else DEFAULT_CONFIG)
    for item in overrides or ():
        apply_override(raw, item)
    return _wrap(raw)


def add_config_args(parser) -> None:
    """Standard ``--config`` / ``--set`` arguments shared by every script."""
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set finetune.max_epochs=10 (repeatable)",
    )
