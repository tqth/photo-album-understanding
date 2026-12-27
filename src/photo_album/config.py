"""YAML configs with one level of inheritance (`base:`) and `--set a.b=c` overrides."""
import glob
import os
from pathlib import Path

import yaml


def _merge(base, extra):
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path, overrides=()):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf8"))
    if "base" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("base")), cfg)
    for item in overrides:
        dotted, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got {item!r}")
        node = cfg
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node[key]
        if leaf not in node:
            raise KeyError(f"Unknown config key: {dotted}")
        node[leaf] = yaml.safe_load(value)
    return cfg


def find_input(marker, root="/kaggle/input", max_depth=6):
    """Find `marker` (a relative path) under `root`, whatever folder Kaggle mounted it in."""
    for depth in range(max_depth + 1):
        hits = sorted(glob.glob(os.path.join(root, *["*"] * depth, marker)))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(
        f"Could not find {marker!r} under {root}. Attach the input listed in README.md "
        "to the notebook, or set the path in the config."
    )
