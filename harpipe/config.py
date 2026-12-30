import copy
import hashlib
import json
import os

import yaml


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def deep_update(base, override):
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_nested(cfg, dotted_key, value):
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def get_nested(cfg, dotted_key, default=None):
    node = cfg
    for k in dotted_key.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def expand_grid(base_cfg, grid):
    combos = [{}]
    for k, values in grid.items():
        if not isinstance(values, (list, tuple)):
            values = [values]
        combos = [dict(c, **{k: v}) for c in combos for v in values]
    runs = []
    for c in combos:
        cfg = copy.deepcopy(base_cfg)
        for k, v in c.items():
            set_nested(cfg, k, v)
        runs.append(cfg)
    return runs


def run_id(cfg):
    payload = {
        "data": cfg.get("data", {}),
        "train": {k: v for k, v in cfg.get("train", {}).items()},
        "seed": cfg.get("seed"),
        "split": cfg.get("split_name"),
    }
    s = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def _expand_env(value):
    """Expand ${VAR} or ${VAR:-default} patterns in string values."""
    if not isinstance(value, str):
        return value
    import re
    def replace(m):
        var, default = m.group(1), m.group(2)
        result = os.environ.get(var)
        if result is None:
            if default is not None:
                return default
            raise ValueError(f"Environment variable {var} is not set and no default provided")
        return result
    return re.sub(r"\$\{(\w+)(?::-(.*?))?\}", replace, value)


def _expand_env_recursive(obj):
    if isinstance(obj, dict):
        return {k: _expand_env_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_recursive(v) for v in obj]
    return _expand_env(obj)


def resolve_config(path, overrides=None):
    cfg = load_yaml(path)
    base_path = cfg.pop("defaults", None)
    if base_path:
        base_file = os.path.join(os.path.dirname(path), base_path)
        if not os.path.isabs(base_file):
            base_file = os.path.abspath(base_file)
        cfg = deep_update(resolve_config(base_file), cfg)
    if overrides:
        for k, v in overrides.items():
            set_nested(cfg, k, v)
    return _expand_env_recursive(cfg)
