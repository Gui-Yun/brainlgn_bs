"""
Lightweight JSON config loader for BrainLGN-BS.
"""

from __future__ import annotations

from typing import Any, Dict
import os
import json


def _expand_vars(val, manifest: Dict[str, str]):
    if isinstance(val, str):
        out = val
        for key, repl in manifest.items():
            out = out.replace("${" + key + "}", repl).replace("$" + key, repl)
        return out
    if isinstance(val, list):
        return [_expand_vars(v, manifest) for v in val]
    if isinstance(val, dict):
        return {k: _expand_vars(v, manifest) for k, v in val.items()}
    return val


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    base_dir = os.path.abspath(os.path.dirname(path))
    manifest = cfg.get("manifest", {})
    manifest.setdefault("BASE_DIR", base_dir)
    manifest.setdefault("OUTPUT_DIR", os.path.join(base_dir, "results"))

    cfg = _expand_vars(cfg, manifest)
    cfg["manifest"] = manifest
    return cfg
