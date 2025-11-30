"""
Utilities for loading LGN populations from SONATA-style node files.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import csv
import h5py
import numpy as np

from .filters import GaussianSpatialFilter, TemporalFilterCosineBump, SpatioTemporalFilter
from .transfer import ScalarTransferFunction


def _parse_float(val, default=None):
    try:
        if val is None:
            return default
        return float(val)
    except Exception:
        return default


def _parse_tuple_float(val, default: Tuple[float, float]) -> Tuple[float, float]:
    if val is None:
        return default
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return float(val[0]), float(val[1])
    if isinstance(val, str):
        try:
            parts = [p.strip() for p in val.split(",")]
            if len(parts) >= 2:
                return float(parts[0]), float(parts[1])
        except Exception:
            return default
    return default


def _parse_tuple_int(val, default: Tuple[int, int]) -> Tuple[int, int]:
    if val is None:
        return default
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return int(val[0]), int(val[1])
    if isinstance(val, str):
        try:
            parts = [p.strip() for p in val.split(",")]
            if len(parts) >= 2:
                return int(float(parts[0])), int(float(parts[1]))
        except Exception:
            return default
    return default


def _load_node_types(node_types_csv: str) -> Dict[str, Dict[str, Any]]:
    with open(node_types_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {str(row.get("node_type_id") or row.get("node_type")): row for row in reader}


def _find_population_group(nodes_h5: h5py.File, population: str | None):
    if population:
        pop_path = f"/nodes/{population}"
        if pop_path in nodes_h5:
            return nodes_h5[pop_path], population
        # fall back to search by name

    if "/nodes" not in nodes_h5:
        raise KeyError("nodes file missing /nodes group.")

    if population is None:
        # choose first available population
        for name, grp in nodes_h5["/nodes"].items():
            return grp, name

    # population specified but not found
    raise KeyError(f"Population '{population}' not found in nodes file.")


def _collect_positions(group: h5py.Group, node_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if "x" in group and "y" in group:
        return group["x"][...], group["y"][...]

    node_group_ids = group.get("node_group_id", None)
    if node_group_ids is not None:
        xs = np.zeros_like(node_ids, dtype=float)
        ys = np.zeros_like(node_ids, dtype=float)
        for sub_name, sub_grp in group.items():
            if not sub_name.isdigit():
                continue
            if "x" not in sub_grp or "y" not in sub_grp:
                continue
            mask = node_group_ids[...] == int(sub_name)
            xs[mask] = sub_grp["x"][...][: mask.sum()]
            ys[mask] = sub_grp["y"][...][: mask.sum()]
        return xs, ys

    # fallback: concatenate numeric subgroups
    xs_list = []
    ys_list = []
    for sub_name, sub_grp in group.items():
        if sub_name.isdigit() and "x" in sub_grp and "y" in sub_grp:
            xs_list.extend(sub_grp["x"][...])
            ys_list.extend(sub_grp["y"][...])
    if xs_list:
        return np.array(xs_list), np.array(ys_list)

    raise KeyError("Could not locate x/y positions in nodes file.")


def load_sonata_population(nodes_file: str,
                           node_types_file: str,
                           population: str | None = None):
    """
    Load an LGN population from SONATA node files and create filter/transfer objects.

    Returns:
        filters: list[SpatioTemporalFilter]
        transfers: list[ScalarTransferFunction]
        meta: list[dict] entries with keys population, node_id, type_id, position
    """
    node_types = _load_node_types(node_types_file)

    with h5py.File(nodes_file, "r") as h5:
        group, pop_name = _find_population_group(h5, population)
        node_ids = group["node_id"][...]
        node_type_ids = group["node_type_id"][...]
        xs, ys = _collect_positions(group, node_ids)

    filters: List[SpatioTemporalFilter] = []
    transfers: List[ScalarTransferFunction] = []
    meta: List[Dict[str, Any]] = []

    for nid, type_id, x, y in zip(node_ids, node_type_ids, xs, ys):
        trow = node_types.get(str(type_id), {})

        sigma_x = _parse_float(trow.get("sigma_x"), None)
        sigma_y = _parse_float(trow.get("sigma_y"), None)
        if sigma_x is None or sigma_y is None:
            sigma_x, sigma_y = _parse_tuple_float(trow.get("sigma"), (2.0, 2.0))
        spatial = GaussianSpatialFilter(translate=(float(x), float(y)),
                                        sigma=(float(sigma_x), float(sigma_y)))

        if "weights" in trow and trow["weights"]:
            w0, w1 = _parse_tuple_float(trow["weights"], (0.6, -0.4))
        else:
            w0 = _parse_float(trow.get("w0"), 0.6)
            w1 = _parse_float(trow.get("w1"), -0.4)
        if "kpeaks" in trow and trow["kpeaks"]:
            k0, k1 = _parse_tuple_float(trow["kpeaks"], (15.0, 45.0))
        else:
            k0 = _parse_float(trow.get("k0"), 15.0)
            k1 = _parse_float(trow.get("k1"), 45.0)
        if "delays" in trow and trow["delays"]:
            d0, d1 = _parse_tuple_int(trow["delays"], (0, 0))
        else:
            d0 = int(_parse_float(trow.get("d0"), 0) or 0)
            d1 = int(_parse_float(trow.get("d1"), 0) or 0)

        temporal = TemporalFilterCosineBump(weights=(w0, w1),
                                            kpeaks=(k0, k1),
                                            delays=(d0, d1))

        amplitude = _parse_float(trow.get("amplitude"), None)
        if amplitude is None:
            polarity = str(trow.get("on_off") or trow.get("polarity") or "").lower()
            base = abs(_parse_float(trow.get("amp_abs"), 1.5))
            amplitude = -base if polarity.startswith("off") else base

        bias = _parse_float(trow.get("bias"), 0.0)

        st_filter = SpatioTemporalFilter(spatial, temporal, amplitude=float(amplitude))
        transfer = ScalarTransferFunction(f"Max(0, s + {bias})")

        filters.append(st_filter)
        transfers.append(transfer)
        meta.append({
            "population": pop_name,
            "node_id": int(nid),
            "type_id": int(type_id),
            "position": (float(x), float(y)),
        })

    return filters, transfers, meta
