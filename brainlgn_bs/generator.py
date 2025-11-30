"""
LGN population generator for the BrainLGN-BS backend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from .filters import GaussianSpatialFilter, TemporalFilterCosineBump, SpatioTemporalFilter
from .transfer import ScalarTransferFunction


def _rng(seed: int) -> np.random.RandomState:
    return np.random.RandomState(int(seed))


def _sample_uniform(rs: np.random.RandomState, lo: float, hi: float):
    return rs.uniform(float(lo), float(hi))


def _jitter_tuple(base: Tuple[float, float], jitter: float, rs: np.random.RandomState) -> Tuple[float, float]:
    scale = rs.uniform(1.0 - jitter, 1.0 + jitter, size=2)
    return float(base[0] * scale[0]), float(base[1] * scale[1])


def generate_population(cell_types_cfg: List[Dict[str, Any]],
                        layout_cfg: Dict[str, Any],
                        base_seed: int = 0):
    """
    Generate a population of SpatioTemporalFilter + ScalarTransferFunction pairs.
    """

    Xg = int(layout_cfg.get("X_grids", 10))
    Yg = int(layout_cfg.get("Y_grids", 10))
    X_len = float(layout_cfg.get("X_len", 240.0))
    Y_len = float(layout_cfg.get("Y_len", 120.0))

    tile_w = X_len / max(Xg, 1)
    tile_h = Y_len / max(Yg, 1)

    rs = _rng(base_seed)

    filters: List[SpatioTemporalFilter] = []
    transfers: List[ScalarTransferFunction] = []
    gids: List[int] = []
    positions: List[Tuple[float, float]] = []
    types: List[str] = []
    populations: List[str] = []

    gid = 0
    for ix in range(Xg):
        for iy in range(Yg):
            x0, x1 = ix * tile_w, (ix + 1) * tile_w
            y0, y1 = iy * tile_h, (iy + 1) * tile_h
            for ct in cell_types_cfg:
                name = ct.get("name", "LGN")
                population = ct.get("population", name)
                n_per_tile = int(ct.get("n_per_tile", 1))
                sigma_range = ct.get("spatial", {}).get("sigma_range", [2.0, 2.0])
                t_cfg = ct.get("temporal", {})
                weights = tuple(t_cfg.get("weights", (0.6, -0.4)))
                kpeaks = tuple(t_cfg.get("kpeaks", (15.0, 45.0)))
                delays = tuple(t_cfg.get("delays", (0, 0)))
                jitter = float(t_cfg.get("jitter_percent", 0.05))
                amp_range = ct.get("amplitude_range", [1.0, 1.0])
                bias_range = ct.get("transfer", {}).get("bias_range", [0.0, 0.0])

                for _ in range(n_per_tile):
                    tx = _sample_uniform(rs, x0, x1)
                    ty = _sample_uniform(rs, y0, y1)

                    if isinstance(sigma_range, (int, float)):
                        sigma = (float(sigma_range), float(sigma_range))
                    else:
                        s_min = float(sigma_range[0])
                        s_max = float(sigma_range[1])
                        sigma_val = rs.triangular(s_min, (s_min + s_max) * 0.5, s_max)
                        sigma = (sigma_val, sigma_val)

                    weights_j = _jitter_tuple(weights, jitter, rs)
                    kpeaks_j = _jitter_tuple(kpeaks, jitter, rs)

                    spatial = GaussianSpatialFilter(translate=(tx - X_len / 2.0, ty - Y_len / 2.0),
                                                    sigma=sigma)
                    temporal = TemporalFilterCosineBump(weights=weights_j, kpeaks=kpeaks_j, delays=delays)
                    amplitude = _sample_uniform(rs, amp_range[0], amp_range[1])
                    filt = SpatioTemporalFilter(spatial, temporal, amplitude=amplitude)
                    bias = _sample_uniform(rs, bias_range[0], bias_range[1])
                    transfer = ScalarTransferFunction(f"Max(0, s + {bias})")

                    filters.append(filt)
                    transfers.append(transfer)
                    gids.append(gid)
                    positions.append((tx, ty))
                    types.append(name)
                    populations.append(population)
                    gid += 1

    meta = {
        "gids": np.array(gids, dtype=np.int64),
        "positions": np.array(positions, dtype=np.float32),
        "types": np.array(types),
        "populations": np.array(populations, dtype=object),
    }
    return filters, transfers, meta
