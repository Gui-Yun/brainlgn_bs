"""
Local implementations of spatial/temporal filters used by the BrainLGN-BS
pipeline. These classes are intentionally lightweight but mirror the public
surface of the BMTK counterparts closely enough to reuse existing configs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple
import math
import numpy as np


def _to_tuple2(val, dtype=float) -> Tuple[float, float]:
    if isinstance(val, (list, tuple)):
        if len(val) != 2:
            raise ValueError("Expected a sequence of length 2.")
        return dtype(val[0]), dtype(val[1])
    return dtype(val), dtype(val)


class GaussianSpatialFilter:
    """Simple 2D Gaussian with optional rotation and translation."""

    def __init__(self,
                 translate: Tuple[float, float] = (0.0, 0.0),
                 sigma: Tuple[float, float] = (1.0, 1.0),
                 rotation: float = 0.0):
        sx, sy = _to_tuple2(sigma, float)
        if sx <= 0 or sy <= 0:
            raise ValueError("sigma components must be positive.")
        self.translate = (float(translate[0]), float(translate[1]))
        self.sigma = (sx, sy)
        self.rotation = float(rotation)

    def kernel(self, row_range: Iterable[int], col_range: Iterable[int]) -> np.ndarray:
        rows = np.asarray(list(row_range), dtype=np.float64)
        cols = np.asarray(list(col_range), dtype=np.float64)
        if rows.ndim != 1 or cols.ndim != 1:
            raise ValueError("row_range/col_range must be 1D sequences.")

        yy, xx = np.meshgrid(rows, cols, indexing="ij")  # array axes match stimulus indexing

        cx = (cols[0] + cols[-1]) * 0.5 + self.translate[0]
        cy = (rows[0] + rows[-1]) * 0.5 + self.translate[1]
        x = xx - cx
        y = yy - cy

        if self.rotation:
            theta = math.radians(self.rotation)
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            xr = x * cos_t + y * sin_t
            yr = -x * sin_t + y * cos_t
            x, y = xr, yr

        sx, sy = self.sigma
        kernel = np.exp(-0.5 * ((x / sx) ** 2 + (y / sy) ** 2))
        total = np.sum(kernel)
        if total > 0:
            kernel /= total
        return kernel


def _nlin(x: np.ndarray) -> np.ndarray:
    eps = 1e-20
    return np.log(np.asarray(x, dtype=np.float64) + eps)


def _invnl(x: np.ndarray) -> np.ndarray:
    eps = 1e-20
    return np.exp(np.asarray(x, dtype=np.float64)) - eps


def _raised_cosine_ff(x: np.ndarray, c: np.ndarray, dc: float) -> np.ndarray:
    vals = (x - c) * np.pi / (dc * 2.0)
    vals = np.clip(vals, -np.pi, np.pi)
    return (np.cos(vals) + 1.0) / 2.0


def _normalize_cols(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=0)
    norms[norms == 0] = 1.0
    return mat / norms


class TemporalFilterCosineBump:
    """Temporal filter implementation mirroring BMTK's cosine-bump basis."""

    def __init__(self,
                 weights: Tuple[float, float] = (0.6, -0.4),
                 kpeaks: Tuple[float, float] = (15.0, 45.0),
                 delays: Tuple[int, int] = (0, 0),
                 nkt: int = 600,
                 base_dt: float = 0.001):
        if len(weights) != 2 or len(kpeaks) != 2 or len(delays) != 2:
            raise ValueError("weights, kpeaks, delays must have length 2.")
        if weights[0] <= 0:
            raise ValueError("First weight must be positive to mimic ON peak.")
        if kpeaks[0] >= kpeaks[1]:
            raise ValueError("kpeaks must be increasing.")
        if delays[0] > delays[1]:
            raise ValueError("delays must be non-decreasing.")

        self.weights = np.asarray(weights, dtype=np.float64)
        self.kpeaks = np.asarray(kpeaks, dtype=np.float64)
        self.delays = np.asarray(delays, dtype=int)
        self.nkt = int(nkt)
        self.base_dt = float(base_dt)

        self._t_support = np.arange(self.nkt, dtype=np.float64) * self.base_dt
        self._kernel = self._build_kernel()

    @property
    def t_support(self) -> np.ndarray:
        return self._t_support

    def _build_kernel(self) -> np.ndarray:
        b = 0.3
        ncos = len(self.weights)
        ylim = np.array([100.0, 200.0], dtype=np.float64)

        yrnge = _nlin(ylim + b)
        db = (yrnge[-1] - yrnge[0]) / (ncos - 1)
        ctrs = _nlin(self.kpeaks)
        mxt = _invnl(yrnge[ncos - 1] + 2 * db) - b
        kt0 = np.arange(0, mxt, 1.0)
        log_time = _nlin(kt0 + b)

        basis_list = []
        for kk in range(ncos):
            basis_list.append(_raised_cosine_ff(log_time, ctrs[kk], db))
        kbasis = np.stack(basis_list, axis=1)
        kbasis = kbasis[::-1, :]

        if kbasis.shape[0] < self.nkt:
            pad = np.zeros((self.nkt - kbasis.shape[0], ncos))
            kbasis = np.vstack([pad, kbasis])
        else:
            kbasis = kbasis[-self.nkt:, :]

        kbasis = _normalize_cols(kbasis)

        # Apply delays by padding zeros to each column
        col0 = np.concatenate([kbasis[:, 0], np.zeros(self.delays[0])], axis=0)
        col1 = np.concatenate([kbasis[:, 1], np.zeros(self.delays[1])], axis=0)
        len_diff = int(self.delays[1] - self.delays[0])
        if len_diff > 0:
            col1 = col1[len_diff:]
        elif len_diff < 0:
            col0 = col0[-len_diff:]

        length = max(len(col0), len(col1))
        if len(col0) < length:
            col0 = np.concatenate([np.zeros(length - len(col0)), col0])
        if len(col1) < length:
            col1 = np.concatenate([np.zeros(length - len(col1)), col1])

        kbasis2 = np.stack([col0, col1], axis=1)
        kbasis2 = _normalize_cols(kbasis2)

        weights_column = self.weights[:, None]
        kernel = kbasis2 @ weights_column
        kernel = kernel[:, 0][::-1]
        return kernel

    def resample(self, frame_rate: float, length: int | None = None) -> np.ndarray:
        target_dt = 1.0 / float(frame_rate)
        if length is None:
            duration = self._t_support[-1] + self.base_dt
            length = int(math.ceil(duration / target_dt))
        times = np.arange(length, dtype=np.float64) * target_dt
        kernel = np.interp(times, np.arange(len(self._kernel)) * self.base_dt, self._kernel, left=0.0, right=0.0)
        kernel = kernel[::-1]
        kernel = np.roll(kernel, 1)
        kernel[0] = 0.0
        return kernel


@dataclass
class SpatioTemporalFilter:
    spatial_filter: GaussianSpatialFilter
    temporal_filter: TemporalFilterCosineBump
    amplitude: float = 1.0

    def spatial_kernel(self, height: int, width: int) -> np.ndarray:
        rows = np.arange(height)
        cols = np.arange(width)
        kernel = self.spatial_filter.kernel(rows, cols)
        return kernel

    def temporal_kernel(self, num_frames: int, frame_rate: float) -> np.ndarray:
        return self.temporal_filter.resample(frame_rate, length=num_frames)

    def amplitude_scale(self) -> float:
        return float(self.amplitude)
