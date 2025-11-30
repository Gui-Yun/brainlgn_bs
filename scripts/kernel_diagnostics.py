"""
Diagnose spatial and temporal kernel differences between BrainLGN-BS and BMTK.

Usage:
    python brainlgn_bs/scripts/kernel_diagnostics.py configs/grating_single.json

Outputs:
    - Prints MAE/MaxAbs for spatial and temporal kernels.
    - Saves comparison figures into brainlgn_bs/results/.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Ensure local package import
SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PKG_ROOT.parent
for path in (PKG_ROOT.as_posix(), WORKSPACE_ROOT.as_posix()):
    if path not in sys.path:
        sys.path.insert(0, path)

from brainlgn_bs.config_parser import load_config
from brainlgn_bs.run import build_movie, _build_spatiotemporal_filter, _build_transfer
from brainlgn_bs.filters import GaussianSpatialFilter, TemporalFilterCosineBump

from bmtk.simulator.filternet.lgnmodel.spatialfilter import GaussianSpatialFilter as BmtkGaussian
from bmtk.simulator.filternet.lgnmodel.temporalfilter import TemporalFilterCosineBump as BmtkTemporal


def _get_neuron_cfg(cfg: Dict) -> Dict:
    if cfg.get("neurons"):
        return cfg["neurons"][0]
    return cfg.get("neuron", {})


def _ensure_results_dir():
    out_dir = PKG_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    return out_dir


def compare_spatial(ncfg: Dict, row_size: int, col_size: int) -> Tuple[np.ndarray, np.ndarray]:
    sigma = ncfg.get("spatial", {}).get("sigma", (2.0, 2.0))
    if isinstance(sigma, (int, float)):
        sigma = (float(sigma), float(sigma))
    translate = tuple(ncfg.get("spatial", {}).get("translate", (0.0, 0.0)))

    # BrainLGN-BS
    bs_filter = GaussianSpatialFilter(translate=translate, sigma=sigma)
    rows = np.arange(row_size, dtype=np.float64)
    cols = np.arange(col_size, dtype=np.float64)
    kernel_bs = bs_filter.kernel(rows, cols)

    # BMTK
    bmtk_filter = BmtkGaussian(translate=translate, sigma=sigma)
    kernel_obj = bmtk_filter.get_kernel(range(row_size), range(col_size), threshold=0.0)
    kernel_bmtk = kernel_obj.full()

    return kernel_bs, kernel_bmtk


def compare_temporal(ncfg: Dict, num_frames: int, frame_rate: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_cfg = ncfg.get("temporal", {})
    weights = tuple(t_cfg.get("weights", (0.6, -0.4)))
    kpeaks = tuple(t_cfg.get("kpeaks", (15.0, 45.0)))
    delays = tuple(t_cfg.get("delays", (0, 0)))

    # BrainLGN-BS
    bs_temp = TemporalFilterCosineBump(weights=weights, kpeaks=kpeaks, delays=delays)
    kernel_bs = bs_temp.resample(frame_rate=frame_rate, length=num_frames)

    # BMTK
    bmtk_temp = BmtkTemporal(weights=weights, kpeaks=kpeaks, delays=delays)
    t_range = np.arange(num_frames) * (1.0 / frame_rate)
    kernel_obj = bmtk_temp.get_kernel(t_range=t_range, threshold=0.0, reverse=True)
    kernel_bmtk = kernel_obj.full(truncate_t=False)
    kernel_bmtk = kernel_bmtk[:num_frames]

    time_axis = t_range[:len(kernel_bmtk)]
    return kernel_bs[:len(kernel_bmtk)], kernel_bmtk, time_axis


def plot_spatial(kernel_bs: np.ndarray,
                 kernel_bmtk: np.ndarray,
                 out_path: Path):
    diff = kernel_bs - kernel_bmtk
    vlim = max(np.max(np.abs(kernel_bs)), np.max(np.abs(kernel_bmtk)))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    im0 = axes[0].imshow(kernel_bmtk, cmap="bwr", vmin=-vlim, vmax=vlim)
    axes[0].set_title("BMTK spatial")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(kernel_bs, cmap="bwr", vmin=-vlim, vmax=vlim)
    axes[1].set_title("BrainLGN-BS spatial")
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(diff, cmap="PiYG")
    axes[2].set_title("Difference (BS - BMTK)")
    axes[2].set_xlabel("X")
    axes[2].set_ylabel("Y")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_temporal(kernel_bs: np.ndarray,
                  kernel_bmtk: np.ndarray,
                  time_axis: np.ndarray,
                  out_path: Path):
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    ax.plot(time_axis[:len(kernel_bmtk)], kernel_bmtk, label="BMTK", linewidth=2)
    ax.plot(time_axis[:len(kernel_bs)], kernel_bs, label="BrainLGN-BS", linestyle="--")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Kernel amplitude")
    ax.legend()
    ax.set_title("Temporal kernel comparison")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Kernel diagnostics between BrainLGN-BS and BMTK.")
    parser.add_argument("config", help="BrainLGN-BS configuration file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ncfg = _get_neuron_cfg(cfg)
    movie = build_movie(cfg)

    row_size = movie.data.shape[1]
    col_size = movie.data.shape[2]
    num_frames = movie.data.shape[0]
    frame_rate = movie.frame_rate

    kernel_bs_spatial, kernel_bmtk_spatial = compare_spatial(ncfg, row_size, col_size)
    spatial_diff = kernel_bs_spatial - kernel_bmtk_spatial
    spatial_mae = float(np.mean(np.abs(spatial_diff)))
    spatial_max = float(np.max(np.abs(spatial_diff)))

    kernel_bs_temporal, kernel_bmtk_temporal, t_axis = compare_temporal(ncfg, num_frames, frame_rate)
    temporal_diff = kernel_bs_temporal - kernel_bmtk_temporal[:len(kernel_bs_temporal)]
    temporal_mae = float(np.mean(np.abs(temporal_diff)))
    temporal_max = float(np.max(np.abs(temporal_diff)))

    out_dir = _ensure_results_dir()
    plot_spatial(kernel_bs_spatial, kernel_bmtk_spatial, out_dir / "spatial_kernel_comparison.png")
    plot_temporal(kernel_bs_temporal, kernel_bmtk_temporal, t_axis, out_dir / "temporal_kernel_comparison.png")

    print("Spatial kernel:")
    print(f"  shape={kernel_bs_spatial.shape}, MAE={spatial_mae:.4e}, MaxAbs={spatial_max:.4e}")
    print("Temporal kernel:")
    print(f"  length={len(kernel_bs_temporal)}, MAE={temporal_mae:.4e}, MaxAbs={temporal_max:.4e}")
    print(f"Figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
