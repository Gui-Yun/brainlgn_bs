"""
Compare BrainLGN-BS outputs with BMTK reference implementation.

Usage
-----
python brainlgn_bs/scripts/compare_with_bmtk.py path/to/config.json

The script will:
 1. Load a BrainLGN-BS configuration.
 2. Build the stimulus movie defined in the config.
 3. Evaluate the neuron(s) using both BrainLGN-BS (pure NumPy path) and
    BMTK's LNUnit reference.
 4. Report MAE/MaxAbs differences for each neuron and overall.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt

# Ensure local package is importable when running as a script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
for path in (PKG_ROOT, WORKSPACE_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from brainlgn_bs.config_parser import load_config
from brainlgn_bs.run import build_movie, _build_spatiotemporal_filter, _build_transfer
from brainlgn_bs.neuron import LGNNeuron

# BMTK reference imports
from bmtk.simulator.filternet.lgnmodel.spatialfilter import GaussianSpatialFilter as BmtkGaussian
from bmtk.simulator.filternet.lgnmodel.temporalfilter import TemporalFilterCosineBump as BmtkTemporal
from bmtk.simulator.filternet.lgnmodel.linearfilter import SpatioTemporalFilter as BmtkSpatioTemporal
from bmtk.simulator.filternet.lgnmodel.transferfunction import ScalarTransferFunction as BmtkTransfer
from bmtk.simulator.filternet.lgnmodel.lnunit import LNUnit as BmtkLNUnit
from bmtk.simulator.filternet.lgnmodel.movie import Movie as BmtkMovie


def _extract_neuron_configs(cfg: Dict) -> Tuple[List[Dict], Dict]:
    """Return a list of neuron configs and run settings."""
    run_cfg = cfg.get("run", {})
    neurons_cfg = []

    if cfg.get("cell_types") and cfg.get("layout"):
        raise ValueError("Population configs are not supported in this comparison script.")

    if cfg.get("neurons"):
        neurons_cfg = list(cfg["neurons"])
    else:
        neurons_cfg = [cfg.get("neuron", {})]

    return neurons_cfg, run_cfg


def _build_bmtk_components(ncfg: Dict) -> Tuple[BmtkSpatioTemporal, BmtkTransfer]:
    spatial_cfg = ncfg.get("spatial", {})
    sigma = spatial_cfg.get("sigma", (2.0, 2.0))
    if isinstance(sigma, (int, float)):
        sigma = (float(sigma), float(sigma))
    translate = spatial_cfg.get("translate", (0.0, 0.0))

    temporal_cfg = ncfg.get("temporal", {})
    weights = temporal_cfg.get("weights", (0.6, -0.4))
    kpeaks = temporal_cfg.get("kpeaks", (15.0, 45.0))
    delays = temporal_cfg.get("delays", (0, 0))

    amplitude = float(ncfg.get("amplitude", 1.0))
    bias = float(ncfg.get("transfer", {}).get("bias", 0.0))

    spatial = BmtkGaussian(translate=translate, sigma=sigma)
    temporal = BmtkTemporal(weights=weights, kpeaks=kpeaks, delays=delays)
    st_filter = BmtkSpatioTemporal(spatial, temporal, amplitude=amplitude)
    transfer = BmtkTransfer(f"Max(0, s + {bias})")
    return st_filter, transfer


def _ensure_results_dir() -> Path:
    out_dir = Path(PKG_ROOT) / "results"
    out_dir.mkdir(exist_ok=True)
    return out_dir


def _save_rate_plots(rates_bs: np.ndarray, rates_bmtk: np.ndarray, idx: int):
    out_dir = _ensure_results_dir()
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.plot(rates_bmtk, label="BMTK", linewidth=2)
    ax.plot(rates_bs, label="BrainLGN-BS", linestyle="--")
    ax.set_title(f"Neuron {idx} rates")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Rate (Hz)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"rates_neuron_{idx}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(8, 3))
    diff = rates_bs - rates_bmtk
    ax.plot(diff)
    ax.set_title(f"Neuron {idx} (BS - BMTK)")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Rate diff (Hz)")
    fig.tight_layout()
    fig.savefig(out_dir / f"rates_diff_neuron_{idx}.png", dpi=150)
    plt.close(fig)


def compare(config_path: str, verbose: bool = True, save_plots: bool = False):
    cfg = load_config(config_path)
    neurons_cfg, run_cfg = _extract_neuron_configs(cfg)
    downsample = int(run_cfg.get("downsample", 1))

    movie = build_movie(cfg)
    stim = np.asarray(movie.data, dtype=np.float64)
    frame_rate = float(movie.frame_rate)

    bmtk_movie = BmtkMovie(stim, frame_rate=frame_rate)

    mae_list = []
    maxabs_list = []

    for idx, ncfg in enumerate(neurons_cfg):
        # BrainLGN-BS evaluation
        filt_bs = _build_spatiotemporal_filter(ncfg)
        tf_bs = _build_transfer(ncfg)
        neuron_bs = LGNNeuron(filt_bs.spatial_filter, filt_bs.temporal_filter, tf_bs, amplitude=filt_bs.amplitude)
        rates_bs = neuron_bs.evaluate(stim, frame_rate=frame_rate, separable=True, downsample=downsample)

        # BMTK reference
        st_filter_bmtk, transfer_bmtk = _build_bmtk_components(ncfg)
        lnunit = BmtkLNUnit(st_filter_bmtk, transfer_bmtk)
        _, rates_bmtk = lnunit.get_cursor(bmtk_movie, separable=True).evaluate()
        rates_bmtk = np.asarray(rates_bmtk, dtype=np.float64)
        if downsample and downsample > 1:
            rates_bmtk = rates_bmtk[::downsample]

        min_len = min(len(rates_bs), len(rates_bmtk))
        rates_bs = rates_bs[:min_len]
        rates_bmtk = rates_bmtk[:min_len]

        diff = rates_bs - rates_bmtk
        mae = float(np.mean(np.abs(diff)))
        maxabs = float(np.max(np.abs(diff)))

        mae_list.append(mae)
        maxabs_list.append(maxabs)

        if verbose:
            print(f"Neuron {idx}: MAE={mae:.3e}, MaxAbs={maxabs:.3e}")
        if save_plots:
            _save_rate_plots(rates_bs, rates_bmtk, idx)

    if verbose:
        if mae_list:
            print("Overall:")
            print(f"  MAE mean={np.mean(mae_list):.3e}, max={np.max(mae_list):.3e}")
            print(f"  MaxAbs mean={np.mean(maxabs_list):.3e}, max={np.max(maxabs_list):.3e}")
        else:
            print("No neurons found in configuration.")


def main():
    parser = argparse.ArgumentParser(description="Compare BrainLGN-BS with BMTK outputs.")
    parser.add_argument("config", help="BrainLGN-BS JSON configuration file.")
    parser.add_argument("--save-plots", action="store_true", help="Save rate comparison plots to results/.")
    args = parser.parse_args()

    compare(args.config, save_plots=args.save_plots)


if __name__ == "__main__":
    main()
