"""
Command-line entry point for BrainLGN-BS.
"""
from __future__ import annotations
import os
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
from .config_parser import load_config
from .stimuli import drifting_grating, full_field_flash, from_npy, from_video, Movie
from .filters import GaussianSpatialFilter, TemporalFilterCosineBump, SpatioTemporalFilter
from .transfer import ScalarTransferFunction
from .neuron import LGNNeuron
from .generator import generate_population
from .poisson import generate_inhomogeneous_poisson
from .io_output import write_spikes_csv, write_spikes_h5, write_rates_h5
from .network_loader import load_sonata_population


def _ensure_dir(path: str, overwrite: bool) -> None:
    if os.path.isdir(path):
        if not overwrite:
            return
    else:
        os.makedirs(path, exist_ok=True)


def build_movie(cfg: Dict[str, Any]) -> Movie:
    inp = cfg["inputs"]
    mod = inp.get("module", "grating").lower()
    run = cfg.get("run", {})
    frame_rate = float(run.get("frame_rate", inp.get("frame_rate", 1000.0)))

    if mod == "grating":
        return drifting_grating(
            row_size=int(inp.get("row_size", 120)),
            col_size=int(inp.get("col_size", 240)),
            frame_rate=frame_rate,
            duration=float(inp.get("duration", run.get("tstop", 1000.0) / 1000.0)),
            gray_screen=float(inp.get("gray_screen_dur", 0.0)),
            cpd=float(inp.get("cpd", 0.04)),
            temporal_f=float(inp.get("temporal_f", 4.0)),
            theta=float(inp.get("theta", 0.0)),
            contrast=float(inp.get("contrast", 1.0)),
            phase=float(inp.get("phase", 0.0)),
        )
    if mod == "flash":
        return full_field_flash(
            row_size=int(inp.get("row_size", 120)),
            col_size=int(inp.get("col_size", 240)),
            frame_rate=frame_rate,
            pre=float(inp.get("pre", 0.2)),
            on=float(inp.get("on", 0.2)),
            off=float(inp.get("off", 0.2)),
            post=float(inp.get("post", 0.2)),
            max_intensity=float(inp.get("max_intensity", 1.0)),
        )
    if mod == "npy":
        return from_npy(inp["path"], frame_rate=frame_rate)
    if mod == "movie":
        path = inp.get("data_file") or inp.get("path")
        if path is None:
            raise ValueError("movie input requires 'data_file' or 'path'.")
        data = np.load(path)
        if isinstance(data, np.lib.npyio.NpzFile):
            if "frames" in data:
                arr = data["frames"]
            else:
                arr = data[list(data.keys())[0]]
        else:
            arr = data
        return Movie(arr, frame_rate=frame_rate)
    if mod == "video":
        return from_video(inp["path"], to_gray=bool(inp.get("to_gray", True)), target_frame_rate=frame_rate)
    raise ValueError(f"Unknown input module: {mod}")


def _build_spatiotemporal_filter(ncfg: Dict[str, Any]) -> SpatioTemporalFilter:
    s_cfg = ncfg.get("spatial", {})
    sigma = s_cfg.get("sigma", (2.0, 2.0))
    if isinstance(sigma, (int, float)):
        sigma = (float(sigma), float(sigma))
    translate = s_cfg.get("translate", (0.0, 0.0))
    spatial = GaussianSpatialFilter(translate=tuple(translate), sigma=tuple(sigma))

    t_cfg = ncfg.get("temporal", {})
    weights = tuple(t_cfg.get("weights", (0.6, -0.4)))
    kpeaks = tuple(t_cfg.get("kpeaks", (15.0, 45.0)))
    delays = tuple(t_cfg.get("delays", (0, 0)))
    temporal = TemporalFilterCosineBump(weights=weights, kpeaks=kpeaks, delays=delays)

    amplitude = float(ncfg.get("amplitude", 1.0))
    return SpatioTemporalFilter(spatial, temporal, amplitude=amplitude)


def _build_transfer(ncfg: Dict[str, Any]) -> ScalarTransferFunction:
    bias = float(ncfg.get("transfer", {}).get("bias", 0.0))
    return ScalarTransferFunction(f"Max(0, s + {bias})")


def _evaluate_population(filters: List[SpatioTemporalFilter],
                         transfers: List[ScalarTransferFunction],
                         movie: Movie,
                         backend: str,
                         separable: bool,
                         downsample: int,
                         batch_size=None):
    stim = movie.data
    frame_rate = movie.frame_rate
    backend = backend.lower()

    if not separable:
        raise NotImplementedError("Non-separable evaluation is not supported in the minimal implementation.")

    if backend in ("brainstate", "jax", "bs"):
        from .bs_backend import eval_separable_multi_batched
        return eval_separable_multi_batched(filters, transfers, stim, frame_rate=frame_rate,
                                            downsample=downsample, batch_size=batch_size)

    rates = []
    for lf, tf in zip(filters, transfers):
        nrn = LGNNeuron(lf.spatial_filter, lf.temporal_filter, tf, amplitude=lf.amplitude)
        rates.append(nrn.evaluate(stim, frame_rate=frame_rate, separable=True, downsample=downsample))
    return np.stack(rates, axis=0)


def _build_from_networks(cfg: Dict[str, Any]) -> Tuple[List[SpatioTemporalFilter], List[ScalarTransferFunction], List[Dict[str, Any]]]:
    network_cfg = cfg.get("networks", {})
    node_specs = network_cfg.get("nodes", [])
    filters: List[SpatioTemporalFilter] = []
    transfers: List[ScalarTransferFunction] = []
    meta: List[Dict[str, Any]] = []
    base_dir = cfg["manifest"]["BASE_DIR"]
    for spec in node_specs:
        nodes_file = spec.get("nodes_file")
        node_types_file = spec.get("node_types_file")
        if not nodes_file or not node_types_file:
            raise ValueError("Each network node spec must include 'nodes_file' and 'node_types_file'.")
        if not os.path.isabs(nodes_file):
            nodes_file = os.path.normpath(os.path.join(base_dir, nodes_file))
        if not os.path.isabs(node_types_file):
            node_types_file = os.path.normpath(os.path.join(base_dir, node_types_file))
        population = spec.get("population")
        flist, tlist, mlist = load_sonata_population(nodes_file, node_types_file, population=population)
        filters.extend(flist)
        transfers.extend(tlist)
        meta.extend(mlist)
    if not filters:
        raise ValueError("No neurons were loaded from network configuration.")
    return filters, transfers, meta


def _build_from_neuron_list(neurons_cfg: List[Dict[str, Any]]) -> Tuple[List[SpatioTemporalFilter], List[ScalarTransferFunction], List[Dict[str, Any]]]:
    filters: List[SpatioTemporalFilter] = []
    transfers: List[ScalarTransferFunction] = []
    meta: List[Dict[str, Any]] = []
    for idx, ncfg in enumerate(neurons_cfg):
        filt = _build_spatiotemporal_filter(ncfg)
        transfer = _build_transfer(ncfg)
        filters.append(filt)
        transfers.append(transfer)
        meta.append({
            "population": ncfg.get("population", "default"),
            "node_id": int(ncfg.get("node_id", idx)),
            "position": tuple(ncfg.get("spatial", {}).get("translate", (0.0, 0.0))),
            "type_id": ncfg.get("type_id"),
        })
    return filters, transfers, meta


def _build_from_population(cell_types_cfg, layout_cfg, base_seed: int) -> Tuple[List[SpatioTemporalFilter], List[ScalarTransferFunction], List[Dict[str, Any]]]:
    filters, transfers, meta = generate_population(cell_types_cfg, layout_cfg, base_seed=base_seed)
    gids = meta.get("gids", np.arange(len(filters)))
    positions = meta.get("positions", np.zeros((len(filters), 2), dtype=np.float32))
    types = meta.get("types", np.array(["LGN"] * len(filters)))
    populations_arr = meta.get("populations", np.array(["default"] * len(filters), dtype=object))
    meta_list: List[Dict[str, Any]] = []
    for gid, pos, typ, pop in zip(gids, positions, types, populations_arr):
        meta_list.append({
            "population": str(pop),
            "node_id": int(gid),
            "position": (float(pos[0]), float(pos[1])),
            "type_id": typ,
        })
    return filters, transfers, meta_list


def _build_single_neuron(ncfg: Dict[str, Any]) -> Tuple[List[SpatioTemporalFilter], List[ScalarTransferFunction], List[Dict[str, Any]]]:
    filt = _build_spatiotemporal_filter(ncfg)
    transfer = _build_transfer(ncfg)
    meta = [{
        "population": ncfg.get("population", "default"),
        "node_id": int(ncfg.get("node_id", 0)),
        "position": tuple(ncfg.get("spatial", {}).get("translate", (0.0, 0.0))),
        "type_id": ncfg.get("type_id"),
    }]
    return [filt], [transfer], meta


def _organize_rates_by_population(rates: np.ndarray,
                                  meta: List[Dict[str, Any]],
                                  times: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
    pop_data: Dict[str, Dict[str, Any]] = {}
    for idx, info in enumerate(meta):
        population = info.get("population", "default")
        node_id = int(info.get("node_id", idx))
        entry = pop_data.setdefault(population, {"node_ids": [], "rates": []})
        entry["node_ids"].append(node_id)
        entry["rates"].append(rates[idx])

    organized: Dict[str, Dict[str, np.ndarray]] = {}
    for population, pdata in pop_data.items():
        node_ids = np.asarray(pdata["node_ids"], dtype=np.int64)
        rate_stack = np.stack(pdata["rates"], axis=0)
        order = np.argsort(node_ids)
        organized[population] = {
            "node_ids": node_ids[order],
            "rates": rate_stack[order],
            "times": times,
        }
    return organized


def run_config(cfg: Dict[str, Any]) -> None:
    out_cfg = cfg.get("output", {})
    out_dir = out_cfg.get("output_dir", cfg["manifest"]["OUTPUT_DIR"])
    overwrite = bool(out_cfg.get("overwrite_output_dir", True))
    _ensure_dir(out_dir, overwrite)

    movie = build_movie(cfg)

    backend = cfg.get("run", {}).get("backend", os.getenv("BRAINLGN_BACKEND", "brainstate"))
    separable = bool(cfg.get("run", {}).get("separable", True))
    downsample = int(cfg.get("run", {}).get("downsample", 1))
    batch_size = cfg.get("run", {}).get("batch_size", None)

    neurons_cfg = cfg.get("neurons")
    cell_types_cfg = cfg.get("cell_types")
    layout_cfg = cfg.get("layout")
    networks_cfg = cfg.get("networks")

    if networks_cfg:
        filters, transfers, meta = _build_from_networks(cfg)
    elif cell_types_cfg and layout_cfg:
        filters, transfers, meta = _build_from_population(cell_types_cfg, layout_cfg,
                                                          base_seed=int(cfg.get("run", {}).get("base_seed", 0)))
    elif neurons_cfg:
        filters, transfers, meta = _build_from_neuron_list(neurons_cfg)
    else:
        filters, transfers, meta = _build_single_neuron(cfg.get("neuron", {}))

    rates = _evaluate_population(filters, transfers, movie, backend, separable, downsample, batch_size)
    if rates.ndim == 1:
        rates = rates[None, :]

    dt = downsample / movie.frame_rate
    times = np.arange(rates.shape[1], dtype=np.float64) * dt

    rates_by_pop = _organize_rates_by_population(rates, meta, times)

    if out_cfg.get("rates_h5"):
        write_rates_h5(os.path.join(out_dir, out_cfg["rates_h5"]), rates_by_pop)

    base_seed = int(cfg.get("run", {}).get("base_seed", 0))
    spikes = generate_inhomogeneous_poisson(rates, dt=dt, meta=meta, base_seed=base_seed)
    spikes_ms = {pop: {"timestamps": data["timestamps"] * 1000.0, "node_ids": data["node_ids"]}
                 for pop, data in spikes.items()}

    if out_cfg.get("spikes_csv"):
        write_spikes_csv(os.path.join(out_dir, out_cfg["spikes_csv"]), spikes_ms)
    if out_cfg.get("spikes_h5"):
        write_spikes_h5(os.path.join(out_dir, out_cfg["spikes_h5"]), spikes_ms)

    print(f"Wrote outputs to: {out_dir}")


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print("Usage: python -m brainlgn_bs.run path/to/config.json")
        return 1
    cfg = load_config(argv[0])
    run_config(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
