"""
SONATA-style output writers for BrainLGN-BS.
"""

from __future__ import annotations

from typing import Dict
import numpy as np
import csv
import h5py


def write_rates_h5(path: str, data_by_pop: Dict[str, Dict[str, np.ndarray]]) -> None:
    """Write firing rates using BMTK/SONATA-style layout."""
    with h5py.File(path, "w") as f:
        root = f.create_group("firing_rates")
        for population, pdata in data_by_pop.items():
            pop_grp = root.create_group(population)
            pop_grp.create_dataset("node_id", data=np.asarray(pdata["node_ids"], dtype=np.uint64))
            pop_grp.create_dataset("times", data=np.asarray(pdata["times"], dtype=np.float64))
            rates = np.asarray(pdata["rates"], dtype=np.float64)
            pop_grp.create_dataset("firing_rates_Hz", data=rates.T)


def write_spikes_h5(path: str, spikes_by_pop: Dict[str, Dict[str, np.ndarray]], units: str = "ms") -> None:
    """Write spikes in SONATA format."""
    with h5py.File(path, "w") as f:
        root = f.create_group("spikes")
        for population, sdata in spikes_by_pop.items():
            pop_grp = root.create_group(population)
            ts = np.asarray(sdata["timestamps"], dtype=np.float64)
            pop_grp.create_dataset("timestamps", data=ts)
            pop_grp["timestamps"].attrs["units"] = units
            pop_grp.create_dataset("node_ids", data=np.asarray(sdata["node_ids"], dtype=np.uint64))


def write_spikes_csv(path: str, spikes_by_pop: Dict[str, Dict[str, np.ndarray]], units: str = "ms") -> None:
    """Write spikes to CSV matching BMTK column order."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter=" ")
        writer.writerow(["timestamps", "population", "node_ids"])
        for population, sdata in spikes_by_pop.items():
            ts = np.asarray(sdata["timestamps"], dtype=np.float64)
            node_ids = np.asarray(sdata["node_ids"], dtype=np.int64)
            for t, nid in zip(ts, node_ids):
                writer.writerow([float(t), population, int(nid)])
