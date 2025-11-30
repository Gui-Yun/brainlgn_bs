"""
Poisson spike generation for BrainLGN-BS.
"""

from typing import Dict, List, Tuple
import numpy as np


def _gen_seeds(n: int, base_seed: int) -> np.ndarray:
    rs = np.random.RandomState(base_seed)
    return rs.randint(0, 2**31 - 1, size=n)


def generate_inhomogeneous_poisson(rates_hz: np.ndarray,
                                   dt: float,
                                   meta: List[Dict[str, any]],
                                   base_seed: int = 0) -> Dict[str, Dict[str, np.ndarray]]:
    rates = np.asarray(rates_hz, dtype=np.float64)
    if rates.ndim == 1:
        rates = rates[None, :]

    n, t = rates.shape
    if len(meta) != n:
        raise ValueError("Meta length must match number of rate traces.")

    p = 1.0 - np.exp(-rates * float(dt))
    p = np.clip(p, 0.0, 1.0)

    seeds = _gen_seeds(n, base_seed)

    spikes: Dict[str, Dict[str, List[np.ndarray]]] = {}

    for idx in range(n):
        rng = np.random.RandomState(int(seeds[idx]))
        mask = rng.rand(t) < p[idx]
        if not np.any(mask):
            continue
        ti = np.nonzero(mask)[0]
        timestamps = ti.astype(np.float64) * float(dt)

        info = meta[idx]
        population = info.get("population", "default")
        node_id = int(info.get("node_id", idx))

        entry = spikes.setdefault(population, {"timestamps": [], "node_ids": []})
        entry["timestamps"].append(timestamps)
        entry["node_ids"].append(np.full(timestamps.size, node_id, dtype=np.int64))

    # Convert to arrays and sort by timestamps within each population
    result: Dict[str, Dict[str, np.ndarray]] = {}
    for pop, data in spikes.items():
        if not data["timestamps"]:
            continue
        ts = np.concatenate(data["timestamps"])
        ids = np.concatenate(data["node_ids"])
        order = np.argsort(ts, kind="mergesort")
        result[pop] = {
            "timestamps": ts[order],
            "node_ids": ids[order]
        }
    return result
