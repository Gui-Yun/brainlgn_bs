"""
BrainState/JAX backend for the BrainLGN-BS pipeline.
"""
from __future__ import annotations
import os
from typing import Iterable
import numpy as np
try:
    import jax
    if os.getenv("BRAINLGN_JAX_X64", "1").lower() not in ("0", "false", "no"):
        try:
            jax.config.update("jax_enable_x64", True)
        except Exception:
            pass
    import jax.numpy as jnp
except Exception:
    jax = None
    jnp = None
from .filters import SpatioTemporalFilter
from .transfer import ScalarTransferFunction


def _require_jax():
    if jnp is None:
        raise ImportError("JAX is required for the BrainLGN-BS backend. Install jax/jaxlib.")


def _check_finite(arr: np.ndarray, name: str):
    if not np.all(np.isfinite(arr)):
        raise FloatingPointError(f"Non-finite values detected in {name}.")


def eval_separable(linear_filter: SpatioTemporalFilter,
                   transfer_function: ScalarTransferFunction,
                   stimulus: np.ndarray,
                   frame_rate: float,
                   downsample: int = 1) -> np.ndarray:
    _require_jax()
    stim = np.asarray(stimulus, dtype=np.float64)
    if stim.ndim != 3:
        raise ValueError("stimulus must have shape (T, H, W).")
    T, H, W = stim.shape
    spatial = linear_filter.spatial_kernel(H, W) * linear_filter.amplitude_scale()
    temporal = linear_filter.temporal_kernel(T, frame_rate)
    _check_finite(stim, "stimulus")
    _check_finite(spatial, "spatial_kernel")
    _check_finite(temporal, "temporal_kernel")
    stim_j = jnp.asarray(stim)
    spatial_j = jnp.asarray(spatial)
    temporal_j = jnp.asarray(temporal)
    spatial_resp = jnp.tensordot(stim_j, spatial_j, axes=((1, 2), (0, 1)))
    pad = temporal_j.shape[0] - 1
    sig = jnp.concatenate([jnp.zeros((pad,), dtype=spatial_resp.dtype), spatial_resp])
    lin = jnp.convolve(sig, temporal_j[::-1], mode="valid")
    bias = float(transfer_function.bias)
    rates = jnp.maximum(0.0, lin + bias)
    if downsample and downsample > 1:
        rates = rates[::int(downsample)]
    return np.asarray(rates)


def eval_separable_multi(linear_filters: Iterable[SpatioTemporalFilter],
                         transfer_functions: Iterable[ScalarTransferFunction],
                         stimulus: np.ndarray,
                         frame_rate: float,
                         downsample: int = 1) -> np.ndarray:
    _require_jax()
    stim = np.asarray(stimulus, dtype=np.float64)
    if stim.ndim != 3:
        raise ValueError("stimulus must have shape (T, H, W).")
    T, H, W = stim.shape
    lfs = list(linear_filters)
    tfs = list(transfer_functions)
    if len(lfs) != len(tfs):
        raise ValueError("linear_filters and transfer_functions must have the same length.")
    N = len(lfs)
    if N == 0:
        return np.zeros((0, T), dtype=np.float64)
    spatial_stack = []
    temporal_stack = []
    bias_list = []
    for lf, tf in zip(lfs, tfs):
        sk = lf.spatial_kernel(H, W) * lf.amplitude_scale()
        tk = lf.temporal_kernel(T, frame_rate)
        _check_finite(sk, "spatial_kernel")
        _check_finite(tk, "temporal_kernel")
        spatial_stack.append(sk)
        temporal_stack.append(tk)
        bias_list.append(float(tf.bias))
    spatial_arr = np.stack(spatial_stack, axis=0)
    temporal_arr = np.stack(temporal_stack, axis=0)
    _check_finite(spatial_arr, "spatial_stack")
    _check_finite(temporal_arr, "temporal_stack")
    stim_j = jnp.asarray(stim)
    spatial_j = jnp.asarray(spatial_arr)
    temporal_j = jnp.asarray(temporal_arr)
    spatial_resp = jnp.tensordot(stim_j, spatial_j, axes=((1, 2), (1, 2)))
    pad = temporal_j.shape[1] - 1
    def _conv(sig, kern):
        sig_pad = jnp.concatenate([jnp.zeros((pad,), dtype=sig.dtype), sig])
        return jnp.convolve(sig_pad, kern[::-1], mode="valid")
    responses = jax.vmap(_conv, in_axes=(1, 0), out_axes=1)(spatial_resp, temporal_j)
    responses = jnp.transpose(responses)
    bias = jnp.asarray(np.array(bias_list, dtype=np.float64))[:, None]
    rates = jnp.maximum(0.0, responses + bias)
    if downsample and downsample > 1:
        rates = rates[:, ::int(downsample)]
    return np.asarray(rates)


def eval_separable_multi_batched(linear_filters, transfer_functions, stimulus, frame_rate, downsample=1, batch_size=None):
    lfs = list(linear_filters)
    tfs = list(transfer_functions)
    if batch_size is None or batch_size <= 0 or batch_size >= len(lfs):
        return eval_separable_multi(lfs, tfs, stimulus, frame_rate=frame_rate, downsample=downsample)
    chunks = []
    for start in range(0, len(lfs), batch_size):
        end = min(len(lfs), start + batch_size)
        chunks.append(eval_separable_multi(lfs[start:end], tfs[start:end], stimulus, frame_rate=frame_rate, downsample=downsample))
    return np.concatenate(chunks, axis=0)
