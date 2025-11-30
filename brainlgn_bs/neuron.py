"""
LGN neuron model built purely on the local filter implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .filters import GaussianSpatialFilter, TemporalFilterCosineBump, SpatioTemporalFilter
from .transfer import ScalarTransferFunction


@dataclass
class LGNNeuron:
    spatial_filter: GaussianSpatialFilter
    temporal_filter: TemporalFilterCosineBump
    transfer_function: ScalarTransferFunction
    amplitude: float = 1.0

    def __post_init__(self):
        self.linear_filter = SpatioTemporalFilter(
            spatial_filter=self.spatial_filter,
            temporal_filter=self.temporal_filter,
            amplitude=self.amplitude,
        )

    def evaluate(self,
                 stimulus,
                 frame_rate: float,
                 separable: bool = True,
                 downsample: int = 1) -> np.ndarray:
        """
        Evaluate separable LN pipeline (space -> time -> non-linearity).
        """
        if not separable:
            raise NotImplementedError("Non-separable path is not implemented in the minimal BS backend.")

        stim = np.asarray(stimulus, dtype=np.float64)
        if stim.ndim != 3:
            raise ValueError("stimulus must have shape (T, H, W).")

        T, H, W = stim.shape
        spatial_k = self.linear_filter.spatial_kernel(H, W) * self.linear_filter.amplitude_scale()
        temporal_k = self.linear_filter.temporal_kernel(T, frame_rate)

        spatial_resp = np.tensordot(stim, spatial_k, axes=((1, 2), (0, 1)))
        kernel_len = len(temporal_k)
        sig_tmp = np.zeros(kernel_len + len(spatial_resp) - 1, dtype=np.float64)
        sig_tmp[kernel_len - 1:] = spatial_resp
        lin_full = np.convolve(sig_tmp, temporal_k[::-1], mode="valid")

        rates = self.transfer_function(lin_full)

        if downsample and downsample > 1:
            rates = rates[::int(downsample)]

        return np.asarray(rates, dtype=np.float64)

    def update(self, stimulus, frame_rate: float):
        return self.evaluate(stimulus, frame_rate=frame_rate)


def create_simple_on_unit():
    """Helper constructing a trivial ON neuron for smoke tests."""
    spatial = GaussianSpatialFilter(sigma=(3.0, 3.0))
    temporal = TemporalFilterCosineBump(weights=(0.8, -0.4), kpeaks=(15.0, 45.0), delays=(0, 20))
    transfer = ScalarTransferFunction("Max(0, s)")
    return LGNNeuron(spatial, temporal, transfer, amplitude=1.0)
