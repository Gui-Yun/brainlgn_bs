"""
BrainLGN-BS: Minimal LGN network simulator implemented with pure NumPy/JAX
and without any BMTK runtime dependencies.

The package exposes a small API surface that mirrors the brainlgn-X project
but is backed entirely by lightweight local implementations.
"""

from . import (
    stimuli,
    filters,
    transfer,
    neuron,
    bs_backend,
    generator,
    poisson,
    io_output,
    run,
    config_parser,
    network_loader,
)

__all__ = [
    "stimuli",
    "filters",
    "transfer",
    "neuron",
    "bs_backend",
    "generator",
    "poisson",
    "io_output",
    "run",
    "config_parser",
    "network_loader",
]
