"""
Transfer functions for the BrainLGN-BS pipeline.
"""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np


class ScalarTransferFunction:
    """Simple scalar non-linearity (currently supports ReLU + bias)."""

    def __init__(self, expression: str = "Max(0, s)"):
        self.transfer_function_string = expression
        bias = _parse_bias(expression)
        self.bias = 0.0 if bias is None else float(bias)
        self._callable: Callable[[np.ndarray], np.ndarray] = (
            lambda x: np.maximum(0.0, x + self.bias)
        )

    def __call__(self, x):
        return self._callable(np.asarray(x, dtype=np.float64))

    def to_dict(self):
        return {"expression": self.transfer_function_string, "bias": self.bias}


def _parse_bias(expr: str) -> Optional[float]:
    s = expr.replace(" ", "").lower()
    if not s.startswith("max(0,"):
        return None
    if not s.endswith(")"):
        return None
    inner = s[len("max(0,"):-1]
    if inner == "s":
        return 0.0
    if inner.startswith("s+"):
        try:
            return float(inner[2:])
        except ValueError:
            return None
    if inner.startswith("s-"):
        try:
            return -float(inner[2:])
        except ValueError:
            return None
    return None
