"""
Visual stimuli generators and a minimal Movie container for the BrainLGN-BS
pipeline. All functions operate purely on NumPy arrays.
"""

from typing import Optional, Tuple
import math
import numpy as np


class Movie:
    """Container pairing a (T, H, W) array with metadata."""

    def __init__(self, data: np.ndarray, frame_rate: float):
        arr = np.asarray(data)
        if arr.ndim != 3:
            raise ValueError("Movie data must have shape (T, H, W).")
        self.data = arr
        self.frame_rate = float(frame_rate)
        self.t_range = np.arange(arr.shape[0], dtype=np.float64) / self.frame_rate

    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.data.shape

    def as_array(self) -> np.ndarray:
        return self.data


def drifting_grating(row_size: int,
                     col_size: int,
                     frame_rate: float,
                     duration: float,
                     gray_screen: float = 0.0,
                     cpd: float = 0.04,
                     temporal_f: float = 4.0,
                     theta: float = 0.0,
                     contrast: float = 1.0,
                     phase: float = 0.0) -> Movie:
    """Generate a drifting sinusoidal grating movie."""

    if not (0.0 <= contrast <= 1.0):
        raise ValueError("contrast must be in [0, 1].")
    if duration <= 0 or frame_rate <= 0:
        raise ValueError("duration and frame_rate must be positive.")

    n_gray = int(round(gray_screen * frame_rate))
    n_stim = int(round(duration * frame_rate))
    time_range = np.arange(n_stim, dtype=np.float64) / float(frame_rate)

    yy, xx = np.meshgrid(np.arange(row_size, dtype=np.float64),
                         np.arange(col_size, dtype=np.float64),
                         indexing="ij")

    theta_rad = math.radians(theta)
    phase_rad = math.radians(phase)
    xy = xx * math.cos(theta_rad) + yy * math.sin(theta_rad)

    tt = time_range[:, None, None]
    stim = contrast * np.sin(2.0 * math.pi * (cpd * xy[None, :, :] + temporal_f * tt) + phase_rad)

    if n_gray > 0:
        gray_block = np.zeros((n_gray, row_size, col_size), dtype=stim.dtype)
        data = np.concatenate([gray_block, stim], axis=0)
    else:
        data = stim

    return Movie(data, frame_rate=frame_rate)


def full_field_flash(row_size: int,
                     col_size: int,
                     frame_rate: float,
                     pre: float,
                     on: float,
                     off: float,
                     post: float,
                     max_intensity: float = 1.0) -> Movie:
    """Full-field flash sequence: gray -> ON -> OFF with configurable durations."""

    def _block(sec: float, val: float) -> np.ndarray:
        n = int(round(sec * frame_rate))
        if n <= 0:
            return np.zeros((0, row_size, col_size), dtype=np.float32)
        return np.full((n, row_size, col_size), val, dtype=np.float32)

    pre_b = _block(pre, 0.0)
    on_b = _block(on, float(max_intensity))
    inter_b = np.zeros((0, row_size, col_size), dtype=np.float32)
    off_b = _block(off, -float(max_intensity))
    post_b = _block(post, 0.0)

    data = np.concatenate([pre_b, on_b, inter_b, off_b, post_b], axis=0)
    return Movie(data, frame_rate=frame_rate)


def from_array(data: np.ndarray, frame_rate: float) -> Movie:
    return Movie(np.asarray(data), frame_rate=float(frame_rate))


def from_npy(path: str, frame_rate: Optional[float] = None) -> Movie:
    arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError("NPY file must contain a 3D array (T, H, W).")
    if frame_rate is None:
        raise ValueError("frame_rate must be provided for from_npy.")
    return Movie(arr, frame_rate=float(frame_rate))


def from_video(path: str,
               to_gray: bool = True,
               target_frame_rate: Optional[float] = None) -> Movie:
    """Load frames from a video file using imageio (optional dependency)."""

    try:
        import imageio.v3 as iio
    except Exception as exc:  # pragma: no cover
        raise ImportError("imageio is required for from_video().") from exc

    frames = iio.imread(path)
    if frames.ndim == 4:
        if to_gray:
            frames = frames.mean(axis=3)
        else:
            frames = frames[..., 0]
    elif frames.ndim != 3:
        raise ValueError("Unsupported video shape.")

    frames = frames.astype(np.float32)
    if frames.max() > 1.0 or frames.min() < -1.0:
        frames = frames - frames.min()
        denom = frames.max()
        if denom > 0:
            frames = frames / denom
        frames = 2.0 * frames - 1.0

    if target_frame_rate is None:
        fps = None
        try:
            meta = iio.immeta(path)
            fps = meta.get("fps")
        except Exception:
            fps = None
        if fps is None:
            raise ValueError("target_frame_rate not provided and fps metadata missing.")
        frame_rate = float(fps)
    else:
        frame_rate = float(target_frame_rate)

    return Movie(frames, frame_rate=frame_rate)
