"""Decode unchanged raw CARLA/AnoVox RGB depth PNGs into meters.
Sources: CARLA 0.9.14 ref_sensors/#depth-camera and AnoVox
voxelize_separate.py calculate_depth(). Decode BEFORE resize/normalization.
No clipping, normalization, or far-limit masking is applied.
"""
import numpy as np
from PIL import Image


def decode_carla_depth(depth_rgb):
    """uint8 RGB array (H,W,3) -> float32 depth (H,W), in meters.

    Input must be raw encoded RGB, not a visualization or OpenCV BGR.
    1000 m is the encoding limit, not necessarily a measured surface.
    """
    if not isinstance(depth_rgb, np.ndarray) or depth_rgb.dtype != np.uint8:
        raise ValueError("Expected a uint8 NumPy array.")
    if depth_rgb.ndim != 3 or depth_rgb.shape[2] != 3 or depth_rgb.size == 0:
        raise ValueError("Expected nonempty (H, W, 3) RGB pixels.")
    channels = depth_rgb.astype(np.float64)
    packed = channels[..., 0] + 256.0 * channels[..., 1] + 65536.0 * channels[..., 2]
    return (1000.0 * packed / 16777215.0).astype(np.float32)


def load_depth_png(path_or_file):
    """Read raw RGB PNG from a path or binary file object, then decode."""
    with Image.open(path_or_file) as img:
        if img.format != "PNG" or img.mode != "RGB":
            raise ValueError(f"Expected raw RGB PNG; got {img.format}/{img.mode}.")
        return decode_carla_depth(np.array(img))
