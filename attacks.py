from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter


def gaussian_noise_attack(
    image_uint8: np.ndarray,
    sigma: float = 8.0,
    seed: int | None = None,
) -> np.ndarray:
    """Additive Gaussian noise attack."""
    rng = np.random.default_rng(seed)
    noisy = image_uint8.astype(np.float64) + rng.normal(0.0, sigma, image_uint8.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def jpeg_compression_attack(image_uint8: np.ndarray, quality: int = 50) -> np.ndarray:
    """JPEG recompression attack using OpenCV JPEG codec."""
    quality = int(np.clip(quality, 1, 100))
    ok, encoded = cv2.imencode(
        ".jpg",
        image_uint8,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")

    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise RuntimeError("JPEG decoding failed")
    return decoded


def median_filter_attack(image_uint8: np.ndarray, size: int = 3) -> np.ndarray:
    """Median filtering attack."""
    filtered = median_filter(image_uint8, size=size)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def cropping_attack(image_uint8: np.ndarray, keep_ratio: float = 0.8) -> np.ndarray:
    """
    Partial destruction by center-cropping and zero-padding to original size.
    """
    keep_ratio = float(np.clip(keep_ratio, 0.1, 1.0))
    height, width = image_uint8.shape

    crop_h = max(1, int(height * keep_ratio))
    crop_w = max(1, int(width * keep_ratio))

    y0 = (height - crop_h) // 2
    x0 = (width - crop_w) // 2

    attacked = np.zeros_like(image_uint8)
    attacked[y0 : y0 + crop_h, x0 : x0 + crop_w] = image_uint8[
        y0 : y0 + crop_h,
        x0 : x0 + crop_w,
    ]
    return attacked
