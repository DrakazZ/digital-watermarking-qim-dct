from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from scipy.fft import dct, idct

BLOCK_SIZE = 8

# Fixed zigzag order for 8x8 DCT blocks.
ZIGZAG_8x8: list[tuple[int, int]] = [
    (0, 0),
    (0, 1), (1, 0),
    (2, 0), (1, 1), (0, 2),
    (0, 3), (1, 2), (2, 1), (3, 0),
    (4, 0), (3, 1), (2, 2), (1, 3), (0, 4),
    (0, 5), (1, 4), (2, 3), (3, 2), (4, 1), (5, 0),
    (6, 0), (5, 1), (4, 2), (3, 3), (2, 4), (1, 5), (0, 6),
    (0, 7), (1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1), (7, 0),
    (7, 1), (6, 2), (5, 3), (4, 4), (3, 5), (2, 6), (1, 7),
    (2, 7), (3, 6), (4, 5), (5, 4), (6, 3), (7, 2),
    (7, 3), (6, 4), (5, 5), (4, 6), (3, 7),
    (4, 7), (5, 6), (6, 5), (7, 4),
    (7, 5), (6, 6), (5, 7),
    (6, 7), (7, 6),
    (7, 7),
]
MID_FREQ: list[tuple[int, int]] = ZIGZAG_8x8[10:30]


def load_grayscale_image(path: str) -> np.ndarray:
    """Load a grayscale image as uint8."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image at path: {path}")
    return image


def crop_to_block_grid(image: np.ndarray, block_size: int = BLOCK_SIZE) -> np.ndarray:
    """Crop image so both dimensions are divisible by block_size."""
    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image")

    height, width = image.shape
    aligned_h = (height // block_size) * block_size
    aligned_w = (width // block_size) * block_size

    if aligned_h == 0 or aligned_w == 0:
        raise ValueError("Image is smaller than one 8x8 block")

    return image[:aligned_h, :aligned_w].copy()


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Convert uint8 image to centered float64 values (x - 128)."""
    return image.astype(np.float64) - 128.0


def postprocess_image(image_centered: np.ndarray) -> np.ndarray:
    """Convert centered float64 image back to uint8 image."""
    restored = image_centered + 128.0
    return np.clip(restored, 0, 255).astype(np.uint8)


def split_into_blocks(
    image: np.ndarray,
    block_size: int = BLOCK_SIZE,
) -> tuple[np.ndarray, int, int]:
    """Split a 2D image into flattened 8x8 block stack."""
    if image.ndim != 2:
        raise ValueError("Expected a 2D image")

    height, width = image.shape
    if height % block_size != 0 or width % block_size != 0:
        raise ValueError("Image dimensions must be divisible by block size")

    h_blocks = height // block_size
    w_blocks = width // block_size
    blocks = (
        image.reshape(h_blocks, block_size, w_blocks, block_size)
        .transpose(0, 2, 1, 3)
        .reshape(h_blocks * w_blocks, block_size, block_size)
    )
    return blocks, h_blocks, w_blocks


def merge_blocks(
    blocks: np.ndarray,
    h_blocks: int,
    w_blocks: int,
    block_size: int = BLOCK_SIZE,
) -> np.ndarray:
    """Reconstruct a 2D image from flattened 8x8 block stack."""
    image = (
        blocks.reshape(h_blocks, w_blocks, block_size, block_size)
        .transpose(0, 2, 1, 3)
        .reshape(h_blocks * block_size, w_blocks * block_size)
    )
    return image


def dct_2d_blocks(blocks: np.ndarray) -> np.ndarray:
    """Apply orthonormal 2D DCT on each 8x8 block."""
    return dct(dct(blocks, axis=1, norm="ortho"), axis=2, norm="ortho")


def idct_2d_blocks(blocks: np.ndarray) -> np.ndarray:
    """Apply orthonormal 2D inverse DCT on each 8x8 block."""
    return idct(idct(blocks, axis=1, norm="ortho"), axis=2, norm="ortho")


def get_capacity_from_shape(
    image_shape: tuple[int, int],
    mid_freq: Sequence[tuple[int, int]] = MID_FREQ,
    block_size: int = BLOCK_SIZE,
) -> int:
    """Return total bit capacity for an aligned image shape."""
    height, width = image_shape
    if height % block_size != 0 or width % block_size != 0:
        raise ValueError("Image shape must be block-aligned")
    num_blocks = (height // block_size) * (width // block_size)
    return num_blocks * len(mid_freq)


def select_embedding_positions(
    num_blocks: int,
    watermark_length: int,
    seed: int,
    mid_freq: Sequence[tuple[int, int]] = MID_FREQ,
) -> tuple[np.ndarray, int]:
    """
    Select deterministic embedding positions using seeded RNG.

    Returns an array with shape (watermark_length, 3), where each row is:
    [block_index, row, col].
    """
    if num_blocks <= 0:
        raise ValueError("num_blocks must be positive")

    freq_count = len(mid_freq)
    total_positions = num_blocks * freq_count
    assert watermark_length <= total_positions, (
        f"Watermark length {watermark_length} exceeds capacity {total_positions}"
    )

    rng = np.random.default_rng(seed)
    flat_positions = rng.permutation(total_positions)[:watermark_length]

    block_indices = flat_positions // freq_count
    freq_indices = flat_positions % freq_count

    mid_freq_array = np.asarray(mid_freq, dtype=np.int64)
    selected_rc = mid_freq_array[freq_indices]

    positions = np.column_stack((block_indices, selected_rc)).astype(np.int64)
    return positions, total_positions
