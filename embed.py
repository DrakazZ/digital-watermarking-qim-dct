from __future__ import annotations

import numpy as np

from utils import (
    dct_2d_blocks,
    idct_2d_blocks,
    merge_blocks,
    postprocess_image,
    preprocess_image,
    select_embedding_positions,
    split_into_blocks,
)


def generate_watermark(length: int, seed: int) -> np.ndarray:
    """Generate a reproducible binary watermark using a seeded RNG."""
    if length <= 0:
        raise ValueError("Watermark length must be positive")
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=length, dtype=np.uint8)


def qim_embed_coefficient(coef: float, bit: int, delta: float) -> float:
    """Embed one bit using lattice-based QIM."""
    q = np.round(coef / delta)
    if bit == 0:
        return q * delta
    return q * delta + (delta / 2.0)


def embed_watermark(
    image_uint8: np.ndarray,
    watermark: np.ndarray,
    delta: float,
    seed: int,
) -> tuple[np.ndarray, int]:
    """
    Embed a binary watermark into an image in the block-DCT domain.

    Returns:
        watermarked_image: uint8 image with embedded watermark
        total_positions: available embedding capacity
    """
    if delta <= 0:
        raise ValueError("delta must be > 0")

    bits = np.asarray(watermark, dtype=np.uint8).ravel()
    if bits.size == 0:
        raise ValueError("Watermark cannot be empty")
    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Watermark must be binary (0/1)")

    image_centered = preprocess_image(image_uint8)
    blocks, h_blocks, w_blocks = split_into_blocks(image_centered)
    dct_blocks = dct_2d_blocks(blocks)

    positions, total_positions = select_embedding_positions(
        num_blocks=dct_blocks.shape[0],
        watermark_length=bits.size,
        seed=seed,
    )

    for idx, (block_idx, row, col) in enumerate(positions):
        coef = dct_blocks[block_idx, row, col]
        dct_blocks[block_idx, row, col] = qim_embed_coefficient(
            coef=coef,
            bit=int(bits[idx]),
            delta=delta,
        )

    reconstructed_blocks = idct_2d_blocks(dct_blocks)
    reconstructed_image = merge_blocks(reconstructed_blocks, h_blocks, w_blocks)
    watermarked_image = postprocess_image(reconstructed_image)

    return watermarked_image, total_positions
