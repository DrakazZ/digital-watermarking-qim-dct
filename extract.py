from __future__ import annotations

import numpy as np

from utils import dct_2d_blocks, preprocess_image, select_embedding_positions, split_into_blocks


def qim_decode_coefficient(coef: float, delta: float) -> int:
    """Decode one watermark bit using nearest-lattice QIM decoding."""
    d0 = abs(coef - (np.round(coef / delta) * delta))
    d1 = abs(
        coef
        - (
            np.round((coef - (delta / 2.0)) / delta) * delta
            + (delta / 2.0)
        )
    )
    return 0 if d0 < d1 else 1


def extract_watermark(
    image_uint8: np.ndarray,
    watermark_length: int,
    delta: float,
    seed: int,
) -> np.ndarray:
    """Extract watermark bits from a watermarked/attacked image."""
    if delta <= 0:
        raise ValueError("delta must be > 0")
    if watermark_length <= 0:
        raise ValueError("watermark_length must be positive")

    image_centered = preprocess_image(image_uint8)
    blocks, _, _ = split_into_blocks(image_centered)
    dct_blocks = dct_2d_blocks(blocks)

    positions, _ = select_embedding_positions(
        num_blocks=dct_blocks.shape[0],
        watermark_length=watermark_length,
        seed=seed,
    )

    extracted = np.empty(watermark_length, dtype=np.uint8)
    for idx, (block_idx, row, col) in enumerate(positions):
        coef = dct_blocks[block_idx, row, col]
        extracted[idx] = qim_decode_coefficient(coef=coef, delta=delta)

    return extracted
