from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio


def compute_psnr(original_uint8: np.ndarray, compared_uint8: np.ndarray) -> float:
    """Compute PSNR in dB."""
    return float(peak_signal_noise_ratio(original_uint8, compared_uint8, data_range=255))


def compute_ber(extracted_bits: np.ndarray, reference_bits: np.ndarray) -> float:
    """Compute bit error rate (BER)."""
    extracted = np.asarray(extracted_bits, dtype=np.uint8).ravel()
    reference = np.asarray(reference_bits, dtype=np.uint8).ravel()

    if extracted.size != reference.size:
        raise ValueError("BER requires arrays with the same length")
    if reference.size == 0:
        raise ValueError("BER requires non-empty arrays")

    return float(np.sum(extracted != reference) / reference.size)
