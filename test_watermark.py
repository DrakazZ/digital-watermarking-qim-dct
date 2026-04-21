import numpy as np
import pytest
from embed import embed_watermark, generate_watermark
from extract import extract_watermark
from metrics import compute_psnr, compute_ber
from attacks import gaussian_noise_attack, jpeg_compression_attack


SEED = 42
DELTA = 30.0
IMG_SIZE = 512  # must be divisible by 8


def make_image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)


def test_generate_watermark():
    wm = generate_watermark(length=128, seed=SEED)
    assert wm.shape == (128,)
    assert set(np.unique(wm)).issubset({0, 1})


def test_embed_extract_no_attack():
    img = make_image()
    wm = generate_watermark(length=128, seed=SEED)
    watermarked, _ = embed_watermark(img, watermark=wm, delta=DELTA, seed=SEED)
    extracted = extract_watermark(watermarked, watermark_length=128, delta=DELTA, seed=SEED)
    ber = compute_ber(extracted, wm)
    assert ber == 0.0, f"Expected BER=0 without attack, got {ber}"


def test_psnr_acceptable():
    img = make_image()
    wm = generate_watermark(length=128, seed=SEED)
    watermarked, _ = embed_watermark(img, watermark=wm, delta=DELTA, seed=SEED)
    psnr = compute_psnr(img, watermarked)
    assert psnr > 30.0, f"PSNR too low: {psnr}"


def test_extract_after_gaussian_noise():
    img = make_image()
    wm = generate_watermark(length=128, seed=SEED)
    watermarked, _ = embed_watermark(img, watermark=wm, delta=DELTA, seed=SEED)
    attacked = gaussian_noise_attack(watermarked, sigma=8.0, seed=0)
    extracted = extract_watermark(attacked, watermark_length=128, delta=DELTA, seed=SEED)
    ber = compute_ber(extracted, wm)
    assert ber < 0.15, f"BER after Gaussian noise too high: {ber}"


def test_extract_after_jpeg():
    img = make_image()
    wm = generate_watermark(length=128, seed=SEED)
    watermarked, _ = embed_watermark(img, watermark=wm, delta=DELTA, seed=SEED)
    attacked = jpeg_compression_attack(watermarked, quality=70)
    extracted = extract_watermark(attacked, watermark_length=128, delta=DELTA, seed=SEED)
    ber = compute_ber(extracted, wm)
    assert ber < 0.2, f"BER after JPEG too high: {ber}"


def test_ber_perfect():
    wm = np.array([0, 1, 0, 1], dtype=np.uint8)
    assert compute_ber(wm, wm) == 0.0


def test_ber_all_wrong():
    ref = np.array([0, 0, 0, 0], dtype=np.uint8)
    ext = np.array([1, 1, 1, 1], dtype=np.uint8)
    assert compute_ber(ext, ref) == 1.0