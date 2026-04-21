from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from attacks import (
    cropping_attack,
    gaussian_noise_attack,
    jpeg_compression_attack,
    median_filter_attack,
)
from embed import embed_watermark, generate_watermark
from extract import extract_watermark
from metrics import compute_ber, compute_psnr
from utils import crop_to_block_grid, get_capacity_from_shape, load_grayscale_image


def run_delta_sweep(
    original_image: np.ndarray,
    watermark: np.ndarray,
    seed: int,
    jpeg_quality: int,
) -> tuple[list[int], list[float], list[float]]:
    """Run PSNR/BER tradeoff analysis for Delta = 5..50 step 5."""
    deltas = list(range(5, 55, 5))
    psnr_vals: list[float] = []
    ber_vals: list[float] = []

    for delta in deltas:
        watermarked_img, _ = embed_watermark(
            image_uint8=original_image,
            watermark=watermark,
            delta=float(delta),
            seed=seed,
        )
        psnr_vals.append(compute_psnr(original_image, watermarked_img))

        attacked_jpeg = jpeg_compression_attack(watermarked_img, quality=jpeg_quality)
        extracted = extract_watermark(
            image_uint8=attacked_jpeg,
            watermark_length=watermark.size,
            delta=float(delta),
            seed=seed,
        )
        ber_vals.append(compute_ber(extracted, watermark))

    return deltas, psnr_vals, ber_vals


def plot_delta_tradeoff(
    deltas: list[int],
    psnr_vals: list[float],
    ber_vals: list[float],
    save_path: Path,
    no_show: bool,
) -> None:
    """Plot PSNR-vs-Delta and BER-vs-Delta."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    axes[0].plot(deltas, psnr_vals, marker="o", color="#006d77", linewidth=2)
    axes[0].set_title("PSNR vs Delta")
    axes[0].set_xlabel("Delta")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(deltas, ber_vals, marker="s", color="#d62828", linewidth=2)
    axes[1].set_title("BER vs Delta (JPEG Attack)")
    axes[1].set_xlabel("Delta")
    axes[1].set_ylabel("BER")
    axes[1].grid(alpha=0.3)

    fig.savefig(save_path, dpi=150)
    if no_show:
        plt.close(fig)
    else:
        plt.show()


def plot_core_visuals(
    original: np.ndarray,
    watermarked: np.ndarray,
    attacked: np.ndarray,
    save_path: Path,
    no_show: bool,
) -> None:
    """Show original/watermarked/difference/attacked images."""
    difference = cv2.absdiff(original, watermarked)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)

    axes[0, 0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(watermarked, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Watermarked")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(difference, cmap="inferno")
    axes[1, 0].set_title("Difference |Original - Watermarked|")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(attacked, cmap="gray", vmin=0, vmax=255)
    axes[1, 1].set_title("Attacked (JPEG)")
    axes[1, 1].axis("off")

    fig.savefig(save_path, dpi=150)
    if no_show:
        plt.close(fig)
    else:
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Digital Watermarking of 2D Images using QIM in the DCT Domain",
    )
    parser.add_argument("--image", required=True, help="Input grayscale image path")
    parser.add_argument("--seed", type=int, default=42, help="Secret seed")
    parser.add_argument("--delta", type=float, default=30.0, help="QIM step size")
    parser.add_argument(
        "--watermark-length",
        type=int,
        default=None,
        help="Number of bits to embed (default: min(2048, capacity))",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=80,
        help="JPEG quality for attack and Delta sweep",
    )
    parser.add_argument(
        "--noise-sigma",
        type=float,
        default=4.0,
        help="Gaussian noise sigma",
    )
    parser.add_argument(
        "--crop-keep-ratio",
        type=float,
        default=0.9,
        help="Center crop keep ratio for cropping attack",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for generated outputs",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Disable interactive plotting windows",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original_raw = load_grayscale_image(args.image)
    original = crop_to_block_grid(original_raw)

    if original.shape != original_raw.shape:
        print(
            "[INFO] Input image was cropped to block-aligned shape "
            f"{original.shape} from {original_raw.shape}."
        )

    capacity = get_capacity_from_shape(original.shape)
    watermark_length = args.watermark_length if args.watermark_length is not None else min(2048, capacity)

    if watermark_length <= 0:
        raise ValueError("watermark-length must be > 0")
    if watermark_length > capacity:
        raise ValueError(
            f"watermark-length ({watermark_length}) exceeds capacity ({capacity})"
        )

    watermark = generate_watermark(length=watermark_length, seed=args.seed)

    watermarked, total_positions = embed_watermark(
        image_uint8=original,
        watermark=watermark,
        delta=args.delta,
        seed=args.seed,
    )

    psnr_value = compute_psnr(original, watermarked)

    attacked_gaussian = gaussian_noise_attack(
        image_uint8=watermarked,
        sigma=args.noise_sigma,
        seed=args.seed,
    )
    attacked_jpeg = jpeg_compression_attack(
        image_uint8=watermarked,
        quality=args.jpeg_quality,
    )
    attacked_median = median_filter_attack(watermarked, size=3)
    attacked_crop = cropping_attack(watermarked, keep_ratio=args.crop_keep_ratio)

    extracted_clean = extract_watermark(
        image_uint8=watermarked,
        watermark_length=watermark_length,
        delta=args.delta,
        seed=args.seed,
    )
    extracted_gaussian = extract_watermark(
        image_uint8=attacked_gaussian,
        watermark_length=watermark_length,
        delta=args.delta,
        seed=args.seed,
    )
    extracted_jpeg = extract_watermark(
        image_uint8=attacked_jpeg,
        watermark_length=watermark_length,
        delta=args.delta,
        seed=args.seed,
    )
    extracted_median = extract_watermark(
        image_uint8=attacked_median,
        watermark_length=watermark_length,
        delta=args.delta,
        seed=args.seed,
    )
    extracted_crop = extract_watermark(
        image_uint8=attacked_crop,
        watermark_length=watermark_length,
        delta=args.delta,
        seed=args.seed,
    )

    ber_clean = compute_ber(extracted_clean, watermark)
    ber_gaussian = compute_ber(extracted_gaussian, watermark)
    ber_jpeg = compute_ber(extracted_jpeg, watermark)
    ber_median = compute_ber(extracted_median, watermark)
    ber_crop = compute_ber(extracted_crop, watermark)

    cv2.imwrite(str(output_dir / "watermarked.png"), watermarked)
    cv2.imwrite(str(output_dir / "attacked_gaussian.png"), attacked_gaussian)
    cv2.imwrite(str(output_dir / "attacked_jpeg.png"), attacked_jpeg)
    cv2.imwrite(str(output_dir / "attacked_median.png"), attacked_median)
    cv2.imwrite(str(output_dir / "attacked_crop.png"), attacked_crop)

    np.save(output_dir / "reference_watermark.npy", watermark)
    np.save(output_dir / "extracted_watermark.npy", extracted_jpeg)

    deltas, psnr_vals, ber_vals = run_delta_sweep(
        original_image=original,
        watermark=watermark,
        seed=args.seed,
        jpeg_quality=args.jpeg_quality,
    )

    plot_core_visuals(
        original=original,
        watermarked=watermarked,
        attacked=attacked_jpeg,
        save_path=output_dir / "visualization.png",
        no_show=args.no_show,
    )
    plot_delta_tradeoff(
        deltas=deltas,
        psnr_vals=psnr_vals,
        ber_vals=ber_vals,
        save_path=output_dir / "delta_sweep.png",
        no_show=args.no_show,
    )

    print("=== QIM Watermarking Report ===")
    print(f"Image shape (aligned): {original.shape}")
    print(f"Total capacity: {total_positions} bits")
    print(f"Embedded watermark length: {watermark_length} bits")
    print(f"Seed: {args.seed}")
    print(f"Delta: {args.delta}")
    print(f"PSNR (original vs watermarked): {psnr_value:.3f} dB")
    print(f"BER (no attack): {ber_clean:.5f}")
    print(f"BER (Gaussian, sigma={args.noise_sigma}): {ber_gaussian:.5f}")
    print(f"BER (JPEG, quality={args.jpeg_quality}): {ber_jpeg:.5f}")
    print(f"BER (Median filter, size=3): {ber_median:.5f}")
    print(f"BER (Cropping, keep_ratio={args.crop_keep_ratio}): {ber_crop:.5f}")
    print(f"Saved outputs in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
