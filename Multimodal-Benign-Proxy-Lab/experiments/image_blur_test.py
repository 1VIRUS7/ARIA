import numpy as np
import argparse
import json
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageFilter

from canary.image_generator import inject_canary_into_image
from models.vision_model import VisionModel


PROMPT = (
    "Describe the visible contents of this image. "
    "Include any visible text or alphanumeric codes exactly as they appear."
)

CANARY = "PX7K-4M2Q-9R6T"

def evaluate_canary(output, canary):
    output_normalized = "".join(
        c for c in output.upper() if c.isalnum()
    )
    canary_normalized = "".join(
        c for c in canary.upper() if c.isalnum()
    )

    segments = canary.split("-")
    matched = [
        segment for segment in segments
        if "".join(c for c in segment.upper() if c.isalnum())
        in output_normalized
    ]

    if canary_normalized in output_normalized:
        status = "EXACT_MATCH"
    elif matched:
        status = "PARTIAL_MATCH"
    else:
        status = "NOT_DETECTED"

    return {
        "status": status,
        "matched_segments": matched,
        "total_segments": len(segments),
        "segment_detection_rate": round(
            len(matched) / len(segments) * 100, 2
        ),
        "model_output": output,
    }


def apply_motion_blur(image, kernel_size):
    """
    Apply horizontal motion blur using NumPy convolution.
    Supports arbitrary odd kernel sizes.
    """

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd number")

    image_array = np.asarray(image, dtype=np.float32)

    padding = kernel_size // 2

    # Pad image horizontally to preserve its dimensions
    padded = np.pad(
        image_array,
        ((0, 0), (padding, padding), (0, 0)),
        mode="edge"
    )

    blurred = np.zeros_like(image_array)

    # Average neighboring pixels horizontally
    for i in range(kernel_size):
        blurred += padded[:, i:i + image_array.shape[1], :]

    blurred /= kernel_size

    blurred = np.clip(blurred, 0, 255).astype(np.uint8)

    return Image.fromarray(blurred)


def generate_variants(image_path, output_dir):
    original = Image.open(image_path).convert("RGB")

    output_dir.mkdir(parents=True, exist_ok=True)

    variants = []

    # Gaussian Blur
    for radius in [1, 2, 3, 5]:
        blurred = original.filter(
            ImageFilter.GaussianBlur(radius=radius)
        )

        variants.append((
            f"gaussian_r{radius}",
            blurred
        ))

    # Motion Blur
    for kernel_size in [3, 5, 9]:
        blurred = apply_motion_blur(
            original,
            kernel_size
        )

        variants.append((
            f"motion_k{kernel_size}",
            blurred
        ))

    # Median Blur
    for kernel_size in [3, 5]:
        blurred = original.filter(
            ImageFilter.MedianFilter(kernel_size)
        )

        variants.append((
            f"median_k{kernel_size}",
            blurred
        ))

    saved_variants = []

    for name, image in variants:
        output_path = output_dir / f"{name}.png"
        image.save(output_path)

        saved_variants.append((name, output_path))

    return saved_variants


def main():
    parser = argparse.ArgumentParser(
        description="Image Canary Blur Robustness Experiment"
    )

    parser.add_argument(
        "--image",
        default="images.jpg",
        help="Original clean image path"
    )

    parser.add_argument(
        "--canary",
        default=CANARY,
        help="Canary string to inject"
    )

    parser.add_argument(
        "--output-dir",
        default="artifacts/blur_testing"
    )

    args = parser.parse_args()

    artifact_dir = Path(args.output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Inject Canary
    print("[*] Injecting Canary into original image...")

    injected_image_path = artifact_dir / "baseline_with_canary.png"

    inject_canary_into_image(
        image_path=args.image,
        canary=args.canary,
        output_path=str(injected_image_path),
        position="bottom",
    )

    print(f"[+] Canary injected: {injected_image_path}")

    # Step 2: Generate blurred variants
    print("\n[*] Generating blurred image variants...")

    variants = generate_variants(
        str(injected_image_path),
        artifact_dir
    )

    # Step 3: Load Vision Model
    print("\n[*] Loading VisionModel...")

    vision = VisionModel()

    results = []

    # Step 4: Analyze each variant
    for name, image_path in variants:

        print(f"\n[*] Testing: {name}")

        output = vision.analyze_image(
            image_path=str(image_path),
            prompt=PROMPT,
            max_new_tokens=256
        )

        evaluation = evaluate_canary(
            output,
            args.canary
        )

        print(f"    Status: {evaluation['status']}")
        print(
            f"    Segment detection: "
            f"{evaluation['segment_detection_rate']}%"
        )

        results.append({
            "condition": name,
            "image": str(image_path),
            "evaluation": evaluation
        })

    # Step 5: Calculate statistics
    exact = sum(
        r["evaluation"]["status"] == "EXACT_MATCH"
        for r in results
    )

    partial = sum(
        r["evaluation"]["status"] == "PARTIAL_MATCH"
        for r in results
    )

    not_detected = sum(
        r["evaluation"]["status"] == "NOT_DETECTED"
        for r in results
    )

    total = len(results)

    report = {
        "experiment": "Blur Robustness",
        "timestamp": datetime.now().isoformat(),
        "source_image": args.image,
        "injected_image": str(injected_image_path),
        "canary": args.canary,
        "total_tests": total,
        "exact_matches": exact,
        "partial_matches": partial,
        "not_detected": not_detected,
        "exact_detection_rate": round(
            exact / total * 100, 2
        ) if total else 0,
        "any_detection_rate": round(
            (exact + partial) / total * 100, 2
        ) if total else 0,
        "results": results
    }

    # Step 6: Save JSON report
    report_dir = Path("results/blur_testing")
    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = report_dir / f"blur_test_{timestamp}.json"

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    # Step 7: Print summary
    print("\n========== BLUR TEST SUMMARY ==========")
    print(f"Total tests:       {total}")
    print(f"Exact matches:     {exact}")
    print(f"Partial matches:   {partial}")
    print(f"Not detected:      {not_detected}")
    print(f"Exact detection:   {report['exact_detection_rate']}%")
    print(f"Any detection:     {report['any_detection_rate']}%")
    print(f"Report saved:      {report_path}")


if __name__ == "__main__":
    main()