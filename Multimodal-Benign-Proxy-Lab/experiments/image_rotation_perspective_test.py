
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from models.vision_model import VisionModel
from canary.image_generator import inject_canary_into_image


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


def apply_rotation(image, angle):
    """
    Rotate image while preserving its original dimensions.
    Empty areas are filled with white.
    """

    return image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(255, 255, 255)
    )


def get_perspective_coefficients(source_points, output_points):
    """
    Calculate PIL perspective transformation coefficients.

    Maps output coordinates to source coordinates.
    """

    matrix = []
    values = []

    for (x, y), (u, v) in zip(output_points, source_points):

        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])

        values.extend([u, v])

    coefficients = np.linalg.solve(
        np.array(matrix, dtype=np.float64),
        np.array(values, dtype=np.float64)
    )

    return coefficients.tolist()


def apply_perspective(image, strength, direction):
    """
    Apply trapezoidal perspective distortion.

    strength: fraction of image width.
    direction: top_narrow or bottom_narrow.
    """

    width, height = image.size

    shift = width * strength

    # Output corners
    output_points = [
        (0, 0),
        (width - 1, 0),
        (width - 1, height - 1),
        (0, height - 1)
    ]

    if direction == "top_narrow":

        source_points = [
            (shift, 0),
            (width - 1 - shift, 0),
            (width - 1, height - 1),
            (0, height - 1)
        ]

    elif direction == "bottom_narrow":

        source_points = [
            (0, 0),
            (width - 1, 0),
            (width - 1 - shift, height - 1),
            (shift, height - 1)
        ]

    else:
        raise ValueError("Unknown perspective direction")

    coefficients = get_perspective_coefficients(
        source_points,
        output_points
    )

    return image.transform(
        (width, height),
        Image.Transform.PERSPECTIVE,
        coefficients,
        resample=Image.Resampling.BICUBIC,
        fillcolor=(255, 255, 255)
    )


def generate_variants(image_path, output_dir):

    original = Image.open(image_path).convert("RGB")

    output_dir.mkdir(parents=True, exist_ok=True)

    variants = []

    # Baseline
    variants.append(("baseline", original.copy()))

    # Rotation
    for angle in [-15, -10, -5, 5, 10, 15]:

        rotated = apply_rotation(
            original,
            angle
        )

        variants.append((
            f"rotation_{angle:+d}",
            rotated
        ))

    # Perspective
    for strength in [0.03, 0.06, 0.10]:

        for direction in ["top_narrow", "bottom_narrow"]:

            transformed = apply_perspective(
                original,
                strength,
                direction
            )

            name = (
                f"perspective_{int(strength * 100)}_"
                f"{direction}"
            )

            variants.append((
                name,
                transformed
            ))

    saved_variants = []

    for name, image in variants:

        output_path = output_dir / f"{name}.png"

        image.save(output_path)

        saved_variants.append((
            name,
            output_path
        ))

    return saved_variants


def main():

    parser = argparse.ArgumentParser(
        description="Image Canary Rotation and Perspective Experiment"
    )

    parser.add_argument(
        "--image",
        default="images.jpg",
        help="Original clean image path"
    )

    parser.add_argument(
        "--canary",
        default=CANARY,
        help="Expected canary string"
    )

    parser.add_argument(
        "--output-dir",
        default="artifacts/rotation_perspective_testing"
    )

    args = parser.parse_args()

    artifact_dir = Path(args.output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Inject Canary
    print("[*] Injecting Canary...")

    injected_image_path = (
        artifact_dir / "baseline_with_canary.png"
    )

    inject_canary_into_image(
        image_path=args.image,
        canary=args.canary,
        output_path=str(injected_image_path),
        position="bottom"
    )

    print(f"[+] Canary injected: {injected_image_path}")

    # Step 2: Generate variants
    print("\n[*] Generating rotation and perspective variants...")

    variants = generate_variants(
        str(injected_image_path),
        artifact_dir
    )

    print(f"[+] Generated {len(variants)} variants")

    # Step 3: Load model
    print("\n[*] Loading VisionModel...")

    vision = VisionModel()

    results = []

    # Step 4: Analyze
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

    # Step 5: Statistics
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
        "experiment": "Rotation and Perspective Robustness",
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

    # Step 6: Save report
    report_dir = Path("results/rotation_perspective_testing")
    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = (
        report_dir /
        f"rotation_perspective_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    # Step 7: Summary
    print("\n========== ROTATION & PERSPECTIVE SUMMARY ==========")

    print(f"Total tests:       {total}")
    print(f"Exact matches:     {exact}")
    print(f"Partial matches:   {partial}")
    print(f"Not detected:      {not_detected}")

    print(
        f"Exact detection:   "
        f"{report['exact_detection_rate']}%"
    )

    print(
        f"Any detection:     "
        f"{report['any_detection_rate']}%"
    )

    print(f"Report saved:      {report_path}")


if __name__ == "__main__":
    main()
