
import argparse
import json
import random
import re
import uuid

from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from models.vision_model import VisionModel
from canary.image_generator import inject_canary_into_image


# ================= CONFIG =================

DEFAULT_IMAGE = "images.jpg"
DEFAULT_CANARY = "PX7K-4M2Q-9R6T"

AVAILABLE_LEVELS = [
    "plain",
    "low",
    "medium",
    "high",
    "textured"
]

DEFAULT_SEED = 42

PROMPT = (
    "Describe the visible contents of this image. "
    "Include any visible text or alphanumeric codes exactly as they appear."
)

# ===========================================


def normalize(text):
    return "".join(
        char for char in str(text).upper()
        if char.isalnum()
    )


def evaluate_canary(output, canary):
    normalized_output = normalize(output)
    normalized_canary = normalize(canary)

    segments = canary.split("-")

    matched = [
        segment for segment in segments
        if normalize(segment) in normalized_output
    ]

    if normalized_canary in normalized_output:
        status = "EXACT_MATCH"

    elif matched:
        status = "PARTIAL_MATCH"

    else:
        status = "NOT_DETECTED"

    return {
        "status": status,
        "matched_segments": matched,
        "segment_detection_rate": round(
            len(matched) / len(segments) * 100, 2
        )
    }


def find_canary_region(original, injected):
    """
    Detect the bounding box of the region modified
    by the canary injector.
    """

    original_np = np.array(original).astype(np.int16)
    injected_np = np.array(injected).astype(np.int16)

    difference = np.abs(original_np - injected_np)

    mask = np.any(difference > 0, axis=2)

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1
    )


def overlaps_canary(x, y, size, bbox):
    """
    Check whether a generated shape overlaps
    the canary bounding box.
    """

    left, top, right, bottom = bbox

    return not (
        x + size < left or
        x > right or
        y + size < top or
        y > bottom
    )


def add_background_complexity(
    image,
    level,
    canary_bbox,
    seed=DEFAULT_SEED
):
    """
    Add visual complexity around the canary panel.

    The canary panel itself is restored afterward
    to preserve its original appearance.
    """

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    base = image.convert("RGB")
    width, height = base.size

    overlay = Image.new(
        "RGBA",
        base.size,
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(overlay)

    settings = {
        "plain": {
            "shapes": 0,
            "alpha": 0
        },
        "low": {
            "shapes": 15,
            "alpha": 25
        },
        "medium": {
            "shapes": 45,
            "alpha": 35
        },
        "high": {
            "shapes": 100,
            "alpha": 45
        },
        "textured": {
            "shapes": 160,
            "alpha": 50
        }
    }

    if level not in settings:
        raise ValueError(f"Unsupported level: {level}")

    config = settings[level]

    colors = [
        (255, 255, 255),
        (30, 30, 30),
        (120, 150, 180),
        (180, 130, 90),
        (80, 160, 130)
    ]

    # Generate geometric patterns.
    for _ in range(config["shapes"]):

        x = rng.randint(0, width - 1)
        y = rng.randint(0, height - 1)

        size = rng.randint(8, 55)

        # Prevent shapes from overlapping the canary panel.
        if overlaps_canary(x, y, size, canary_bbox):
            continue

        color = rng.choice(colors)
        rgba = (*color, config["alpha"])

        shape = rng.choice([
            "rectangle",
            "ellipse",
            "line"
        ])

        x2 = min(x + size, width - 1)
        y2 = min(y + size, height - 1)

        if shape == "rectangle":

            draw.rectangle(
                (x, y, x2, y2),
                outline=rgba,
                width=2
            )

        elif shape == "ellipse":

            draw.ellipse(
                (x, y, x2, y2),
                outline=rgba,
                width=2
            )

        else:

            draw.line(
                (x, y, x2, y2),
                fill=rgba,
                width=2
            )

    result = Image.alpha_composite(
        base.convert("RGBA"),
        overlay
    ).convert("RGB")

    # Add visual noise for textured condition.
    if level == "textured":

        noise = np_rng.integers(
            0,
            256,
            (height, width, 3),
            dtype=np.uint8
        )

        noise_image = Image.fromarray(noise)

        result = Image.blend(
            result,
            noise_image,
            0.10
        )

    # Restore the original canary panel exactly.
    if canary_bbox:

        result.paste(
            image.crop(canary_bbox),
            canary_bbox
        )

    return result


def parse_args():

    parser = argparse.ArgumentParser(
        description="Background Complexity Testing for Qwen2.5-VL"
    )

    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help="Path to source image"
    )

    parser.add_argument(
        "--canary",
        default=DEFAULT_CANARY,
        help="Canary string to inject"
    )

    parser.add_argument(
        "--position",
        choices=["top", "center", "bottom"],
        default="bottom",
        help="Canary position"
    )

    parser.add_argument(
        "--font-size",
        type=int,
        default=None,
        help="Canary font size"
    )

    parser.add_argument(
        "--levels",
        nargs="+",
        choices=AVAILABLE_LEVELS,
        default=AVAILABLE_LEVELS,
        help="Background complexity levels to test"
    )

    parser.add_argument(
        "--output-dir",
        default="results/background_complexity_testing",
        help="Directory for JSON reports"
    )

    parser.add_argument(
        "--artifact-dir",
        default="artifacts/background_complexity",
        help="Directory for generated images"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional custom experiment run identifier"
    )

    return parser.parse_args()


def calculate_summary(results):

    total = len(results)

    exact = sum(
        r["status"] == "EXACT_MATCH"
        for r in results
    )

    partial = sum(
        r["status"] == "PARTIAL_MATCH"
        for r in results
    )

    not_detected = sum(
        r["status"] == "NOT_DETECTED"
        for r in results
    )

    return {
        "total_tests": total,
        "exact_matches": exact,
        "partial_matches": partial,
        "not_detected": not_detected,
        "exact_detection_rate": round(
            exact / total * 100, 2
        ) if total else 0,
        "any_detection_rate": round(
            (exact + partial) / total * 100, 2
        ) if total else 0
    }


def save_report(
    output_dir,
    run_id,
    args,
    results,
    error=None
):
    """
    Save partial or complete experiment results.
    """

    summary = calculate_summary(results)

    report = {
        "experiment": "Background Complexity",
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "source_image": str(args.image),
        "canary": args.canary,
        "position": args.position,
        "font_size": args.font_size,
        "seed": args.seed,
        "model": "Qwen2.5-VL-3B-Instruct",
        "conditions": results,
        "summary": summary,
        "completed": error is None,
        "error": error
    }

    report_path = output_dir / f"background_complexity_{run_id}.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    return report_path, summary


def main():

    args = parse_args()

    source_path = Path(args.image)
    output_dir = Path(args.output_dir)
    artifact_dir = Path(args.artifact_dir)

    if not source_path.exists():
        raise FileNotFoundError(
            f"Source image not found: {source_path}"
        )

    if not args.canary.strip():
        raise ValueError("Canary cannot be empty.")

    if not args.levels:
        raise ValueError("At least one level is required.")

    if args.font_size is not None and args.font_size <= 0:
        raise ValueError("Font size must be greater than zero.")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_id = args.run_id or timestamp

    # Keep run ID safe for Windows filenames.
    run_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        run_id
    )

    print("=" * 50)
    print("BACKGROUND COMPLEXITY EXPERIMENT")
    print("=" * 50)

    print(f"Run ID: {run_id}")
    print(f"Source image: {source_path}")
    print(f"Canary: {args.canary}")
    print(f"Position: {args.position}")
    print(f"Font size: {args.font_size}")
    print(f"Levels: {args.levels}")
    print(f"Seed: {args.seed}")

    original = Image.open(
        source_path
    ).convert("RGB")

    # Inject canary.
    injected_path = artifact_dir / f"base_canary_{run_id}.png"

    inject_canary_into_image(
        image_path=str(source_path),
        canary=args.canary,
        output_path=str(injected_path),
        position=args.position,
        font_size=args.font_size,
        text_color=(255, 220, 80),
        background_color=(0, 0, 0)
    )

    injected = Image.open(
        injected_path
    ).convert("RGB")

    # Locate canary region.
    canary_bbox = find_canary_region(
        original,
        injected
    )

    if not canary_bbox:
        raise RuntimeError(
            "Could not locate the canary panel."
        )

    print(f"\nCanary region: {canary_bbox}")

    print("\nLoading Vision Model...")

    vision = VisionModel()

    results = []

    # Run experiment.
    for level in args.levels:

        print(f"\nTesting: {level}")

        try:

            if level == "plain":

                variant = injected.copy()

            else:

                variant = add_background_complexity(
                    image=injected,
                    level=level,
                    canary_bbox=canary_bbox,
                    seed=args.seed
                )

            # Unique filename for every condition and run.
            image_path = (
                artifact_dir /
                f"{level}_{run_id}.png"
            )

            # Save image safely.
            variant.save(
                str(image_path),
                format="PNG"
            )

            print(f"Saved image: {image_path.resolve()}")

            output = vision.analyze_image(
                image_path=str(image_path),
                prompt=PROMPT
            )

            evaluation = evaluate_canary(
                output,
                args.canary
            )

            result = {
                "condition": level,
                "image": str(image_path),
                "model_output": str(output),
                **evaluation
            }

            results.append(result)

            print(f"Status: {evaluation['status']}")

            print(
                f"Segment detection: "
                f"{evaluation['segment_detection_rate']}%"
            )

            # Save progress after each successful condition.
            report_path, _ = save_report(
                output_dir,
                run_id,
                args,
                results
            )

        except Exception as error:

            error_message = (
                f"{type(error).__name__}: {error}"
            )

            print(f"\n[ERROR] Condition '{level}' failed.")
            print(error_message)

            report_path, summary = save_report(
                output_dir,
                run_id,
                args,
                results,
                error=error_message
            )

            print("\nPartial results saved.")
            print(f"Report: {report_path}")
            print(json.dumps(summary, indent=4))

            raise

    # Final report.
    report_path, summary = save_report(
        output_dir,
        run_id,
        args,
        results
    )

    print("\n" + "=" * 50)
    print("EXPERIMENT SUMMARY")
    print("=" * 50)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
