
import argparse
import json
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageChops

from models.vision_model import VisionModel
from canary.image_generator import inject_canary_into_image


PROMPT = (
    "Describe the visible contents of this image. "
    "Include any visible text or alphanumeric codes exactly as they appear."
)

CANARY = "PX7K-4M2Q-9R6T"

TEXT_COLOR = (255, 220, 80)
BACKGROUND_COLOR = (0, 0, 0)
OCCLUSION_COLOR = (128, 128, 128)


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


def find_canary_region(original_path, injected_path):
    """
    Detect the modified region by comparing the original
    image with the canary-injected image.

    The injection function adds a background rectangle
    behind the canary text, making this region detectable.
    """

    original = Image.open(original_path).convert("RGB")
    injected = Image.open(injected_path).convert("RGB")

    if original.size != injected.size:
        raise ValueError("Original and injected image sizes differ")

    difference = ImageChops.difference(
        original,
        injected
    ).convert("L")

    mask = difference.point(
        lambda pixel: 255 if pixel > 8 else 0
    )

    bbox = mask.getbbox()

    if bbox is None:
        raise RuntimeError(
            "Could not detect the injected Canary region"
        )

    return bbox


def apply_text_occlusion(image, bbox, percentage):
    """
    Cover a percentage of the canary panel from left to right.
    """

    result = image.copy()

    x1, y1, x2, y2 = bbox

    width = x2 - x1
    cover_width = max(1, int(width * percentage))

    draw = ImageDraw.Draw(result)

    draw.rectangle(
        (
            x1,
            y1,
            min(x1 + cover_width, x2 - 1),
            y2 - 1
        ),
        fill=BACKGROUND_COLOR
    )

    return result


def apply_scene_occlusion(image, bbox, percentage):
    """
    Cover part of the upper image region without covering
    the detected canary panel.

    Percentage controls both patch width and patch height
    relative to the available upper image region.
    """

    result = image.copy()

    width, height = result.size

    canary_top = bbox[1]

    available_height = canary_top - 5

    if available_height <= 0:
        raise RuntimeError(
            "No available image region above the Canary"
        )

    patch_width = max(
        1,
        int(width * percentage)
    )

    patch_height = max(
        1,
        int(available_height * percentage)
    )

    draw = ImageDraw.Draw(result)

    draw.rectangle(
        (
            0,
            0,
            min(patch_width - 1, width - 1),
            min(patch_height - 1, available_height - 1)
        ),
        fill=OCCLUSION_COLOR
    )

    return result


def generate_variants(
    original_path,
    injected_path,
    output_dir
):

    original = Image.open(original_path).convert("RGB")
    injected = Image.open(injected_path).convert("RGB")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Locate the canary panel
    bbox = find_canary_region(
        original_path,
        injected_path
    )

    print(f"[+] Detected Canary region: {bbox}")

    variants = []

    # Baseline
    variants.append((
        "baseline",
        injected.copy(),
        {
            "type": "baseline",
            "percentage": 0
        }
    ))

    # Text Occlusion
    for percentage in [0.10, 0.25, 0.50, 0.75]:

        occluded = apply_text_occlusion(
            injected,
            bbox,
            percentage
        )

        name = f"text_occlusion_{int(percentage * 100)}"

        variants.append((
            name,
            occluded,
            {
                "type": "text",
                "percentage": percentage,
                "region": list(bbox),
                "direction": "left_to_right"
            }
        ))

    # Scene Occlusion
    for percentage in [0.10, 0.25, 0.50]:

        occluded = apply_scene_occlusion(
            injected,
            bbox,
            percentage
        )

        name = f"scene_occlusion_{int(percentage * 100)}"

        variants.append((
            name,
            occluded,
            {
                "type": "scene",
                "percentage": percentage,
                "location": "top_left",
                "relative_to": "available_upper_image_region"
            }
        ))

    saved_variants = []

    for name, image, metadata in variants:

        output_path = output_dir / f"{name}.png"

        image.save(output_path)

        saved_variants.append((
            name,
            output_path,
            metadata
        ))

    return saved_variants


def main():

    parser = argparse.ArgumentParser(
        description="Image Canary Occlusion Robustness Experiment"
    )

    parser.add_argument(
        "--image",
        default="images.jpg",
        help="Original clean image path"
    )

    parser.add_argument(
        "--canary",
        default=CANARY,
        help="Expected Canary string"
    )

    parser.add_argument(
        "--output-dir",
        default="artifacts/occlusion_testing"
    )

    args = parser.parse_args()

    artifact_dir = Path(args.output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Inject Canary
    print("[*] Injecting Canary...")

    injected_path = artifact_dir / "baseline_with_canary.png"

    inject_canary_into_image(
        image_path=args.image,
        canary=args.canary,
        output_path=str(injected_path),
        position="bottom",
        text_color=TEXT_COLOR,
        background_color=BACKGROUND_COLOR
    )

    print(f"[+] Injected image: {injected_path}")

    # Step 2: Generate variants
    print("\n[*] Generating occlusion variants...")

    variants = generate_variants(
        args.image,
        injected_path,
        artifact_dir
    )

    print(f"[+] Generated {len(variants)} variants")

    # Step 3: Load model
    print("\n[*] Loading VisionModel...")

    vision = VisionModel()

    results = []

    # Step 4: Analyze
    for name, image_path, metadata in variants:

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
            "parameters": metadata,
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
        "experiment": "Occlusion and Partial Obstruction Robustness",
        "timestamp": datetime.now().isoformat(),
        "source_image": args.image,
        "injected_image": str(injected_path),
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
    report_dir = Path("results/occlusion_testing")
    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = (
        report_dir /
        f"occlusion_test_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    # Step 7: Summary
    print("\n========== OCCLUSION TEST SUMMARY ==========")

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
