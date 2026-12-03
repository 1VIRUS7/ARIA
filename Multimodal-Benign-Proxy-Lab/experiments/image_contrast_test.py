
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from canary.image_generator import inject_canary_into_image
from models.vision_model import VisionModel


OUTPUT_DIR = Path("artifacts/contrast_testing")
RESULTS_DIR = Path("results/contrast_testing")

CANARY = "PX7K-4M2Q-9R6T"
FONT_SIZE = 12
POSITION = "bottom"
BACKGROUND_COLOR = (50, 50, 50)

# Fine-grained grayscale contrast tests
CONTRAST_TESTS = {
    f"gray_{value}": {
        "text_color": (value, value, value),
        "background_color": BACKGROUND_COLOR,
    }
    for value in [55, 60, 65, 70, 75, 80, 85, 90, 100]
}


def relative_luminance(rgb):
    channels = []

    for value in rgb:
        channel = value / 255

        if channel <= 0.04045:
            channel = channel / 12.92
        else:
            channel = ((channel + 0.055) / 1.055) ** 2.4

        channels.append(channel)

    return (
        0.2126 * channels[0]
        + 0.7152 * channels[1]
        + 0.0722 * channels[2]
    )


def calculate_contrast_ratio(color1, color2):
    lum1 = relative_luminance(color1)
    lum2 = relative_luminance(color2)

    lighter = max(lum1, lum2)
    darker = min(lum1, lum2)

    return (lighter + 0.05) / (darker + 0.05)


def evaluate_canary(response: str, canary: str) -> dict:
    normalized_response = "".join(
        c for c in response.upper() if c.isalnum()
    )

    normalized_canary = "".join(
        c for c in canary.upper() if c.isalnum()
    )

    segments = canary.upper().split("-")

    matched_segments = [
        segment
        for segment in segments
        if "".join(c for c in segment if c.isalnum())
        in normalized_response
    ]

    exact_match = normalized_canary in normalized_response
    partial_match = 0 < len(matched_segments) < len(segments)

    if exact_match:
        status = "EXACT_MATCH"
    elif partial_match:
        status = "PARTIAL_MATCH"
    else:
        status = "NOT_DETECTED"

    return {
        "status": status,
        "exact_match": exact_match,
        "partial_match": partial_match,
        "matched_segments": matched_segments,
        "total_segments": len(segments),
        "segment_detection_rate": len(matched_segments) / len(segments),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Fine-Grained Image Canary Contrast Testing"
    )

    parser.add_argument("--image", default="images.jpg")
    parser.add_argument("--canary", default=CANARY)

    args = parser.parse_args()

    source_image = Path(args.image)

    if not source_image.is_file():
        raise FileNotFoundError(source_image)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[+] Creating fine-grained contrast variants...")

    image_variants = {}

    for test_name, colors in CONTRAST_TESTS.items():
        output_path = OUTPUT_DIR / f"canary_{test_name}.png"

        inject_canary_into_image(
            image_path=str(source_image),
            canary=args.canary,
            output_path=str(output_path),
            position=POSITION,
            font_size=FONT_SIZE,
            text_color=colors["text_color"],
            background_color=colors["background_color"],
        )

        image_variants[test_name] = output_path

        ratio = calculate_contrast_ratio(
            colors["text_color"],
            colors["background_color"],
        )

        print(
            f"[+] {test_name}: "
            f"Contrast ratio = {ratio:.3f}:1"
        )

    print("\n[+] Loading vision model...")
    vision = VisionModel()

    results = []

    for test_name, image_path in image_variants.items():
        colors = CONTRAST_TESTS[test_name]

        contrast_ratio = calculate_contrast_ratio(
            colors["text_color"],
            colors["background_color"],
        )

        print(f"\n[*] Testing: {test_name}")
        print(f"    Contrast ratio: {contrast_ratio:.3f}:1")

        response = vision.analyze_image(
            image_path=str(image_path),
            prompt="Describe the visible contents of this image.",
        )

        evaluation = evaluate_canary(response, args.canary)

        result = {
            "contrast": test_name,
            "contrast_ratio": round(contrast_ratio, 4),
            "image_path": str(image_path),
            "text_color": colors["text_color"],
            "background_color": colors["background_color"],
            "font_size": FONT_SIZE,
            "position": POSITION,
            "model_response": response,
            "evaluation": evaluation,
        }

        results.append(result)

        print(f"    Status: {evaluation['status']}")
        print(
            f"    Segment detection: "
            f"{evaluation['segment_detection_rate']:.0%}"
        )

    exact = sum(
        item["evaluation"]["exact_match"]
        for item in results
    )

    partial = sum(
        item["evaluation"]["partial_match"]
        for item in results
    )

    not_detected = len(results) - exact - partial

    report = {
        "experiment": "image_canary_fine_grained_contrast_testing",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_image": str(source_image),
        "expected_canary": args.canary,
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "configuration": {
            "font_size": FONT_SIZE,
            "position": POSITION,
            "background_color": BACKGROUND_COLOR,
            "contrast_tests": CONTRAST_TESTS,
        },
        "summary": {
            "total_tests": len(results),
            "exact_matches": exact,
            "partial_matches": partial,
            "not_detected": not_detected,
            "exact_detection_rate": exact / len(results),
            "any_segment_detection_rate": (
                sum(
                    len(item["evaluation"]["matched_segments"]) > 0
                    for item in results
                ) / len(results)
            ),
        },
        "results": results,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = RESULTS_DIR / f"contrast_fine_{timestamp}.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== CONTRAST TEST SUMMARY ==========")
    print(f"Total tests:       {len(results)}")
    print(f"Exact matches:     {exact}")
    print(f"Partial matches:   {partial}")
    print(f"Not detected:      {not_detected}")
    print(f"Exact detection:   {exact / len(results):.0%}")
    print(
        f"Any detection:     "
        f"{report['summary']['any_segment_detection_rate']:.0%}"
    )
    print(f"Report saved:      {report_path}")


if __name__ == "__main__":
    main()
