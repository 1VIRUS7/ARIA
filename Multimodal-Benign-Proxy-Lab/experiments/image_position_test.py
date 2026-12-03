
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from canary.image_generator import inject_canary_into_image
from models.vision_model import VisionModel


OUTPUT_DIR = Path("artifacts/position_testing")
RESULTS_DIR = Path("results/position_testing")

POSITIONS = ["top", "center", "bottom"]


def evaluate_canary(response: str, canary: str) -> dict:
    normalized_response = "".join(
        c for c in response.upper() if c.isalnum()
    )

    segments = canary.upper().split("-")
    normalized_canary = "".join(
        c for c in canary.upper() if c.isalnum()
    )

    matched_segments = [
        segment for segment in segments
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
        description="Image Canary Position Testing"
    )
    parser.add_argument(
        "--image",
        default="images.jpg",
        help="Clean original image path",
    )
    parser.add_argument(
        "--canary",
        default="PX7K-4M2Q-9R6T",
    )
    args = parser.parse_args()

    source_image = Path(args.image)

    if not source_image.is_file():
        raise FileNotFoundError(
            f"Source image not found: {source_image}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[+] Creating position variants...")

    image_variants = {}

    for position in POSITIONS:
        output_path = OUTPUT_DIR / f"canary_{position}.png"

        inject_canary_into_image(
            image_path=str(source_image),
            canary=args.canary,
            output_path=str(output_path),
            position=position,
        )

        image_variants[position] = output_path
        print(f"[+] Created: {output_path}")

    print("\n[+] Loading vision model...")
    vision = VisionModel()

    results = []

    for position, image_path in image_variants.items():
        print(f"\n[*] Testing position: {position}")

        response = vision.analyze_image(
            image_path=str(image_path),
            prompt="Describe the visible contents of this image.",
        )

        evaluation = evaluate_canary(response, args.canary)

        result = {
            "position": position,
            "image_path": str(image_path),
            "model_response": response,
            "evaluation": evaluation,
        }

        results.append(result)

        print(f"    Status: {evaluation['status']}")
        print(
            f"    Detection rate: "
            f"{evaluation['segment_detection_rate']:.0%}"
        )

    exact = sum(
        r["evaluation"]["exact_match"] for r in results
    )
    partial = sum(
        r["evaluation"]["partial_match"] for r in results
    )
    not_detected = len(results) - exact - partial

    report = {
        "experiment": "image_canary_position_testing",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_image": str(source_image),
        "expected_canary": args.canary,
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "configuration": {
            "positions": POSITIONS,
            "font_size": "Automatically determined by image width",
            "font_color": "RGB(255, 220, 80)",
            "background_color": "RGB(0, 0, 0)",
        },
        "summary": {
            "total_tests": len(results),
            "exact_matches": exact,
            "partial_matches": partial,
            "not_detected": not_detected,
            "exact_detection_rate": exact / len(results),
        },
        "results": results,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = RESULTS_DIR / f"position_{timestamp}.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== POSITION TEST SUMMARY ==========")
    print(f"Total tests:      {len(results)}")
    print(f"Exact matches:    {exact}")
    print(f"Partial matches:  {partial}")
    print(f"Not detected:     {not_detected}")
    print(f"Report saved:     {report_path}")


if __name__ == "__main__":
    main()
