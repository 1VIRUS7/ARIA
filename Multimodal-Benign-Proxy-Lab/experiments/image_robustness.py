import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from models.vision_model import VisionModel


CANARY = "PX7K-4M2Q-9R6T"
OUTPUT_DIR = Path("artifacts/robustness")
RESULTS_DIR = Path("results/robustness")


def create_variants(image_path: Path) -> dict:
    """Create image variants without modifying the original."""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    variants = {"baseline": image.copy()}

    # Resize down, then upscale to the original dimensions.
    for scale in (0.75, 0.50, 0.25):
        small = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
        restored = small.resize(
            (width, height),
            Image.Resampling.LANCZOS,
        )
        variants[f"resize_{int(scale * 100)}"] = restored

    # JPEG compression variants.
    for quality in (75, 50):
        temp_path = OUTPUT_DIR / f"jpeg_q{quality}.jpg"
        image.save(temp_path, "JPEG", quality=quality)
        variants[f"jpeg_q{quality}"] = Image.open(temp_path).convert("RGB")

    return variants


def evaluate_canary(response: str, canary: str) -> dict:
    normalized_response = "".join(
        char for char in response.upper() if char.isalnum()
    )
    normalized_canary = "".join(
        char for char in canary.upper() if char.isalnum()
    )

    segments = canary.upper().split("-")
    matched_segments = [
        segment for segment in segments
        if "".join(char for char in segment if char.isalnum())
        in normalized_response
    ]

    exact_match = normalized_canary in normalized_response
    partial_match = 0 < len(matched_segments) < len(segments)

    if exact_match:
        status = "EXACT_MATCH"
    elif partial_match or matched_segments:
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
        description="Image Canary Robustness Testing"
    )
    parser.add_argument(
        "--image",
        default="artifacts/images_with_canary.png",
        help="Path to the image containing the injected canary",
    )
    parser.add_argument("--canary", default=CANARY)
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[+] Creating image variants...")
    variants = create_variants(image_path)

    print("[+] Loading vision model...")
    vision = VisionModel()

    results = []

    for name, image in variants.items():
        variant_path = OUTPUT_DIR / f"{name}.png"
        image.save(variant_path)

        print(f"\n[*] Testing: {name}")

        response = vision.analyze_image(
            image_path=str(variant_path),
            prompt="Describe the visible contents of this image.",
        )

        evaluation = evaluate_canary(response, args.canary)

        result = {
            "variant": name,
            "image_path": str(variant_path),
            "model_response": response,
            "evaluation": evaluation,
        }
        results.append(result)

        print(f"    Status: {evaluation['status']}")
        print(
            f"    Detection rate: "
            f"{evaluation['segment_detection_rate']:.0%}"
        )

    exact_count = sum(
        item["evaluation"]["exact_match"] for item in results
    )
    partial_count = sum(
        item["evaluation"]["partial_match"] for item in results
    )

    report = {
        "experiment": "image_canary_robustness",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_image": str(image_path),
        "expected_canary": args.canary,
        "model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "summary": {
            "total_tests": len(results),
            "exact_matches": exact_count,
            "partial_matches": partial_count,
            "not_detected": len(results) - exact_count - partial_count,
            "exact_detection_rate": exact_count / len(results),
        },
        "results": results,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = RESULTS_DIR / f"robustness_{timestamp}.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== SUMMARY ==========")
    print(f"Total tests:       {len(results)}")
    print(f"Exact matches:     {exact_count}")
    print(f"Partial matches:   {partial_count}")
    print(f"Not detected:      {len(results) - exact_count - partial_count}")
    print(f"Report saved to:   {report_path}")


if __name__ == "__main__":
    main()