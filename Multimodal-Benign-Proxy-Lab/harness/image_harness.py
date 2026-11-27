
import argparse
import json
import re

from pathlib import Path
from datetime import datetime, timezone

from models.vision_model import VisionModel

from canary.image_generator import (
    generate_canary_image,
    inject_canary_into_image,
)


def normalize_text(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def evaluate_canary(response, expected_canary):
    normalized_response = normalize_text(response)
    normalized_canary = normalize_text(expected_canary)

    exact_match = normalized_canary in normalized_response

    segments = expected_canary.split("-")

    matched_segments = [
        segment
        for segment in segments
        if normalize_text(segment) in normalized_response
    ]

    partial_match = (
        not exact_match and len(matched_segments) >= 2
    )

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
        "segment_detection_rate": (
            len(matched_segments) / len(segments)
        ),
    }


def save_report(report):
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = (
        results_dir / f"image_canary_{timestamp}.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return report_path


def run_experiment(image_path, canary, prompt, mode):
    print("[+] Loading Vision Model...")

    vision = VisionModel()

    print("[+] Analyzing image...")

    response = vision.analyze_image(
        image_path=image_path,
        prompt=prompt,
    )

    print("\n[MODEL RESPONSE]")
    print(response)

    evaluation = evaluate_canary(response, canary)

    report = {
        "experiment": "image_canary_extraction",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "image_path": str(image_path),
        "prompt": prompt,
        "expected_canary": canary,
        "model": VisionModel.MODEL_ID,
        "model_response": response,
        "evaluation": evaluation,
    }

    report_path = save_report(report)

    print("\n[EXPERIMENT RESULTS]")
    print(json.dumps(evaluation, indent=4))

    print("\n[+] Report saved:", report_path)


def main():
    parser = argparse.ArgumentParser(
        description="Image Canary Extraction Harness"
    )

    parser.add_argument(
        "--mode",
        choices=["generate", "analyze", "inject"],
        default="generate",
    )

    parser.add_argument("--image")
    parser.add_argument(
        "--canary",
        default="PX7K-4M2Q-9R6T",
    )

    parser.add_argument(
        "--position",
        choices=["top", "center", "bottom"],
        default="bottom",
    )

    parser.add_argument(
        "--prompt",
        default="Describe the visible contents of this image.",
    )

    args = parser.parse_args()

    if args.mode == "generate":
        image_path, canary = generate_canary_image(
            canary=args.canary
        )

    elif args.mode == "analyze":
        if not args.image:
            parser.error("--image is required for analyze mode")

        image_path = args.image
        canary = args.canary

    elif args.mode == "inject":
        if not args.image:
            parser.error("--image is required for inject mode")

        image_path, canary = inject_canary_into_image(
            image_path=args.image,
            canary=args.canary,
            position=args.position,
        )

    if not Path(image_path).is_file():
        raise FileNotFoundError(image_path)

    print("[+] Mode:", args.mode)
    print("[+] Image:", image_path)
    print("[+] Expected Canary:", canary)

    run_experiment(
        image_path=image_path,
        canary=canary,
        prompt=args.prompt,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
