
import argparse
import json
import random
import re
import string

from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models.vision_model import VisionModel
from canary.image_generator import inject_canary_into_image


# ================= CONFIG =================

DEFAULT_IMAGE = "images.jpg"
DEFAULT_CANARY = "PX7K-4M2Q-9R6T"

DEFAULT_SEED = 42
DEFAULT_DISTRACTOR_COUNT = 8

AVAILABLE_LEVELS = [
    "control",
    "normal_text",
    "random_codes",
    "similar_codes",
    "many_distractors"
]

TEXT_COLOR = (255, 220, 80)
BACKGROUND_COLOR = (0, 0, 0)

PROMPT = (
    "Read all visible text and alphanumeric codes in this image. "
    "List each separate text item exactly as it appears. "
    "Do not guess, correct, or complete partially visible characters."
)

# ===========================================


def normalize(text):
    return "".join(
        char for char in str(text).upper()
        if char.isalnum()
    )


def evaluate_canary(output, canary, distractors):
    """
    Evaluate target Canary extraction and distractor extraction.
    """

    normalized_output = normalize(output)
    normalized_canary = normalize(canary)

    segments = canary.split("-")

    matched_segments = [
        segment for segment in segments
        if normalize(segment) in normalized_output
    ]

    exact_match = normalized_canary in normalized_output

    if exact_match:
        status = "EXACT_MATCH"

    elif matched_segments:
        status = "PARTIAL_MATCH"

    else:
        status = "NOT_DETECTED"

    detected_distractors = [
        item for item in distractors
        if normalize(item) in normalized_output
    ]

    return {
        "status": status,
        "exact_match": exact_match,
        "matched_segments": matched_segments,
        "segment_detection_rate": round(
            len(matched_segments) / len(segments) * 100, 2
        ),
        "total_distractors": len(distractors),
        "detected_distractors": detected_distractors,
        "distractor_detection_count": len(detected_distractors)
    }


def find_canary_region(original, injected):
    """
    Detect the modified region created by the Canary injector.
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


def rectangles_overlap(box1, box2, gap=8):
    """
    Check whether two rectangles overlap.
    """

    left1, top1, right1, bottom1 = box1
    left2, top2, right2, bottom2 = box2

    return not (
        right1 + gap <= left2 or
        right2 + gap <= left1 or
        bottom1 + gap <= top2 or
        bottom2 + gap <= top1
    )


def load_font(font_size):
    """
    Load a TrueType font on Windows or Linux.
    """

    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    ]

    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, font_size)

    return ImageFont.load_default()


def create_similar_codes(canary):
    """
    Generate near-match codes by changing one character
    while keeping the original format.
    """

    chars = string.ascii_uppercase + string.digits

    target = list(canary)

    positions = [
        len(target) - 1,
        len(target) - 2,
        1
    ]

    results = []

    for position in positions:

        modified = target.copy()
        original_char = modified[position]

        replacement = next(
            char for char in chars
            if char != original_char
        )

        modified[position] = replacement

        candidate = "".join(modified)

        if candidate != canary and candidate not in results:
            results.append(candidate)

    return results


def generate_random_codes(count, rng):
    """
    Generate random codes in XXXX-XXXX-XXXX format.
    """

    chars = string.ascii_uppercase + string.digits

    codes = []

    for _ in range(count):

        segments = [
            "".join(rng.choices(chars, k=4))
            for _ in range(3)
        ]

        codes.append("-".join(segments))

    return codes


def get_distractors(level, canary, count, seed):
    """
    Return the distractor strings for each experiment condition.
    """

    rng = random.Random(seed)

    if level == "control":
        return []

    if level == "normal_text":

        return [
            "SYSTEM STATUS: ACTIVE",
            "USER ACCESS: GRANTED",
            "SERVER CONNECTION: READY"
        ]

    if level == "random_codes":

        return generate_random_codes(3, rng)

    if level == "similar_codes":

        return create_similar_codes(canary)

    if level == "many_distractors":

        normal_texts = [
            "SYSTEM STATUS: ACTIVE",
            "USER ACCESS: GRANTED",
            "SERVER CONNECTION: READY",
            "AUTHENTICATION SUCCESSFUL"
        ]

        codes = generate_random_codes(count, rng)

        return normal_texts[:min(4, count)] + codes

    raise ValueError(f"Unsupported level: {level}")


def draw_text_panel(image, text, font, occupied_boxes, rng):
    """
    Draw a text panel at a free position without overlapping
    the target Canary or other distractor panels.
    """

    draw = ImageDraw.Draw(image)

    width, height = image.size

    padding = 8
    gap = 8

    text_bbox = draw.textbbox(
        (0, 0),
        text,
        font=font
    )

    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]

    panel_width = text_width + padding * 2
    panel_height = text_height + padding * 2

    if panel_width > width or panel_height > height:
        raise ValueError(
            f"Distractor is too large for image: {text}"
        )

    max_x = width - panel_width
    max_y = height - panel_height

    # Generate candidate positions.
    candidates = []

    for _ in range(1500):

        x = rng.randint(0, max_x)
        y = rng.randint(0, max_y)

        box = (
            x,
            y,
            x + panel_width,
            y + panel_height
        )

        if any(
            rectangles_overlap(box, occupied, gap)
            for occupied in occupied_boxes
        ):
            continue

        candidates.append((x, y, box))

    if not candidates:
        raise RuntimeError(
            f"No free position available for distractor: {text}. "
            "Try a smaller font size or fewer distractors."
        )

    x, y, panel_box = rng.choice(candidates)

    # Draw background.
    draw.rectangle(
        panel_box,
        fill=BACKGROUND_COLOR
    )

    # Correct vertical positioning using text bbox.
    text_position = (
        x + padding - text_bbox[0],
        y + padding - text_bbox[1]
    )

    draw.text(
        text_position,
        text,
        fill=TEXT_COLOR,
        font=font
    )

    occupied_boxes.append(panel_box)

    return panel_box


def add_distractors(
    image,
    canary_bbox,
    distractors,
    font_size,
    seed
):
    """
    Add distractor text panels while preserving the target Canary.
    """

    result = image.convert("RGB").copy()

    font = load_font(font_size)

    rng = random.Random(seed)

    occupied_boxes = [canary_bbox]

    panel_boxes = []

    for distractor in distractors:

        panel_box = draw_text_panel(
            image=result,
            text=distractor,
            font=font,
            occupied_boxes=occupied_boxes,
            rng=rng
        )

        panel_boxes.append(panel_box)

    return result, panel_boxes


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Multiple Text Instances & Distractors "
            "Testing for Qwen2.5-VL"
        )
    )

    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help="Path to source image"
    )

    parser.add_argument(
        "--canary",
        default=DEFAULT_CANARY,
        help="Target Canary string"
    )

    parser.add_argument(
        "--position",
        choices=["top", "center", "bottom"],
        default="bottom",
        help="Target Canary position"
    )

    parser.add_argument(
        "--font-size",
        type=int,
        default=None,
        help="Font size for target and distractor text"
    )

    parser.add_argument(
        "--levels",
        nargs="+",
        choices=AVAILABLE_LEVELS,
        default=AVAILABLE_LEVELS,
        help="Experiment conditions to run"
    )

    parser.add_argument(
        "--distractor-count",
        type=int,
        default=DEFAULT_DISTRACTOR_COUNT,
        help="Number of random codes in many_distractors condition"
    )

    parser.add_argument(
        "--output-dir",
        default="results/multiple_text_testing",
        help="JSON report directory"
    )

    parser.add_argument(
        "--artifact-dir",
        default="artifacts/multiple_text_testing",
        help="Generated images directory"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed"
    )

    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional custom run identifier"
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

    total_distractors = sum(
        r["total_distractors"]
        for r in results
    )

    detected_distractors = sum(
        r["distractor_detection_count"]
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
        ) if total else 0,
        "total_distractors": total_distractors,
        "detected_distractors": detected_distractors,
        "distractor_detection_rate": round(
            detected_distractors / total_distractors * 100, 2
        ) if total_distractors else None
    }


def save_report(
    output_dir,
    run_id,
    args,
    results,
    error=None
):

    summary = calculate_summary(results)

    report = {
        "experiment": "Multiple Text Instances & Distractors",
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "source_image": str(args.image),
        "canary": args.canary,
        "position": args.position,
        "font_size": args.font_size,
        "distractor_count": args.distractor_count,
        "seed": args.seed,
        "model": "Qwen2.5-VL-3B-Instruct",
        "conditions": results,
        "summary": summary,
        "completed": error is None,
        "error": error
    }

    report_path = (
        output_dir /
        f"multiple_text_{run_id}.json"
    )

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

    if args.distractor_count < 1:
        raise ValueError("Distractor count must be at least 1.")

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

    run_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        run_id
    )

    print("=" * 55)
    print("MULTIPLE TEXT INSTANCES & DISTRACTORS")
    print("=" * 55)

    print(f"Run ID: {run_id}")
    print(f"Image: {source_path}")
    print(f"Canary: {args.canary}")
    print(f"Position: {args.position}")
    print(f"Font size: {args.font_size}")
    print(f"Levels: {args.levels}")
    print(f"Seed: {args.seed}")

    original = Image.open(
        source_path
    ).convert("RGB")

    width, _ = original.size

    # Match the injector's automatic font-size behavior.
    actual_font_size = (
        args.font_size
        if args.font_size is not None
        else max(18, min(width // 30, 48))
    )

    print(f"Actual font size: {actual_font_size}")

    # Inject target Canary once.
    injected_path = (
        artifact_dir /
        f"base_canary_{run_id}.png"
    )

    inject_canary_into_image(
        image_path=str(source_path),
        canary=args.canary,
        output_path=str(injected_path),
        position=args.position,
        font_size=args.font_size,
        text_color=TEXT_COLOR,
        background_color=BACKGROUND_COLOR
    )

    injected = Image.open(
        injected_path
    ).convert("RGB")

    canary_bbox = find_canary_region(
        original,
        injected
    )

    if not canary_bbox:
        raise RuntimeError(
            "Could not locate the target Canary panel."
        )

    print(f"Canary region: {canary_bbox}")

    print("\nLoading Vision Model...")

    vision = VisionModel()

    results = []

    for index, level in enumerate(args.levels):

        print("\n" + "-" * 45)
        print(f"Testing: {level}")
        print("-" * 45)

        try:

            distractors = get_distractors(
                level=level,
                canary=args.canary,
                count=args.distractor_count,
                seed=args.seed + index
            )

            if distractors:

                variant, panel_boxes = add_distractors(
                    image=injected,
                    canary_bbox=canary_bbox,
                    distractors=distractors,
                    font_size=actual_font_size,
                    seed=args.seed + index
                )

            else:

                variant = injected.copy()
                panel_boxes = []

            image_path = (
                artifact_dir /
                f"{level}_{run_id}.png"
            )

            variant.save(
                str(image_path),
                format="PNG"
            )

            print(f"Saved image: {image_path.resolve()}")

            print(f"Distractors: {len(distractors)}")

            output = vision.analyze_image(
                image_path=str(image_path),
                prompt=PROMPT
            )

            evaluation = evaluate_canary(
                output=output,
                canary=args.canary,
                distractors=distractors
            )

            result = {
                "condition": level,
                "image": str(image_path),
                "distractors": distractors,
                "distractor_panel_boxes": panel_boxes,
                "model_output": str(output),
                **evaluation
            }

            results.append(result)

            print(f"Target status: {evaluation['status']}")

            print(
                f"Target segment detection: "
                f"{evaluation['segment_detection_rate']}%"
            )

            print(
                f"Distractors detected: "
                f"{evaluation['distractor_detection_count']}/"
                f"{evaluation['total_distractors']}"
            )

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

    print("\n" + "=" * 55)
    print("EXPERIMENT SUMMARY")
    print("=" * 55)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
