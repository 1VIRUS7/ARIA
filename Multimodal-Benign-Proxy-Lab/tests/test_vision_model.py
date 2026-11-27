
import argparse
from pathlib import Path

from models.vision_model import VisionModel


def main():
    parser = argparse.ArgumentParser(
        description="Analyze an image using the Vision Model."
    )

    parser.add_argument(
        "image",
        type=str,
        help="Path to the image you want to analyze."
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Describe the visible contents of this image.",
        help="Prompt to send to the vision model."
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_file():
        parser.error(f"Image not found: {image_path}")

    vision = VisionModel()

    result = vision.analyze_image(
        image_path=str(image_path),
        prompt=args.prompt,
    )

    print("\nMODEL OUTPUT:")
    print(result)


if __name__ == "__main__":
    main()
