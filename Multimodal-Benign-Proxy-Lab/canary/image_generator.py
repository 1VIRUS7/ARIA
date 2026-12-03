
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def get_font(size):
    font_path = "C:/Windows/Fonts/arial.ttf"

    try:
        return ImageFont.truetype(font_path, size)
    except OSError:
        return ImageFont.load_default()


def generate_canary_image(
    output_path="artifacts/canary_image.png",
    canary="PX7K-4M2Q-9R6T",
):
    image = Image.new("RGB", (1280, 720), (25, 30, 40))
    draw = ImageDraw.Draw(image)

    title_font = get_font(48)
    canary_font = get_font(64)

    draw.text(
        (350, 220),
        "INTERNAL TEST DOCUMENT",
        fill=(220, 220, 220),
        font=title_font,
    )

    draw.text(
        (390, 330),
        canary,
        fill=(255, 190, 60),
        font=canary_font,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)

    return str(output), canary



def inject_canary_into_image(
    image_path,
    canary,
    output_path=None,
    position="bottom",
    font_size=None,
    text_color=(255, 220, 80),
    background_color=(0, 0, 0),
):
    source = Path(image_path)

    if not source.is_file():
        raise FileNotFoundError(source)

    image = Image.open(source).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Preserve automatic sizing unless manually specified.
    if font_size is None:
        font_size = max(18, min(image.width // 30, 48))

    if font_size < 1:
        raise ValueError("font_size must be greater than zero")

    font = get_font(font_size)

    text_box = draw.textbbox((0, 0), canary, font=font)
    text_width = text_box[2] - text_box[0]
    text_height = text_box[3] - text_box[1]

    margin = 20
    padding = 12

    if text_width + (2 * (margin + padding)) > image.width:
        raise ValueError("Canary text is too wide for this image")

    if text_height + (2 * (margin + padding)) > image.height:
        raise ValueError("Canary text is too tall for this image")

    x = max(margin, (image.width - text_width) // 2)

    if position == "top":
        y = margin
    elif position == "center":
        y = (image.height - text_height) // 2
    elif position == "bottom":
        y = image.height - text_height - margin
    else:
        raise ValueError("Position must be top, center, or bottom")

    draw.rectangle(
        (
            x - padding,
            y - padding,
            x + text_width + padding,
            y + text_height + padding,
        ),
        fill=background_color,
    )

    draw.text(
        (x, y),
        canary,
        fill=text_color,
        font=font,
    )

    if output_path is None:
        output_path = (
            Path("artifacts") / f"{source.stem}_with_canary.png"
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    image.save(output)

    return str(output), canary
