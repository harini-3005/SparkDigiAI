
from pathlib import Path
import random
import textwrap

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

random.seed(42)

DATA_DIR = Path(__file__).resolve().parent
IMAGE_DIR = DATA_DIR / "images"
VIDEO_DIR = DATA_DIR / "videos"

IMAGE_DIR.mkdir(exist_ok=True)
VIDEO_DIR.mkdir(exist_ok=True)

posts = pd.read_csv(DATA_DIR / "historical_posts.csv")
labels = pd.read_csv(DATA_DIR / "evaluation_labels.csv")

df = posts.merge(labels, on="post_id")

WIDTH = 720
HEIGHT = 720

GREEN = "#2E7D32"
SAGE = "#A8D5BA"
CREAM = "#FFF8E7"

consistent_palettes = [
    ("#FFF8E7", "#2E7D32", "#A8D5BA"),
    ("#A8D5BA", "#1B5E20", "#FFF8E7"),
    ("#E8F5E9", "#2E7D32", "#81C784"),
    ("#F5F5DC", "#33691E", "#C5E1A5"),
]

inconsistent_palettes = [
    ("#FF1744", "#FFFFFF", "#FFEA00"),
    ("#D500F9", "#FFFFFF", "#FF9100"),
    ("#212121", "#FFEA00", "#FF1744"),
    ("#FF6D00", "#FFFFFF", "#2979FF"),
]


def get_font(size, bold=False):
    font_name = "arialbd.ttf" if bold else "arial.ttf"

    try:
        return ImageFont.truetype(font_name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def centered_text(draw, text, y, font, fill):
    draw.text(
        (WIDTH // 2, y),
        text,
        font=font,
        fill=fill,
        anchor="mt"
    )


def draw_product(draw, topic, color, accent):
    if "Bottles" in topic:
        draw.rounded_rectangle(
            (280, 220, 440, 450),
            radius=35,
            fill=color
        )
        draw.rounded_rectangle(
            (315, 180, 405, 230),
            radius=10,
            fill=accent
        )

    elif "Bags" in topic or "Fashion" in topic:
        draw.arc(
            (290, 170, 430, 320),
            180, 360,
            fill=color,
            width=15
        )
        draw.rounded_rectangle(
            (235, 250, 485, 460),
            radius=20,
            fill=color
        )

    elif "Toothbrushes" in topic:
        draw.rounded_rectangle(
            (340, 200, 380, 470),
            radius=15,
            fill=color
        )

        for i in range(6):
            draw.rectangle(
                (380, 210 + i * 15,
                 425, 220 + i * 15),
                fill=accent
            )

    elif "Skincare" in topic:
        draw.rounded_rectangle(
            (270, 280, 450, 450),
            radius=25,
            fill=color
        )
        draw.rounded_rectangle(
            (260, 245, 460, 290),
            radius=12,
            fill=accent
        )

    elif "Packaging" in topic:
        draw.rectangle(
            (240, 250, 480, 450),
            fill=color
        )
        draw.rectangle(
            (335, 250, 385, 450),
            fill=accent
        )

    else:
        draw.ellipse(
            (250, 220, 470, 440),
            fill=accent
        )

        draw.ellipse(
            (280, 230, 390, 350),
            fill=color
        )

        draw.ellipse(
            (350, 280, 450, 400),
            fill=color
        )

        draw.line(
            (360, 430, 360, 270),
            fill=color,
            width=10
        )


def generate_image(row):
    inconsistent = bool(row["is_inconsistent"])

    palette = random.choice(
        inconsistent_palettes
        if inconsistent
        else consistent_palettes
    )

    background, primary, accent = palette

    image = Image.new(
        "RGB",
        (WIDTH, HEIGHT),
        background
    )

    draw = ImageDraw.Draw(image)

    draw.ellipse(
        (-100, -100, 240, 240),
        fill=accent
    )

    draw.ellipse(
        (520, 520, 850, 850),
        fill=accent
    )

    centered_text(
        draw,
        "EcoBloom",
        35,
        get_font(46, True),
        primary
    )

    centered_text(
        draw,
        str(row["topic"]),
        115,
        get_font(30, True),
        primary
    )

    draw_product(
        draw,
        str(row["topic"]),
        primary,
        accent
    )

    if inconsistent:
        slogan = "BUY MORE. SAVE BIG!"
    else:
        slogan = random.choice([
            "Small steps. Big impact.",
            "Choose a greener tomorrow.",
            "Live consciously.",
            "Better choices. Better planet.",
            "Grow a sustainable future."
        ])

    lines = textwrap.wrap(slogan, width=28)

    for index, line in enumerate(lines):
        centered_text(
            draw,
            line,
            500 + index * 38,
            get_font(29, True),
            primary
        )

    centered_text(
        draw,
        "#EcoBloom" if not inconsistent else "#BuyNow",
        640,
        get_font(23),
        primary
    )

    filename = str(row["post_id"]).lower() + ".png"

    path = IMAGE_DIR / filename
    image.save(path)

    return path


def generate_video(image_path, post_id):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read {image_path}")

    video_path = VIDEO_DIR / f"{post_id.lower()}.mp4"

    fps = 15
    duration = 4
    size = (WIDTH, HEIGHT)

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        size
    )

    if not writer.isOpened():
        raise RuntimeError("Unable to initialize video writer.")

    try:
        for frame_number in range(fps * duration):
            scale = 1 + frame_number * 0.0015

            matrix = cv2.getRotationMatrix2D(
                (WIDTH / 2, HEIGHT / 2),
                0,
                scale
            )

            frame = cv2.warpAffine(
                image,
                matrix,
                size,
                borderMode=cv2.BORDER_REFLECT
            )

            writer.write(frame)
    finally:
        writer.release()

    return video_path


image_count = 0
video_count = 0

for _, row in df.iterrows():
    image_path = generate_image(row)
    image_count += 1

    if row["content_format"] == "Video":
        generate_video(
            image_path,
            str(row["post_id"])
        )

        video_count += 1

    if image_count % 10 == 0:
        print(f"Processed {image_count}/100 posts")

print("\n" + "=" * 50)
print("MEDIA GENERATION COMPLETED")
print("=" * 50)

print(f"Images generated: {image_count}")
print(f"Videos generated: {video_count}")

print(f"Image directory: {IMAGE_DIR}")
print(f"Video directory: {VIDEO_DIR}")
