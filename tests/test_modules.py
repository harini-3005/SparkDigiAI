
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from config import BASE_DIR, DATA_DIR
from modules.ingestion import (
    load_dataset,
    validate_dataset,
    get_all_posts
)
from utils.database import fetch_all


def test_database_tables():
    tables = fetch_all("""
        SELECT name FROM sqlite_master
        WHERE type = 'table'
    """)

    existing = {table["name"] for table in tables}

    expected = {
        "posts",
        "analysis_results",
        "brand_profiles",
        "generated_content",
        "performance_predictions",
        "campaigns"
    }

    assert expected.issubset(existing), "Missing database tables"


def test_dataset_validation():
    df = load_dataset()

    errors = validate_dataset(df)

    assert not errors, str(errors)


def test_post_count():
    df = get_all_posts()

    assert len(df) == 100, "Expected 100 posts"


def test_unique_post_ids():
    df = get_all_posts()

    assert df["post_id"].is_unique, "Duplicate posts found"


def test_platforms():
    df = get_all_posts()

    expected = {
        "Instagram",
        "Facebook",
        "LinkedIn"
    }

    assert set(df["platform"]) == expected


def test_engagement_rate():
    df = get_all_posts()

    total = (
        df["likes"]
        + df["comments"]
        + df["shares"]
        + df["saves"]
    )

    calculated = (
        total
        .div(df["reach"].replace(0, np.nan))
        .mul(100)
        .fillna(0)
        .round(2)
    )

    assert np.allclose(
        calculated,
        df["engagement_rate"]
    ), "Engagement calculation mismatch"


def test_image_integrity():
    df = get_all_posts()

    for _, row in df.iterrows():

        path = BASE_DIR / row["image_path"]

        assert path.is_file(), f"Missing image: {path}"

        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            image.load()

            assert image.width > 0
            assert image.height > 0


def test_video_integrity():
    df = get_all_posts()

    videos = df[df["content_format"] == "Video"]

    assert not videos.empty, "No video posts found"

    for _, row in videos.iterrows():

        path = BASE_DIR / row["video_path"]

        assert path.is_file(), f"Missing video: {path}"

        cap = cv2.VideoCapture(str(path))

        try:
            assert cap.isOpened(), f"Invalid video: {path}"

            fps = cap.get(cv2.CAP_PROP_FPS)

            assert fps > 0, f"Invalid FPS: {path}"

            frame_count = 0

            while True:
                success, frame = cap.read()

                if not success:
                    break

                assert frame is not None
                frame_count += 1

            assert frame_count >= 60, (
                f"Incomplete sample video: {path}"
            )

        finally:
            cap.release()


def test_evaluation_labels():
    labels = pd.read_csv(
        DATA_DIR / "evaluation_labels.csv"
    )

    posts = get_all_posts()

    assert len(labels) == 100

    assert labels["post_id"].is_unique

    assert set(labels["post_id"]) == set(posts["post_id"])

    assert labels["is_inconsistent"].sum() == 10


def test_content_formats():
    df = get_all_posts()

    expected = {
        "Image",
        "Carousel",
        "Video"
    }

    assert set(df["content_format"]) == expected
