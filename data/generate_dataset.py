
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

random.seed(42)

DATA_DIR = Path(__file__).resolve().parent
DATA_DIR.mkdir(exist_ok=True)

BRAND_NAME = "EcoBloom"

platforms = ["Instagram", "Facebook", "LinkedIn"]

topics = [
    ("Reusable Bottles", "Stay hydrated and reduce plastic waste"),
    ("Bamboo Toothbrushes", "Make your morning routine greener"),
    ("Eco Bags", "Carry your essentials sustainably"),
    ("Organic Skincare", "Care for your skin and the planet"),
    ("Recycled Packaging", "Small packaging changes make a difference"),
    ("Plant-Based Products", "Discover the power of natural ingredients"),
    ("Zero Waste Living", "Take one small step towards zero waste"),
    ("Sustainable Fashion", "Choose conscious fashion every day"),
    ("Earth Awareness", "Protect the planet for future generations"),
    ("Green Home", "Create a healthier and greener home"),
]

openings = [
    "Small steps create big changes.",
    "A greener tomorrow starts today.",
    "Make sustainability part of your everyday life.",
    "Together, we can make a difference.",
    "Choose better for yourself and the planet.",
    "Simple choices can create lasting impact.",
    "Live consciously and inspire change.",
    "Sustainable living can be simple.",
    "Every mindful choice matters.",
    "Let's grow a greener future together.",
]

calls_to_action = [
    "Share your sustainable habits with us.",
    "Start your eco-friendly journey today.",
    "Tell us your favourite green tip.",
    "Save this post for later.",
    "Tag someone who loves sustainable living.",
    "Explore more conscious choices.",
    "Join our green community.",
    "Try this small change today.",
    "Inspire someone to live sustainably.",
    "What sustainable swap will you make next?",
]

inconsistent_captions = [
    "BUY NOW!!! Cheapest products guaranteed!",
    "Forget the environment. Discounts are all that matter.",
    "Luxury is everything. Waste doesn't matter.",
    "Hurry up! Buy more before everyone else!",
    "Who cares about sustainability? Just shop!",
    "Plastic is convenient. Why bother changing?",
    "Spend more and impress everyone!",
    "Throw away your old products and buy new ones!",
    "Our competitors are terrible. Only buy from us!",
    "STOP THINKING AND START BUYING NOW!",
]

hashtags = [
    "#EcoBloom",
    "#SustainableLiving",
    "#EcoFriendly",
    "#GreenLifestyle",
    "#ZeroWaste",
    "#GoGreen",
    "#EarthFriendly",
    "#ConsciousLiving",
    "#SaveThePlanet",
    "#EcoProducts",
]

inconsistent_ids = set(random.sample(range(1, 101), 10))

rows = []
labels = []

start_date = datetime(2026, 6, 1)

for i in range(1, 101):

    platform = random.choice(platforms)

    content_format = random.choices(
        ["Image", "Carousel", "Video"],
        weights=[50, 30, 20],
        k=1
    )[0]

    topic, message = topics[(i - 1) % len(topics)]

    is_inconsistent = i in inconsistent_ids

    if is_inconsistent:
        caption = inconsistent_captions[len([
            label for label in labels
            if label["is_inconsistent"]
        ])]

        post_hashtags = "#Sale #BuyNow #Trending"

    else:
        caption = (
            f"{random.choice(openings)} "
            f"{message}. "
            f"{random.choice(calls_to_action)}"
        )

        post_hashtags = " ".join(
            ["#EcoBloom"] + random.sample(hashtags[1:], 4)
        )

    published_at = start_date + timedelta(
        days=i,
        hours=random.choice([8, 10, 12, 15, 18, 20])
    )

    impressions = random.randint(1500, 20000)

    reach = int(
        impressions * random.uniform(0.55, 0.95)
    )

    format_factor = {
        "Image": 1.0,
        "Carousel": 1.3,
        "Video": 1.6
    }[content_format]

    consistency_factor = 0.55 if is_inconsistent else 1.0

    likes = int(
        reach
        * random.uniform(0.015, 0.055)
        * format_factor
        * consistency_factor
    )

    comments = int(likes * random.uniform(0.04, 0.15))
    shares = int(likes * random.uniform(0.03, 0.18))
    saves = int(likes * random.uniform(0.05, 0.20))

    engagement = likes + comments + shares + saves

    engagement_rate = round(
        engagement / reach * 100, 2
    )

    post_id = f"POST_{i:03d}"

    rows.append({
        "post_id": post_id,
        "brand_name": BRAND_NAME,
        "platform": platform,
        "published_at": published_at.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "content_format": content_format,
        "caption": caption,
        "hashtags": post_hashtags,
        "image_path": f"data/images/post_{i:03d}.png",
        "video_path": (
            f"data/videos/post_{i:03d}.mp4"
            if content_format == "Video"
            else ""
        ),
        "likes": likes,
        "comments": comments,
        "shares": shares,
        "saves": saves,
        "impressions": impressions,
        "reach": reach,
        "engagement_rate": engagement_rate,
    })

    labels.append({
        "post_id": post_id,
        "topic": topic,
        "is_inconsistent": is_inconsistent
    })

df = pd.DataFrame(rows)

dataset_path = DATA_DIR / "historical_posts.csv"
df.to_csv(dataset_path, index=False)

labels_path = DATA_DIR / "evaluation_labels.csv"
pd.DataFrame(labels).to_csv(labels_path, index=False)

print("=" * 50)
print("ECOBLOOM DATASET GENERATED SUCCESSFULLY")
print("=" * 50)

print(f"\nBrand: {BRAND_NAME}")
print(f"Total posts: {len(df)}")
print(f"Consistent posts: {100 - len(inconsistent_ids)}")
print(f"Inconsistent posts: {len(inconsistent_ids)}")

print("\nPlatform distribution:")
print(df["platform"].value_counts())

print("\nContent format distribution:")
print(df["content_format"].value_counts())

print("\nAverage engagement rate:")
print(f"{df['engagement_rate'].mean():.2f}%")

print(f"\nDataset saved to: {dataset_path}")
print(f"Evaluation labels saved to: {labels_path}")

print("\nDATASET GENERATION COMPLETED")
