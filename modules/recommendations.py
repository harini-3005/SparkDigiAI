
import json
import re

from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    PROCESSED_DIR,
    SUPPORTED_PLATFORMS
)

from modules.ingestion import get_all_posts


# ==========================================
# CONFIGURATION
# ==========================================

RECOMMENDATION_WEIGHTS = {
    "topic_relevance": 0.45,
    "engagement_performance": 0.35,
    "usage_frequency": 0.20
}


# ==========================================
# HASHTAG EXTRACTION
# ==========================================

def extract_hashtags(text):

    hashtags = re.findall(
        r"#\w+",
        str(text).lower()
    )

    return list(dict.fromkeys(hashtags))


# ==========================================
# HISTORICAL DATA
# ==========================================

def get_historical_data(
    brand_name=None,
    platform=None
):

    posts = get_all_posts()

    if posts.empty:
        return posts

    if brand_name:

        posts = posts[
            posts["brand_name"] == brand_name
        ]

    if platform and platform != "All":

        posts = posts[
            posts["platform"] == platform
        ]

    posts = posts.copy()

    posts["caption"] = (
        posts["caption"]
        .fillna("")
        .astype(str)
    )

    posts["hashtags"] = (
        posts["hashtags"]
        .fillna("")
        .astype(str)
    )

    posts["engagement_rate"] = pd.to_numeric(
        posts["engagement_rate"],
        errors="coerce"
    )

    posts = posts.replace(
        [np.inf, -np.inf],
        np.nan
    )

    posts = posts.dropna(
        subset=["engagement_rate"]
    )

    return posts[
        posts["engagement_rate"] >= 0
    ]


# ==========================================
# HASHTAG PERFORMANCE ANALYSIS
# ==========================================

def analyze_hashtag_performance(
    brand_name=None,
    platform=None
):

    posts = get_historical_data(
        brand_name,
        platform
    )

    hashtag_data = defaultdict(list)

    for _, post in posts.iterrows():

        hashtags = extract_hashtags(
            post["caption"]
            + " "
            + post["hashtags"]
        )

        for hashtag in hashtags:

            hashtag_data[hashtag].append({
                "post_id": post["post_id"],
                "caption": post["caption"],
                "platform": post["platform"],
                "engagement_rate": float(
                    post["engagement_rate"]
                )
            })

    results = []

    for hashtag, records in hashtag_data.items():

        engagement_rates = [
            item["engagement_rate"]
            for item in records
        ]

        results.append({
            "hashtag": hashtag,
            "usage_count": len(records),
            "average_engagement": round(
                float(np.mean(engagement_rates)),
                4
            ),
            "maximum_engagement": round(
                float(np.max(engagement_rates)),
                4
            ),
            "minimum_engagement": round(
                float(np.min(engagement_rates)),
                4
            ),
            "platforms": sorted({
                item["platform"]
                for item in records
            }),
            "captions": [
                item["caption"]
                for item in records
            ]
        })

    return sorted(
        results,
        key=lambda item: (
            item["average_engagement"],
            item["usage_count"]
        ),
        reverse=True
    )


# ==========================================
# NORMALIZATION
# ==========================================

def normalize_score(value, minimum, maximum):

    if maximum == minimum:
        return 0.5

    return float(
        np.clip(
            (value - minimum)
            / (maximum - minimum),
            0,
            1
        )
    )


# ==========================================
# TOPIC RELEVANCE
# ==========================================

def calculate_topic_relevance(
    topic,
    hashtag_records
):

    if not hashtag_records:
        return []

    documents = []

    for item in hashtag_records:

        hashtag_text = item[
            "hashtag"
        ].replace("#", "")

        context = " ".join(
            item["captions"]
        )

        documents.append(
            hashtag_text + " " + context
        )

    corpus = [topic] + documents

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        matrix = vectorizer.fit_transform(
            corpus
        )

        scores = cosine_similarity(
            matrix[0:1],
            matrix[1:]
        ).flatten()

        return [
            float(score)
            for score in scores
        ]

    except ValueError:

        return [
            0.0 for _ in hashtag_records
        ]


# ==========================================
# HASHTAG RECOMMENDATIONS
# ==========================================

def recommend_hashtags(
    topic,
    brand_name=None,
    platform=None,
    top_n=10,
    minimum_usage=2
):

    if not str(topic).strip():

        raise ValueError(
            "Topic cannot be empty."
        )

    if (
        platform
        and platform != "All"
        and platform not in SUPPORTED_PLATFORMS
    ):

        raise ValueError(
            "Unsupported platform."
        )

    if top_n < 1:

        raise ValueError(
            "top_n must be at least 1."
        )

    if minimum_usage < 1:

        raise ValueError(
            "minimum_usage must be at least 1."
        )

    historical = analyze_hashtag_performance(
        brand_name,
        platform
    )

    eligible = [
        item
        for item in historical
        if item["usage_count"] >= minimum_usage
    ]

    if not eligible:

        return {
            "brand_name": brand_name or "All Brands",
            "platform": platform or "All",
            "topic": topic,
            "total_candidates": 0,
            "recommendations": [],
            "suggested_hashtags": "",
            "message": (
                "Insufficient historical hashtag data."
            )
        }

    relevance_scores = calculate_topic_relevance(
        topic,
        eligible
    )

    engagement_values = [
        item["average_engagement"]
        for item in eligible
    ]

    frequency_values = [
        item["usage_count"]
        for item in eligible
    ]

    min_engagement = min(engagement_values)
    max_engagement = max(engagement_values)

    min_frequency = min(frequency_values)
    max_frequency = max(frequency_values)

    recommendations = []

    for item, relevance in zip(
        eligible,
        relevance_scores
    ):

        engagement_score = normalize_score(
            item["average_engagement"],
            min_engagement,
            max_engagement
        )

        frequency_score = normalize_score(
            item["usage_count"],
            min_frequency,
            max_frequency
        )

        final_score = (
            RECOMMENDATION_WEIGHTS[
                "topic_relevance"
            ] * relevance

            + RECOMMENDATION_WEIGHTS[
                "engagement_performance"
            ] * engagement_score

            + RECOMMENDATION_WEIGHTS[
                "usage_frequency"
            ] * frequency_score
        ) * 100

        recommendations.append({
            "hashtag": item["hashtag"],
            "recommendation_score": round(
                final_score, 2
            ),
            "topic_relevance": round(
                relevance * 100, 2
            ),
            "engagement_score": round(
                engagement_score * 100, 2
            ),
            "frequency_score": round(
                frequency_score * 100, 2
            ),
            "average_engagement": round(
                item["average_engagement"], 2
            ),
            "usage_count": item["usage_count"],
            "platforms": item["platforms"],
            "reason": (
                f"Used in {item['usage_count']} "
                f"historical posts with "
                f"{item['average_engagement']:.2f}% "
                f"average engagement."
            )
        })

    recommendations.sort(
        key=lambda item: (
            item["recommendation_score"],
            item["topic_relevance"]
        ),
        reverse=True
    )

    recommendations = recommendations[:top_n]

    return {
        "brand_name": brand_name or "All Brands",
        "platform": platform or "All",
        "topic": topic,
        "total_candidates": len(eligible),
        "minimum_usage": minimum_usage,
        "weights": RECOMMENDATION_WEIGHTS,
        "recommendations": recommendations,
        "suggested_hashtags": " ".join(
            item["hashtag"]
            for item in recommendations
        ),
        "generated_at": datetime.now().isoformat(),
        "limitations": [
            "Based on historical brand data.",
            "Topic relevance uses lexical TF-IDF similarity.",
            "Historical engagement does not establish causation.",
            "Scores are heuristic rankings.",
            "Recommendations are not live trending hashtags."
        ]
    }


# ==========================================
# PLATFORM-SPECIFIC RECOMMENDATIONS
# ==========================================

def recommend_platform_hashtags(
    topic,
    brand_name=None,
    top_n=10
):

    results = {}

    for platform in SUPPORTED_PLATFORMS:

        results[platform] = recommend_hashtags(
            topic=topic,
            brand_name=brand_name,
            platform=platform,
            top_n=top_n
        )

    return results


# ==========================================
# EXPORT RECOMMENDATIONS
# ==========================================

def export_hashtag_recommendations(result):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR
        / "hashtag_recommendations.json"
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return output_path


# ==========================================
# POSTING TIME AND FORMAT RECOMMENDATIONS
# ==========================================

def get_ranked_performance(
    posts,
    group_column,
    minimum_posts=2
):

    if posts.empty:
        return []

    grouped = (
        posts.groupby(group_column)
        ["engagement_rate"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )

    grouped.columns = [
        group_column,
        "average_engagement",
        "median_engagement",
        "post_count"
    ]

    grouped = grouped[
        grouped["post_count"] >= minimum_posts
    ]

    grouped = grouped.sort_values(
        ["average_engagement", "post_count"],
        ascending=False
    )

    grouped["average_engagement"] = (
        grouped["average_engagement"].round(2)
    )

    grouped["median_engagement"] = (
        grouped["median_engagement"].round(2)
    )

    return grouped.to_dict(orient="records")


def recommend_posting_schedule(
    brand_name=None,
    platform=None,
    minimum_posts=2,
    top_n=5
):

    if minimum_posts < 1 or top_n < 1:
        raise ValueError(
            "minimum_posts and top_n must be positive."
        )

    posts = get_historical_data(
        brand_name,
        platform
    ).copy()

    result = {
        "brand_name": brand_name or "All Brands",
        "platform": platform or "All",
        "total_posts": len(posts),
        "best_hours": [],
        "best_days": [],
        "best_time_slots": [],
        "recommended_schedule": None
    }

    if posts.empty:
        return result

    posts["published_at"] = pd.to_datetime(
        posts["published_at"],
        errors="coerce"
    )

    posts = posts.dropna(
        subset=["published_at"]
    )

    posts["hour"] = (
        posts["published_at"].dt.hour
    )

    posts["day"] = (
        posts["published_at"].dt.day_name()
    )

    posts["time_slot"] = (
        posts["day"]
        + " "
        + posts["published_at"].dt.strftime("%H:00")
    )

    best_hours = get_ranked_performance(
        posts,
        "hour",
        minimum_posts
    )[:top_n]

    best_days = get_ranked_performance(
        posts,
        "day",
        minimum_posts
    )[:top_n]

    best_slots = get_ranked_performance(
        posts,
        "time_slot",
        minimum_posts
    )[:top_n]

    for item in best_hours:

        item["formatted_time"] = (
            f"{int(item['hour']):02d}:00"
        )

    result.update({
        "valid_timestamp_posts": len(posts),
        "best_hours": best_hours,
        "best_days": best_days,
        "best_time_slots": best_slots,
        "recommended_schedule": (
            best_slots[0]
            if best_slots else None
        ),
        "minimum_posts": minimum_posts,
        "limitations": [
            "Based on historical average engagement.",
            "Dataset timezone is not independently verified.",
            "Small sample sizes may produce unstable rankings.",
            "Historical association does not establish causation."
        ]
    })

    return result


# ==========================================
# CONTENT FORMAT RECOMMENDATIONS
# ==========================================

def recommend_content_formats(
    brand_name=None,
    platform=None,
    minimum_posts=2
):

    posts = get_historical_data(
        brand_name,
        platform
    )

    formats = get_ranked_performance(
        posts,
        "content_format",
        minimum_posts
    )

    return {
        "brand_name": brand_name or "All Brands",
        "platform": platform or "All",
        "total_posts": len(posts),
        "format_rankings": formats,
        "recommended_format": (
            formats[0]["content_format"]
            if formats else None
        ),
        "minimum_posts": minimum_posts,
        "limitations": [
            "Based on observed historical engagement.",
            "Content format alone does not determine performance.",
            "Synthetic data limits real-world applicability."
        ]
    }


# ==========================================
# PLATFORM PERFORMANCE RECOMMENDATIONS
# ==========================================

def recommend_platform_strategy(
    brand_name=None
):

    posts = get_historical_data(
        brand_name
    )

    rankings = get_ranked_performance(
        posts,
        "platform",
        minimum_posts=2
    )

    strategies = {}

    for platform in SUPPORTED_PLATFORMS:

        strategies[platform] = {
            "posting_schedule": (
                recommend_posting_schedule(
                    brand_name=brand_name,
                    platform=platform
                )
            ),
            "content_formats": (
                recommend_content_formats(
                    brand_name=brand_name,
                    platform=platform
                )
            )
        }

    return {
        "brand_name": brand_name or "All Brands",
        "platform_rankings": rankings,
        "highest_average_engagement_platform": (
            rankings[0]["platform"]
            if rankings else None
        ),
        "platform_strategies": strategies
    }


# ==========================================
# COMBINED RECOMMENDATION ENGINE
# ==========================================

def generate_recommendation_report(
    topic,
    brand_name=None,
    platform=None
):

    report = {
        "brand_name": brand_name or "All Brands",
        "platform": platform or "All",
        "topic": topic,

        "hashtag_recommendations": (
            recommend_hashtags(
                topic=topic,
                brand_name=brand_name,
                platform=platform
            )
        ),

        "posting_schedule": (
            recommend_posting_schedule(
                brand_name=brand_name,
                platform=platform
            )
        ),

        "content_formats": (
            recommend_content_formats(
                brand_name=brand_name,
                platform=platform
            )
        ),

        "platform_strategy": (
            recommend_platform_strategy(
                brand_name=brand_name
            )
        ),

        "generated_at": (
            datetime.now().isoformat()
        ),

        "disclaimer": (
            "Recommendations are derived from historical "
            "data and do not guarantee future engagement."
        )
    }

    return report


# ==========================================
# EXPORT STRATEGY REPORT
# ==========================================

def export_strategy_report(report):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR
        / "intelligent_recommendations.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return output_path


# ==========================================
# TERMINAL TEST
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        "SPARK DIGI AI - HASHTAG RECOMMENDATIONS"
    )

    print("=" * 60)

    brand = "EcoBloom"

    topic = (
        "Sustainable living and zero-waste habits"
    )

    print("\nAnalyzing historical hashtags...")

    historical = analyze_hashtag_performance(
        brand_name=brand
    )

    print(
        f"Unique hashtags found: {len(historical)}"
    )

    print("\nTOP HISTORICAL HASHTAGS")

    for item in historical[:10]:

        print(
            f"{item['hashtag']} | "
            f"Usage: {item['usage_count']} | "
            f"Average Engagement: "
            f"{item['average_engagement']:.2f}%"
        )

    print("\n" + "=" * 60)

    print("TOPIC-BASED HASHTAG RECOMMENDATIONS")

    print("=" * 60)

    result = recommend_hashtags(
        topic=topic,
        brand_name=brand,
        platform="Instagram",
        top_n=10
    )

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\n" + "=" * 60)

    print("PLATFORM-SPECIFIC RECOMMENDATIONS")

    print("=" * 60)

    platform_results = recommend_platform_hashtags(
        topic=topic,
        brand_name=brand,
        top_n=5
    )

    for platform, recommendation in (
        platform_results.items()
    ):

        print(f"\n{platform}:")

        print(
            recommendation["suggested_hashtags"]
        )

    report = {
        "topic_recommendations": result,
        "platform_recommendations": platform_results
    }

    output_path = export_hashtag_recommendations(
        report
    )

    print(f"\nReport saved: {output_path}")

    print(
        "\nHASHTAG RECOMMENDATIONS COMPLETED"
    )
