
import json
import re

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import PROCESSED_DIR

from modules.ingestion import get_all_posts

from modules.brand_voice import (
    extract_brand_voice,
    get_available_brands
)

from modules.image_analysis import (
    resolve_image_path,
    extract_dominant_colors
)

from utils.database import (
    get_analysis,
    save_analysis
)


WEIGHTS = {
    "semantic_alignment": 40,
    "vocabulary_alignment": 20,
    "tone_alignment": 20,
    "visual_alignment": 20
}


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def normalize_text(text):

    return re.sub(
        r"[^a-z0-9\s]",
        " ",
        str(text).lower()
    ).strip()


def contains_phrase(text, phrase):

    text = normalize_text(text)
    phrase = normalize_text(phrase)

    if not phrase:
        return False

    return bool(
        re.search(
            r"\b" + re.escape(phrase) + r"\b",
            text
        )
    )


# ==========================================
# SEMANTIC ALIGNMENT
# ==========================================

def calculate_semantic_scores(posts, profile):

    reference = " ".join([
        profile["brand_identity"],
        profile["brand_voice_summary"],
        " ".join(profile["core_values"]),
        " ".join(profile["content_pillars"]),
        " ".join(profile["preferred_vocabulary"])
    ])

    captions = (
        posts["caption"].fillna("").astype(str)
        + " "
        + posts["hashtags"].fillna("").astype(str)
    ).tolist()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    try:

        vectors = vectorizer.fit_transform(
            [reference] + captions
        )

        similarities = cosine_similarity(
            vectors[1:],
            vectors[0:1]
        ).flatten()

        return np.clip(
            similarities * 300,
            0,
            100
        )

    except ValueError:

        return np.zeros(len(posts))


# ==========================================
# VOCABULARY ALIGNMENT
# ==========================================

def calculate_vocabulary_score(caption, profile):

    preferred = profile.get(
        "preferred_vocabulary", []
    )

    avoid = profile.get(
        "avoid_vocabulary", []
    )

    preferred_matches = [
        word for word in preferred
        if contains_phrase(caption, word)
    ]

    avoided_matches = [
        word for word in avoid
        if contains_phrase(caption, word)
    ]

    score = (
        50
        + len(preferred_matches) * 15
        - len(avoided_matches) * 30
    )

    return {
        "score": float(np.clip(score, 0, 100)),
        "preferred_matches": preferred_matches,
        "avoided_matches": avoided_matches
    }


# ==========================================
# TONE ALIGNMENT
# ==========================================

def calculate_tone_score(post_id, profile):

    analysis = get_analysis(
        post_id, "text"
    )

    if analysis is None:

        return None

    actual_tone = analysis.get("tone", "")

    expected_tones = [
        profile["primary_tone"]
    ] + profile.get("secondary_tones", [])

    actual_words = set(
        normalize_text(actual_tone).split()
    )

    expected_words = set(
        normalize_text(
            " ".join(expected_tones)
        ).split()
    )

    overlap = actual_words & expected_words

    if overlap:
        score = 100

    elif analysis.get("sentiment") == "Negative":
        score = 20

    else:
        score = 50

    return float(score)


# ==========================================
# COLOUR ALIGNMENT
# ==========================================

def hex_to_rgb(hex_code):

    hex_code = hex_code.lstrip("#")

    if len(hex_code) != 6:
        raise ValueError("Invalid HEX colour.")

    return np.array([
        int(hex_code[i:i + 2], 16)
        for i in (0, 2, 4)
    ], dtype=float)


def calculate_visual_score(post, profile):

    brand_colors = profile.get(
        "dominant_colors", []
    )

    if not brand_colors or not post["image_path"]:
        return None

    cached = get_analysis(
        post["post_id"], "image"
    )

    if cached:

        colors = cached["dominant_colors"]

    else:

        try:

            path = resolve_image_path(
                post["image_path"]
            )

            colors = extract_dominant_colors(
                path,
                n_colors=3
            )

        except Exception:

            return None

    palette = [
        hex_to_rgb(color)
        for color in brand_colors
    ]

    weighted_score = 0
    total_weight = 0

    for color in colors:

        rgb = np.array(
            color["rgb"],
            dtype=float
        )

        distance = min(
            np.linalg.norm(rgb - expected)
            for expected in palette
        )

        similarity = max(
            0,
            100 - distance / 2
        )

        weight = color["percentage"]

        weighted_score += similarity * weight
        total_weight += weight

    if total_weight == 0:
        return None

    return round(
        weighted_score / total_weight,
        2
    )


# ==========================================
# CLASSIFICATION
# ==========================================

def classify_score(score):

    if score >= 45:
        return "Consistent"

    if score >= 25:
        return "Needs Improvement"

    return "Inconsistent"


# ==========================================
# ANALYZE ALL BRAND POSTS
# ==========================================

def analyze_brand_consistency(brand_name):

    profile = extract_brand_voice(
        brand_name
    )

    posts = get_all_posts()

    posts = posts[
        posts["brand_name"] == brand_name
    ].reset_index(drop=True)

    if posts.empty:
        raise ValueError("No brand posts available.")

    semantic_scores = calculate_semantic_scores(
        posts,
        profile
    )

    results = []

    for index, post in posts.iterrows():

        vocabulary = calculate_vocabulary_score(
            post["caption"],
            profile
        )

        scores = {
            "semantic_alignment": round(
                float(semantic_scores[index]), 2
            ),
            "vocabulary_alignment": vocabulary["score"],
            "tone_alignment": calculate_tone_score(
                post["post_id"],
                profile
            ),
            "visual_alignment": calculate_visual_score(
                post,
                profile
            )
        }

        available_weight = sum(
            WEIGHTS[key]
            for key, value in scores.items()
            if value is not None
        )

        weighted_score = sum(
            value * WEIGHTS[key]
            for key, value in scores.items()
            if value is not None
        )

        final_score = round(
            weighted_score / available_weight,
            2
        )

        reasons = []

        for key, value in scores.items():

            if value is None:

                reasons.append(
                    f"{key.replace('_', ' ').title()}: "
                    "Evidence unavailable."
                )

            elif value < 50:

                reasons.append(
                    f"Low {key.replace('_', ' ')}."
                )

        if vocabulary["avoided_matches"]:

            reasons.append(
                "Off-brand vocabulary: "
                + ", ".join(
                    vocabulary["avoided_matches"]
                )
            )

        result = {
            "post_id": post["post_id"],
            "brand_name": brand_name,
            "platform": post["platform"],
            "caption": post["caption"],
            "consistency_score": final_score,
            "classification": classify_score(
                final_score
            ),
            "component_scores": scores,
            "evidence_coverage": available_weight,
            "preferred_matches": vocabulary[
                "preferred_matches"
            ],
            "avoided_matches": vocabulary[
                "avoided_matches"
            ],
            "reasons": reasons
        }

        save_analysis(
            post["post_id"],
            "consistency",
            result
        )

        results.append(result)

        print(
            f"{post['post_id']} | "
            f"{final_score:.2f} | "
            f"{result['classification']}"
        )

    return results


# ==========================================
# CONSISTENCY SUMMARY
# ==========================================

def get_consistency_summary(results):

    if not results:
        return {}

    df = pd.DataFrame(results)

    return {
        "total_posts": len(df),
        "average_consistency": round(
            float(df["consistency_score"].mean()),
            2
        ),
        "consistent": int(
            (df["classification"] == "Consistent").sum()
        ),
        "needs_improvement": int(
            (
                df["classification"]
                == "Needs Improvement"
            ).sum()
        ),
        "inconsistent": int(
            (df["classification"] == "Inconsistent").sum()
        ),
        "average_evidence_coverage": round(
            float(df["evidence_coverage"].mean()),
            2
        )
    }


# ==========================================
# EXPORT REPORT
# ==========================================

def export_consistency_report(results):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "summary": get_consistency_summary(results),
        "results": results
    }

    path = (
        PROCESSED_DIR
        / "brand_consistency_report.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return path


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("SPARK DIGI AI - BRAND CONSISTENCY")
    print("=" * 50)

    brands = get_available_brands()

    if not brands:
        raise SystemExit("No brands available.")

    results = analyze_brand_consistency(
        brands[0]
    )

    summary = get_consistency_summary(
        results
    )

    print("\nCONSISTENCY SUMMARY")

    print(json.dumps(
        summary,
        indent=4
    ))

    path = export_consistency_report(
        results
    )

    print(f"\nReport saved: {path}")

    print("\nBRAND CONSISTENCY ANALYSIS COMPLETED")
