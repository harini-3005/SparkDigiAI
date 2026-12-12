
import json
import re
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import SIMILARITY_THRESHOLD

from modules.ingestion import get_all_posts

from utils.gemini_client import generate_embedding

from utils.database import (
    fetch_all,
    execute_query,
    initialize_database
)


def normalize_text(text):

    text = str(text).lower()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def collect_reference_content(
    brand_name,
    exclude_content_id=None
):

    references = []

    posts = get_all_posts()

    if not posts.empty:

        posts = posts[
            posts["brand_name"] == brand_name
        ]

        for _, post in posts.iterrows():

            references.append({
                "reference_id": str(post["post_id"]),
                "source": "Historical Post",
                "platform": post["platform"],
                "caption": str(post["caption"])
            })

    records = fetch_all(
        """
        SELECT id, platform, content_json
        FROM generated_content
        WHERE brand_name = ?
        """,
        (brand_name,)
    )

    for record in records:

        if record["id"] == exclude_content_id:
            continue

        content = json.loads(
            record["content_json"]
        )

        caption = content.get("caption", "")

        if caption.strip():

            references.append({
                "reference_id": f"GEN_{record['id']}",
                "source": "Generated Content",
                "platform": record["platform"],
                "caption": caption
            })

    return references


def calculate_tfidf_similarity(
    caption,
    references
):

    if not references:
        return []

    documents = [normalize_text(caption)]

    documents.extend([
        normalize_text(item["caption"])
        for item in references
    ])

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(
        documents
    )

    scores = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    ).flatten()

    results = []

    for reference, score in zip(
        references, scores
    ):

        item = reference.copy()

        item["text_similarity"] = round(
            float(score), 4
        )

        item["exact_duplicate"] = (
            normalize_text(caption)
            == normalize_text(reference["caption"])
        )

        results.append(item)

    return sorted(
        results,
        key=lambda item: item["text_similarity"],
        reverse=True
    )


def calculate_semantic_similarity(
    caption,
    candidates
):

    if not candidates:
        return []

    query_embedding = np.asarray(
        generate_embedding(caption),
        dtype=float
    ).reshape(1, -1)

    results = []

    for candidate in candidates:

        reference_embedding = np.asarray(
            generate_embedding(
                candidate["caption"]
            ),
            dtype=float
        ).reshape(1, -1)

        score = cosine_similarity(
            query_embedding,
            reference_embedding
        )[0][0]

        item = candidate.copy()

        item["semantic_similarity"] = round(
            float(np.clip(score, 0, 1)), 4
        )

        results.append(item)

    return results


def classify_similarity(score, exact=False):

    if exact:
        return "Exact Duplicate"

    if score >= SIMILARITY_THRESHOLD:
        return "High Similarity"

    if score >= 0.65:
        return "Moderate Similarity"

    return "Low Similarity"


def analyze_similarity(
    caption,
    brand_name,
    content_id=None,
    use_semantic=False,
    top_k=5
):

    if not normalize_text(caption):
        raise ValueError(
            "Caption cannot be empty."
        )

    initialize_database()

    references = collect_reference_content(
        brand_name,
        exclude_content_id=content_id
    )

    references = [
        item for item in references
        if normalize_text(item["caption"])
    ]

    if not references:

        return {
            "status": "No reference content",
            "references_checked": 0,
            "maximum_similarity": None,
            "originality_score": None,
            "matches": []
        }

    lexical_results = calculate_tfidf_similarity(
        caption,
        references
    )

    candidates = lexical_results[:max(1, top_k)]

    semantic_error = None
    semantic_completed = False

    if use_semantic:

        try:

            candidates = calculate_semantic_similarity(
                caption,
                candidates
            )

            semantic_completed = True

        except Exception as error:

            semantic_error = str(error)

    for item in candidates:

        text_score = item["text_similarity"]

        semantic_score = item.get(
            "semantic_similarity"
        )

        if item["exact_duplicate"]:

            combined_score = 1.0

        elif semantic_score is not None:

            combined_score = (
                0.4 * text_score
                + 0.6 * semantic_score
            )

        else:

            combined_score = text_score

        item["similarity_score"] = round(
            combined_score, 4
        )

        item["classification"] = classify_similarity(
            combined_score,
            item["exact_duplicate"]
        )

    candidates.sort(
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    best_match = candidates[0]

    maximum_similarity = best_match[
        "similarity_score"
    ]

    result = {
        "brand_name": brand_name,
        "caption": caption,
        "references_checked": len(references),
        "semantic_candidates_checked": (
            len(candidates)
            if semantic_completed else 0
        ),
        "semantic_analysis_completed": (
            semantic_completed
        ),
        "semantic_error": semantic_error,
        "maximum_similarity": maximum_similarity,
        "similarity_percentage": round(
            maximum_similarity * 100, 2
        ),
        "originality_score": round(
            (1 - maximum_similarity) * 100, 2
        ),
        "status": best_match["classification"],
        "duplicate_detected": any(
            item["exact_duplicate"]
            for item in lexical_results
        ),
        "matches": candidates,
        "threshold": SIMILARITY_THRESHOLD,
        "score_type": "Heuristic similarity estimate"
    }

    if content_id is not None:

        records = fetch_all(
            """
            SELECT content_json
            FROM generated_content
            WHERE id = ?
            AND brand_name = ?
            """,
            (content_id, brand_name)
        )

        if records:

            content = json.loads(
                records[0]["content_json"]
            )

            content["similarity_status"] = (
                result["status"]
            )

            content["similarity_analysis"] = result

            execute_query(
                """
                UPDATE generated_content
                SET similarity_score = ?,
                    content_json = ?
                WHERE id = ?
                AND brand_name = ?
                """,
                (
                    maximum_similarity,
                    json.dumps(
                        content,
                        ensure_ascii=False
                    ),
                    content_id,
                    brand_name
                )
            )

    return result


if __name__ == "__main__":

    print("=" * 50)
    print("SPARK DIGI AI - SIMILARITY DETECTION")
    print("=" * 50)

    result = analyze_similarity(
        caption=(
            "Start your sustainable journey "
            "with small mindful choices for "
            "a greener tomorrow."
        ),
        brand_name="EcoBloom",
        use_semantic=False
    )

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nSIMILARITY ANALYSIS COMPLETED")
