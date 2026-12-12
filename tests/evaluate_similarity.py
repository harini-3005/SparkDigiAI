
import json

from config import PROCESSED_DIR

from modules.similarity import analyze_similarity
from modules.ingestion import get_all_posts
from utils.database import fetch_all


def evaluate_similarity():

    brand = "EcoBloom"
    results = []

    posts = get_all_posts()

    posts = posts[
        posts["brand_name"] == brand
    ]

    original_caption = posts.iloc[0]["caption"]

    test_cases = [
        {
            "name": "Exact Duplicate Detection",
            "caption": original_caption,
            "expected": "Exact Duplicate",
            "semantic": False
        },
        {
            "name": "Case Insensitive Duplicate",
            "caption": original_caption.upper(),
            "expected": "Exact Duplicate",
            "semantic": False
        },
        {
            "name": "Punctuation Normalization",
            "caption": original_caption + "!!!",
            "expected": "Exact Duplicate",
            "semantic": False
        },
        {
            "name": "Unrelated Content Detection",
            "caption": (
                "Python programming supports "
                "object oriented software development."
            ),
            "expected": "Low Similarity",
            "semantic": False
        },
        {
            "name": "Original Caption Detection",
            "caption": (
                "Turn your balcony into a miniature "
                "herb garden using reclaimed containers."
            ),
            "expected": "Low Similarity",
            "semantic": False
        }
    ]

    for test in test_cases:

        result = analyze_similarity(
            caption=test["caption"],
            brand_name=brand,
            use_semantic=test["semantic"]
        )

        passed = (
            result["status"] == test["expected"]
        )

        results.append({
            "test": test["name"],
            "expected": test["expected"],
            "actual": result["status"],
            "similarity": result[
                "similarity_percentage"
            ],
            "passed": passed
        })

    # Self-match exclusion test

    records = fetch_all(
        """
        SELECT id, content_json
        FROM generated_content
        WHERE brand_name = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (brand,)
    )

    if records:

        record = records[0]

        content = json.loads(
            record["content_json"]
        )

        content_id = record["id"]

        result = analyze_similarity(
            caption=content["caption"],
            brand_name=brand,
            content_id=content_id,
            use_semantic=False
        )

        self_match = any(
            item["reference_id"]
            == f"GEN_{content_id}"
            for item in result["matches"]
        )

        results.append({
            "test": "Self-Match Exclusion",
            "expected": "No self-match",
            "actual": (
                "Self-match found"
                if self_match
                else "No self-match"
            ),
            "passed": not self_match
        })

    # Semantic similarity integration test

    semantic_result = analyze_similarity(
        caption=(
            "Protect our environment by making "
            "small eco-friendly decisions every day."
        ),
        brand_name=brand,
        use_semantic=True,
        top_k=3
    )

    semantic_completed = semantic_result.get(
        "semantic_analysis_completed", False
    )

    semantic_scores = [
        item["semantic_similarity"]
        for item in semantic_result["matches"]
        if "semantic_similarity" in item
    ]

    semantic_passed = (
        semantic_completed
        and len(semantic_scores) == 3
        and all(
            0 <= score <= 1
            for score in semantic_scores
        )
    )

    results.append({
        "test": "Gemini Semantic Similarity",
        "expected": "Three valid semantic scores",
        "actual": (
            "Semantic analysis completed"
            if semantic_completed
            else "Semantic analysis unavailable"
        ),
        "semantic_scores": semantic_scores,
        "error": semantic_result.get(
            "semantic_error"
        ),
        "passed": semantic_passed
    })

    passed_count = sum(
        item["passed"] for item in results
    )

    total = len(results)

    evaluation = {
        "total_tests": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "test_pass_rate": round(
            passed_count / total * 100, 2
        ),
        "semantic_analysis_completed": (
            semantic_completed
        ),
        "results": results,
        "limitations": [
            "Small functional test suite.",
            "Synthetic reference dataset.",
            "Similarity thresholds are heuristic.",
            "Semantic search uses lexical shortlisting.",
            "Semantic integration test does not measure "
            "paraphrase detection accuracy."
        ]
    }

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR
        / "similarity_evaluation.json"
    )

    output_path.write_text(
        json.dumps(
            evaluation,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return evaluation


if __name__ == "__main__":

    print("=" * 55)
    print("SPARK DIGI AI - SIMILARITY EVALUATION")
    print("=" * 55)

    evaluation = evaluate_similarity()

    for result in evaluation["results"]:

        status = (
            "PASS" if result["passed"] else "FAIL"
        )

        print(f"\n[{status}] {result['test']}")
        print(f"Expected: {result['expected']}")
        print(f"Actual: {result['actual']}")

        if "similarity" in result:
            print(
                f"Similarity: {result['similarity']}%"
            )

        if result.get("error"):
            print(f"Error: {result['error']}")

    print("\n" + "=" * 55)
    print("EVALUATION SUMMARY")
    print("=" * 55)

    print(f"Total Tests: {evaluation['total_tests']}")
    print(f"Passed: {evaluation['passed']}")
    print(f"Failed: {evaluation['failed']}")
    print(
        f"Test Pass Rate: "
        f"{evaluation['test_pass_rate']}%"
    )

    print(
        "\nReport saved: "
        "data/processed/similarity_evaluation.json"
    )

    print("\nSIMILARITY EVALUATION COMPLETED")

    raise SystemExit(
        0 if evaluation["failed"] == 0 else 1
    )
