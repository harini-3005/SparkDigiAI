
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

from config import PROCESSED_DIR
from modules.ingestion import get_all_posts
from modules.text_analysis import analyze_post
from modules.image_analysis import analyze_post_image
from modules.video_analysis import analyze_post_video
from utils.database import get_analysis, fetch_all


ANALYZERS = {
    "text": analyze_post,
    "image": analyze_post_image,
    "video": analyze_post_video
}


# ==========================================
# ANALYZE SINGLE POST
# ==========================================

def analyze_multimodal_post(
    post_id,
    force=False,
    delay=3
):

    posts = get_all_posts()

    if posts.empty:
        raise ValueError("No historical posts available.")

    selected = posts[posts["post_id"] == post_id]

    if selected.empty:
        raise ValueError(f"Post not found: {post_id}")

    post = selected.iloc[0]

    result = {
        "post_id": post_id,
        "brand_name": post["brand_name"],
        "platform": post["platform"],
        "content_format": post["content_format"],
        "text_analysis": None,
        "image_analysis": None,
        "video_analysis": None,
        "errors": [],
        "quota_limited": False
    }

    analysis_types = ["text"]

    if post["image_path"]:
        analysis_types.append("image")

    if post["video_path"]:
        analysis_types.append("video")

    for analysis_type in analysis_types:

        try:

            cached = None

            if not force:
                cached = get_analysis(
                    post_id,
                    analysis_type
                )

            if cached is not None:

                result[f"{analysis_type}_analysis"] = cached

            else:

                result[f"{analysis_type}_analysis"] = (
                    ANALYZERS[analysis_type](
                        post_id,
                        force=force
                    )
                )

                if delay > 0:
                    time.sleep(delay)

        except Exception as e:

            error = str(e)

            result["errors"].append({
                "analysis_type": analysis_type,
                "error": error
            })

            print(f"[ERROR] {post_id} - {analysis_type}: {error}")

            if (
                "429" in error
                or "RESOURCE_EXHAUSTED" in error.upper()
            ):

                result["quota_limited"] = True
                break

    result["status"] = (
        "Completed"
        if not result["errors"]
        else "Partial"
        if any(
            result[f"{kind}_analysis"] is not None
            for kind in analysis_types
        )
        else "Failed"
    )

    return result


# ==========================================
# BATCH MULTIMODAL ANALYSIS
# ==========================================

def batch_analyze_posts(
    limit=None,
    force=False,
    delay=3,
    progress_callback=None
):

    posts = get_all_posts()

    if posts.empty:
        raise ValueError("No historical posts available.")

    if limit is not None:
        posts = posts.head(limit)

    total = len(posts)

    results = []

    completed = 0
    partial = 0
    failed = 0
    quota_limited = False

    print(f"\nStarting analysis of {total} posts")

    for index, (_, post) in enumerate(
        posts.iterrows(), start=1
    ):

        post_id = post["post_id"]

        print(
            f"\n[{index}/{total}] "
            f"Analyzing {post_id}"
        )

        result = analyze_multimodal_post(
            post_id,
            force=force,
            delay=delay
        )

        results.append(result)

        if result["status"] == "Completed":
            completed += 1

        elif result["status"] == "Partial":
            partial += 1

        else:
            failed += 1

        print(
            f"{post_id}: {result['status']}"
        )

        if progress_callback:
            progress_callback(index, total, result)

        if result["quota_limited"]:

            quota_limited = True

            print(
                "\nAPI quota limit reached. "
                "Saved results are preserved."
            )

            break

    summary = {
        "requested_posts": total,
        "processed_posts": len(results),
        "completed": completed,
        "partial": partial,
        "failed": failed,
        "remaining": total - len(results),
        "quota_limited": quota_limited,
        "timestamp": datetime.now().isoformat()
    }

    output = {
        "summary": summary,
        "results": results
    }

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR / "multimodal_results.json"
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return output


# ==========================================
# ANALYSIS COVERAGE
# ==========================================

def get_analysis_coverage():

    posts = get_all_posts()

    rows = fetch_all("""
        SELECT post_id, analysis_type
        FROM analysis_results
    """)

    analyzed = {
        (row["post_id"], row["analysis_type"])
        for row in rows
    }

    coverage = {}

    for analysis_type in ["text", "image", "video"]:

        if analysis_type == "text":
            eligible = posts

        else:
            column = f"{analysis_type}_path"

            eligible = posts[
                posts[column].fillna("").ne("")
            ] if not posts.empty else posts

        total = len(eligible)

        completed = sum(
            (post_id, analysis_type) in analyzed
            for post_id in eligible.get("post_id", [])
        )

        coverage[analysis_type] = {
            "completed": completed,
            "total": total,
            "percentage": round(
                completed / total * 100, 2
            ) if total else 0
        }

    return coverage


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=5
    )

    parser.add_argument(
        "--all",
        action="store_true"
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=3
    )

    parser.add_argument(
        "--force",
        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("SPARK DIGI AI - MULTIMODAL ANALYSIS")
    print("=" * 50)

    output = batch_analyze_posts(
        limit=None if args.all else args.limit,
        force=args.force,
        delay=args.delay
    )

    print("\nBATCH ANALYSIS SUMMARY")

    print(json.dumps(
        output["summary"],
        indent=4
    ))

    print("\nOVERALL ANALYSIS COVERAGE")

    print(json.dumps(
        get_analysis_coverage(),
        indent=4
    ))

    print("\n" + "=" * 50)
    print("BATCH ANALYSIS FINISHED")
    print("=" * 50)
