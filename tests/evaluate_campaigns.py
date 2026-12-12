
import json
import math

from config import (
    PROCESSED_DIR,
    CAMPAIGN_DIR,
    CAMPAIGN_COUNT,
    SUPPORTED_PLATFORMS
)

from modules.campaign_generator import (
    get_campaign_history,
    validate_campaign_collection,
    summarize_campaigns,
    CampaignConcept
)

from modules.similarity import normalize_text


# ==========================================
# CAMPAIGN EVALUATION
# ==========================================

def evaluate_campaigns():

    history = get_campaign_history(
        brand_name="EcoBloom"
    )

    if not history:

        raise ValueError(
            "No saved campaign collections found."
        )

    report = history[0]

    campaigns = report["campaigns"]

    summary = report["summary"]

    results = []

    # --------------------------------------
    # TEST HELPER
    # --------------------------------------

    def run_test(name, function):

        try:

            assert function(), (
                "Validation condition failed."
            )

            results.append({
                "test": name,
                "status": "PASS",
                "details": "Validation successful."
            })

            print(f"\n[PASS] {name}")

        except Exception as error:

            results.append({
                "test": name,
                "status": "FAIL",
                "details": str(error)
            })

            print(f"\n[FAIL] {name}: {error}")

    # --------------------------------------
    # TEST 1 - CAMPAIGN COUNT
    # --------------------------------------

    run_test(
        "Exactly 10 Campaign Concepts",
        lambda: (
            len(campaigns) == CAMPAIGN_COUNT
            and report["total_campaigns"]
            == CAMPAIGN_COUNT
        )
    )

    # --------------------------------------
    # TEST 2 - HISTORICAL DATA COVERAGE
    # --------------------------------------

    run_test(
        "100 Historical Posts Analyzed",
        lambda: (
            report["historical_posts_analyzed"]
            >= 100
        )
    )

    # --------------------------------------
    # TEST 3 - SCHEMA VALIDATION
    # --------------------------------------

    def test_schema():

        for campaign in campaigns:

            CampaignConcept.model_validate(
                campaign
            )

        return True

    run_test(
        "Campaign Schema Validation",
        test_schema
    )

    # --------------------------------------
    # TEST 4 - UNIQUE CAMPAIGN IDS
    # --------------------------------------

    run_test(
        "Unique Campaign IDs",
        lambda: len({
            item["campaign_id"]
            for item in campaigns
        }) == len(campaigns)
    )

    # --------------------------------------
    # TEST 5 - UNIQUE CAMPAIGN NAMES
    # --------------------------------------

    run_test(
        "Unique Campaign Names",
        lambda: len({
            normalize_text(
                item["campaign_name"]
            )
            for item in campaigns
        }) == len(campaigns)
    )

    # --------------------------------------
    # TEST 6 - PLATFORM COVERAGE
    # --------------------------------------

    run_test(
        "All Three Platforms Covered",
        lambda: {
            item["platform"]
            for item in campaigns
        } == set(SUPPORTED_PLATFORMS)
    )

    # --------------------------------------
    # TEST 7 - FORMAT COVERAGE
    # --------------------------------------

    run_test(
        "All Three Content Formats Covered",
        lambda: {
            item["content_format"]
            for item in campaigns
        } == {
            "Image",
            "Carousel",
            "Video"
        }
    )

    # --------------------------------------
    # TEST 8 - REQUIRED CONTENT
    # --------------------------------------

    def test_required_content():

        required_fields = [
            "campaign_name",
            "concept",
            "objective",
            "target_audience",
            "content_pillar",
            "caption",
            "call_to_action",
            "visual_concept",
            "brand_alignment_reason",
            "novelty_reason",
            "historical_insight"
        ]

        for campaign in campaigns:

            for field in required_fields:

                if not str(
                    campaign.get(field, "")
                ).strip():

                    return False

            if not campaign.get(
                "design_guidelines"
            ):

                return False

            if not campaign.get(
                "success_metrics"
            ):

                return False

        return True

    run_test(
        "Required Campaign Content Completeness",
        test_required_content
    )

    # --------------------------------------
    # TEST 9 - HOOKS AND HASHTAGS
    # --------------------------------------

    run_test(
        "Hooks and Hashtags Availability",
        lambda: all(
            len(item["hooks"]) >= 2
            and len(item["hashtags"]) >= 3
            and all(
                hook.strip()
                for hook in item["hooks"]
            )
            and all(
                tag.startswith("#")
                and len(tag) > 1
                for tag in item["hashtags"]
            )
            for item in campaigns
        )
    )

    # --------------------------------------
    # TEST 10 - VIDEO STORYBOARDS
    # --------------------------------------

    def test_video_storyboards():

        videos = [
            item
            for item in campaigns
            if item["content_format"] == "Video"
        ]

        if not videos:

            return False

        for video in videos:

            if not video["video_script"].strip():

                return False

            scenes = video["storyboard"]

            if not 3 <= len(scenes) <= 5:

                return False

            scene_numbers = [
                scene["scene_number"]
                for scene in scenes
            ]

            if scene_numbers != list(
                range(1, len(scenes) + 1)
            ):

                return False

            for scene in scenes:

                if not scene["visual"].strip():

                    return False

                if not scene["duration"].strip():

                    return False

        return True

    run_test(
        "Video Scripts and Storyboards",
        test_video_storyboards
    )

    # --------------------------------------
    # TEST 11 - BRAND ALIGNMENT SCORES
    # --------------------------------------

    run_test(
        "Brand Alignment Score Validity",
        lambda: all(
            math.isfinite(
                item["brand_alignment_score"]
            )
            and 0 <= item["brand_alignment_score"] <= 100
            for item in campaigns
        )
    )

    # --------------------------------------
    # TEST 12 - ORIGINALITY SCORE VALIDITY
    # --------------------------------------

    def test_originality_scores():

        for campaign in campaigns:

            analysis = campaign[
                "originality_analysis"
            ]

            score = analysis[
                "originality_score"
            ]

            similarity = analysis[
                "maximum_similarity_percentage"
            ]

            if not (
                math.isfinite(score)
                and math.isfinite(similarity)
                and 0 <= score <= 100
                and 0 <= similarity <= 100
            ):

                return False

            if abs(
                score + similarity - 100
            ) > 0.02:

                return False

        return True

    run_test(
        "Originality Score Validity",
        test_originality_scores
    )

    # --------------------------------------
    # TEST 13 - HISTORICAL SIMILARITY
    # --------------------------------------

    run_test(
        "Historical Reference Coverage",
        lambda: all(
            item["originality_analysis"][
                "historical_references_checked"
            ] >= 100
            for item in campaigns
        )
    )

    # --------------------------------------
    # TEST 14 - EXACT DUPLICATE DETECTION
    # --------------------------------------

    def test_duplicate_captions():

        captions = [
            normalize_text(
                item["caption"]
            )
            for item in campaigns
        ]

        if len(captions) != len(set(captions)):

            return False

        return all(
            item["originality_analysis"][
                "maximum_similarity_percentage"
            ] < 100
            for item in campaigns
        )

    run_test(
        "No Detected Exact Duplicate Captions",
        test_duplicate_captions
    )

    # --------------------------------------
    # TEST 15 - SIMILARITY THRESHOLD
    # --------------------------------------

    run_test(
        "Campaign Similarity Threshold Check",
        lambda: all(
            item["originality_analysis"][
                "maximum_similarity_percentage"
            ] < 65
            for item in campaigns
        )
    )

    # --------------------------------------
    # TEST 16 - ENGAGEMENT PREDICTIONS
    # --------------------------------------

    def test_predictions():

        for campaign in campaigns:

            prediction = campaign[
                "performance_prediction"
            ].get(
                "predicted_engagement_rate"
            )

            if prediction is None:

                return False

            if (
                not math.isfinite(prediction)
                or prediction < 0
            ):

                return False

        return True

    run_test(
        "Engagement Prediction Validity",
        test_predictions
    )

    # --------------------------------------
    # TEST 17 - PUBLISHING RECOMMENDATIONS
    # --------------------------------------

    def test_schedule():

        valid_days = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]

        for campaign in campaigns:

            prediction = campaign[
                "performance_prediction"
            ]

            if prediction.get(
                "recommended_day"
            ) not in valid_days:

                return False

            hour = prediction.get(
                "recommended_hour", ""
            )

            hour_value, minute_value = (
                map(int, hour.split(":"))
            )

            if not (
                0 <= hour_value <= 23
                and 0 <= minute_value <= 59
            ):

                return False

        return True

    run_test(
        "Publishing Schedule Validity",
        test_schedule
    )

    # --------------------------------------
    # TEST 18 - HASHTAG RECOMMENDATIONS
    # --------------------------------------

    run_test(
        "Historical Hashtag Recommendations",
        lambda: all(
            len(
                item.get(
                    "historical_hashtag_recommendations",
                    []
                )
            ) > 0
            for item in campaigns
        )
    )

    # --------------------------------------
    # TEST 19 - SUMMARY CONSISTENCY
    # --------------------------------------

    run_test(
        "Campaign Summary Consistency",
        lambda: (
            summarize_campaigns(campaigns)
            == summary
        )
    )

    # --------------------------------------
    # TEST 20 - COLLECTION VALIDATION
    # --------------------------------------

    def test_collection():

        validate_campaign_collection(
            campaigns
        )

        return True

    run_test(
        "Complete Campaign Collection Validation",
        test_collection
    )

    # --------------------------------------
    # TEST 21 - DATABASE PERSISTENCE
    # --------------------------------------

    run_test(
        "Campaign Database Persistence",
        lambda: (
            isinstance(
                report["collection_id"],
                int
            )
            and report["collection_id"] > 0
        )
    )

    # --------------------------------------
    # TEST 22 - JSON REPORT EXPORT
    # --------------------------------------

    def test_json_export():

        files = list(
            CAMPAIGN_DIR.glob(
                "campaign_collection_*.json"
            )
        )

        for file in files:

            try:

                exported = json.loads(
                    file.read_text(
                        encoding="utf-8"
                    )
                )

                if (
                    exported.get("collection_id")
                    == report["collection_id"]
                    and exported.get("campaigns")
                    == campaigns
                ):

                    return True

            except (
                ValueError,
                OSError
            ):

                continue

        return False

    run_test(
        "Campaign JSON Report Export",
        test_json_export
    )

    # ======================================
    # EVALUATION SUMMARY
    # ======================================

    passed = sum(
        item["status"] == "PASS"
        for item in results
    )

    failed = len(results) - passed

    evaluation = {
        "brand_name": report["brand_name"],

        "collection_id": report[
            "collection_id"
        ],

        "total_campaigns": len(campaigns),

        "historical_posts_analyzed": report[
            "historical_posts_analyzed"
        ],

        "total_tests": len(results),

        "passed": passed,

        "failed": failed,

        "test_pass_rate": round(
            passed / len(results) * 100,
            2
        ),

        "campaign_metrics": summary,

        "results": results,

        "limitations": [
            "Functional validation does not establish "
            "creative quality or factual accuracy.",

            "Brand alignment scores are LLM estimates.",

            "Originality uses lexical similarity "
            "rather than independent semantic evaluation.",

            "Engagement predictions use synthetic "
            "historical training data.",

            "Video scripts and storyboards are "
            "conceptual outputs, not rendered videos."
        ]
    }

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR
        / "campaign_evaluation.json"
    )

    output_path.write_text(
        json.dumps(
            evaluation,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return evaluation, output_path


# ==========================================
# TERMINAL EXECUTION
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        "SPARK DIGI AI - CAMPAIGN EVALUATION"
    )

    print("=" * 60)

    evaluation, output_path = (
        evaluate_campaigns()
    )

    print("\n" + "=" * 60)

    print("CAMPAIGN METRICS")

    print("=" * 60)

    print(
        json.dumps(
            evaluation["campaign_metrics"],
            indent=4
        )
    )

    print("\n" + "=" * 60)

    print("TEST SUMMARY")

    print("=" * 60)

    print(
        "Total Campaigns:",
        evaluation["total_campaigns"]
    )

    print(
        "Total Tests:",
        evaluation["total_tests"]
    )

    print(
        "Passed:",
        evaluation["passed"]
    )

    print(
        "Failed:",
        evaluation["failed"]
    )

    print(
        "Test Pass Rate:",
        f"{evaluation['test_pass_rate']}%"
    )

    print(f"\nReport saved: {output_path}")

    if evaluation["failed"] == 0:

        print(
            "\nCAMPAIGN EVALUATION COMPLETED"
        )

    else:

        print(
            "\nCAMPAIGN EVALUATION REQUIRES REVIEW"
        )

        raise SystemExit(1)
