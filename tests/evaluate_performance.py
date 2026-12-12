
import json
import math

import pandas as pd

from config import PROCESSED_DIR

from modules.performance import (
    load_performance_model,
    get_model_evaluation,
    predict_engagement,
    compare_content_formats,
    prepare_features,
    FEATURES,
    TARGET,
    MODEL_PATH,
    PREDICTIONS_PATH
)

from modules.ingestion import get_all_posts

from utils.database import fetch_one


def evaluate_performance():

    results = []

    def run_test(name, function):

        try:

            passed = bool(function())

            results.append({
                "test": name,
                "passed": passed,
                "error": None
            })

        except Exception as error:

            results.append({
                "test": name,
                "passed": False,
                "error": str(error)
            })

    sample_input = {
        "platform": "Instagram",
        "content_format": "Video",
        "caption": (
            "Discover simple sustainable habits "
            "for a greener future."
        ),
        "hashtags": "#EcoBloom #Sustainability",
        "publishing_hour": 18,
        "day_of_week": 2
    }

    # TEST 1 - Model file

    run_test(
        "Trained Model File Exists",
        lambda: MODEL_PATH.exists()
    )

    # TEST 2 - Model loading

    def test_model_loading():

        bundle = load_performance_model()

        return (
            "model" in bundle
            and hasattr(bundle["model"], "predict")
            and bundle["features"] == FEATURES
        )

    run_test(
        "Model Loading",
        test_model_loading
    )

    # TEST 3 - Evaluation metrics

    def test_evaluation_metrics():

        evaluation = get_model_evaluation()

        if not evaluation:
            return False

        metrics = evaluation["metrics"]

        return (
            math.isfinite(metrics["mae"])
            and math.isfinite(metrics["rmse"])
            and math.isfinite(metrics["r2"])
            and metrics["mae"] >= 0
            and metrics["rmse"] >= 0
            and metrics["r2"] <= 1
        )

    run_test(
        "Evaluation Metrics Validity",
        test_evaluation_metrics
    )

    # TEST 4 - Chronological split

    def test_chronological_split():

        evaluation = get_model_evaluation()

        train_end = pd.Timestamp(
            evaluation["training_period"]["end"]
        )

        test_start = pd.Timestamp(
            evaluation["testing_period"]["start"]
        )

        return (
            train_end < test_start
            and evaluation["training_samples"]
            + evaluation["testing_samples"]
            == evaluation["total_samples"]
        )

    run_test(
        "Chronological Train-Test Split",
        test_chronological_split
    )

    # TEST 5 - Feature preparation

    def test_feature_preparation():

        posts = get_all_posts()

        data = prepare_features(posts)

        return (
            not data.empty
            and all(
                feature in data.columns
                for feature in FEATURES
            )
            and not data[FEATURES].isna().any().any()
        )

    run_test(
        "Feature Engineering",
        test_feature_preparation
    )

    # TEST 6 - Feature leakage check

    def test_feature_leakage():

        prohibited_features = {
            "likes",
            "comments",
            "shares",
            "saves",
            "reach",
            "impressions",
            "engagement_rate"
        }

        return (
            not prohibited_features.intersection(
                FEATURES
            )
            and TARGET not in FEATURES
        )

    run_test(
        "Post-Publication Feature Leakage Check",
        test_feature_leakage
    )

    # TEST 7 - Prediction validity

    def test_prediction():

        result = predict_engagement(
            **sample_input,
            save=False
        )

        prediction = result[
            "predicted_engagement_rate"
        ]

        return (
            math.isfinite(prediction)
            and prediction >= 0
        )

    run_test(
        "Engagement Prediction Validity",
        test_prediction
    )

    # TEST 8 - All supported platforms

    def test_platforms():

        platforms = [
            "Instagram",
            "Facebook",
            "LinkedIn"
        ]

        for platform in platforms:

            inputs = {
                **sample_input,
                "platform": platform
            }

            result = predict_engagement(
                **inputs,
                save=False
            )

            if not math.isfinite(
                result["predicted_engagement_rate"]
            ):
                return False

        return True

    run_test(
        "All Supported Platforms",
        test_platforms
    )

    # TEST 9 - Content format comparison

    def test_format_comparison():

        results = compare_content_formats(
            platform=sample_input["platform"],
            caption=sample_input["caption"],
            hashtags=sample_input["hashtags"],
            publishing_hour=18,
            day_of_week=2
        )

        formats = {
            item["content_format"]
            for item in results
        }

        scores = [
            item["predicted_engagement_rate"]
            for item in results
        ]

        return (
            len(results) == 3
            and formats == {
                "Image",
                "Carousel",
                "Video"
            }
            and scores == sorted(
                scores,
                reverse=True
            )
        )

    run_test(
        "Content Format Comparison",
        test_format_comparison
    )

    # TEST 10 - Invalid input validation

    def test_invalid_inputs():

        invalid_cases = [
            {"platform": "Unknown"},
            {"content_format": "Unknown"},
            {"publishing_hour": 25},
            {"publishing_hour": -1},
            {"day_of_week": 7},
            {"day_of_week": -1},
            {"caption": ""}
        ]

        for invalid in invalid_cases:

            inputs = {
                **sample_input,
                **invalid
            }

            try:

                predict_engagement(
                    **inputs,
                    save=False
                )

                return False

            except ValueError:

                continue

        return True

    run_test(
        "Invalid Input Validation",
        test_invalid_inputs
    )

    # TEST 11 - Database persistence

    def test_database_persistence():

        prediction = predict_engagement(
            **sample_input,
            save=True
        )

        prediction_id = prediction[
            "prediction_id"
        ]

        record = fetch_one(
            """
            SELECT *
            FROM performance_predictions
            WHERE id = ?
            """,
            (prediction_id,)
        )

        if not record:
            return False

        saved = json.loads(
            record["prediction_json"]
        )

        return (
            record["platform"]
            == prediction["platform"]

            and math.isclose(
                float(record["predicted_engagement"]),
                prediction["predicted_engagement_rate"],
                abs_tol=0.001
            )

            and saved["caption"]
            == prediction["caption"]
        )

    run_test(
        "Prediction Database Persistence",
        test_database_persistence
    )

    # TEST 12 - Prediction report

    def test_prediction_report():

        if not PREDICTIONS_PATH.exists():
            return False

        df = pd.read_csv(
            PREDICTIONS_PATH
        )

        evaluation = get_model_evaluation()

        required_columns = {
            "post_id",
            "actual_engagement",
            "predicted_engagement",
            "absolute_error"
        }

        if not required_columns.issubset(
            df.columns
        ):
            return False

        calculated_mae = abs(
            df["actual_engagement"]
            - df["predicted_engagement"]
        ).mean()

        return (
            len(df)
            == evaluation["testing_samples"]

            and math.isclose(
                calculated_mae,
                evaluation["metrics"]["mae"],
                abs_tol=0.0001
            )
        )

    run_test(
        "Held-Out Prediction Report",
        test_prediction_report
    )

    # ==========================================
    # EVALUATION SUMMARY
    # ==========================================

    total = len(results)

    passed = sum(
        item["passed"]
        for item in results
    )

    evaluation = get_model_evaluation() or {}

    report = {
        "total_tests": total,
        "passed": passed,
        "failed": total - passed,
        "test_pass_rate": round(
            passed / total * 100,
            2
        ),
        "model_metrics": evaluation.get(
            "metrics", {}
        ),
        "baseline": evaluation.get(
            "baseline", {}
        ),
        "results": results,
        "limitations": [
            "Functional tests do not measure "
            "real-world predictive accuracy.",

            "The feature leakage check verifies "
            "known post-publication variables only.",

            "The model uses a small synthetic dataset.",

            "Random Forest may not outperform "
            "the baseline on every metric."
        ]
    }

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR
        / "performance_test_report.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return report


# ==========================================
# TERMINAL EXECUTION
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        "SPARK DIGI AI - PERFORMANCE EVALUATION"
    )

    print("=" * 60)

    report = evaluate_performance()

    for result in report["results"]:

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            f"\n[{status}] {result['test']}"
        )

        if result["error"]:

            print(
                f"Error: {result['error']}"
            )

    print("\n" + "=" * 60)

    print("MODEL METRICS")

    print("=" * 60)

    for metric, value in report[
        "model_metrics"
    ].items():

        print(
            f"{metric.upper()}: {value}"
        )

    print("\nBASELINE COMPARISON")

    for metric, value in report[
        "baseline"
    ].items():

        print(f"{metric}: {value}")

    print("\n" + "=" * 60)

    print("TEST SUMMARY")

    print("=" * 60)

    print(
        f"Total Tests: {report['total_tests']}"
    )

    print(
        f"Passed: {report['passed']}"
    )

    print(
        f"Failed: {report['failed']}"
    )

    print(
        f"Test Pass Rate: "
        f"{report['test_pass_rate']}%"
    )

    print(
        "\nReport saved: "
        "data/processed/performance_test_report.json"
    )

    print(
        "\nPERFORMANCE EVALUATION COMPLETED"
    )

    raise SystemExit(
        0 if report["failed"] == 0 else 1
    )
