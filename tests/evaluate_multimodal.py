
import json

from config import PROCESSED_DIR
from utils.database import fetch_all
from modules.multimodal_analysis import get_analysis_coverage
from modules.text_analysis import TextAnalysisResult
from modules.image_analysis import ImageAnalysisResult
from modules.video_analysis import VideoAnalysisResult


SCHEMAS = {
    "text": TextAnalysisResult,
    "image": ImageAnalysisResult,
    "video": VideoAnalysisResult
}


def evaluate_multimodal():

    rows = fetch_all("""
        SELECT post_id, analysis_type, result_json
        FROM analysis_results
    """)

    results = []

    for row in rows:

        kind = row["analysis_type"]

        if kind not in SCHEMAS:
            continue

        try:
            data = json.loads(row["result_json"])

            SCHEMAS[kind].model_validate(data)

            assert data["post_id"] == row["post_id"]

            if kind == "text":
                assert "statistics" in data

            elif kind == "image":
                colors = data["dominant_colors"]

                assert len(colors) > 0

                percentage = sum(
                    c["percentage"] for c in colors
                )

                assert abs(percentage - 100) < 0.1

                assert data["statistics"]["width"] > 0
                assert data["statistics"]["height"] > 0

            elif kind == "video":
                assert data["metadata"]["duration_seconds"] > 0
                assert data["metadata"]["fps"] > 0
                assert len(data["keyframes"]) > 0
                assert "motion_analysis" in data

            results.append({
                "post_id": row["post_id"],
                "analysis_type": kind,
                "status": "PASSED"
            })

        except Exception as e:

            results.append({
                "post_id": row["post_id"],
                "analysis_type": kind,
                "status": "FAILED",
                "error": str(e)
            })

    total = len(results)

    passed = sum(
        r["status"] == "PASSED"
        for r in results
    )

    failed = total - passed

    report = {
        "total_evaluated": total,
        "passed": passed,
        "failed": failed,
        "validation_pass_rate": round(
            passed / total * 100, 2
        ) if total else None,
        "coverage": get_analysis_coverage(),
        "results": results
    }

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR / "multimodal_evaluation.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    return report


if __name__ == "__main__":

    print("=" * 50)
    print("SPARK DIGI AI - MULTIMODAL EVALUATION")
    print("=" * 50)

    report = evaluate_multimodal()

    for result in report["results"]:

        print(
            f"{result['post_id']} | "
            f"{result['analysis_type']} | "
            f"{result['status']}"
        )

        if "error" in result:
            print(result["error"])

    print("\nEVALUATION SUMMARY")

    print(f"Total evaluated: {report['total_evaluated']}")
    print(f"Passed: {report['passed']}")
    print(f"Failed: {report['failed']}")

    rate = report["validation_pass_rate"]

    print(
        f"Validation pass rate: {rate}%"
        if rate is not None
        else "Validation pass rate: N/A"
    )

    print("\nANALYSIS COVERAGE")

    for kind, info in report["coverage"].items():

        print(
            f"{kind.title()}: "
            f"{info['completed']}/{info['total']} "
            f"({info['percentage']}%)"
        )

    print("\nEvaluation report saved successfully.")

    if report["total_evaluated"] == 0:
        raise SystemExit("No saved analyses to evaluate.")

    if report["failed"] > 0:
        raise SystemExit(1)
