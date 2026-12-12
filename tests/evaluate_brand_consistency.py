
import json
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from config import DATA_DIR, PROCESSED_DIR


def evaluate_brand_consistency():

    labels = pd.read_csv(
        DATA_DIR / "evaluation_labels.csv"
    )

    report_path = (
        PROCESSED_DIR
        / "brand_consistency_report.json"
    )

    with open(
        report_path,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    predictions = pd.DataFrame(
        report["results"]
    )

    df = labels.merge(
        predictions,
        on="post_id",
        how="inner",
        validate="one_to_one"
    )

    if len(df) != len(labels):
        raise ValueError(
            "Some labeled posts have no predictions."
        )

    df["actual"] = (
        df["is_inconsistent"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "false": 0})
    )

    if df["actual"].isna().any():
        raise ValueError("Invalid evaluation labels.")

    df["actual"] = df["actual"].astype(int)

    df["predicted"] = (
        df["classification"] == "Inconsistent"
    ).astype(int)

    y_true = df["actual"]
    y_pred = df["predicted"]

    accuracy = accuracy_score(
        y_true, y_pred
    )

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        -df["consistency_score"]
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    evaluation = {
        "evaluation_type": "Calibration dataset evaluation",
        "dataset_type": "Synthetic",
        "total_posts": len(df),
        "accuracy": round(float(accuracy) * 100, 2),
        "precision": round(float(precision) * 100, 2),
        "recall": round(float(recall) * 100, 2),
        "f1_score": round(float(f1) * 100, 2),
        "roc_auc": round(float(auc), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Not Inconsistent",
                "Inconsistent"
            ],
            output_dict=True,
            zero_division=0
        ),
        "limitations": [
            "Synthetic dataset.",
            "Thresholds calibrated on the same dataset.",
            "No independent test dataset evaluated.",
            "Brand consistency scores are heuristic."
        ]
    }

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR
        / "brand_consistency_evaluation.json"
    )

    output_path.write_text(
        json.dumps(evaluation, indent=4),
        encoding="utf-8"
    )

    df[[
        "post_id",
        "actual",
        "predicted",
        "consistency_score",
        "classification"
    ]].to_csv(
        PROCESSED_DIR / "consistency_predictions.csv",
        index=False
    )

    return evaluation


if __name__ == "__main__":

    print("=" * 50)
    print("SPARK DIGI AI - BRAND CONSISTENCY EVALUATION")
    print("=" * 50)

    result = evaluate_brand_consistency()

    print("\nEVALUATION METRICS")

    print(f"Total Posts: {result['total_posts']}")
    print(f"Accuracy: {result['accuracy']}%")
    print(f"Precision: {result['precision']}%")
    print(f"Recall: {result['recall']}%")
    print(f"F1 Score: {result['f1_score']}%")
    print(f"ROC-AUC: {result['roc_auc']}")

    print("\nCONFUSION MATRIX")

    for key, value in result[
        "confusion_matrix"
    ].items():

        print(f"{key}: {value}")

    print("\nEvaluation report saved successfully.")

    print(
        "\nNOTE: These metrics represent calibration "
        "dataset performance, not independent test accuracy."
    )
