
import json
import pickle
import re

import numpy as np
import pandas as pd

from datetime import datetime

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from config import PROCESSED_DIR

from modules.ingestion import get_all_posts

from utils.database import (
    initialize_database,
    execute_query
)


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = (
    PROCESSED_DIR / "performance_model.pkl"
)

EVALUATION_PATH = (
    PROCESSED_DIR / "performance_evaluation.json"
)

PREDICTIONS_PATH = (
    PROCESSED_DIR / "performance_predictions.csv"
)

CATEGORICAL_FEATURES = [
    "platform",
    "content_format"
]

NUMERICAL_FEATURES = [
    "caption_length",
    "word_count",
    "hashtag_count",
    "publishing_hour",
    "day_of_week"
]

FEATURES = (
    CATEGORICAL_FEATURES
    + NUMERICAL_FEATURES
)

TARGET = "engagement_rate"


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def count_hashtags(text):

    return len(
        set(
            re.findall(
                r"#\w+",
                str(text).lower()
            )
        )
    )


def prepare_features(df):

    data = df.copy()

    data["published_at"] = pd.to_datetime(
        data["published_at"],
        errors="coerce"
    )

    data["caption"] = (
        data["caption"]
        .fillna("")
        .astype(str)
    )

    data["hashtags"] = (
        data["hashtags"]
        .fillna("")
        .astype(str)
    )

    data["caption_length"] = (
        data["caption"].str.len()
    )

    data["word_count"] = (
        data["caption"]
        .str.split()
        .str.len()
    )

    data["hashtag_count"] = data.apply(
        lambda row: count_hashtags(
            row["caption"] + " " + row["hashtags"]
        ),
        axis=1
    )

    data["publishing_hour"] = (
        data["published_at"].dt.hour
    )

    data["day_of_week"] = (
        data["published_at"].dt.day_of_week
    )

    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce"
    )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna(
        subset=FEATURES + [
            TARGET,
            "published_at"
        ]
    )

    data = data[data[TARGET] >= 0]

    return data.sort_values(
        "published_at"
    ).reset_index(drop=True)


# ==========================================
# MODEL CREATION
# ==========================================

def create_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                "passthrough",
                NUMERICAL_FEATURES
            )
        ]
    )

    regressor = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])

    return pipeline


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

def get_feature_importance(model):

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importances = (
        model.named_steps["regressor"]
        .feature_importances_
    )

    results = []

    for name, importance in zip(
        feature_names,
        importances
    ):

        clean_name = (
            name.replace("categorical__", "")
            .replace("numerical__", "")
        )

        results.append({
            "feature": clean_name,
            "importance": round(
                float(importance) * 100,
                4
            )
        })

    return sorted(
        results,
        key=lambda item: item["importance"],
        reverse=True
    )


# ==========================================
# MODEL TRAINING AND EVALUATION
# ==========================================

def train_performance_model(
    brand_name=None
):

    posts = get_all_posts()

    if posts.empty:

        raise ValueError(
            "No historical posts available."
        )

    if brand_name:

        posts = posts[
            posts["brand_name"] == brand_name
        ]

    data = prepare_features(posts)

    if len(data) < 20:

        raise ValueError(
            "At least 20 valid historical posts "
            "are required for model training."
        )

    # Chronological 80/20 split

    split_index = int(len(data) * 0.8)

    train_data = data.iloc[
        :split_index
    ].copy()

    test_data = data.iloc[
        split_index:
    ].copy()

    X_train = train_data[FEATURES]

    y_train = train_data[TARGET]

    X_test = test_data[FEATURES]

    y_test = test_data[TARGET]

    # Train evaluation model

    model = create_model()

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    predictions = np.maximum(
        predictions,
        0
    )

    # Evaluation metrics

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    # Baseline comparison

    baseline_predictions = np.full(
        len(y_test),
        y_train.mean()
    )

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            baseline_predictions
        )
    )

    improvement = (
        (
            baseline_mae - mae
        ) / baseline_mae * 100
        if baseline_mae > 0
        else None
    )

    evaluation = {
        "model": "Random Forest Regressor",
        "brand_name": brand_name or "All Brands",
        "total_samples": len(data),
        "training_samples": len(train_data),
        "testing_samples": len(test_data),
        "split_method": "Chronological 80/20",
        "target": TARGET,
        "metrics": {
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4),
            "r2": round(float(r2), 4)
        },
        "baseline": {
            "method": "Training mean",
            "mae": round(
                float(baseline_mae), 4
            ),
            "rmse": round(
                float(baseline_rmse), 4
            ),
            "mae_improvement_percentage": (
                round(float(improvement), 2)
                if improvement is not None
                else None
            )
        },
        "feature_importance": (
            get_feature_importance(model)
        ),
        "training_period": {
            "start": str(
                train_data["published_at"].min()
            ),
            "end": str(
                train_data["published_at"].max()
            )
        },
        "testing_period": {
            "start": str(
                test_data["published_at"].min()
            ),
            "end": str(
                test_data["published_at"].max()
            )
        },
        "evaluated_at": (
            datetime.now().isoformat()
        ),
        "limitations": [
            "Small historical dataset.",
            "Synthetic demo data is not representative "
            "of real-world engagement.",
            "Predictions are estimates, not guarantees.",
            "No causal relationship is established.",
            "Publishing times use dataset timestamps."
        ]
    }

    # Save held-out predictions

    prediction_df = test_data[[
        "post_id",
        "platform",
        "content_format",
        "published_at"
    ]].copy()

    prediction_df["actual_engagement"] = (
        y_test.to_numpy()
    )

    prediction_df["predicted_engagement"] = (
        predictions
    )

    prediction_df["absolute_error"] = abs(
        prediction_df["actual_engagement"]
        - prediction_df["predicted_engagement"]
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_df.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    EVALUATION_PATH.write_text(
        json.dumps(
            evaluation,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Retrain final model using all available data
    # after completing holdout evaluation.

    final_model = create_model()

    final_model.fit(
        data[FEATURES],
        data[TARGET]
    )

    model_bundle = {
        "model": final_model,
        "features": FEATURES,
        "brand_name": brand_name,
        "trained_at": (
            datetime.now().isoformat()
        ),
        "training_samples": len(data),
        "evaluation": evaluation
    }

    with open(MODEL_PATH, "wb") as file:

        pickle.dump(
            model_bundle,
            file
        )

    return evaluation


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_performance_model():

    if not MODEL_PATH.exists():

        train_performance_model()

    # Only load trusted, locally generated files.

    with open(MODEL_PATH, "rb") as file:

        return pickle.load(file)


def get_model_evaluation():

    if not EVALUATION_PATH.exists():

        return None

    return json.loads(
        EVALUATION_PATH.read_text(
            encoding="utf-8"
        )
    )


# ==========================================
# ENGAGEMENT PREDICTION
# ==========================================

def predict_engagement(
    platform,
    content_format,
    caption,
    hashtags="",
    publishing_hour=12,
    day_of_week=0,
    save=True
):

    initialize_database()

    supported_platforms = [
        "Instagram",
        "Facebook",
        "LinkedIn"
    ]

    supported_formats = [
        "Image",
        "Carousel",
        "Video"
    ]

    if platform not in supported_platforms:

        raise ValueError(
            "Unsupported social media platform."
        )

    if content_format not in supported_formats:

        raise ValueError(
            "Unsupported content format."
        )

    if not 0 <= publishing_hour <= 23:

        raise ValueError(
            "Publishing hour must be 0 to 23."
        )

    if not 0 <= day_of_week <= 6:

        raise ValueError(
            "Day of week must be 0 to 6."
        )

    caption = str(caption)

    hashtags = str(hashtags)

    if not caption.strip():

        raise ValueError(
            "Caption cannot be empty."
        )

    bundle = load_performance_model()

    model = bundle["model"]

    input_data = {
        "platform": platform,
        "content_format": content_format,
        "caption_length": len(caption),
        "word_count": len(caption.split()),
        "hashtag_count": count_hashtags(
            caption + " " + hashtags
        ),
        "publishing_hour": publishing_hour,
        "day_of_week": day_of_week
    }

    input_df = pd.DataFrame([
        input_data
    ])

    prediction = float(
        model.predict(
            input_df[FEATURES]
        )[0]
    )

    prediction = max(
        0,
        prediction
    )

    days = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    result = {
        "platform": platform,
        "content_format": content_format,
        "caption": caption,
        "hashtags": hashtags,
        "predicted_engagement_rate": round(
            prediction, 2
        ),
        "publishing_hour": publishing_hour,
        "day_of_week": days[day_of_week],
        "features": input_data,
        "model": "Random Forest Regressor",
        "model_brand": (
            bundle.get("brand_name")
            or "All Brands"
        ),
        "model_trained_at": (
            bundle.get("trained_at")
        ),
        "prediction_type": (
            "Estimated engagement percentage"
        ),
        "predicted_at": (
            datetime.now().isoformat()
        ),
        "disclaimer": (
            "Prediction based on historical patterns. "
            "Actual engagement may vary."
        )
    }

    if save:

        prediction_id = execute_query(
            """
            INSERT INTO performance_predictions (
                platform,
                content_format,
                predicted_engagement,
                prediction_json
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                platform,
                content_format,
                result[
                    "predicted_engagement_rate"
                ],
                json.dumps(
                    result,
                    ensure_ascii=False
                )
            )
        )

        result["prediction_id"] = prediction_id

    return result


# ==========================================
# COMPARE CONTENT FORMATS
# ==========================================

def compare_content_formats(
    platform,
    caption,
    hashtags="",
    publishing_hour=12,
    day_of_week=0
):

    formats = [
        "Image",
        "Carousel",
        "Video"
    ]

    results = []

    for content_format in formats:

        prediction = predict_engagement(
            platform=platform,
            content_format=content_format,
            caption=caption,
            hashtags=hashtags,
            publishing_hour=publishing_hour,
            day_of_week=day_of_week,
            save=False
        )

        results.append(prediction)

    return sorted(
        results,
        key=lambda item: item[
            "predicted_engagement_rate"
        ],
        reverse=True
    )


# ==========================================
# TERMINAL TEST
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        "SPARK DIGI AI - PERFORMANCE PREDICTION"
    )

    print("=" * 60)

    print("\nTraining Random Forest model...")

    evaluation = train_performance_model(
        brand_name="EcoBloom"
    )

    print(
        json.dumps(
            evaluation,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nMODEL TRAINING COMPLETED")

    print("\n" + "=" * 60)

    print("SAMPLE ENGAGEMENT PREDICTION")

    print("=" * 60)

    prediction = predict_engagement(
        platform="Instagram",
        content_format="Video",
        caption=(
            "Discover five simple ways to "
            "live sustainably and protect "
            "our planet every day."
        ),
        hashtags=(
            "#Sustainability #EcoFriendly "
            "#GreenLiving #EcoBloom"
        ),
        publishing_hour=18,
        day_of_week=2
    )

    print(
        json.dumps(
            prediction,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\n" + "=" * 60)

    print("CONTENT FORMAT COMPARISON")

    print("=" * 60)

    comparisons = compare_content_formats(
        platform="Instagram",
        caption=prediction["caption"],
        hashtags=prediction["hashtags"],
        publishing_hour=18,
        day_of_week=2
    )

    for item in comparisons:

        print(
            f"{item['content_format']}: "
            f"{item['predicted_engagement_rate']}%"
        )

    print("\nPERFORMANCE PREDICTION COMPLETED")
