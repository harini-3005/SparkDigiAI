
import pandas as pd

from config import DATA_DIR
from utils.database import (
    initialize_database,
    get_connection,
    fetch_all
)


REQUIRED_COLUMNS = [
    "post_id",
    "brand_name",
    "platform",
    "published_at",
    "content_format",
    "caption",
    "hashtags",
    "image_path",
    "video_path",
    "likes",
    "comments",
    "shares",
    "saves",
    "impressions",
    "reach"
]


NUMERIC_COLUMNS = [
    "likes",
    "comments",
    "shares",
    "saves",
    "impressions",
    "reach"
]


TEXT_COLUMNS = [
    "post_id",
    "brand_name",
    "platform",
    "content_format",
    "caption",
    "hashtags",
    "image_path",
    "video_path"
]


SUPPORTED_PLATFORMS = [
    "Instagram",
    "Facebook",
    "LinkedIn"
]


SUPPORTED_FORMATS = [
    "Image",
    "Carousel",
    "Video"
]


PLATFORM_MAP = {
    "instagram": "Instagram",
    "facebook": "Facebook",
    "linkedin": "LinkedIn"
}


# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset(source=None):
    if source is None:
        source = DATA_DIR / "historical_posts.csv"

    return pd.read_csv(source, dtype={"post_id": str})


# ==========================================
# VALIDATE DATASET
# ==========================================

def validate_dataset(df):
    errors = []

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        errors.append(
            f"Missing columns: {missing_columns}"
        )
        return errors

    if df.empty:
        errors.append("Dataset is empty.")
        return errors

    for col in ["post_id", "brand_name", "caption"]:
        missing = (
            df[col]
            .fillna("")
            .astype(str)
            .str.strip()
            .eq("")
        )

        if missing.any():
            errors.append(
                f"{col} contains {missing.sum()} empty values."
            )

    # Validate platforms without case sensitivity
    platforms = (
        df["platform"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    invalid_platforms = df[
        ~platforms.isin(PLATFORM_MAP.keys())
    ]

    if not invalid_platforms.empty:
        errors.append(
            "Dataset contains unsupported platforms."
        )

    # Validate content formats
    formats = (
        df["content_format"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.title()
    )

    invalid_formats = df[
        ~formats.isin(SUPPORTED_FORMATS)
    ]

    if not invalid_formats.empty:
        errors.append(
            "Dataset contains unsupported content formats."
        )

    # Validate publishing dates
    dates = pd.to_datetime(
        df["published_at"],
        errors="coerce"
    )

    if dates.isna().any():
        errors.append(
            "Invalid publishing dates detected."
        )

    # Validate numeric columns
    for col in NUMERIC_COLUMNS:

        values = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        invalid = (
            (df[col].notna() & values.isna())
            | (values < 0)
            | values.isin([float("inf"), float("-inf")])
            | (values.notna() & (values % 1 != 0))
            | (values >= 2**63)
        )

        if invalid.any():
            errors.append(
                f"{col} contains invalid numeric values."
            )

    return errors


# ==========================================
# CLEAN DATASET
# ==========================================

def clean_dataset(df):
    df = df.copy()

    # Clean text columns
    for col in TEXT_COLUMNS:
        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # Normalize platform names
    df["platform"] = (
        df["platform"]
        .str.lower()
        .map(PLATFORM_MAP)
    )

    # Normalize content formats
    df["content_format"] = (
        df["content_format"]
        .str.title()
    )

    # Remove duplicate posts
    df = df.drop_duplicates(
        subset=["post_id"],
        keep="last"
    ).copy()

    # Clean numeric columns
    for col in NUMERIC_COLUMNS:
        df[col] = (
            pd.to_numeric(
                df[col],
                errors="coerce"
            )
            .fillna(0)
            .clip(lower=0)
            .astype("int64")
        )

    # Format publishing dates
    df["published_at"] = pd.to_datetime(
        df["published_at"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d %H:%M:%S")

    # Calculate total engagement
    total_engagement = (
        df["likes"].astype(float)
        + df["comments"]
        + df["shares"]
        + df["saves"]
    )

    # Calculate engagement rate
    df["engagement_rate"] = (
        total_engagement
        .div(df["reach"].replace(0, float("nan")))
        .mul(100)
        .fillna(0)
        .round(2)
    )

    return df.reset_index(drop=True)


# ==========================================
# INGEST DATASET INTO SQLITE
# ==========================================

def ingest_dataset(source=None):

    initialize_database()

    try:
        df = load_dataset(source)

    except Exception as e:
        return {
            "success": False,
            "errors": [f"Unable to load dataset: {e}"],
            "inserted": 0
        }

    errors = validate_dataset(df)

    if errors:
        return {
            "success": False,
            "errors": errors,
            "inserted": 0
        }

    original_count = len(df)

    df = clean_dataset(df)

    columns = REQUIRED_COLUMNS + [
        "engagement_rate"
    ]

    placeholders = ", ".join(
        ["?"] * len(columns)
    )

    column_names = ", ".join(columns)

    update_columns = ", ".join(
        f"{col} = excluded.{col}"
        for col in columns
        if col != "post_id"
    )

    query = f"""
        INSERT INTO posts ({column_names})
        VALUES ({placeholders})
        ON CONFLICT(post_id)
        DO UPDATE SET {update_columns}
    """

    records = list(
        df[columns].itertuples(
            index=False,
            name=None
        )
    )

    conn = get_connection()

    try:
        conn.executemany(query, records)
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()

    return {
        "success": True,
        "original_count": original_count,
        "inserted": len(records),
        "duplicates_removed": original_count - len(df),
        "errors": []
    }


# ==========================================
# RETRIEVE ALL POSTS
# ==========================================

def get_all_posts():

    initialize_database()

    rows = fetch_all(
        """
        SELECT * FROM posts
        ORDER BY published_at DESC
        """
    )

    return pd.DataFrame(rows)


# ==========================================
# DATASET SUMMARY
# ==========================================

def get_dataset_summary():

    df = get_all_posts()

    if df.empty:
        return {}

    return {
        "total_posts": len(df),

        "total_brands": df["brand_name"].nunique(),

        "total_platforms": df["platform"].nunique(),

        "total_likes": int(df["likes"].sum()),

        "total_comments": int(df["comments"].sum()),

        "total_shares": int(df["shares"].sum()),

        "total_saves": int(df["saves"].sum()),

        "total_reach": int(df["reach"].sum()),

        "total_impressions": int(
            df["impressions"].sum()
        ),

        "average_engagement_rate": round(
            float(df["engagement_rate"].mean()),
            2
        ),

        "platform_distribution": (
            df["platform"]
            .value_counts()
            .to_dict()
        ),

        "format_distribution": (
            df["content_format"]
            .value_counts()
            .to_dict()
        )
    }


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("SPARK DIGI AI - DATA INGESTION")
    print("=" * 50)

    result = ingest_dataset()

    if result["success"]:

        print("\nDataset ingestion: PASSED")

        print(
            f"Original records: "
            f"{result['original_count']}"
        )

        print(
            f"Records saved: "
            f"{result['inserted']}"
        )

        print(
            f"Duplicates removed: "
            f"{result['duplicates_removed']}"
        )

        summary = get_dataset_summary()

        print("\nDATASET SUMMARY")

        for key, value in summary.items():
            print(f"{key}: {value}")

        print("\n" + "=" * 50)
        print("DATA INGESTION COMPLETED")
        print("=" * 50)

    else:

        print("\nDataset ingestion: FAILED")

        for error in result["errors"]:
            print(f"[ERROR] {error}")

        raise SystemExit(1)
