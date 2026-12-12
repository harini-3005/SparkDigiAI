
import sqlite3
import json
from datetime import datetime

from config import DATABASE_PATH


def get_connection():
    DATABASE_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def initialize_database():
    conn = get_connection()

    try:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS posts (
            post_id TEXT PRIMARY KEY,
            brand_name TEXT NOT NULL,
            platform TEXT,
            published_at TEXT,
            content_format TEXT,
            caption TEXT,
            hashtags TEXT,
            image_path TEXT,
            video_path TEXT,
            likes INTEGER DEFAULT 0,
            comments INTEGER DEFAULT 0,
            shares INTEGER DEFAULT 0,
            saves INTEGER DEFAULT 0,
            impressions INTEGER DEFAULT 0,
            reach INTEGER DEFAULT 0,
            engagement_rate REAL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS analysis_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id TEXT NOT NULL,
            analysis_type TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at TEXT,
            UNIQUE(post_id, analysis_type),
            FOREIGN KEY(post_id) REFERENCES posts(post_id)
        );

        CREATE TABLE IF NOT EXISTS brand_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            brand_name TEXT UNIQUE NOT NULL,
            profile_json TEXT NOT NULL,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS generated_content (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            brand_name TEXT,
            platform TEXT,
            content_type TEXT,
            prompt TEXT,
            content_json TEXT,
            similarity_score REAL,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS performance_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            platform TEXT,
            content_format TEXT,
            predicted_engagement REAL,
            prediction_json TEXT,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS campaigns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            brand_name TEXT,
            campaign_name TEXT,
            campaign_json TEXT,
            created_at TEXT
        );
        """)

        conn.commit()

    finally:
        conn.close()


def execute_query(query, params=()):
    conn = get_connection()

    try:
        cursor = conn.execute(query, params)
        conn.commit()
        return cursor.lastrowid

    finally:
        conn.close()


def fetch_all(query, params=()):
    conn = get_connection()

    try:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    finally:
        conn.close()


def fetch_one(query, params=()):
    conn = get_connection()

    try:
        row = conn.execute(query, params).fetchone()
        return dict(row) if row else None

    finally:
        conn.close()


def save_analysis(post_id, analysis_type, result):
    return execute_query(
        """
        INSERT INTO analysis_results
        (post_id, analysis_type, result_json, created_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(post_id, analysis_type)
        DO UPDATE SET
            result_json = excluded.result_json,
            created_at = excluded.created_at
        """,
        (
            post_id,
            analysis_type,
            json.dumps(result, ensure_ascii=False),
            datetime.now().isoformat()
        )
    )


def get_analysis(post_id, analysis_type):
    row = fetch_one(
        """
        SELECT result_json FROM analysis_results
        WHERE post_id = ? AND analysis_type = ?
        """,
        (post_id, analysis_type)
    )

    return json.loads(row["result_json"]) if row else None


def save_brand_profile(brand_name, profile):
    return execute_query(
        """
        INSERT INTO brand_profiles
        (brand_name, profile_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(brand_name)
        DO UPDATE SET
            profile_json = excluded.profile_json,
            updated_at = excluded.updated_at
        """,
        (
            brand_name,
            json.dumps(profile, ensure_ascii=False),
            datetime.now().isoformat()
        )
    )


def get_brand_profile(brand_name):
    row = fetch_one(
        """
        SELECT profile_json FROM brand_profiles
        WHERE brand_name = ?
        """,
        (brand_name,)
    )

    return json.loads(row["profile_json"]) if row else None


if __name__ == "__main__":
    initialize_database()

    tables = fetch_all(
        """
        SELECT name FROM sqlite_master
        WHERE type = 'table'
        AND name NOT LIKE 'sqlite_%'
        ORDER BY name
        """
    )

    print("=" * 50)
    print("SPARK DIGI AI - DATABASE INITIALIZED")
    print("=" * 50)

    for table in tables:
        print(f"[OK] {table['name']}")

    print(f"\nTotal tables: {len(tables)}")
    print(f"Database location: {DATABASE_PATH}")
    print("\nDATABASE SETUP COMPLETED")
