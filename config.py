import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"
)

DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
VIDEO_DIR = DATA_DIR / "videos"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
CAMPAIGN_DIR = OUTPUT_DIR / "campaigns"

DATABASE_PATH = DATA_DIR / "sparkdigi.db"

SUPPORTED_PLATFORMS = [
    "Instagram",
    "Facebook",
    "LinkedIn"
]

SIMILARITY_THRESHOLD = 0.85
CAMPAIGN_COUNT = 10