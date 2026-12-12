from google import genai
from google.genai import types

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_EMBEDDING_MODEL
)


def get_client():
    if not GEMINI_API_KEY:
        raise ValueError("Gemini API key is missing.")

    return genai.Client(api_key=GEMINI_API_KEY)


def generate_text(prompt):
    client = get_client()

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text


def generate_multimodal(prompt, media_bytes, mime_type):
    client = get_client()

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            prompt,
            types.Part.from_bytes(
                data=media_bytes,
                mime_type=mime_type
            )
        ]
    )

    return response.text


def generate_embedding(text):
    client = get_client()

    response = client.models.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        contents=text
    )

    return response.embeddings[0].values