from utils.gemini_client import (
    generate_text,
    generate_embedding
)

from config import (
    GEMINI_MODEL,
    GEMINI_EMBEDDING_MODEL
)


def main():
    print("=" * 50)
    print("SPARK DIGI AI - API CONNECTIVITY TEST")
    print("=" * 50)

    print(f"\nGeneration model: {GEMINI_MODEL}")
    print(f"Embedding model: {GEMINI_EMBEDDING_MODEL}")

    print("\n[1] Testing text generation...")

    try:
        response = generate_text(
            "Reply only with: Spark Digi AI connected successfully."
        )

        if not response:
            raise ValueError("Empty response received.")

        print(response)
        print("Text Generation: PASSED")

    except Exception as e:
        print(f"Text Generation: FAILED - {e}")
        return 1

    print("\n[2] Testing embeddings...")

    try:
        embedding = generate_embedding(
            "Social media brand intelligence"
        )

        if not embedding:
            raise ValueError("Empty embedding received.")

        print(f"Embedding dimensions: {len(embedding)}")
        print("Embedding Generation: PASSED")

    except Exception as e:
        print(f"Embedding Generation: FAILED - {e}")
        return 1

    print("\n" + "=" * 50)
    print("ALL API TESTS PASSED")
    print("=" * 50)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())