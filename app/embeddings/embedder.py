
import requests
import numpy as np

OLLAMA_URL = "http://localhost:11434/api"
MODEL = "nomic-embed-text"

# Reuse the same HTTP connection across embedding requests.
session = requests.Session()


def embed_documents(texts: list[str]) -> np.ndarray:
    if not texts or any(not text.strip() for text in texts):
        raise ValueError("Documents cannot be empty")

    inputs = [f"Search_document: {text}" for text in texts]

    response = session.post(
        f"{OLLAMA_URL}/embed",
        json={
            "model": MODEL,
            "input": inputs
        },
        timeout=120
    )

    response.raise_for_status()

    return np.array(
        response.json()["embeddings"],
        dtype=np.float32
    )


def embed_query(text: str) -> np.ndarray:
    if not text.strip():
        raise ValueError("Query cannot be empty")

    response = session.post(
        f"{OLLAMA_URL}/embed",
        json={
            "model": MODEL,
            "input": f"Search_query: {text}"
        },
        timeout=120
    )

    response.raise_for_status()

    return np.array(
        response.json()["embeddings"][0],
        dtype=np.float32
    )
