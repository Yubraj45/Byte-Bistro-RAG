
from app.embeddings.embedder import embed_query
from app.core.vector_store import COLLECTION_NAME, client


def retrieve_candidates(
    query: str,
    limit: int = 10,
    score_threshold: float = 0.60
):
    query_vector = embed_query(query)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True
    )

    candidates = [
        point
        for point in results.points
        if point.score >= score_threshold
    ]

    return candidates


def retrieve_chunks(
    query: str,
    limit: int = 10,
    score_threshold: float = 0.60,
    final_limit: int = 5
):
    candidates = retrieve_candidates(
        query,
        limit,
        score_threshold
    )

    # Return Qdrant's original ranking.
    # CrossEncoder reranking is disabled for now.
    return candidates[:final_limit]


if __name__ == "__main__":
    query = "What happens when someone steals from the restaurant?"

    results = retrieve_chunks(query)

    for point in results:
        print(point.payload["text"])
        print(point.score)
