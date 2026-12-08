
import time
import math
import statistics

from app.evaluation.evaluation_dataset import evaluation_dataset
from app.retrieval.retrieval import retrieve_candidates
from app.retrieval.reranker import rerank_documents


RUNS = 5
TOP_K = 5


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0

    retrieved_top_k = retrieved[:k]
    relevant_found = sum(
        1 for chunk in retrieved_top_k
        if chunk in relevant
    )

    return relevant_found / len(relevant)


def precision_at_k(retrieved, relevant, k):
    retrieved_top_k = retrieved[:k]

    if not retrieved_top_k:
        return 0.0

    relevant_found = sum(
        1 for chunk in retrieved_top_k
        if chunk in relevant
    )

    return relevant_found / k


def ndcg_at_k(retrieved, relevant, k):
    dcg = 0.0

    for position, chunk in enumerate(retrieved[:k], start=1):
        relevance = 1 if chunk in relevant else 0
        dcg += relevance / math.log2(position + 1)

    ideal_relevant = min(len(relevant), k)

    if ideal_relevant == 0:
        return 0.0

    idcg = sum(
        1 / math.log2(position + 1)
        for position in range(1, ideal_relevant + 1)
    )

    return dcg / idcg


def get_chunk_indices(documents):
    return [
        document.payload["chunk_index"]
        for document in documents
    ]


def benchmark():
    retrieval_times = []
    reranking_times = []
    total_times = []

    before_recalls = []
    after_recalls = []

    before_precisions = []
    after_precisions = []

    before_ndcgs = []
    after_ndcgs = []

    print("=" * 65)
    print("RAG RETRIEVAL BENCHMARK")
    print("=" * 65)

    # --------------------------------------------------
    # WARM-UP
    # --------------------------------------------------

    print("\nWarming up embedding model, Qdrant and CrossEncoder...")

    warmup_query = evaluation_dataset[0]["query"]

    warmup_candidates = retrieve_candidates(warmup_query)
    rerank_documents(warmup_query, warmup_candidates)

    print("Warm-up completed.\n")

    # --------------------------------------------------
    # BENCHMARK
    # --------------------------------------------------

    for item in evaluation_dataset:

        query = item["query"]
        relevant_chunks = item["relevant_chunks"]

        query_retrieval_times = []
        query_reranking_times = []
        query_total_times = []

        # Store results from the final measured run
        original_indices = []
        reranked_indices = []

        print("-" * 65)
        print(f"Query: {query}")

        for run in range(RUNS):

            # Start total timing
            total_start = time.perf_counter()

            # ------------------------------------------
            # 1. QDRANT RETRIEVAL
            # ------------------------------------------

            retrieval_start = time.perf_counter()

            candidates = retrieve_candidates(
                query,
                limit=10,
                score_threshold=0.60
            )

            retrieval_end = time.perf_counter()

            retrieval_time = retrieval_end - retrieval_start

            # ------------------------------------------
            # 2. CROSS-ENCODER RERANKING
            # ------------------------------------------

            reranking_start = time.perf_counter()

            reranked_documents = rerank_documents(
                query,
                candidates
            )

            reranking_end = time.perf_counter()

            reranking_time = reranking_end - reranking_start

            # ------------------------------------------
            # 3. TOTAL TIME
            # ------------------------------------------

            total_end = time.perf_counter()

            total_time = total_end - total_start

            query_retrieval_times.append(retrieval_time)
            query_reranking_times.append(reranking_time)
            query_total_times.append(total_time)

            # Keep results for quality evaluation
            original_indices = get_chunk_indices(candidates[:TOP_K])

            reranked_indices = get_chunk_indices(
                reranked_documents[:TOP_K]
            )

        # ----------------------------------------------
        # 4. QUALITY METRICS
        # ----------------------------------------------

        before_recall = recall_at_k(
            original_indices,
            relevant_chunks,
            TOP_K
        )

        after_recall = recall_at_k(
            reranked_indices,
            relevant_chunks,
            TOP_K
        )

        before_precision = precision_at_k(
            original_indices,
            relevant_chunks,
            TOP_K
        )

        after_precision = precision_at_k(
            reranked_indices,
            relevant_chunks,
            TOP_K
        )

        before_ndcg = ndcg_at_k(
            original_indices,
            relevant_chunks,
            TOP_K
        )

        after_ndcg = ndcg_at_k(
            reranked_indices,
            relevant_chunks,
            TOP_K
        )

        before_recalls.append(before_recall)
        after_recalls.append(after_recall)

        before_precisions.append(before_precision)
        after_precisions.append(after_precision)

        before_ndcgs.append(before_ndcg)
        after_ndcgs.append(after_ndcg)

        # ----------------------------------------------
        # 5. LATENCY RESULTS
        # ----------------------------------------------

        avg_retrieval = statistics.mean(query_retrieval_times)
        avg_reranking = statistics.mean(query_reranking_times)
        avg_total = statistics.mean(query_total_times)

        retrieval_times.extend(query_retrieval_times)
        reranking_times.extend(query_reranking_times)
        total_times.extend(query_total_times)

        print("\nRetrieval quality:")
        print(f"  Before reranking - Recall@5:    {before_recall:.4f}")
        print(f"  After reranking  - Recall@5:    {after_recall:.4f}")

        print(f"  Before reranking - Precision@5: {before_precision:.4f}")
        print(f"  After reranking  - Precision@5: {after_precision:.4f}")

        print(f"  Before reranking - NDCG@5:      {before_ndcg:.4f}")
        print(f"  After reranking  - NDCG@5:      {after_ndcg:.4f}")

        print("\nAverage latency:")
        print(f"  Qdrant retrieval: {avg_retrieval * 1000:.2f} ms")
        print(f"  CrossEncoder:     {avg_reranking * 1000:.2f} ms")
        print(f"  Total:            {avg_total * 1000:.2f} ms")

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 65)

    print("\nAVERAGE RETRIEVAL QUALITY")

    print(
        f"Recall@5:    "
        f"Before = {statistics.mean(before_recalls):.4f} | "
        f"After = {statistics.mean(after_recalls):.4f}"
    )

    print(
        f"Precision@5: "
        f"Before = {statistics.mean(before_precisions):.4f} | "
        f"After = {statistics.mean(after_precisions):.4f}"
    )

    print(
        f"NDCG@5:      "
        f"Before = {statistics.mean(before_ndcgs):.4f} | "
        f"After = {statistics.mean(after_ndcgs):.4f}"
    )

    print("\nAVERAGE LATENCY")

    avg_retrieval = statistics.mean(retrieval_times)
    avg_reranking = statistics.mean(reranking_times)
    avg_total = statistics.mean(total_times)

    print(f"Qdrant retrieval: {avg_retrieval * 1000:.2f} ms")
    print(f"CrossEncoder:     {avg_reranking * 1000:.2f} ms")
    print(f"Total pipeline:   {avg_total * 1000:.2f} ms")

    print("\nRERANKING OVERHEAD")

    if avg_retrieval > 0:
        overhead = (avg_reranking / avg_retrieval) * 100
        print(f"Reranking time relative to Qdrant: {overhead:.2f}%")

    print("\nBenchmark completed.")


if __name__ == "__main__":
    benchmark()
