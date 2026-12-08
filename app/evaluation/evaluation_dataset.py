import math
from app.retrieval.retrieval import retrieve_candidates, retrieve_chunks
from app.retrieval.reranker import rerank_documents

evaluation_dataset = [
    {
        "query": "What happens when someone steals from the restaurant?",
        "relevant_chunks": [5, 9]
    },
    {
        "query": "What should employees wear during their shifts?",
        "relevant_chunks": [1, 2]
    },
    {
        "query": "What should employees do if they are going to be late?",
        "relevant_chunks": [1]
    },
    {
        "query": "What employment benefits and leave are employees entitled to?",
        "relevant_chunks": [1, 7]
    },
    {
        "query": "How should employees maintain cleanliness in the workplace?",
        "relevant_chunks": [2, 3]
    }
]


def recall_at_k(retrieved_chunks, relevant_chunks, k):
    if not relevant_chunks:
        return None

    relevant = set(relevant_chunks)
    retrieved = set(retrieved_chunks[:k])

    common = retrieved & relevant

    recall = len(common) / len(relevant)
    return recall

# retrieved_chunks = [1, 5, 3, 7, 8]
# relevant_chunks = [1, 2, 3, 4]

# print(recall_at_k(retrieved_chunks, relevant_chunks, 3))
# print(recall_at_k(retrieved_chunks, relevant_chunks, 5))


def precision_at_k(retrieved_chunks, relevant_chunks, k):
    if not retrieved_chunks or k <= 0:
        return None

    retrieved = set(retrieved_chunks[:k])
    relevant = set(relevant_chunks)

    common = retrieved & relevant

    precision = len(common) / k
    return precision

# retrieved_chunks = [1, 5, 3, 7, 8]
# relevant_chunks = [1, 2, 3, 4]

# print(precision_at_k(retrieved_chunks, relevant_chunks, 3))
# print(precision_at_k(retrieved_chunks, relevant_chunks, 5))


def reciprocal_rank(retrieved_chunks, relevant_chunks):
    relevant = set(relevant_chunks)

    for position, chunk in enumerate(retrieved_chunks, start=1):
        print(position, chunk)

        if chunk in relevant:
            return 1 / position

    return 0

# retrieved_chunks = [5, 7, 2, 1, 8]
# relevant_chunks = [1, 2, 3]

# print(reciprocal_rank(retrieved_chunks, relevant_chunks))


def mean_reciprocal_rank(evaluation_dataset):
    rr_scores = []
    for item in evaluation_dataset:
        question = item["query"]
        relevant_chunk = item["relevant_chunks"]

        retrieved_documents = retrieve_chunks(question)
        retrieved_indices = [
            point.payload["chunk_index"]
            for point in retrieved_documents
        ]

        rr = reciprocal_rank(retrieved_indices, relevant_chunk)
        rr_scores.append(rr)

    if not rr_scores:
        return None
    return sum(rr_scores) / len(rr_scores)

# print("MRR:", mean_reciprocal_rank(evaluation_dataset))


def mean_recall_at_k(evaluation_dataset, k):
    recall_score = []
    for item in evaluation_dataset:
        question = item["query"]
        relevant_chunk = item["relevant_chunks"]

        retrieved_documents = retrieve_chunks(question)

        retrieved_indices = [
            point.payload["chunk_index"]
            for point in retrieved_documents
        ]

        recall = recall_at_k(retrieved_indices, relevant_chunk, k=k)
        recall_score.append(recall)

    return sum(recall_score) / len(recall_score)

# print("Mean Recall@3:", mean_recall_at_k(evaluation_dataset, 3))
# print("Mean Recall@5:", mean_recall_at_k(evaluation_dataset, 5))


def compare_retrieval(evaluation_dataset):
    if not evaluation_dataset:
        print("Evaluation dataset is empty.")
        return

    before_scores_recall = []
    after_scores_recall = []
    before_scores_precision = []
    after_scores_precision = []
    before_scores_ndcg = []
    after_scores_ndcg = []

    for item in evaluation_dataset:
        query = item["query"]
        relevant_chunks = item["relevant_chunks"]

        # before reranking
        before_docs = retrieve_candidates(query)

        # after reranking
        after_docs = rerank_documents(query, before_docs)[:5]

        before_indices = [
            point.payload["chunk_index"]
            for point in before_docs
        ]

        after_indices = [
            point.payload["chunk_index"]
            for point in after_docs
        ]
        
        print(f"\nQuery: {query}")
        print("Relevant chunks:", relevant_chunks)
        print("Before:", before_indices[:5])
        print("After: ", after_indices[:5])
        
        before_recall = recall_at_k(before_indices, relevant_chunks, 5)
        before_precision = precision_at_k(before_indices, relevant_chunks, 5)
        before_ndcg = ndcg_at_k(before_indices, relevant_chunks, 5)

        after_recall = recall_at_k(after_indices, relevant_chunks, 5)
        after_precision = precision_at_k(after_indices, relevant_chunks, 5)
        after_ndcg = ndcg_at_k(after_indices, relevant_chunks, 5)
        
        print(f"\nQuery: {query}")
        print(f"Before NDCG@5: {before_ndcg:.4f}")
        print(f"After NDCG@5:  {after_ndcg:.4f}")

        before_scores_recall.append(before_recall)
        after_scores_recall.append(after_recall)

        before_scores_precision.append(before_precision)
        after_scores_precision.append(after_precision)

        before_scores_ndcg.append(before_ndcg)
        after_scores_ndcg.append(after_ndcg)

    before_mean_recall = sum(before_scores_recall) / len(before_scores_recall)
    after_mean_recall = sum(after_scores_recall) / len(after_scores_recall)

    before_mean_precision = sum(before_scores_precision) / len(before_scores_precision)
    after_mean_precision = sum(after_scores_precision) / len(after_scores_precision)

    before_mean_ndcg = sum(before_scores_ndcg) / len(before_scores_ndcg)
    after_mean_ndcg = sum(after_scores_ndcg) / len(after_scores_ndcg)

    print(f"Mean Recall@5 Before Reranking:     {before_mean_recall:.4f}")
    print(f"Mean Recall@5 After Reranking: {after_mean_recall:.4f}")
    print(f"Mean Precision@5 Before Reranking:     {before_mean_precision:.4f}")
    print(f"Mean Precision@5 After Reranking: {after_mean_precision:.4f}")
    
    print(f"Mean NDCG@5 Before Reranking: {before_mean_ndcg:.4f}")
    print(f"Mean NDCG@5 After Reranking:  {after_mean_ndcg:.4f}")


def dcg_at_k(retrieved_chunks, relevant_chunks, k):
    dcg = 0
    relevant = set(relevant_chunks)
    for position, chunk in enumerate(retrieved_chunks[:k], start=1):
        if chunk in relevant:
            dcg += 1 / math.log2(position + 1)

    return dcg


def idcg_at_k(relevant_chunks, k):
    ideal_relevant_count = min(len(relevant_chunks), k)
    idcg = 0

    for position in range(1, ideal_relevant_count + 1):
        idcg += 1 / math.log2(position + 1)

    return idcg


def ndcg_at_k(retrieved_chunks, relevant_chunk, k):
    dcg = dcg_at_k(retrieved_chunks, relevant_chunk, k)
    idcg = idcg_at_k(relevant_chunk, k)

    if idcg == 0:
        return None
    ndcg = dcg / idcg
    return ndcg


def mean_ndcg_at_k(evaluation_dataset, k):
    ndcg_score = []
    for item in evaluation_dataset:
        question = item["query"]
        relevant_chunk = item["relevant_chunks"]

        retrieved_documents = retrieve_chunks(question)

        retrieved_indices = [
            point.payload["chunk_index"]
            for point in retrieved_documents
        ]

        ndcg = ndcg_at_k(retrieved_indices, relevant_chunk, k=k)
        ndcg_score.append(ndcg)
    if len(ndcg_score) == 0:
        return None
    return sum(ndcg_score) / len(ndcg_score)




if __name__ == "__main__":
    print("Mean NDCG@5:", mean_ndcg_at_k(evaluation_dataset, 5))
    compare_retrieval(evaluation_dataset)
