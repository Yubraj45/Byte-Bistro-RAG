from sentence_transformers import CrossEncoder
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
reranker = CrossEncoder(MODEL_NAME)
import numpy as np

def rerank_documents(query: str, documents: list):
    if not documents:
        return []
    
    
    texts = [chunk.payload["text"] for chunk in documents]
    pairs = [
        [query, text]
        for text in texts
    ]

    scores = reranker.predict(pairs)
    indices = np.argsort(scores)[::-1] #returns the indices of the sorted array in decending order
    # print("Cross-Encoder scores:", scores)
    # for document, score in zip(texts, scores):
    #     print(f"Cross-Encoder Score: {score:.4f}")
    #     print(f"Text: {document}\n")
    
    ranked_documents =[
        documents[i] for i in indices
    ]
    return ranked_documents


