from app.embeddings.embedder import embed_documents, embed_query

documents = [
    "Employees receive 15 days of annual leave.",
    "Employees must arrive at work on time."
]

doc_vectors = embed_documents(documents)
query_vector = embed_query(
    "How many annual leave days do employees get?"
)

print("Document vectors:", doc_vectors.shape)
print("Query vector:", query_vector.shape)