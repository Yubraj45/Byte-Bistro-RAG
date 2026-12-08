from qdrant_client import QdrantClient, models
from app.core.vector_store import create_collection, client, COLLECTION_NAME
from app.embeddings.embedder import embed_documents


import uuid


# print(client.get_collection(COLLECTION_NAME))


def store_chunks(chunks):
    if not chunks:
        return 
    
    texts = [chunk.text for chunk in chunks]
    embeddings = embed_documents(texts)
    points =[]
    
    for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
        id=str(uuid.uuid4())
        payload = {"text": chunk.text,
                   **chunk.metadata}
        point = models.PointStruct(id=id, vector=vector.tolist(), payload=payload)
        points.append(point)
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    