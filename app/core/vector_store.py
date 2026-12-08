from qdrant_client import QdrantClient , models
from app.embeddings.embedder import embed_documents
import uuid


COLLECTION_NAME = "byte_bistro"
VECTOR_SIZE = 768

client = QdrantClient(url="http://localhost:6333", timeout=120)

def create_collection():
    if client.collection_exists(COLLECTION_NAME):
        print("Collection already exists.")
    else:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )
        print("Collection created successfully.")

def reset_collection():
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        print("Old collection deleted.")

    create_collection()
    

def store_chunks(chunks):
    if not chunks:
        return

    texts = [chunk.text for chunk in chunks]
    embeddings = embed_documents(texts)

    points = []

    for chunk, vector in zip(chunks, embeddings):
        payload = {
            "text": chunk.text,
            **chunk.metadata
        }

        point = models.PointStruct(
            id=str(uuid.uuid4()),
            vector=vector.tolist(),
            payload=payload
        )

        points.append(point)

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    print(f"Successfully stored {len(points)} chunks.")
