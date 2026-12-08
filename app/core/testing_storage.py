from app.ingestion.loader import load_document
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import chunk_text
from app.core.vector_store import  create_collection
from app.core.testing_vector_store import store_chunks
from app.core.vector_store import client, COLLECTION_NAME

create_collection()

document = load_document("docs/handbook.md")

cleaned_text = clean_text(document.text)

chunks = chunk_text(
    text=cleaned_text,
    source=document.metadata["source"],
    file_type=document.metadata["file_type"]
)

store_chunks(chunks)

collection = client.get_collection(COLLECTION_NAME)

print("Stored points:", collection.points_count)