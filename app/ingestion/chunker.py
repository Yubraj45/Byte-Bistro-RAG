from dataclasses import dataclass

from app.ingestion.cleaner import clean_text
from app.ingestion.loader import load_document

import re


@dataclass
class DocumentChunk:
    text: str
    metadata: dict


def split_sentences(
    paragraphs: str
):
    text = paragraphs.strip()

    sentences = []
    last_end = 0

    for match in re.finditer(r"[^.!?]+[.!?]+", text):
       # extracting the match sentence
       sentence = match.group().strip()
       sentences.append(sentence)
       last_end = match.end()

       # extract remaining text using last_end
    remaining = text[last_end:].strip()

    if len(remaining):
        sentences.append(remaining)
    return sentences

# print(split_sentences("Employees must arrive on time. Are employees allowed to leave? Yes!"))

# print(split_sentences("Employees must maintain proper hygiene"))

# print(split_sentences("Employees must arrive on time. Maintain proper hygiene"))

# text = "Employees must arrive on time. Are employees allowed to leave? Yes!"

# print(split_sentences(text))

def split_long_paragraph(
    paragraph: str,
    chunk_size: int,
    chunk_overlap: int
) -> list[str]:

    sentences = split_sentences(paragraph)
    chunks = []
    current = []
    current_length = 0

    for sentence in sentences:
        extra_length = len(sentence) + (1 if current else 0)

        if current and current_length + extra_length > chunk_size:
            chunks.append(" ".join(current))

            # Keep whole sentence for the overlap
            overlap_sentence = []
            overlap_length = 0

            for previous_sentence in reversed(current):
                extra = len(previous_sentence) + (1 if overlap_sentence else 0)

                if overlap_length + extra > chunk_overlap:
                    break

                overlap_sentence.insert(0, previous_sentence)
                overlap_length += extra

            current = overlap_sentence
            current_length = len(" ".join(current))
            # print("LONG PARA OVERLAP:", repr(" ".join(current)))
            # print("OVERLAP LENGTH:", current_length)

        current.append(sentence)
        current_length += len(sentence) + (1 if len(current) > 1 else 0)

    if current:
        final_chunk = " ".join(current)

        # Don't add a redundant chunk contained in the previous one
        if not chunks or final_chunk != chunks[-1]:
            chunks.append(final_chunk)

    return chunks


def chunk_text(
    text: str,
    source: str,
    file_type: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[DocumentChunk]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Invalid chunk_overlap")

    paragraphs = [
        p.strip() for p in text.split("\n\n") if p.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        # print("PARAGRAPH LENGTH:", len(paragraph))
        if len(paragraph) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            chunks.extend(
                split_long_paragraph(paragraph, chunk_size, chunk_overlap)
            )
            continue

        candidate = (
            current_chunk + "\n\n" + paragraph
            if current_chunk else paragraph
        )

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)

            overlap_sentences = []
            overlap_length = 0

            for sentence in reversed(split_sentences(current_chunk)):
                extra = len(sentence) + (1 if overlap_sentences else 0)
                if overlap_length + extra > chunk_overlap:
                    break
                overlap_sentences.insert(0, sentence)
                overlap_length += extra

            overlap = " ".join(overlap_sentences)
            # print("OVERLAP:", repr(overlap))
            # print("OVERLAP LENGTH:", len(overlap))
            
            current_chunk = (
                overlap + "\n\n" + paragraph
                if overlap else paragraph
            )

    if current_chunk:
        chunks.append(current_chunk)
    
    return [
        DocumentChunk(
            text = chunk,
            metadata = {
                "source": source,
                "file_type": file_type,
                "chunk_index": i,
                "total_chunks": len(chunks)
            }
        )
        for i, chunk in enumerate(chunks)
    ]

docs = load_document("docs/handbook.md")
cleaned = clean_text(docs.text)

chunks = chunk_text(
    cleaned , 
    source = docs.metadata["source"],
    file_type = docs.metadata["file_type"]
)
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(
        f"Chunk {i}: Length={len(chunk.text)}, "
        f"Within limit={len(chunk.text) <= 500}"
    )
    
# for chunk in chunks[:2]:
#     print("\n--- CHUNK ---")
#     print("Length:", len(chunk.text))
#     print(chunk.text)

for chunk in chunks:
    print(f"\nChunk Index: {chunk.metadata['chunk_index']}")
    print(chunk.text)
    print("-" * 50)