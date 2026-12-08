# Byte Bistro — Local Retrieval-Augmented Generation (RAG)

A local Retrieval-Augmented Generation (RAG) application that answers questions about the Byte Bistro employee handbook using semantic search and a locally hosted Large Language Model.

The application retrieves relevant information from the handbook using vector similarity search and generates answers grounded in the retrieved context.

## Features

- Load Markdown and text documents.
- Clean and preprocess document text.
- Split documents into sentence-aware chunks with overlapping context.
- Generate text embeddings locally using Ollama.
- Store and retrieve document vectors using Qdrant.
- Generate context-grounded answers using a local LLM.
- Apply a similarity threshold to filter retrieved chunks.
- Return a fallback response when the handbook does not contain sufficient information.
- Evaluate retrieval quality, answer faithfulness, relevance, and correctness.

## Architecture

```text
                 User Question
                       |
                       v
              Query Embedding
              (nomic-embed-text)
                       |
                       v
                Qdrant Search
              (Cosine Similarity)
                       |
                       v
              Retrieve Candidates
                Top 10, threshold
                    0.60
                       |
                       v
                Top 5 Chunks
              (Original Ranking)
                       |
                       v
                Build Context
                       |
                       v
              Answer Generation
              (qwen3:4b-instruct)
                       |
                       v
                Final Answer
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13+ |
| Dependency management | uv |
| Embedding model | nomic-embed-text |
| Generation model | qwen3:4b-instruct |
| LLM runtime | Ollama |
| Vector database | Qdrant |
| Vector similarity | Cosine similarity |
| Embedding dimensions | 768 |
| HTTP communication | Requests |
| Numerical processing | NumPy |

## Project Structure

```text
RAG/
├── app/
│   ├── core/
│   │   ├── vector_store.py
│   │   └── testing_storage.py
│   ├── embeddings/
│   │   └── embedder.py
│   ├── evaluation/
│   │   ├── answer_evaluation.py
│   │   ├── rag_evaluation.py
│   │   └── rag_evaluation_dataset.py
│   ├── generation/
│   │   └── generator.py
│   ├── ingestion/
│   │   ├── loader.py
│   │   ├── cleaner.py
│   │   └── chunker.py
│   ├── retrieval/
│   │   ├── retrieval.py
│   │   └── reranker.py
│   └── main.py
├── docs/
│   └── handbook.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
└── README.md
```

## How It Works

### 1. Document ingestion

The document loader supports `.txt` and `.md` files.

The cleaning stage normalizes line endings and whitespace before chunking.

### 2. Text chunking

Documents are divided into sentence-aware chunks.

- Chunk size: 500 characters
- Chunk overlap: 100 characters

The overlap helps preserve context between neighboring chunks.

### 3. Embedding generation

The `nomic-embed-text` model generates 768-dimensional embeddings locally through Ollama.

Separate prefixes are used for document and query embeddings.

### 4. Vector storage and retrieval

Document embeddings and their associated text and metadata are stored in a Qdrant collection named `byte_bistro`.

The retrieval process:

- Retrieves up to 10 candidates.
- Applies a similarity threshold of 0.60.
- Returns up to 5 chunks using Qdrant's original ranking.

Cross-encoder reranking was experimented with but is disabled in the current pipeline.

### 5. Answer generation

The retrieved chunks are combined into a context and passed to `qwen3:4b-instruct`.

The generation prompt instructs the model to:

- Answer using only the retrieved context.
- Avoid unsupported claims.
- Preserve the meaning and obligation strength of the handbook.
- Give concise answers.
- Indicate when the available context is insufficient.

If no relevant chunks are retrieved, the application returns:

> I don't have enough information in the employee handbook to answer that question.

## Installation and Setup

### Prerequisites

Install the following:

- Python 3.13 or newer
- uv
- Ollama
- Docker Desktop

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd RAG
```

### 2. Install dependencies

```bash
uv sync
```

Activate the virtual environment in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Download Ollama models

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

Make sure Ollama is running locally.

### 4. Start Qdrant

Run Qdrant using Docker:

```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

Qdrant's dashboard is available at:

http://localhost:6333/dashboard

### 5. Index the handbook

The current ingestion script is:

```bash
python -m app.core.testing_storage
```

This loads `docs/handbook.md`, processes it, generates embeddings, and stores the resulting chunks in Qdrant.

Run ingestion only when creating or intentionally rebuilding the collection. Repeated ingestion can create duplicate points.

### 6. Ask questions

```bash
python -m app.main
```

The application prompts you to enter a question about the Byte Bistro employee handbook.

## Evaluation

The project includes separate retrieval and answer evaluation experiments.

### Retrieval evaluation

Metrics implemented include:

- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)

The retrieval dataset contains five manually labeled questions.

The observed mean NDCG@5 for the reranked configuration was approximately 0.9433. In this small dataset, reranking did not improve the overall result compared with the original Qdrant ranking.

### Answer evaluation

The answer evaluation dataset contains 20 questions, including:

- Direct questions
- Questions requiring multiple handbook sections
- Unanswerable questions
- Hallucination-trap questions

The latest recorded evaluation:

| Metric | Result |
|---|---:|
| Fully faithful | 20/20 |
| Relevant | 17/20 |
| Partially relevant | 3/20 |
| Fully correct | 20/20 |

The evaluations use a local Qwen model as an LLM judge. These results should be interpreted as automated evaluation outcomes, not independently verified guarantees of correctness.

## Current Limitations

- The application currently supports Markdown and plain-text documents.
- Retrieval quality depends on document quality, chunking, embeddings, and similarity thresholds.
- The evaluation datasets are relatively small.
- Answer evaluation uses an LLM judge and may contain evaluation errors.
- Cross-encoder reranking is currently disabled.
- The application is designed for local use and requires Ollama and Qdrant to be running.

## Future Improvements

- Support PDF document ingestion.
- Improve retrieval evaluation with a larger labeled dataset.
- Add a user-friendly interface.
- Support multiple documents and collections.
- Improve error handling and application configuration.
- Add automated tests.

## License

A license has not yet been selected for this project.