# Milestone 2 Report: Embeddings, Vector Database, Semantic Search & Multi-Tier Summarization

**Project:** AI Document Summarizer & Question Answering Tool  
**Milestone:** Milestone 2 — Embeddings, ChromaDB Vector Indexing, Semantic Retrieval & Multi-Tier Summarization Engine

---

## 1. Objectives & Modules Implemented

### 1.1 Embedding Generation (`src/embeddings/embedder.py`)
- Uses `SentenceTransformer("all-MiniLM-L6-v2")` when `sentence-transformers` is installed, with a deterministic 384-dimensional `LocalHashEmbedder` fallback in `auto` mode for offline execution.
- Implements mini-batch encoding (`embed_texts`, `embed_chunks`) with progress callbacks (`ProcessingStatus`) to support multi-document and large collections efficiently.
- Validates input types, batch sizes, empty queries, and finite output values, raising `EmbeddingError` on failure.

### 1.2 ChromaDB Vector Database & Management (`src/vector_store/`)
- **`ChromaVectorStore` (`chroma_store.py`)**: Persistent (`PersistentClient`) and ephemeral (`EphemeralClient`) cosine-space indexing storing chunk embeddings, chunk text, `document_id`, `document_name`, original `page_number` / `source_reference`, and `upload_date`.
- **`FAISSVectorStore` (`faiss_store.py`) & `NumpyVectorStore` (`in_memory_store.py`)**: Deduplicated cosine-similarity alternatives behind the shared `BaseVectorStore` contract.
- **`VectorDBManager` (`manager.py`)**: Separate management layer providing:
  - `document_exists(document_id)` & `index_document(..., overwrite=False)` to **prevent duplicate indexing**.
  - `delete_document(document_id)` to cleanly remove all vectors and metadata for a document.
  - `search_similar(..., document_id=...)` to **isolate searches per document** and prevent cross-document mixing.
  - `list_indexed_documents()`, `total_chunks()`, and `clear_all()`.

### 1.3 Semantic Search (`src/rag/retriever.py`)
- **`SemanticRetriever`** embeds user queries with `EmbeddingGenerator.embed_query()`, retrieves top-K matching chunks via `VectorDBManager.search_similar()`, ranks hits by cosine similarity, and returns structured results preserving `document_name`, `page_number` (or `lines X-Y` for TXT), `source_reference`, `chunk_id`, and `passage`.

### 1.4 Multi-Tier Extractive Summarization Engine (`src/summarization/summarizer.py`)
- **Core Extractive Algorithms**:
  - **TextRank** (default): Builds a TF-IDF cosine sentence similarity graph and runs PageRank power iteration (`d=0.85`).
  - **TF-IDF Sentence Ranking**: Scores sentences by normalized inverse document frequency + positional cues.
- **Hierarchical Map-Reduce for Long Documents**: Automatically activates when chunk count exceeds `10` or character count exceeds `10,000` (configurable), running Map sentence extraction per batch followed by a global Reduce ranking pass.
- **Two-Tier Output**:
  - **A. Executive Summary (`ExecutiveSummary`)**: Six strictly grounded sections — `Main Topic`, `Research Objective`, `Important Concepts`, `Research Methodology`, `Major Findings`, and `Conclusion`. Any section lacking document evidence explicitly reports `"Not explicitly stated in the provided document."` rather than fabricating facts.
  - **B. Key Takeaways**: Deduplicated bullet points preserving technical terms and exact page/line citations (`source_reference`, `chunk_id`, `page_number`).
- **Optional Generative Mode**: Configurable LLM path (`method="generative"` with `OPENAI_API_KEY`) clearly labeled as `GENERATIVE SUMMARY` vs. `EXTRACTIVE SUMMARY`, falling back cleanly to extractive TextRank if unavailable.

### 1.5 Streamlit Summary Interface (`app.py`, `assets/styles.css`)
- Includes Document Information card, Summarization Method selector, Generate Summary button, `st.status` + `st.spinner` loading indicators, color-coded Extractive/Generative badges, 6-card Executive Summary layout, Key Takeaways list, error handling, and sidebar document deletion/duplicate-prevention controls.

---

## 2. Verification Scope

All Milestone 1 and Milestone 2 tests were executed against real generated PDF and TXT files using the actual Milestone 1 `DocumentExtractor` and `RecursiveChunker` modules (`tests/test_milestone2.py` alongside `tests/test_document_ingestion.py`, `tests/test_chunking_and_metadata.py`, and `tests/test_rag_pipeline.py`).
