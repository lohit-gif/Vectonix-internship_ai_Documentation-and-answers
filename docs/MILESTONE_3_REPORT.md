# Milestone 3 Report: Complete RAG Pipeline, Grounded Q&A, Refusal Handling & Citation Viewer

**Project:** AI Document Summarizer & Question Answering Tool  
**Milestone:** Milestone 3 — End-to-End Grounded RAG, Configurable LLM Integration, Refusal Handling & Full Streamlit Application

---

## 1. End-to-End RAG Workflow Implemented

```text
User Question
  -> Question Processing (QuestionProcessor: cleanup, ambiguity check, follow-up resolution)
  -> Query Embedding (EmbeddingGenerator.embed_query)
  -> Semantic Search (VectorDBManager + ChromaDB / FAISS / NumPy)
  -> Relevant Chunk Retrieval (SemanticRetriever)
  -> Context Construction (ContextBuilder: bounded char budget with page/line headers)
  -> Answer Generation (GroundedQAEngine: configurable LLM or extractive fallback)
  -> Citation Generation (CitationGenerator: [n] references + highlighted passages)
  -> Final Answer (QAResponse with answer_mode, confidence, citations, refusal status)
```

---

## 2. Core Milestone 3 Capabilities

### 2.1 Question Processing & Follow-Up Context (`src/rag/query_processor.py`)
- Normalizes user input, extracts meaningful content terms, and recognizes document-overview queries (`"What is this document about?"`).
- Resolves pronoun and follow-up questions (e.g., `"How does it prevent duplicates?"`) using recent `ConversationTurn` history so retrieval stays aligned with the conversation topic.
- Flags underspecified or ambiguous standalone queries (`"What about it?"` with empty conversation history) for safe refusal.

### 2.2 Context Construction (`src/rag/context_builder.py`)
- Packages top-ranked `SearchResult` passages into a structured, character-bounded context block preserving `document_name`, `page_number` / `lines X-Y`, and `chunk_id`.

### 2.3 Configurable LLM Integration & Extractive Fallback (`src/rag/qa_engine.py`)
- Reads `LLM_PROVIDER`, `LLM_API_BASE`, `OPENAI_API_KEY`, and `OPENAI_MODEL` strictly from environment variables (never hardcoded).
- When no API key is configured, operates transparently in `extractive_fallback` mode (`used_llm=False`) using retrieved document passages directly—never claiming an LLM produced the answer.

### 2.4 Groundedness & Refusal Handling (`src/rag/qa_engine.py`)
- Evaluates both retrieval similarity and meaningful content-term coverage before answering:
  - **Directly Answered**: Strong evidence -> generates grounded answer with inline `[1]` citations.
  - **Partially Answered**: Answers strictly the supported concepts and explicitly flags terms missing from the uploaded document.
  - **Not Answered / Unrelated / Ambiguous**: Refuses cleanly with:
    `"I couldn't find sufficient information to answer this question from the uploaded document."` and returns `refused=True` with `citations=[]`.

### 2.5 Citation System & Dedicated Citation Viewer (`src/citations/citation_manager.py`, `app.py`)
- Every factual answer cites retrieved chunks with `document_name`, `page_number` (PDF) or `lines X-Y` (TXT), `chunk_id`, similarity score, and full passage text.
- `CitationGenerator.highlight_passage_html()` highlights matching query/answer keywords inside `<mark>` tags for the dedicated **Citation Viewer** page.

### 2.6 Complete 8-Section Streamlit Application (`app.py`)
1. **Home Dashboard**: Total uploaded documents, processed documents, questions asked, indexed chunks, backend status, and recent activity feed.
2. **Document Upload**: PDF/TXT upload, validation, duplicate prevention, OCR-required error handling, and chunking inspection.
3. **Document Summary**: Document info card, Extractive/Generative selector, loading indicators, and 6-section Executive Summary.
4. **Key Takeaways**: Deduplicated bullet points with page/line-range badges.
5. **Ask AI**: Document-scoped or multi-document chat-style Q&A supporting follow-up questions, mode badges, refusal notices, and expandable source passages.
6. **Citation Viewer**: Dedicated viewer displaying source document, page/line reference, chunk ID, and highlighted original passages across multiple sources.
7. **Document History**: Uploaded document registry, deletion controls, and Q&A groundedness audit.
8. **About Project**: Architecture overview, tech stack, and milestone summary.
