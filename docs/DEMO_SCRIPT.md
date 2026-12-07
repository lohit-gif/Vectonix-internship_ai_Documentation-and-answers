# Demonstration Video Checklist & Script

Use this 10-step checklist and narration script when recording the final capstone walkthrough (~3–5 minutes).

---

## Pre-Recording Checklist
- [ ] Public Render/Railway URL (or local `http://localhost:8501`) is open in a clean browser tab.
- [ ] Sample multi-page PDF ready (e.g., `benchmarks/papers/rag_lewis_2020.pdf` or `attention_is_all_you_need.pdf`) plus a `.txt` sample.
- [ ] Microphone audio verified; browser zoom set to `100%` or `110%` for readability.

---

## 10-Step Demonstration Checklist & Script

| Step | Action on Screen | Talking Point / Narration |
| :---: | :--- | :--- |
| **1** | **Open the deployed application** (`Home Dashboard`). | "Welcome to the AI Document Summarizer & Question Answering Tool. On the Home Dashboard, we can see live SQLite metrics—total uploaded documents, processed chunks, questions asked—and the active embedding and vector store backends." |
| **2** | Navigate to **Document Upload** and select a multi-page PDF (e.g., `rag_lewis_2020.pdf`). | "Next, let's upload a 19-page research paper PDF. The upload validator checks file type, size limit, PDF headers, and scanned/empty status." |
| **3** | Click **Process & Index Document**; show progress bar, extracted pages preview, and chunk metadata. | "During processing, text is extracted page by page while preserving 1-based physical page numbers, cleaned, recursively chunked with overlap, embedded, and indexed into our vector database with duplicate protection." |
| **4** | Open **Document Summary**, select the uploaded PDF, keep `Extractive — TextRank`, and click **Generate Summary**. | "In Document Summary, our hierarchical Map-Reduce TextRank engine generates a structured six-part Executive Summary—Main Topic, Objective, Concepts, Methodology, Findings, and Conclusion—strictly grounded in the document." |
| **5** | Open **Key Takeaways** and inspect the bullet list with page badges. | "Switching to Key Takeaways shows deduplicated, technical-term-preserving bullet points, each tagged with its exact page number and chunk ID." |
| **6** | Open **Ask AI** and ask a factual question (e.g., *"What two types of memory do RAG models combine?"*). | "Now let's ask a question in the chat-style Ask AI tab. We can search across all uploaded documents or scope to a single paper." |
| **7** | Show the generated **grounded answer**, confidence badge, and extractive/LLM mode badge. | "Notice the answer clearly states whether it came from extractive grounded fallback or a configured LLM, and provides a concise, non-hallucinated response." |
| **8** | Expand citations in **Ask AI** and then open the **Citation Viewer** tab to show highlighted passages. | "In the Citation Viewer, every claim links back to the original document name, exact page number, chunk ID, and the source passage with matching keywords highlighted." |
| **9** | Return to **Ask AI** and ask an unsupported question (e.g., *"What AES-256 password rotation schedule does RAG use?"*). | "When we ask an unsupported or out-of-scope question, the refusal gate prevents hallucination and returns: *I couldn't find sufficient information to answer this question from the uploaded document.*" |
| **10** | Briefly show **Document History** (stored docs, Q&A groundedness audit, delete button) and **About Project**. | "Finally, Document History lets us audit past Q&A groundedness and delete documents cleanly from both SQLite and the vector store, completing the full RAG workflow." |
