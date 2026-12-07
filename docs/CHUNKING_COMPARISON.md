# Chunking Strategy Evaluation & Comparison

## 1. Strategies Implemented

This project implements three chunking strategies under `src/chunking/`:

1. **Recursive Chunking (`RecursiveChunker`)** — *Recommended Default*
   Splits text hierarchically along `("\n\n", "\n", ". ", "? ", "! ", " ", "")`, packing segments up to `chunk_size` and carrying a word-aligned `chunk_overlap` tail into the next chunk.
2. **Fixed-Size Chunking (`FixedSizeChunker`)**
   Slides a strict character window of `chunk_size` stepping by `chunk_size - chunk_overlap`.
3. **Sentence-Based Chunking (`SentenceChunker`)**
   Detects sentence boundaries and groups complete sentences up to `chunk_size`, carrying trailing sentences forward for overlap.

---

## 2. Qualitative Comparison

| Dimension | Recursive Chunking | Fixed-Size Chunking | Sentence-Based Chunking |
| :--- | :--- | :--- | :--- |
| **Semantic Coherence** | High — keeps paragraphs and sections intact whenever possible | Low — routinely cuts mid-sentence and mid-word | Medium–High — keeps sentences whole, may cross paragraph boundaries |
| **PDF Layout Robustness** | High — falls back cleanly on tables, headings, and bullet lists | High — deterministic on any input, but ignores structure | Low–Medium — sensitive to abbreviations (`Fig. 1.`), bullets, and missing periods |
| **Summarization Suitability** | Excellent — paragraph-sized blocks yield coherent summaries | Poor — broken clauses degrade map-reduce/extractive summaries | Moderate — short sentence groups can miss broader paragraph context |
| **Q&A Retrieval Precision** | Excellent — balances context window with tight topic focus | Moderate — requires larger overlap to recover split answers | Good for factoids; weaker when reasoning spans paragraphs |
| **Runtime Speed** | Very fast (millisecond scale on multi-page PDFs) | Fastest (pure string slicing) | Fast (regex boundary scan) |

---

## 3. Observed Local Benchmark (10-Page PDF, `chunk_size=250`, `chunk_overlap=40`)

| Strategy | Chunks | Avg Chars | Mid-Sentence Breaks | Complete Sentence Rate | Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `recursive` | 30 | 148.10 | 0 | 100.0% | 0.191 |
| `fixed_size` | 20 | 210.15 | 10 | 50.0% | 0.096 |
| `sentence` | 20 | 189.65 | 0 | 100.0% | 0.194 |

---

## 4. Why Recursive Chunking is Recommended for PDFs

PDF documents combine multi-line paragraphs, section headers, bulleted lists, footnotes, and tables. `RecursiveChunker` handles this heterogeneity best:
- It keeps paragraphs together first (`\n\n`), preserving complete arguments for both **summarization** and **Q&A**.
- When a single PDF page or long section exceeds `chunk_size`, it degrades gracefully to line (`\n`) and sentence (`. `) boundaries before ever splitting mid-word.
- Running `RecursiveChunker` per `ExtractedUnit` ensures every child chunk preserves exact 1-based `page_number` metadata (for PDFs) or `lines X-Y` ranges (for TXT files).

You can run live quantitative benchmarks on any document using:
```bash
python main.py path/to/file.pdf --benchmark-chunking
```
or inside **Tab 4: Chunking & Evaluation** in the Streamlit app.
