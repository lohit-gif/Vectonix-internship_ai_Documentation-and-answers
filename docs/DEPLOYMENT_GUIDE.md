# Cloud Deployment Guide (Render & Railway)

## Important Cloud Filesystem Considerations

Cloud containers use **ephemeral root filesystems** by default—any files saved to local `./data/` inside the container are wiped whenever the service restarts or redeploys. To preserve uploaded document metadata (`metadata.db`) and vector embeddings (`chroma_db/`) across restarts:
1. Mount a **Persistent Disk** (Render) or **Volume** (Railway) at `/data`.
2. Point `CHROMA_PERSIST_DIR=/data/chroma_db` and `SQLITE_DB_PATH=/data/metadata.db` to that persistent mount.
3. On startup, `app.py` (`get_pipeline()`) automatically warms up the vector index from SQLite and falls back cleanly to a temporary writable directory if a persistent mount is not yet attached.

---

## Primary Deployment: Render

### A. Upload the Project to GitHub
```bash
git init
git add .
git commit -m "Complete AI Document Summarizer & Question Answering Tool (Milestones 1-4)"
git branch -M main
git remote add origin https://github.com/<your-username>/ai-document-summarizer-qa.git
git push -u origin main
```
*(Verify `.env` and `data/` are excluded by `.gitignore` so no API keys or local test databases are pushed.)*

### B. Connect GitHub to Render
1. Log in to [Render](https://render.com) and click **New +** → **Web Service** (or **Blueprint** to auto-import `render.yaml`).
2. Authorize GitHub and select your `ai-document-summarizer-qa` repository.

### C. Configure Build & Start Commands
- **Runtime:** Python 3 (`3.12.7`) or Docker (using the included `Dockerfile`)
- **Build Command:**
  ```bash
  pip install --upgrade pip && pip install -r requirements.txt
  ```
- **Start Command:**
  ```bash
  streamlit run app.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
  ```
- **Health Check Path:** `/_stcore/health`

### D. Set Environment Variables
In Render Dashboard → **Environment**:
- `PYTHON_VERSION` = `3.12.7`
- `VECTOR_STORE_BACKEND` = `auto` (selects ChromaDB automatically when installed)
- `CHROMA_PERSIST_DIR` = `/data/chroma_db`
- `SQLITE_DB_PATH` = `/data/metadata.db`
- `MAX_FILE_SIZE_MB` = `50`
- `LLM_PROVIDER` = `auto`
- `OPENAI_API_KEY` = *(optional secret; leave unset to use offline extractive mode)*

### E. Configure Persistent Storage
1. In Render Dashboard → **Disks** → **Add Disk** (included automatically if deploying via `render.yaml` on a Starter/paid plan).
2. Set **Mount Path** to `/data` and **Size** to `1 GB` (or larger for heavy PDF collections).

### F. Deploy the Application
1. Click **Create Web Service** (or **Apply** on Blueprint).
2. Watch the build logs until `pip install -r requirements.txt` completes and Streamlit logs `You can now view your Streamlit app in your browser`.

### G. Testing the Public URL
1. Check health endpoint: `https://<your-render-app>.onrender.com/_stcore/health` (returns `ok`).
2. Open `https://<your-render-app>.onrender.com`, upload a multi-page PDF, generate an Executive Summary & Key Takeaways, ask a question, inspect Citation Viewer, and test an unsupported question refusal.

---

## Alternative Deployment: Railway

1. Push the repository to GitHub (Step A above).
2. Log in to [Railway](https://railway.app) → **New Project** → **Deploy from GitHub repo**.
3. Railway detects `railway.json` and `Procfile` automatically (`streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`).
4. **Add Persistent Volume:** Right-click service → **Add Volume** → Mount Path `/data`.
5. **Set Variables:**
   - `CHROMA_PERSIST_DIR=/data/chroma_db`
   - `SQLITE_DB_PATH=/data/metadata.db`
   - `VECTOR_STORE_BACKEND=auto`
   - `LLM_PROVIDER=auto`
   - *(Optional)* `OPENAI_API_KEY=<your-key>`
6. Click **Generate Domain** under **Settings → Networking** to obtain your public `https://<app>.up.railway.app` URL.
