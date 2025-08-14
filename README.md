StudyMate — AI-Powered Academic Assistant
========================================

Upload PDFs, ask questions in natural language, and get concise answers with citations. StudyMate extracts content, builds semantic search over chunked pages using FAISS + SentenceTransformers, and generates answers with either IBM Watsonx Mixtral-8x7B-Instruct or a local CPU model (FLAN-T5) — no external keys required for local mode.

Project Structure
-----------------

```
StudyMate/
├── app.py
├── requirements.txt
├── README.md
├── utils/
│   ├── pdf_processor.py
│   ├── embeddings.py
│   └── llm_query.py
├── data/
│   └── uploaded_pdfs/
└── templates/
    └── custom_ui.py
```

Prerequisites
-------------
- Python 3.9–3.11 recommended
- Optional: IBM Cloud account for Watsonx.ai (only if using the Watsonx backend)

Setup
-----
1. Create and activate a virtual environment.

   Windows PowerShell:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies.
   ```powershell
   pip install -r requirements.txt
   ```

   Notes for Windows:
   - The `faiss-cpu` wheel should install automatically on modern Python versions. If you hit issues, upgrade pip and try again:
     ```powershell
     python -m pip install --upgrade pip
     pip install --no-cache-dir faiss-cpu
     ```

3a. To use IBM Watsonx (optional), set credentials as environment variables (replace placeholders):
   ```powershell
   setx WATSONX_API_KEY "<your_api_key>"
   setx WATSONX_URL "https://us-south.ml.cloud.ibm.com"  # or your region
   setx WATSONX_PROJECT_ID "<your_project_id>"            # or use WATSONX_SPACE_ID
   ```
   Restart your terminal after `setx` so variables take effect.

3b. To use Local CPU mode (no keys needed), just skip step 3a.

4. Run the app.
   ```powershell
   streamlit run app.py
   ```

Usage
-----
1. Upload one or more PDFs.
2. Click "Process documents" to extract text, chunk, and index.
3. Ask a question. The app retrieves the most relevant chunks and queries Mixtral to generate a contextual answer with citations.

Configuration
-------------
- Sidebar lets you choose embedding model, chunk size/overlap, Top-K retrieval, and the answering backend.
- Backends:
  - IBM Watsonx: uses `mistralai/mixtral-8x7b-instruct-v01` (requires credentials)
  - Local (CPU): uses `google/flan-t5-base` by default; `google/flan-t5-small` is faster on low-spec machines
  - Auto: uses Watsonx if credentials are present, otherwise falls back to Local
  
Notes: The first Local run downloads the model; subsequent runs use the local cache.

Troubleshooting
---------------
- Model errors or missing credentials: ensure `WATSONX_API_KEY`, `WATSONX_URL`, and either `WATSONX_PROJECT_ID` or `WATSONX_SPACE_ID` are set.
- PDF extraction issues: verify the file opens locally; scanned images without OCR will produce little to no text.
- Embeddings/FAISS import errors: make sure `faiss-cpu` and `sentence-transformers` are installed; updating pip often helps.

Using a .env file for your Hugging Face token
--------------------------------------------
1. Create a file named `.env` in the project root (same folder as `app.py`).
2. Add your token:
   ```
   HUGGINGFACE_API_TOKEN=hf_xxx_your_token_here
   ```
3. Restart the app. The app will read `.env` automatically if `python-dotenv` is installed (already in `requirements.txt`).
4. You can also paste the token in the app sidebar when using the Hugging Face backend.

Security & Privacy
------------------
- Uploaded PDFs are stored under `data/uploaded_pdfs/` locally on your machine.
- Do not upload sensitive data unless you trust your environment and IBM Cloud configuration.
- Never commit API tokens to a public repository. Use environment variables instead (e.g., `HUGGINGFACE_API_TOKEN`).

License
-------
MIT


