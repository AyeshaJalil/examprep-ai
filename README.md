# ExamPrep AI

A PDF-grounded study assistant with interactive MCQs, original exam practice, and an AI tutor. Intended as a deployable prototype, not an official Cambridge or Edexcel product.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository `examprep-ai` (public for a shareable demo). Upload `app.py` and `requirements.txt` to its root and commit. You can also upload this README. Never upload keys or copyrighted books.
2. Open https://share.streamlit.io/ and sign in with GitHub. Choose Create app / deploy from an existing repository.
3. Select your repository, branch `main`, and main file `app.py`. Choose Python 3.11 in Advanced settings.
4. Get a Groq API key at https://console.groq.com/keys. Prefer bringing your own key in the app sidebar for a public demo (avoids sharing your quota). Alternatively, for your own controlled testing, set `GROQ_API_KEY = "your-key"` in Advanced settings → Secrets. Do not enable a shared key for unrestricted public access.
5. Deploy. Inspect build logs if any dependency fails. The first indexing request downloads the local embedding model.
6. Test with a short, text-based PDF you own or have permission to use. Upload, consent, prepare, generate a 3-question quiz, submit, verify answers against source pages. Test tutor and practice modes. Open in another browser session to confirm data isolation.

## Local setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Paste a Groq key into the sidebar. Model ID defaults to `openai/gpt-oss-20b`; change it if your account lacks access. Model list: https://console.groq.com/docs/models

## Architecture

PDF → PyMuPDF text extraction per page → overlapping word chunks → FastEmbed (BGE small, CPU) → normalized FAISS vectors → topic retrieval → Groq chat completion → quiz validation/scoring or study output.

Only embedding-model weights are globally cached. Chunks, index and results are held in Streamlit session memory. No persistent user storage, login or shared document library. PDF page citations refer to file page numbers, not printed page labels. Selected text excerpts are sent to Groq; do not upload sensitive material.

## Limits / next steps

- Up to 3 PDFs, 20 MB and 150 pages total, 750 chunks. Scanned and diagram-heavy documents require OCR / multimodal support, not included.
- Retrieval is semantic top-k, not syllabus-aware; citations and generated answers need human verification. Questions and marks are not official.
- Public free hosting has CPU, memory and sleep limits. Bring-your-own API key avoids a shared quota; Groq limits still apply.
- To scale: add authenticated users, per-user persistent vector storage, background ingestion, rate limits, curriculum metadata, OCR, evaluation and monitoring. Do not store or publish textbook material without permission.
- Dependency ranges are chosen for Python 3.11; lock exact versions after a successful cloud build. Live API and hosted deployment must be tested with a real key and network access.
