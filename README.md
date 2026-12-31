# Discharge desk

A single-host, multi-user research app for **one discharge summary per JPEG or PNG**. It uses the 500 synthetic discharge pages from [Noisy Medical Document Images](https://huggingface.co/datasets/hmnshudhmn24/noisy-medical-document-images-ocr). The sample importer fetches only the requested image. The ground-truth CSV is excluded from inference.

## Sign in and manage access

Sign in at [Discharge desk](http://127.0.0.1:8501) with the contents of your personal key file. The initial administrator key is in `data/admin.key`. Keep it private. The admin can review all documents and query all approved records. Existing records from before authentication belong to admin. Each reviewer can submit, see, retry and approve their own records and ask general MedGuide questions. Give each person a distinct account. A name identifies the same owner even after revocation, so never reassign it.

```powershell
.\.venv\Scripts\python.exe access.py create alice
.\.venv\Scripts\python.exe access.py rotate alice
.\.venv\Scripts\python.exe access.py revoke alice
```

Run one operation at a time. Creation and rotation write a random key in data/<name>.key. Deliver it privately, then remove the plaintext copy after saving it in a password manager. The registry checks a digest on each API request. Rotation invalidates the previous key. The separate sql-service.key authenticates the API to the SQL launcher.

## Load and queue behavior

The API accepts `Authorization: Bearer <personal key>`. New uploads, imports and retries return HTTP 202. Poll the Location URL every three seconds until status is ready, approved or failed. Check warnings for partial drafts. Include the current revision when approving. HTTP 409 means refresh the record. HTTP 429 means back off. GET /documents supports limit (1–100) and offset.

One API process starts two extraction threads. Each has a dedicated OCR instance and reuses its Ollama connection. SQLite WAL in data/records/queue.sqlite stores the indexed queue, ownership, revision and submit/retry/approval events. Interrupted jobs resume on restart. Keep this directory on local disk. Back up the entire data directory, including the index, consistently with PostgreSQL. Loss of the index loses reviewer ownership.

Tune EXTRACTION_WORKERS (1–8), QUEUE_LIMIT (64) and USER_QUEUE_LIMIT (8) in .env and restart the API. Limits include running jobs. Each account gets 30 POSTs and 360 reads per minute. At most four agent questions and four sample downloads run concurrently. Size workers against available RAM and Ollama throughput. Run one API process per installation for consistent limits.

## Run on this Windows machine

From the discharge_agent directory, run the following in PowerShell. Use separate terminals for the three long-running services. Skip commands for services already running.

```powershell
.\.venv\Scripts\python.exe local_db.py start
.\.venv\Scripts\python.exe storage.py
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8002 --no-access-log --limit-concurrency 160
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run desk.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 12 --browser.gatherUsageStats false
```

```powershell
.\.venv\Scripts\python.exe run_sql_agent.py "C:/Users/meisa/Desktop/Code/ML/Agent_AI/Youtube/Complete-Agentic-AI-Course-main/postgres-database-agent"
```

Start Ollama with the configured model available locally. Select sample 2 and **Import from Hugging Face**, or upload an image up to 12 MiB and 20 megapixels. Compare the fields to the page and edit them before approving. Leave unknown dates blank. For bills or unreadable uploads, leave the record unapproved. **Retry extraction** replaces the unapproved draft. For a batch, run `.venv\Scripts\python.exe import_samples.py 2 10` with the API running. Numbers are inclusive from 1 through 500.

## How data flows

1. OpenCV and Pillow normalize the page. RapidOCR runs bundled PP-OCR models offline by default. To use the native PaddleOCR engine install requirements-paddle.txt and set OCR_BACKEND=paddleocr in .env. The first native run can download model weights.
2. The LangGraph supervisor calls Ollama on 127.0.0.1:11434. Qwen chooses extraction, contrast correction with another OCR pass, vision transcription, or review. Each tool runs at most once per attempt. QWEN_MODEL defaults to qwen3.8:latest on this machine. VISION_MODEL can name a separate local Qwen-VL model. Failed tools leave a draft for review.
3. Pydantic checks field types and date ordering. The app flags missing or mismatched identifiers, codes and medication lines. Compare every field manually. The OCR score describes recognition confidence only. Signature time and encounter dates are separate.
4. An owner-scoped SHA-256 digest identifies each page. Local data lives in data/records/<hash>/ as original, transcript.txt, draft.json and, after approval, approved.json. Byte-identical uploads by the same account reuse the record. Cross-account duplicates and different photos of the same encounter need manual duplicate checking.
5. Approval inserts one row into medical.discharge_summaries and one row per medication line into medical.discharge_medications, joined on document_id. Both writes use one transaction. Reviewed fields are available as columns and reviewed_json. The original machine transcript is separate. Identical retries repair an interrupted local export. Conflicting replacements are rejected.

## Existing agents

- [Postgres Agentic SQL](https://github.com/mghasemi19/Postgres-Agentic-SQL) reads physical tables via SQLAlchemy inspection. The launcher uses the checkout's src/db_agent/api.py with per-process settings for local Qwen and the dedicated reader. In **Ask an agent**, choose Postgres Agentic SQL and ask “Which diagnosis codes appear in the discharge summaries?” or “List the medication instructions for MRN-3920184.” The desk calls POST /v1/query and displays the returned answer, SQL and rows. To use a separately managed instance, configure SQL_AGENT_URL and copy the two entries from sql-agent.env into that instance's environment.
- [MedGuide](https://github.com/mghasemi19/Medical-Chatbot-Multimodel-ChromaDB) runs separately on port 8000 using its own book ingestion, ChromaDB and OpenAI configuration. Set MEDGUIDE_URL and MEDGUIDE_TOKEN if needed. The desk calls POST /api/chat with the typed question, optional bearer token and conversation ID. The chatbot may use external providers. Keep its questions general. No discharge documents are automatically added to the book collection or sent to MedGuide.

## Fresh installation

Install Python 3.12, uv, Ollama with local vision-capable Qwen weights, and PostgreSQL 18. Set PG_BIN if the PostgreSQL binaries are outside the default Windows location. Change the SQL checkout path above to your local path.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements-sql.txt
.\.venv\Scripts\python.exe local_db.py init
.\.venv\Scripts\python.exe access.py create admin
.\.venv\Scripts\python.exe storage.py
.\.venv\Scripts\python.exe -m pytest -q test_app.py
```

Run init once. The dedicated cluster listens on 127.0.0.1:55438. Stop it with `python local_db.py stop`. Keep .env, sql-agent.env and data/ private. These include passwords, plaintext records and database files. For an existing PostgreSQL server provision a writer with schema creation privileges and a discharge_reader role, then set DISCHARGE_DATABASE_URL in .env and DATABASE_URL in sql-agent.env to the corresponding postgresql+psycopg URLs. Run storage.py before starting the API.

Use synthetic data. The services bind to loopback. For remote users, terminate TLS at an authenticated reverse proxy with WebSocket support and request limits, exposing only the desk. Restrict filesystem access to the service account and use encrypted storage and backups. The app stores plaintext files and database rows. Anyone with filesystem access to credentials can bypass the application roles. An external SQL service must enforce the same service key and read-only database role.

