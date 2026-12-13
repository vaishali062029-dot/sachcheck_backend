# SachCheck AI — Backend Deployment (Render)

FastAPI service. Entry point `app.main:app`. Health check `GET /api/health`.

## 1. MongoDB Atlas

1. Create a free M0 cluster (region closest to Singapore for lowest latency).
2. Database Access -> add a user with **Read and write to any database**.
3. Network Access -> Render does not publish static egress IPs on the free and
   starter plans, so allow `0.0.0.0/0`. The connection string itself is the
   credential; keep it only in Render's environment variables.
4. Copy the `mongodb+srv://...` string. Database name: `sachcheck`.

Without `MONGODB_URI` the API falls back to a JSON file on Render's **ephemeral**
disk — every investigation is lost on restart or spin-down. Always set it.

## 2. Create the Render service

Blueprint (recommended): New -> Blueprint -> connect
`vaishali062029-dot/sachcheck_backend` -> Render reads `render.yaml`.

Or configure manually:

| Setting | Value |
| --- | --- |
| Runtime | Python 3 |
| Build command | `pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt` |
| Start command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/api/health` |
| Python version | `3.12.10` (`PYTHON_VERSION`, also pinned in `.python-version`) |

## 3. Environment variables

Set these as secrets in the Render dashboard (they are `sync: false` in
`render.yaml`, so Render prompts for them and never stores them in git):

- `GEMINI_API_KEY` — https://aistudio.google.com/apikey
- `FACTCHECK_API_KEY` — Google Cloud, with "Fact Check Tools API" enabled
- `TAVILY_API_KEY` — https://app.tavily.com
- `MONGODB_URI` — from step 1
- `WIKIMEDIA_CONTACT` — a contact URL or email (Wikimedia User-Agent policy)

Non-secret values are already declared in `render.yaml`. Confirm
`CORS_ORIGINS=https://sachcheck.tech,https://www.sachcheck.tech`.

## 4. Resource sizing — semantic ranking

`plan: free` and `0.5c-512mb` both provide 512 MB RAM. The multilingual
embedding model needs ~800 MB - 1 GB resident, so it cannot load there and
`render.yaml` ships with `ENABLE_EMBEDDINGS=false`.

Unaffected on the free plan: Gemini claim mining and verdicts, Gemini-vision
screenshot OCR, Google Fact Check Tools, Tavily, Google News RSS, Wikipedia,
MongoDB Atlas persistence, Markdown reports, and English/Hindi/Hinglish
detection (pure regex, no model).

Degraded: evidence relevance ranking and near-duplicate detection use lexical
overlap. `GET /api/health` reports this as
`Semantic ranking: skipped — Disabled by configuration`.

To enable full semantic ranking: set `plan: 1c-2g`, `ENABLE_EMBEDDINGS=true`,
and switch `buildCommand` to the ML variant commented in `render.yaml` (it
installs PyTorch from the CPU-only index; the default PyPI wheel pulls
multi-GB CUDA libraries). Expect a slower first boot while the ~470 MB model
downloads, and note that the free plan has no persistent disk, so the model is
re-downloaded after every spin-down.

## 5. Free-plan behaviour

Spins down after 15 minutes idle; the next request takes about a minute to
wake. In-flight investigations do not survive a spin-down — the app's lifespan
handler marks interrupted jobs as failed with a retry message rather than
leaving them stuck as "running".

## 6. Verify

    curl https://<service>.onrender.com/api/health

Expect `"status":"ok"` and an `integrations` array whose entries report the live
state of each provider.
