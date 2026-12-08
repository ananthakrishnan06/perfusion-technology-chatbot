# Decoupled Deployment Guide: Azure (Backend) + Vercel (Frontend)

This repository is pre-configured for a decoupled production architecture:
- **Backend API**: Hosted on **Microsoft Azure App Service** or **Azure Container Apps** (Python 3.12 / FastAPI).
- **Frontend UI**: Hosted on **Vercel** (`frontend/`) with seamless reverse proxy rewrites to your Azure backend.
- **Database**: **Neon Serverless PostgreSQL** (persistent conversation history & sessions).
- **Authentication**: **Supabase Auth** with Google OAuth 2.0.
- **Inference Engine**: **Groq API** (ultra-fast clinical reasoning & citation synthesis).

---

## Architecture Overview

```
                      ┌──────────────────────────────────────────────┐
                      │                End User                      │
                      └──────────────────────┬───────────────────────┘
                                             │
                          https://<your-app>.vercel.app
                                             │
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │              Vercel Frontend                 │
                      │  - Static clinical UI (HTML / Tailwind / JS) │
                      │  - vercel.json reverse proxy for /api/*      │
                      └──────────────────────┬───────────────────────┘
                                             │  (Reverse Proxy / Direct CORS)
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │            Azure App Service                 │
                      │  - FastAPI / Uvicorn (port dynamic / 8000)   │
                      │  - Hybrid BM25 + FAISS Vector Engine         │
                      │  - Rate Limiting + OWASP Defense Headers     │
                      └──────────────┬──────────────────┬────────────┘
                                     │                  │
                                     ▼                  ▼
                       ┌──────────────────────┐  ┌─────────────────────┐
                       │    Neon Postgres     │  │      Groq API       │
                       │  (Conversation Logs) │  │  (RAG LLM Engine)   │
                       └──────────────────────┘  └─────────────────────┘
```

---

## Part 1: Deploy Backend to Microsoft Azure

### Option A: Azure App Service (Code Deployment via GitHub Actions or Git)
1. In the **Azure Portal**, click **Create a resource** &rarr; **Web App**.
2. Configure App Details:
   - **Name**: e.g., `perfusion-backend` (creates `perfusion-backend.azurewebsites.net`).
   - **Publish**: `Code`
   - **Runtime stack**: `Python 3.12`
   - **Operating System**: `Linux`
   - **Pricing Plan**: `Basic B1` or `Free F1` (for evaluation).
3. Under **Settings** &rarr; **Configuration** &rarr; **General settings**:
   - **Startup Command**: `sh startup.sh` (or `python -m uvicorn main:app --host 0.0.0.0 --port 8000`)
4. Under **Settings** &rarr; **Environment variables** (Application settings), add your production secrets:
   | Variable | Value / Description |
   | :--- | :--- |
   | `GROQ_API_KEY` | Your Groq Cloud API key (`gsk_...`) |
   | `GROQ_MODEL` | `llama-3.3-70b-versatile` or `qwen/qwen3.8-27b` |
   | `DATABASE_URL` | Neon PostgreSQL connection string (`postgresql://...`) |
   | `SUPABASE_URL` | `https://vpwrrtpotyprdxcevelr.supabase.co` |
   | `SUPABASE_ANON_KEY` | Your Supabase publishable/anon key |
   | `SUPABASE_SERVICE_ROLE_KEY`| Your Supabase service role key |
   | `GOOGLE_CLIENT_ID` | Your Google OAuth Web Client ID |
   | `GOOGLE_CLIENT_SECRET` | Your Google OAuth Web Client Secret |
   | `CORS_ORIGINS` | `https://<your-vercel-app>.vercel.app,http://localhost:3000` |
   | `WEBSITES_PORT` | `8000` |
5. Connect your GitHub repository (`ananthakrishnan06/perfusion-technology-cahtbot`) in **Deployment Center** to enable automatic continuous deployment on push to `main`.
6. Verify your Azure backend:
   Open `https://<your-azure-app>.azurewebsites.net/health` in your browser. It should return:
   ```json
   {"status":"ok","service":"PerfusionGPT","version":"1.0.0"}
   ```

---

### Option B: Azure Container Apps / Docker Deployment (Recommended)
1. Provision an Azure Resource Group, Azure Container Registry (ACR), and Container App (using Azure Cloud Shell or `az` CLI):
   ```bash
   az group create --name perfusion-rg --location eastus
   az acr create --resource-group perfusion-rg --name perfusionacr --sku Basic --admin-enabled true
   az containerapp up \
     --name perfusion-backend \
     --resource-group perfusion-rg \
     --location eastus \
     --environment perfusion-env \
     --source . \
     --target-port 8080 \
     --ingress external
   ```
   > **Note**: `Dockerfile` exposes port `8080` and runs `uvicorn` with `--proxy-headers`. Allocate at least **1.0 vCPU / 2.0 GiB RAM** for FAISS + ONNX embeddings (`BAAI/bge-small-en-v1.5`).
2. Add the environment variables from Option A (omit `WEBSITES_PORT`) in **Azure Container App &rarr; Settings &rarr; Containers &rarr; Environment variables**.
3. **Automated CI/CD (GitHub Actions)**:
   This repo includes [`.github/workflows/deploy-azure-container-apps.yml`](.github/workflows/deploy-azure-container-apps.yml). To enable automatic deploys on push to `main`, add these **Repository Secrets** in GitHub (**Settings &rarr; Secrets and variables &rarr; Actions**):
   - `AZURE_CREDENTIALS`: JSON output from `az ad sp create-for-rbac --name "perfusion-gh-deploy" --role contributor --scopes /subscriptions/<SUBSCRIPTION_ID>/resourceGroups/perfusion-rg --sdk-auth`
   - `AZURE_ACR_NAME`: e.g. `perfusionacr`
   - `AZURE_CONTAINER_APP_NAME`: e.g. `perfusion-backend`
   - `AZURE_RESOURCE_GROUP`: e.g. `perfusion-rg`

---

## Part 2: Deploy Frontend to Vercel

1. Log in to [Vercel](https://vercel.com) and click **Add New** &rarr; **Project**.
2. Import the repository: `ananthakrishnan06/perfusion-technology-cahtbot`.
3. In the project configure screen:
   - **Framework Preset**: Select `Other`.
   - **Root Directory**: Click edit and select `frontend` (or leave blank if deploying whole repo).
4. **Update Azure Backend URL in `vercel.json`**:
   Before or after deploying, update `frontend/vercel.json` (and root `vercel.json`) with your real Azure URL:
   ```json
   {
     "rewrites": [
       {
         "source": "/api/:path*",
         "destination": "https://<your-azure-app>.azurewebsites.net/api/:path*"
       },
       {
         "source": "/health",
         "destination": "https://<your-azure-app>.azurewebsites.net/health"
       }
     ]
   }
   ```
5. Click **Deploy**. Vercel will provision your site in seconds:
   e.g. `https://perfusion-ai.vercel.app`

---

## Part 3: Synchronize Supabase & Google Cloud OAuth

Once your Vercel URL is live (e.g. `https://perfusion-ai.vercel.app`), update the OAuth redirect whitelist:

### 1. In Supabase Dashboard
1. Go to **Authentication** &rarr; **URL Configuration**.
2. Set **Site URL** to:
   ```
   https://<your-vercel-app>.vercel.app
   ```
3. In **Redirect URLs**, add:
   ```
   https://<your-vercel-app>.vercel.app/**
   http://127.0.0.1:8000/**
   http://localhost:8000/**
   ```
4. Click **Save**.

### 2. In Google Cloud Console
1. Go to **APIs & Services** &rarr; **Credentials**.
2. Edit your **OAuth 2.0 Web Client ID**.
3. Under **Authorized JavaScript origins**, add:
   ```
   https://<your-vercel-app>.vercel.app
   http://127.0.0.1:8000
   ```
4. Under **Authorized redirect URIs**, verify you have:
   ```
   https://vpwrrtpotyprdxcevelr.supabase.co/auth/v1/callback
   ```
5. Click **Save**.

### 3. Persistent browser sessions

- Keep the frontend on its Vercel origin and route `/api/*` through the Vercel rewrite to Azure. The access and refresh cookies are host-only, `HttpOnly`, `Secure` on HTTPS, and scoped to the API paths; they are not shared between the Vercel and Azure hostnames.
- In Azure, set `FRONTEND_URL` to the exact public Vercel origin and include that origin in `CORS_ORIGINS` if the frontend makes direct requests. Keep `SUPABASE_URL` and `SUPABASE_ANON_KEY` configured. Use a stable, random `SECRET_KEY` for signed local sessions.
- The default browser session limit is 30 days. If an existing `session_minutes` value was saved in admin settings, that value still controls the session lifetime. Set it to `43200` only if a 30-day policy is intended. Supabase session time limits and revoked sessions can end a login sooner.
- After deployment, verify Google sign-in, page refresh, browser restart, expired access token recovery, logout, and user-specific chat history on the public Vercel domain.

### 4. Production recovery after the December 2026 audit

- Rotate the previously disclosed `SECRET_KEY` to a new random value of at least 32 characters. Store it as an Azure Container Apps secret and reference it from the `SECRET_KEY` environment variable. Coordinate the rotation before deploying code that rejects short signing keys. Existing locally signed sessions will need to sign in again; Supabase Google sessions use their own provider tokens.
- Keep the admin setting `primary_llm` on `gemini`. Replace the rejected `GROQ_API_KEY` with a valid Groq key so Groq can serve as the secondary provider. `GROQ_BACKUP_API_KEY` is optional and requires a separate valid Groq credential.
- Four legacy PDFs are indexed but their original bytes are missing from durable storage. From a trusted machine that has the original `pdfs/` files and `DATABASE_URL`, run `python -m scripts.backfill_legacy_pdfs` to inspect the dry-run plan. Use `--apply` only after checking the names, hashes, storage space, and intended records. Restart the Container App after the backfill so the originals are restored into its local document directory.

---

## Verification Checklist

- [ ] Azure backend responds with HTTP 200 on `https://<azure-app>.azurewebsites.net/health`
- [ ] Vercel frontend loads cleanly with medical illustration theme on `https://<vercel-app>.vercel.app`
- [ ] Clicking "Sign in with Google" authenticates and returns user profile
- [ ] Asking a clinical perfusion question streams grounded answers with citations
- [ ] Knowledge Library displays indexed textbooks
- [ ] Past conversations persist across refreshes via Neon PostgreSQL

