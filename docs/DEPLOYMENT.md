# Deployment Guide

Hosts the NFL Fantasy Intelligence website 24/7 without running anything on your Mac.

## Architecture

```
Vercel (free)              Render (free → $7/mo)
Next.js frontend    ←→     FastAPI backend
     ↕                          ↕
browser users          persistent disk (/app/data)
                               ↕
                     parquet files (uploaded once)
```

**Cost estimate:**
| Tier | Frontend | Backend | Storage | Monthly |
|------|----------|---------|---------|---------|
| Free | Vercel free | Render free (spins down) | 0 GB disk | $0 |
| Always-on | Vercel free | Render Starter ($7) | 10 GB disk | $7 |

Render free tier spins down after 15 min of inactivity (30-sec cold start). Starter keeps it warm.

---

## Step 1: Deploy the API to Render

1. Go to [render.com](https://render.com) → New → Web Service
2. Connect your GitHub repo (`nfl-fantasy-intelligence`)
3. Settings:
   - **Runtime:** Docker
   - **Dockerfile path:** `./Dockerfile.api`
   - **Region:** Oregon (US West)
   - **Plan:** Free (or Starter for always-on)
4. Add environment variables in the Render dashboard:
   ```
   DATA_DIR=/app/data
   REPORTS_DIR=/app/reports
   CORS_ORIGINS=https://your-app.vercel.app
   ```
5. Add a **Disk** (Starter plan only):
   - Mount path: `/app/data`
   - Size: 10 GB
6. Deploy. Note the URL: `https://nfl-intelligence-api.onrender.com`

### Upload your data to Render

After first deploy, SSH into the service (Starter plan):
```bash
./scripts/upload_data_to_render.sh srv-YOURSERVICE.ssh.render.com
```

This rsyncs `data/processed/*.parquet` to `/app/data/processed/` on Render.

---

## Step 2: Deploy the frontend to Vercel

1. Go to [vercel.com](https://vercel.com) → New Project → Import your GitHub repo
2. **Root Directory:** `web`
3. **Framework preset:** Next.js (auto-detected)
4. Add environment variable:
   ```
   NEXT_PUBLIC_API_URL=https://nfl-intelligence-api.onrender.com
   ```
5. Deploy. Vercel gives you `https://nfl-fantasy-intelligence.vercel.app`

### Auto-deploy

Both services auto-deploy on `git push origin main` via GitHub integration.

---

## Step 3: Update CORS on Render

After getting your Vercel URL, update Render env var:
```
CORS_ORIGINS=https://nfl-fantasy-intelligence.vercel.app
```

Render redeploys automatically.

---

## Local development (unchanged)

```bash
# Terminal 1 — API
uv run uvicorn nfl_intelligence.api.app:app --reload --port 8000

# Terminal 2 — Frontend
cd web && npm run dev

# Terminal 3 — Streamlit (optional research dashboard)
uv run streamlit run dashboard/app.py
```

---

## Data updates

Model training runs locally. After training, upload updated parquets:
```bash
./scripts/upload_data_to_render.sh srv-YOURSERVICE.ssh.render.com
```

The API reads directly from disk — no restart needed.

---

## Health check

```bash
curl https://nfl-intelligence-api.onrender.com/health
# {"status":"ok","version":"0.1.0"}
```

---

## What stays local (never deployed)

- Raw data downloads (nflverse parquet source files)
- Model training artifacts (`.pkl`, `.joblib`)
- Notebooks
- Streamlit dashboard
- API credentials / `.env` files
