# Project Setup and Run Guide

**Explainable AI-Powered Adaptive Learning Platform Using Learning Analytics and Large Language Models for Personalized Education**

> **Created and Built by Anand D**

This guide is written for a developer who has just cloned the repository and has **never run this project before**. Every command, path, and environment variable in this document is derived directly from the repository source — nothing is guessed or fabricated.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Layout](#2-repository-layout)
3. [Prerequisites](#3-prerequisites)
4. [Choose Your Setup Path](#4-choose-your-setup-path)
5. [Step A — Native (Local) Development Setup](#5-step-a--native-local-development-setup)
6. [Step B — Docker Compose Setup](#6-step-b--docker-compose-setup-recommended-for-reproducibility)
7. [Verifying the Installation](#7-verifying-the-installation)
8. [Environment Variable Reference](#8-environment-variable-reference)
9. [Generating Synthetic Demo Data](#9-generating-synthetic-demo-data)
10. [Running Tests](#10-running-tests)
11. [API Documentation](#11-api-documentation)
12. [Common Troubleshooting](#12-common-troubleshooting)
13. [Health and Observability Endpoints](#13-health--observability-endpoints)
14. [Research and Pilot Mode](#14-research--pilot-mode)
15. [CI/CD Pipeline](#15-cicd-pipeline)
16. [Important Warnings and Disclaimers](#16-important-warnings-and-disclaimers)

---

## 1. Project Overview

This is a full-stack, research-oriented platform for personalized education. It integrates:

| Component | Technology |
|---|---|
| Backend API | Python 3.11 · FastAPI · Uvicorn |
| Frontend | React 18 · TypeScript · Vite · Tailwind CSS |
| Database | PostgreSQL 15 |
| Vector Store | ChromaDB (persistent local) |
| ML Pipeline | scikit-learn · XGBoost · LightGBM · SHAP |
| LLM Integration | Google Gemini (primary) · OpenAI (optional) · Ollama (local fallback) |
| Knowledge Graph | NetworkX + PostgreSQL |
| Migrations | Alembic |
| Testing | pytest (backend) · vitest (frontend) |

**Current status:** Software and infrastructure are **complete**. Pilot readiness is **confirmed**. UAT, pilot execution, and research validation are **pending** (awaiting IRB approval and participant recruitment).

---

## 2. Repository Layout

```
Adaptive_Learning_LLMs/
├── .env.example            <- Template — copy to .env and fill in secrets
├── .github/workflows/      <- CI/CD (GitHub Actions)
├── backend/
│   ├── app/                <- FastAPI application source
│   │   ├── api/v1/         <- Route handlers (auth, events, adaptive, tutor, rag, ...)
│   │   ├── config.py       <- Pydantic-settings configuration object
│   │   ├── core/           <- Database engine, exceptions, logging
│   │   ├── ml/             <- ML training and prediction logic
│   │   ├── rag/            <- RAG ingestion and retrieval pipeline
│   │   ├── explainability/ <- SHAP/LIME explanation services
│   │   ├── knowledge_graph/<- Graph traversal and readiness logic
│   │   └── main.py         <- App factory + lifespan manager
│   ├── migrations/         <- Alembic migration scripts
│   ├── tests/              <- pytest test suite (api/, unit/, integration/)
│   ├── requirements.txt
│   ├── alembic.ini
│   └── Dockerfile
├── frontend/
│   ├── src/                <- React/TypeScript source
│   ├── package.json
│   ├── vite.config.ts      <- Dev server on :5173, proxies /api to :8000
│   └── Dockerfile
├── scripts/
│   └── generate_synthetic_data.py <- Demo data generator
├── data/                   <- Data storage (synthetic outputs, etc.)
├── models/                 <- Persisted ML model files
├── rag/                    <- ChromaDB vector store persistence
├── docs/                   <- Architecture, deployment, operations, research docs
├── research/               <- Research methodology and protocol files
├── notebooks/              <- Jupyter notebooks for exploration
└── docker-compose.yml      <- Multi-container orchestration
```

---

## 3. Prerequisites

Install all of the following before proceeding. Version numbers reflect what the project is built and tested against.

### Required

| Tool | Minimum Version | How to Verify |
|---|---|---|
| **Python** | 3.11 | `python --version` |
| **pip** | 23+ | `pip --version` |
| **Node.js** | 20 LTS | `node --version` |
| **npm** | 10+ | `npm --version` |
| **PostgreSQL** | 15 | `psql --version` |
| **Git** | any | `git --version` |

### Required for Docker path only

| Tool | Minimum Version | How to Verify |
|---|---|---|
| **Docker** | 24+ | `docker --version` |
| **Docker Compose** | v2 (bundled with Docker Desktop) | `docker compose version` |

### Optional (for local LLM / offline mode)

| Tool | Notes |
|---|---|
| **Ollama** | Required only if `LLM_PROVIDER=local`. Install from https://ollama.ai. Then: `ollama pull llama3.2` |

> **Windows users:** All commands below use forward-slash paths and bash syntax. If you are on PowerShell, replace `/` with `\` where needed, or use Git Bash / WSL.

---

## 4. Choose Your Setup Path

There are two ways to run this project:

| Path | Best for | Requires |
|---|---|---|
| **A — Native / Local** | Active development, debugging, IDE integration | Python + Node + PostgreSQL installed locally |
| **B — Docker Compose** | Quick start, reproducible environment, CI parity | Docker Desktop |

Both paths use the same `.env` configuration file.

---

## 5. Step A — Native (Local) Development Setup

### A1. Clone the Repository

```bash
git clone <your-repository-url>
cd Adaptive_Learning_LLMs
```

---

### A2. Configure Environment Variables

The project uses a single `.env` file loaded at startup. **This file must exist before you start any service.**

```bash
# Copy the template
cp .env.example .env
```

Now open `.env` in your editor and fill in the values marked `CHANGE_ME_`. At minimum you must set:

| Variable | What to set | How to generate |
|---|---|---|
| `SECRET_KEY` | 32-byte hex string | `python -c "import secrets; print(secrets.token_hex(32))"` |
| `JWT_SECRET_KEY` | 64-byte hex string | `python -c "import secrets; print(secrets.token_hex(64))"` |
| `POSTGRES_PASSWORD` | Strong password of your choice | — |
| `DATABASE_URL` | Must match the above credentials | See format below |
| `GOOGLE_API_KEY` | Your Google Gemini API key | https://aistudio.google.com |

**`DATABASE_URL` format:**
```
postgresql://alp_user:<YOUR_PASSWORD>@localhost:5432/adaptive_learning
```

> **Never commit `.env` to version control.** It is already listed in `.gitignore`.

**LLM Provider options** (`LLM_PROVIDER`):
- `google` — Uses Google Gemini (default; requires `GOOGLE_API_KEY`)
- `openai` — Uses OpenAI (requires `OPENAI_API_KEY`)
- `local` — Uses Ollama running locally (requires Ollama installed; no paid API key needed)

---

### A3. Start PostgreSQL

#### Option 1 — PostgreSQL installed natively

Create the database and user that match your `.env`:

```bash
# Connect as the postgres superuser
psql -U postgres

# Inside psql:
CREATE USER alp_user WITH PASSWORD 'your_strong_password';
CREATE DATABASE adaptive_learning OWNER alp_user;
GRANT ALL PRIVILEGES ON DATABASE adaptive_learning TO alp_user;
\q
```

#### Option 2 — PostgreSQL via Docker (database only)

If you do not have PostgreSQL installed locally but have Docker, run the database container only:

```bash
docker run -d \
  --name alp_postgres \
  -e POSTGRES_DB=adaptive_learning \
  -e POSTGRES_USER=alp_user \
  -e POSTGRES_PASSWORD=your_strong_password \
  -p 5432:5432 \
  postgres:15-alpine
```

> Make sure the credentials match exactly what you put in `.env`.

---

### A4. Set Up the Python Backend

It is **strongly recommended** to use a virtual environment to isolate dependencies.

```bash
# Navigate to the backend directory
cd backend

# Create a virtual environment
python -m venv .venv

# Activate it
# On Linux/macOS:
source .venv/bin/activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Windows (Git Bash):
source .venv/Scripts/activate

# Upgrade pip and install all dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

This installs the following key libraries (among others):

- `fastapi`, `uvicorn` — web framework and ASGI server
- `sqlalchemy`, `alembic`, `psycopg2-binary` — database ORM and migrations
- `chromadb` — vector store for RAG
- `scikit-learn`, `xgboost`, `lightgbm`, `shap` — ML and explainability
- `google-generativeai`, `openai` — LLM providers
- `pytest`, `pytest-asyncio` — testing framework

> On Windows, `psycopg2-binary` may require the Visual C++ Build Tools. If the install fails, install them from https://visualstudio.microsoft.com/visual-cpp-build-tools/ and retry.

---

### A5. Run Database Migrations

Alembic manages the database schema. Run migrations from the `backend/` directory with your virtual environment active.

```bash
# Make sure you are in the backend/ directory with .venv active
alembic upgrade head
```

This applies all migration scripts in `migrations/versions/` to bring the schema up to date.

**If there are no migration files yet** (the `migrations/versions/` directory is empty), generate the initial migration from the existing models:

```bash
alembic revision --autogenerate -m "initial_schema"
alembic upgrade head
```

> Alembic reads `DATABASE_URL` from the `.env` file (via `migrations/env.py`). Make sure `.env` is in the project root and correctly configured before running these commands.

---

### A6. Start the Backend Server

```bash
# Still inside backend/ with .venv active
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

You should see output like:

```
INFO:     Started server process [...]
INFO:     Waiting for application startup.
INFO:     Database connection verified
INFO:     FastAPI application created successfully
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

- `--reload` enables hot-reload on source file changes (development only)
- Backend is now accessible at **http://localhost:8000**

---

### A7. Set Up and Start the Frontend

Open a **new terminal** (keep the backend running).

```bash
# From the project root
cd frontend

# Install JavaScript dependencies
npm install

# Start the development server
npm run dev
```

You should see:

```
  VITE v5.x.x  ready in ... ms

  Local:   http://localhost:5173/
```

- Frontend is accessible at **http://localhost:5173**
- The Vite dev server automatically proxies all `/api` requests to `http://localhost:8000` — no manual CORS configuration is needed in development

---

## 6. Step B — Docker Compose Setup (Recommended for Reproducibility)

Docker Compose brings up all three services — PostgreSQL, Backend, and Frontend — with a single command.

### B1. Configure Environment Variables

Same as Step A2 above:

```bash
cp .env.example .env
# Edit .env and fill in CHANGE_ME_ values
```

> For Docker Compose, the `DATABASE_URL` in your `.env` should use `db` (the service name) instead of `localhost`:
> ```
> DATABASE_URL=postgresql://alp_user:<YOUR_PASSWORD>@db:5432/adaptive_learning
> ```
> The compose file already overrides this at the service level, but keeping it consistent avoids confusion.

### B2. Build and Start All Services

```bash
# From the project root
docker compose up --build
```

This will:
1. Pull `postgres:15-alpine` and start the database container (`alp_postgres`)
2. Build the backend image from `backend/Dockerfile` (installs Python deps)
3. Run `alembic upgrade head` then start `uvicorn` on port 8000 (`alp_backend`)
4. Build the frontend image from `frontend/Dockerfile` and serve Vite on port 5173 (`alp_frontend`)

> First build may take **5–10 minutes** as Docker downloads base images and compiles Python packages. Subsequent starts are much faster.

### B3. Verify Services Are Up

```bash
docker compose ps
```

All three services should show `running` or `healthy`.

### B4. Stop Services

```bash
# Stop without removing containers
docker compose stop

# Stop and remove containers (data volume preserved)
docker compose down

# Stop and remove containers AND data volume (full reset)
docker compose down -v
```

### B5. View Logs

```bash
# All services
docker compose logs -f

# Backend only
docker compose logs -f backend

# Database only
docker compose logs -f db
```

---

## 7. Verifying the Installation

After starting via either path, verify everything is working:

### Health Checks

```bash
# Liveness — is the FastAPI process alive?
curl http://localhost:8000/health/live
# Expected: {"status":"alive","version":"1.0.0"}

# Readiness — is the database connected?
curl http://localhost:8000/health/ready
# Expected: {"status":"ready","version":"1.0.0","database":true,"environment":"development"}
```

### Interactive API Documentation

Open your browser:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

> These are only available when `APP_ENV=development` (the default). They are disabled in production.

### Frontend

Open http://localhost:5173 in your browser. You should see the Adaptive Learning Platform login page.

---

## 8. Environment Variable Reference

The full template is in `.env.example`. The table below explains every group of variables.

### Application Core

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | Environment mode: `development` / `staging` / `production` |
| `APP_NAME` | `Adaptive Learning Platform` | Display name |
| `APP_VERSION` | `1.0.0` | Semantic version |
| `DEBUG` | `true` | Enable debug output |
| `SECRET_KEY` | *(must set)* | 32-byte hex secret for signing |

### Database (PostgreSQL)

| Variable | Default | Description |
|---|---|---|
| `POSTGRES_HOST` | `localhost` | Database hostname |
| `POSTGRES_PORT` | `5432` | Database port |
| `POSTGRES_DB` | `adaptive_learning` | Database name |
| `POSTGRES_USER` | `alp_user` | Database username |
| `POSTGRES_PASSWORD` | *(must set)* | Database password |
| `DATABASE_URL` | *(must set)* | Full PostgreSQL connection URL |

### JWT Authentication

| Variable | Default | Description |
|---|---|---|
| `JWT_SECRET_KEY` | *(must set)* | 64-byte hex secret for JWT signing |
| `JWT_ALGORITHM` | `HS256` | Signing algorithm |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Access token lifetime (minutes) |
| `JWT_REFRESH_TOKEN_EXPIRE_DAYS` | `7` | Refresh token lifetime (days) |

### LLM Provider

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `google` | Primary provider: `google` / `openai` / `local` |
| `GOOGLE_API_KEY` | *(must set if google)* | Google Gemini API key |
| `GOOGLE_MODEL` | `gemini-1.5-flash` | Gemini model name |
| `OPENAI_API_KEY` | *(optional)* | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model name |
| `LLM_MAX_TOKENS` | `2048` | Maximum response token count |
| `LLM_TEMPERATURE` | `0.7` | Sampling temperature |
| `LLM_TIMEOUT_SECONDS` | `30` | Request timeout in seconds |
| `LLM_MAX_CONVERSATION_MESSAGES` | `20` | Max messages kept in context window |
| `LLM_MAX_USER_MESSAGE_LENGTH` | `4000` | Max chars per user turn |

### RAG and Vector Store

| Variable | Default | Description |
|---|---|---|
| `VECTOR_STORE` | `chromadb` | Vector store backend |
| `CHROMA_PERSIST_DIR` | `./rag/chroma_db` | ChromaDB persistence directory |
| `EMBEDDING_MODEL` | `models/embedding-001` | Embedding model name |
| `EMBEDDING_PROVIDER` | `google` | Embedding provider |
| `RAG_CHUNK_SIZE` | `800` | Characters per chunk |
| `RAG_CHUNK_OVERLAP` | `120` | Overlap characters between chunks |
| `RAG_TOP_K` | `5` | Max retrieval candidates |
| `RAG_MIN_RELEVANCE_SCORE` | `0.70` | Cosine similarity threshold |
| `RAG_MAX_CONTEXT_CHUNKS` | `6` | Max chunks injected into LLM prompt |
| `RAG_MAX_FILE_SIZE_MB` | `20` | Upload size limit (MB) |

### ML Pipeline

| Variable | Default | Description |
|---|---|---|
| `MODEL_STORE_DIR` | `./models` | Directory for saved model files |
| `RANDOM_SEED` | `42` | Reproducibility seed |
| `ML_TRAIN_TEST_SPLIT` | `0.2` | Test split fraction |
| `ML_VALIDATION_SPLIT` | `0.1` | Validation split fraction |

### Rate Limiting

| Variable | Default | Description |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | `60` | General request rate limit |
| `LLM_RATE_LIMIT_PER_MINUTE` | `10` | Strict limit for LLM endpoints |

### CORS

| Variable | Default | Description |
|---|---|---|
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Comma-separated allowed origins |

### Adaptive Engine (Heuristic Defaults — Not Empirically Validated)

| Variable | Default | Description |
|---|---|---|
| `MASTERY_BEGINNER_THRESHOLD` | `0.35` | Score below this = beginner |
| `MASTERY_INTERMEDIATE_THRESHOLD` | `0.65` | Score below this = intermediate |
| `MASTERY_ADVANCED_THRESHOLD` | `0.85` | Score at or above this = advanced |
| `REC_WEIGHT_GAP_SCORE` | `0.25` | Gap score weight in recommendation |
| `ADAPTIVE_MAX_RECOMMENDATIONS` | `10` | Max recommendations returned |
| `ADAPTIVE_MAX_PLAN_ITEMS` | `8` | Max items in a study plan |

### Explainability

| Variable | Default | Description |
|---|---|---|
| `EXPLAINABILITY_ENABLED` | `true` | Master switch for explainability |
| `EXPLAINABILITY_SHAP_ENABLED` | `true` | Enable SHAP explanations |
| `EXPLAINABILITY_LIME_ENABLED` | `false` | Enable LIME (off by default) |
| `EXPLAINABILITY_TOP_FEATURES` | `5` | Max features in explanation output |
| `EXPLAINABILITY_LLM_REPHRASE_ENABLED` | `false` | LLM-rephrased explanations |

### Knowledge Graph

| Variable | Default | Description |
|---|---|---|
| `KNOWLEDGE_GRAPH_ENABLED` | `true` | Enable knowledge graph service |
| `KNOWLEDGE_GRAPH_MAX_DEPTH` | `5` | Max traversal depth |
| `KNOWLEDGE_GRAPH_MAX_NODES` | `100` | Max nodes in traversal result |
| `KNOWLEDGE_GRAPH_DEFAULT_PREREQ_THRESHOLD` | `0.60` | Mastery required for prerequisite |
| `KNOWLEDGE_GRAPH_READINESS_THRESHOLD` | `0.80` | Score above this = READY |

### Frontend (Vite)

| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `http://localhost:8000/api/v1` | Backend API base URL (injected at build time) |
| `VITE_APP_NAME` | `Adaptive Learning Platform` | App display name |

### Research and Pilot Mode

| Variable | Default | Description |
|---|---|---|
| `RESEARCH_DATA_COLLECTION_ENABLED` | `false` | **Keep false unless IRB approval is in place** |
| `PILOT_MODE` | `false` | Enable pilot study mode |

---

## 9. Generating Synthetic Demo Data

The project includes a synthetic data generator for development and demonstration purposes. This data is **not suitable for research conclusions** — it is clearly tagged as `SYNTHETIC_DATA_VERSION: DEMO-v2.0`.

```bash
# Run from the project root (not from backend/)
# Ensure .env is configured and the database is running

# Basic usage — generates 30 synthetic students
python scripts/generate_synthetic_data.py

# Generate 50 students with a specific seed
python scripts/generate_synthetic_data.py --students 50 --seed 42

# Dry run — prints stats without writing to the database
python scripts/generate_synthetic_data.py --dry-run --students 10

# Also save generated data as JSON files
python scripts/generate_synthetic_data.py --students 30 --output-dir ./data/synthetic
```

**What it creates:**
- One demo course: "Introduction to Python Programming" with 10 ordered topics
- Synthetic student accounts with simulated interaction events and mastery scores
- All records tagged with `SYNTHETIC_DATA_VERSION` metadata

> This script must be run **after** database migrations have been applied (`alembic upgrade head`).

---

## 10. Running Tests

### 10.1 Backend Tests

Tests use **SQLite in-memory** for speed — no real PostgreSQL or LLM calls are made. The test database is configured automatically in `tests/conftest.py`.

```bash
# Navigate to the backend directory and activate your virtual environment
cd backend
source .venv/bin/activate  # or .venv\Scripts\Activate.ps1 on Windows

# Run the full test suite
pytest

# Run with verbose output
pytest -v

# Run with coverage report
pytest --cov=app tests/

# Run a specific test file
pytest tests/api/test_auth.py -v

# Run only unit tests
pytest tests/unit/ -v

# Run only API tests
pytest tests/api/ -v

# Run only integration tests
pytest tests/integration/ -v
```

**Verified test baseline:** 694 tests passed.

#### What gets tested

| Directory | Coverage |
|---|---|
| `tests/api/` | All REST endpoints (auth, events, analytics, adaptive, tutor, RAG, KG, explainability) |
| `tests/unit/` | Individual service and business logic functions |
| `tests/integration/` | Cross-service and end-to-end workflow tests |

#### Key test fixtures (from `conftest.py`)

| Fixture | Description |
|---|---|
| `client` | FastAPI `TestClient` with SQLite DB override |
| `db_session` | Isolated database session with rollback per test |
| `student_credentials` / `teacher_credentials` | Pre-defined test user payloads |
| `registered_student` / `registered_teacher` | Registered users with tokens |
| `student_auth_headers` / `teacher_auth_headers` | Ready-to-use Bearer auth headers |

> **Important:** Tests must be run from the `backend/` directory, not from the project root. Running `pytest` from the root will fail with import errors.

---

### 10.2 Frontend Tests

```bash
cd frontend

# Run tests once
npm test

# Run linter
npm run lint

# Type-check without emitting files
npx tsc --noEmit
```

Frontend tests use **vitest** with **@testing-library/react** and **jsdom**.

---

## 11. API Documentation

When the backend is running in `development` mode, interactive documentation is available at:

| Interface | URL |
|---|---|
| Swagger UI (interactive) | http://localhost:8000/docs |
| ReDoc (readable) | http://localhost:8000/redoc |

### API Route Groups (all under `/api/v1`)

| Prefix | Phase | Description |
|---|---|---|
| `/auth` | 1 | Register, login, refresh token, profile |
| `/events` | 2 | Log student interaction events |
| `/sessions` | 2 | Study session tracking |
| `/students/me` | 2 | Student profile, mastery, analytics |
| `/teacher` | 2–3 | Teacher dashboard, student list, class analytics |
| `/students/me/knowledge-gaps` | 3 | Knowledge gap detection and scores |
| `/ml/models` | 4 | ML model training, prediction, status |
| `/students/me/recommendations` | 5 | Adaptive content recommendations |
| `/students/me/learning-path` | 5 | Personalized learning path |
| `/students/me/study-plan` | 5 | Adaptive study plan |
| `/tutor/chat` | 6 | LLM-powered tutoring conversation |
| `/tutor/explain` | 6 | Topic explanation generation |
| `/tutor/hint` | 6 | Contextual hints |
| `/tutor/generate-quiz` | 6 | AI quiz generation |
| `/rag/documents` | 7 | Course document upload and management |
| `/rag/search` | 7 | Semantic search over course content |
| `/rag/ask` | 7 | RAG-augmented question answering |
| `/rag/chat` | 7 | RAG-augmented tutoring chat |
| `/explain/students/me` | 8 | SHAP-based explainability for student |
| `/explain/teacher` | 8 | Class-level explainability for teacher |
| `/knowledge-graph/concepts` | 9 | Concept graph management |
| `/knowledge-graph/relationships` | 9 | Prerequisite relationships |
| `/health/live` | — | Liveness probe |
| `/health/ready` | — | Readiness probe (checks DB) |

---

## 12. Common Troubleshooting

### ModuleNotFoundError when starting the backend

**Cause:** Virtual environment is not activated, or dependencies are not installed.

```bash
cd backend
source .venv/bin/activate
pip install -r requirements.txt
```

---

### psycopg2.OperationalError: could not connect to server

**Cause:** PostgreSQL is not running, or the credentials in `.env` do not match.

```bash
# Check if PostgreSQL is accepting connections
pg_isready -h localhost -p 5432

# Test manually
psql -U alp_user -d adaptive_learning -h localhost
```

Verify that `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB` in `.env` match your actual PostgreSQL setup.

---

### alembic upgrade head fails with "relation already exists"

**Cause:** Database tables were created manually or by a previous partial migration run.

```bash
# Check current migration state
alembic current

# Mark the current state as up to date (if tables exist and are correct)
alembic stamp head
```

---

### Frontend shows network error or cannot reach the API

**Cause:** Backend is not running, or the Vite proxy is misconfigured.

1. Confirm the backend is running: `curl http://localhost:8000/health/live`
2. The Vite dev server (`vite.config.ts`) already proxies `/api` to `localhost:8000` — this requires no configuration for local development
3. If you are testing from a different origin, add it to `ALLOWED_ORIGINS` in `.env` and restart the backend

---

### LLM calls fail with Unauthenticated or API key error

**Cause:** `GOOGLE_API_KEY` is missing or invalid.

1. Go to https://aistudio.google.com and generate an API key
2. Set `GOOGLE_API_KEY=your_key_here` in `.env`
3. Restart the backend
4. **Offline alternative:** Set `LLM_PROVIDER=local`, install Ollama from https://ollama.ai, then run `ollama pull llama3.2`

---

### ChromaDB error on startup

**Cause:** The `./rag/chroma_db` directory has incorrect permissions or a corrupted state.

```bash
# From the project root
rm -rf rag/chroma_db
mkdir -p rag/chroma_db
# Restart the backend — ChromaDB will re-initialize
```

---

### npm install fails on Windows

**Cause:** Node.js version mismatch or Windows long path limitation.

```powershell
# Enable long paths (run as Administrator)
git config --global core.longpaths true

# Verify Node version
node --version   # Should be v20.x.x

# Clear npm cache and retry
npm cache clean --force
npm install
```

---

### docker compose up hangs or port conflict

**Cause:** Port 5432, 8000, or 5173 is already in use.

```bash
# Find what is using a port (e.g. 5432) on Linux/macOS:
lsof -i :5432
# On Windows:
netstat -ano | findstr :5432

# After resolving the conflict:
docker compose down && docker compose up --build
```

---

### Tests fail with ImportError or ModuleNotFoundError

**Cause:** Tests must be run from the `backend/` directory.

```bash
# CORRECT:
cd backend
pytest

# INCORRECT — will fail with import errors:
# pytest backend/tests/
```

---

## 13. Health & Observability Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health/live` | GET | Returns `{"status":"alive"}` if the process is up |
| `/health/ready` | GET | Checks DB connection; returns `{"status":"ready","database":true,...}` |

Every HTTP response includes:
- `X-Request-ID` — correlation ID for tracing requests across logs
- `X-Process-Time-Ms` — endpoint latency in milliseconds

Logs are emitted in **structured JSON format** (configurable via `LOG_FORMAT=json`). No sensitive tokens, passwords, or PII are logged.

---

## 14. Research & Pilot Mode

This platform is designed for an IRB-approved research study. Two settings gate research functionality:

```env
RESEARCH_DATA_COLLECTION_ENABLED=false   # Default safe state — do not change without IRB approval
PILOT_MODE=false
```

> **Do not enable `RESEARCH_DATA_COLLECTION_ENABLED=true` unless you have:**
> - Active IRB / ethics board approval
> - Participant consent collected through the platform's consent workflow
> - A data handling plan compliant with applicable privacy regulations (FERPA, GDPR, etc.)

See `docs/research-data-collection.md` and `docs/pilot-study.md` for the full research protocol.

**Pilot Readiness Status:** All infrastructure checks are complete (see `docs/pilot-readiness-checklist.md`). Pilot execution and research validation are pending IRB approval and participant recruitment.

---

## 15. CI/CD Pipeline

The project uses GitHub Actions (`.github/workflows/ci.yml`) with two jobs that run on every push and pull request to `main`:

### Backend CI Job

1. Sets up Python 3.11
2. Installs `requirements.txt` plus `pytest-cov`, `black`, `flake8`
3. Runs Black format check
4. Runs Flake8 lint (fatal errors only: `E9`, `F63`, `F7`, `F82`)
5. Runs `pytest -q --cov=app tests/` with SQLite test database

### Frontend CI Job

1. Sets up Node.js 20
2. Runs `npm ci`
3. Runs ESLint (`npm run lint`)
4. Runs production build check (`npm run build`) — verifies TypeScript compilation and Vite bundling

### Environment variables in CI (backend tests)

```yaml
DATABASE_URL: sqlite:///./test.db
SECRET_KEY: test_secret_key
JWT_SECRET_KEY: test_jwt_secret_key
LLM_PROVIDER: local
```

No real database or API keys are required in CI — all tests are fully self-contained.

---

## 16. Important Warnings and Disclaimers

### Security

**Secret Key Security:** The default values in `.env.example` (e.g., `CHANGE_ME_...`) are placeholders only. Using default secrets in any non-throwaway environment is a critical security risk. Always generate real secrets before first use.

**API Docs in Production:** Swagger UI (`/docs`) and ReDoc (`/redoc`) are only served when `APP_ENV=development`. Set `APP_ENV=production` for any deployment exposed to the public.

### Research Data

**Synthetic Data is not Research Data:** All data generated by `scripts/generate_synthetic_data.py` is clearly tagged `SYNTHETIC — NOT FOR RESEARCH CONCLUSIONS`. It must not be used to draw academic or clinical conclusions.

**Research Data Collection is Off by Default:** `RESEARCH_DATA_COLLECTION_ENABLED=false` is the safe default. Do not enable it without IRB approval and participant consent in place.

### ML Model Outputs

**ML Thresholds are Engineering Defaults:** Mastery thresholds (`MASTERY_*`), recommendation weights (`REC_WEIGHT_*`), and knowledge graph thresholds are configurable engineering parameters. They have **not** been empirically validated through research. Treat all model outputs as experimental.

### Project Status

**Prototype Status:** This is a research prototype, not a production-certified educational system. Software and infrastructure are complete. The platform is pilot-ready. UAT, pilot execution, and research validation are pending IRB approval and participant recruitment.

---

*Created and Built by Anand D*

*Last updated: October 2026*
