# Deployment & Operations Guide

## 1. Production Architecture
The application runs as a set of Docker containers behind an Nginx reverse proxy.
- **Frontend**: React/Vite served statically via Nginx.
- **Backend**: FastAPI running via Uvicorn.
- **Database**: PostgreSQL 15.
- **Vector Store**: ChromaDB (persistent local storage).
- **Knowledge Graph**: Stored relationally in PostgreSQL.

## 2. Environment Configuration
Configuration is injected via environment variables. Create `.env` from `.env.example`.
**Never commit `.env` or any real API keys to the repository.**

### Critical Production Variables
```env
APP_ENV=production
DEBUG=false
SECRET_KEY=... # 32-byte hex
JWT_SECRET_KEY=... # 64-byte hex
DATABASE_URL=postgresql://user:pass@host:5432/db
CORS_ALLOWED_ORIGINS=https://your-production-domain.com
```

## 3. Deployment Flow (Docker Compose)
1. Build images:
   ```bash
   docker compose -f docker-compose.prod.yml build
   ```
2. Database Migration:
   Migrations run automatically on backend container startup via `alembic upgrade head`. (For zero-downtime, run this as a separate pre-deploy step).
3. Start Services:
   ```bash
   docker compose -f docker-compose.prod.yml up -d
   ```

## 4. Rollback Procedure
If a deployment fails:
1. Revert to the previous image tag.
2. Restart the containers.
*Note: Database migrations should only introduce additive changes (e.g., new tables, columns without constraints) to ensure backward compatibility during a rollback.*

## 5. Backups
- **PostgreSQL**: Configure `pg_dump` via a cron job or use managed RDS automated backups.
- **Vector Store**: Back up the `./rag/chroma_db` mounted volume.

## 6. Observability
- **Health Checks**: 
  - Liveness: `/health/live`
  - Readiness (checks DB): `/health/ready`
- **Logs**: Backend uses structured JSON logs with `X-Request-ID` correlation.
- **Metrics**: 5xx errors, rate-limiting (429), and external provider latency should be monitored via external log aggregation (e.g. Datadog, ELK).
