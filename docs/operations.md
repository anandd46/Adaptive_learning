# Operations & Incident Runbook

## 1. Monitoring & Alerts
- Monitor `X-Process-Time-Ms` across endpoints. Spikes in the Adaptive Engine or Tutor indicate scaling bottlenecks.
- Alert on HTTP 500 errors exceeding 1% in a rolling 5-minute window.

## 2. Health Checks
- **Liveness (`/health/live`)**: Ensures the FastAPI Uvicorn process is running.
- **Readiness (`/health/ready`)**: Verifies the connection to PostgreSQL.

## 3. Incident Response Scenarios

### Scenario A: Database Unavailable
**Symptom**: Liveness check passes, but Readiness check fails. Logs show `psycopg2.OperationalError`.
**Resolution**:
1. Check RDS/PostgreSQL instance status.
2. Verify `DATABASE_URL` credentials are correct.
3. Validate connection pool limits are not exhausted. Restart backend if pool is deadlocked.

### Scenario B: LLM Provider Unresponsive
**Symptom**: `LLM_TIMEOUT_SECONDS` errors in the logs. Students see fallback text.
**Resolution**:
1. Change `LLM_PROVIDER` in the configuration to the backup provider (`openai` or `local`).
2. Restart backend containers to apply the new configuration.

### Scenario C: High 429 Rate Limits
**Symptom**: Logs show high counts of `slowapi.errors.RateLimitExceeded`.
**Resolution**:
1. Verify if the traffic is legitimate or abusive.
2. Adjust `RATE_LIMIT_PER_MINUTE` or `LLM_RATE_LIMIT_PER_MINUTE` if legitimate class sizes have increased.

### Scenario D: ChromaDB Startup Failure
**Symptom**: RAG retrieval endpoints fail.
**Resolution**:
1. Check the local storage permissions on `./rag/chroma_db`.
2. Re-initialize if the volume was corrupted.
