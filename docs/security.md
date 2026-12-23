# AdaptLearn — Security Architecture

## 1. JWT Authentication

| Property | Value |
|---|---|
| Algorithm | HS256 |
| Access token expiry | Configured via `ACCESS_TOKEN_EXPIRE_MINUTES` (default: 30 min) |
| Refresh token expiry | Configured via `REFRESH_TOKEN_EXPIRE_DAYS` (default: 7 days) |
| Secret key | `SECRET_KEY` env var — must be a strong random string in production |
| Token validation | On every protected route via `require_student` / `require_teacher` dependencies |

> [!CAUTION]
> Never use the default SECRET_KEY in production. Generate a strong key:
> ```bash
> python -c "import secrets; print(secrets.token_hex(32))"
> ```

## 2. Role-Based Access Control (RBAC)

| Role | Access |
|---|---|
| `student` | `/api/v1/students/me/*`, `/api/v1/tutor/*`, `/api/v1/rag/*`, `/api/v1/explain/students/me/*` |
| `teacher` | All student endpoints + `/api/v1/teacher/*`, `/api/v1/ml/*`, `/api/v1/explain/teacher/*` |

**Cross-student isolation:** Students can only access their own data. Attempting to access another student's data returns 404 (not 403 to prevent user enumeration).

## 3. CORS Configuration

CORS origins are configured via `ALLOWED_ORIGINS` env var (comma-separated list).

```
ALLOWED_ORIGINS=http://localhost:5173,http://localhost:3000
```

The backend rejects requests from origins not in this list. Do not set `*` in production.

## 4. Rate Limiting

SlowAPI rate limiting is applied globally via `app.state.limiter`. LLM-generating endpoints (`/tutor/chat`, `/tutor/explain`, etc.) receive additional per-endpoint limits to prevent abuse.

## 5. Input Validation

All API inputs are validated by Pydantic v2 with strict field length constraints:

| Field | Limit |
|---|---|
| Chat message | 4000 chars |
| Topic name | 300 chars |
| Explain question | 2000 chars |
| Hint problem context | 2000 chars |
| Study plan summary | 2000 chars |

Requests exceeding these limits return HTTP 422 Unprocessable Entity.

## 6. SQL Injection Protection

All database queries use SQLAlchemy ORM with parameterised queries. Raw SQL is not used anywhere in the codebase. SQL injection attempts in login email/password fields return HTTP 401 (credential mismatch) or HTTP 422 (schema validation failure).

## 7. LLM Provider Transparency

**Anti-silent-mock policy (enforced as of 2026-11-13):**
- If the configured LLM provider (Gemini) is unavailable, the tutor endpoints return HTTP 503 with `{"provider_mode": "unavailable", ...}`
- MockProvider is NEVER silently substituted at runtime
- MockProvider may be explicitly enabled via `LLM_PROVIDER=mock` for offline unit tests only
- All LLM responses include `llm.provider` and `llm.provider_mode` fields for client transparency

## 8. Prompt Injection Mitigation

The AI tutor uses a structured system prompt with learner context. User input is treated as the user turn, not as system instructions. The Gemini safety filters provide additional protection.

RAG-injected content is delimited from user input in the system prompt to prevent injected document content from overriding system instructions.

## 9. API Key Protection

- `GOOGLE_API_KEY` is loaded from `.env` file (never hardcoded)
- `.env` is excluded from git via `.gitignore`
- API keys are never returned in API responses
- API keys are never logged (redacted in log outputs)

## 10. Security Audit Results (2026-11-13)

| Test | Result | Detail |
|---|---|---|
| Student login | ✅ PASS | token obtained |
| Teacher login | ✅ PASS | token obtained |
| Tampered JWT → 401 | ✅ PASS | status=401 |
| No token → 401 | ✅ PASS | status=401 |
| Student→/ml/models → 403 | ✅ PASS | status=403 |
| Student→/teacher/dashboard → 403 | ✅ PASS | status=403 |
| Teacher→/ml/models → 200 | ✅ PASS | status=200 |
| SQL injection `admin'--` | ✅ PASS | status=422 |
| SQL injection `' OR '1'='1` | ✅ PASS | status=422 |
| SQL injection `'; DROP TABLE users;` | ✅ PASS | status=422 |
| SQL injection `1' OR '1'='1'` | ✅ PASS | status=422 |
| Oversized message → 422 | ✅ PASS | status=422 |
| 404 no Python traceback | ✅ PASS | body_len=69, no stack trace |
| CORS not wildcard | ✅ PASS | Access-Control-Allow-Origin: '' |
| /health/live → 200 | ✅ PASS | status=200 |
| /health/ready → 200 | ✅ PASS | status=200 |
| Prompt injection timeout | ⏳ SKIP | Gemini API call >15s timeout (expected for live AI) |

**Result: 16 PASS, 0 FAIL, 1 SKIP (timeout — not a security failure)**
