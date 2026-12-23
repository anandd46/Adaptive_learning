"""
FastAPI application factory and lifespan manager.
"""
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.config import get_settings
from app.core.database import check_db_connection
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.api.router import router
from app.schemas.common import HealthResponse

setup_logging()
settings = get_settings()
logger = get_logger(__name__)

# ─── Rate Limiter ─────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address, default_limits=[f"{settings.rate_limit_per_minute}/minute"])


# ─── Application Lifespan ─────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Handle startup and shutdown events."""
    logger.info(
        "Starting Adaptive Learning Platform",
        extra={"version": settings.app_version, "env": settings.app_env},
    )
    db_ok = check_db_connection()
    if not db_ok:
        logger.error("Database connection failed at startup")
    else:
        logger.info("Database connection verified")

    yield

    logger.info("Shutting down Adaptive Learning Platform")


# ─── App Factory ──────────────────────────────────────────────────────────────
def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Adaptive Learning Platform API",
        description=(
            "Explainable AI-Powered Adaptive Learning Using LLMs and Learning Analytics. "
            "Research-oriented platform for personalized education."
        ),
        version=settings.app_version,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        lifespan=lifespan,
    )

    # ─── Rate Limiting ────────────────────────────────────────
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    # ─── CORS ─────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── Security Headers Middleware ──────────────────────────
    @app.middleware("http")
    async def security_headers_middleware(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    # ─── Request Correlation Middleware ───────────────────────
    import uuid
    import time
    @app.middleware("http")
    async def request_correlation_middleware(request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        start_time = time.time()
        
        # We could bind request_id to contextvars here for structured logging
        response = await call_next(request)
        
        process_time_ms = (time.time() - start_time) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{process_time_ms:.2f}"
        return response

    # ─── Exception Handlers ───────────────────────────────────
    register_exception_handlers(app)

    # ─── Routes ───────────────────────────────────────────────
    app.include_router(router)

    # ─── Root & System Endpoints ──────────────────────────────
    @app.get("/", tags=["System"])
    def root() -> dict:
        """Root welcome endpoint with service information and quick links."""
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "status": "online",
            "docs": "/docs",
            "health": "/health/ready",
            "api_prefix": "/api/v1",
            "frontend_url": "http://localhost:5173",
        }

    @app.get("/health/live", tags=["System"])
    def liveness_check() -> dict:
        """Liveness check — is the process running?"""
        return {"status": "alive", "version": settings.app_version}

    @app.get("/health/ready", response_model=HealthResponse, tags=["System"])
    def readiness_check() -> dict:
        """Readiness check — are dependencies available?"""
        db_status = check_db_connection()
        return {
            "status": "ready" if db_status else "unavailable",
            "version": settings.app_version,
            "database": db_status,
            "environment": settings.app_env,
        }

    logger.info("FastAPI application created successfully")
    return app


app = create_app()
