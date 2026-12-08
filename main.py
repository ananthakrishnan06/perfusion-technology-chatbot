import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from config import settings
from api.routes_health import router as health_router
from api.routes_documents import router as documents_router
from api.routes_retrieval import router as retrieval_router
from api.routes_chat import router as chat_router
from api.routes_study import router as study_router
from api.routes_auth import router as auth_router
from api.routes_conversations import router as conversations_router
from storage.db import init_db, is_db_configured
from api.routes_admin import router as admin_router
from api.usage_monitor import monitor_usage
from api.dependencies import get_container

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("perfusion_gpt")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Initializes storage, loads indices, and warms up foundational services.
    """
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}...")
    settings.ensure_directories()
    # Initialize PostgreSQL database if configured (with backoff retries for cold serverless databases)
    db_ready = init_db()
    if not db_ready and is_db_configured():
        import time
        for delay in (0.5, 1.0, 2.0):
            time.sleep(delay)
            db_ready = init_db()
            if db_ready:
                break
    # Trigger singleton container creation and index loading
    container = get_container()
    logger.info(
        f"Initialized knowledge base: {len(container.metadata_store.documents)} documents, "
        f"{len(container.metadata_store.chunks)} chunks, {container.vector_store.total_vectors} vectors in FAISS."
    )
    # Pre-warm embedding model to eliminate first-query cold-start latency
    container.embedding_manager.warmup()
    if db_ready:
        from storage.knowledge_archive import restore_library
        restore_library(container.document_service, restore_files=False, restore_existing=False)
    elif is_db_configured():
        logger.error("PostgreSQL database unavailable at startup; archived uploads could not be restored.")
    chunk_ids = {chunk.chunk_id for chunk in container.metadata_store.get_all_chunks()}
    normalized = container.document_service.normalize_existing_chunks()
    if normalized or chunk_ids != container.vector_store.chunk_id_set or len(chunk_ids) != container.vector_store.total_vectors:
        logger.warning("Knowledge metadata and vector index differ. Rebuilding search indexes.")
        container.document_service.rebuild_indices()
    elif container.keyword_search.chunk_count() != len(chunk_ids):
        logger.warning("Keyword search index differs from metadata. Syncing BM25 index.")
        container.document_service._sync_bm25_from_store()
    logger.info(
        f"Active knowledge base ready: {len(container.metadata_store.documents)} documents, "
        f"{len(container.metadata_store.chunks)} chunks, {container.vector_store.total_vectors} vectors in FAISS."
    )
    yield
    logger.info(f"Shutting down {settings.APP_NAME}...")


app = FastAPI(
    title="PerfusionGPT — RAG Backend for Perfusion Technology",
    description=(
        "Evidence-grounded Retrieval-Augmented Generation (RAG) backend for Perfusion Technology education. "
        "Retrieves authoritative information from uploaded medical textbooks, lecture notes, and papers, "
        "and synthesizes answers with authentic page-level citations using Groq."
    ),
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# Configure CORS
# Defense-in-depth: Never allow credentials when wildcard origin is set (prevents arbitrary origin reflection)
cors_allow_creds = bool(settings.CORS_ALLOW_CREDENTIALS and ("*" not in settings.CORS_ORIGINS))

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=cors_allow_creds,
    allow_methods=settings.CORS_ALLOW_METHODS,
    allow_headers=settings.CORS_ALLOW_HEADERS,
)


@app.middleware("http")
async def add_security_and_cache_headers(request: Request, call_next):
    response = await call_next(request)
    # Defense-in-depth OWASP HTTP security headers
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    microphone = "self" if request.url.path.startswith("/app/") else ""
    response.headers["Permissions-Policy"] = f"camera=(), microphone=({microphone}), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.tailwindcss.com https://cdn.jsdelivr.net https://unpkg.com https://accounts.google.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' data: https://fonts.gstatic.com; "
        "img-src 'self' data: https: blob:; "
        "connect-src 'self' https: wss:; "
        "frame-src 'self' https://accounts.google.com; "
        "object-src 'none'; "
        "base-uri 'self';"
    )

    if request.url.path.startswith(settings.API_PREFIX + "/"):
        response.headers["Cache-Control"] = "private, no-store"
    if request.url.path.startswith("/app") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


from fastapi.exceptions import RequestValidationError

# Global Exception Handlers to prevent internal trace leaks
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    error_messages = []
    for err in errors:
        loc = " -> ".join([str(x) for x in err.get("loc", []) if x != "body"])
        msg = err.get("msg", "Invalid parameter")
        error_messages.append(f"{loc}: {msg}" if loc else msg)
    combined = "; ".join(error_messages) or "Invalid request parameters"
    status_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)
    return JSONResponse(
        status_code=status_422,
        content={
            "error": True,
            "status_code": 422,
            "message": combined,
            "detail": combined
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    detail_str = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content={
            "error": True,
            "status_code": exc.status_code,
            "message": detail_str,
            "detail": detail_str
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.method} {request.url.path}: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": True,
            "status_code": 500,
            "message": "An internal server error occurred while processing your request.",
            "detail": "An internal server error occurred while processing your request."
        }
    )


# Register API Routers
app.middleware('http')(monitor_usage)

app.include_router(health_router)
app.include_router(documents_router, prefix=settings.API_PREFIX)
app.include_router(retrieval_router, prefix=settings.API_PREFIX)
app.include_router(chat_router, prefix=settings.API_PREFIX)
app.include_router(study_router, prefix=settings.API_PREFIX)
app.include_router(auth_router, prefix=settings.API_PREFIX)
app.include_router(admin_router, prefix=settings.API_PREFIX)
app.include_router(conversations_router, prefix=settings.API_PREFIX)

# Mount Frontend UI (Matching User's Perfusion AI Specification)
frontend_dir = Path(__file__).resolve().parent / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


# PWA Manifest & Service Worker Endpoints (for standalone PWA execution)
@app.get("/manifest.json", include_in_schema=False)
def get_manifest():
    manifest_path = frontend_dir / "manifest.json"
    if manifest_path.exists():
        from fastapi.responses import FileResponse
        return FileResponse(str(manifest_path), media_type="application/manifest+json")
    raise HTTPException(status_code=404, detail="Manifest not found")


@app.get("/sw.js", include_in_schema=False)
def get_service_worker():
    sw_path = frontend_dir / "sw.js"
    if sw_path.exists():
        from fastapi.responses import FileResponse
        return FileResponse(
            str(sw_path),
            media_type="application/javascript",
            headers={
                "Service-Worker-Allowed": "/",
                "Cache-Control": "no-cache, no-store, must-revalidate"
            }
        )
    raise HTTPException(status_code=404, detail="Service worker not found")


@app.get("/", summary="API Root", tags=["Health"])
def api_root():
    """Root endpoint for backend API status and documentation link."""
    return {
        "status": "online",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs_url": "/docs",
        "health_check": "/api/v1/health"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

