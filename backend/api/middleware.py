"""
api/middleware.py

Custom middleware for the FastAPI application:
  - RequestLoggingMiddleware : logs method, path, status code, and latency
  - global exception handler : catches unhandled exceptions and returns a
    structured JSON error instead of a raw 500 traceback
"""

import time
import traceback

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.core.logger import get_logger

logger = get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Log every incoming request and its response status + latency.

    Output format:
        POST /chat | 200 | 342ms
    """

    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000

        logger.info(
            f"{request.method} {request.url.path} "
            f"| {response.status_code} "
            f"| {elapsed_ms:.1f}ms"
        )
        return response


def register_exception_handlers(app: FastAPI) -> None:
    """
    Register a catch-all exception handler that returns structured JSON
    instead of exposing raw tracebacks to the client.
    """

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.error(
            f"Unhandled exception on {request.method} {request.url.path}:\n"
            + traceback.format_exc()
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "detail": str(exc),
                "path": str(request.url.path),
            },
        )
