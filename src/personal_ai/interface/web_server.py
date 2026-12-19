"""Zero-dependency localhost-only Web UI and JSON REST API (Milestone A11)."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from personal_ai import __version__
from personal_ai.core.exceptions import PersonalAIError
from personal_ai.core.orchestrator import Orchestrator
from personal_ai.interface.chat import ChatSession
from personal_ai.knowledge import KnowledgeBase
from personal_ai.memory import SQLiteMemoryStore
from personal_ai.tracking import ProjectTracker

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_BODY_BYTES = 65_536
_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


class WebServerError(PersonalAIError):
    """Raised when local web server configuration violates security policy."""


class WebAppContext:
    """Thread-safe container of core services exposed to the local HTTP server."""

    def __init__(
        self,
        *,
        orchestrator: Orchestrator,
        memory_store: SQLiteMemoryStore,
        project_tracker: ProjectTracker,
        knowledge_base: KnowledgeBase,
        chat_session: ChatSession,
    ) -> None:
        self.orchestrator = orchestrator
        self.memory_store = memory_store
        self.project_tracker = project_tracker
        self.knowledge_base = knowledge_base
        self.chat_session = chat_session
        self.lock = threading.Lock()


class LocalWebServer(ThreadingHTTPServer):
    """Typed ``ThreadingHTTPServer`` carrying ``WebAppContext``."""

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        ctx: WebAppContext,
    ) -> None:
        self.ctx = ctx
        super().__init__(server_address, handler_cls)


class _RequestHandler(BaseHTTPRequestHandler):
    server: LocalWebServer

    def log_message(self, format: str, *args: object) -> None:
        del format, args

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        params = parse_qs(parsed.query)
        ctx = self.server.ctx

        if route == "/":
            html_bytes = _DASHBOARD_PATH.read_bytes()
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_bytes)
            return

        if route == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "version": __version__,
                    "models": len(ctx.orchestrator.model_router.list_models()),
                    "projects": len(ctx.project_tracker.list_projects()),
                    "knowledge": ctx.knowledge_base.stats(),
                },
            )
            return

        if route == "/api/models":
            models = {
                alias: info.model_dump(mode="json")
                for alias, info in ctx.orchestrator.model_router.list_models().items()
            }
            self._send_json(
                HTTPStatus.OK,
                {
                    "default_model": ctx.orchestrator.model_router.default_model,
                    "routing": ctx.orchestrator.model_router.get_routing_table(),
                    "models": models,
                },
            )
            return

        if route == "/api/projects":
            projects = [p.model_dump(mode="json") for p in ctx.project_tracker.list_projects()]
            self._send_json(HTTPStatus.OK, {"projects": projects})
            return

        if route == "/api/memory":
            query = params.get("q", [""])[0] or None
            records = [r.model_dump(mode="json") for r in ctx.memory_store.search(query, limit=10)]
            self._send_json(HTTPStatus.OK, {"records": records})
            return

        if route == "/api/knowledge":
            query = params.get("q", [""])[0]
            hits = [h.model_dump(mode="json") for h in ctx.knowledge_base.search(query, top_k=5)]
            self._send_json(HTTPStatus.OK, {"hits": hits})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint '{route}'."})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/chat":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint '{parsed.path}'."})
            return

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
            return

        if content_len <= 0 or content_len > _MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Request body size must be between 1 and {_MAX_BODY_BYTES} bytes."},
            )
            return

        raw_body = self.rfile.read(content_len)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be valid JSON."})
            return

        message = body.get("message") if isinstance(body, dict) else None
        if not isinstance(message, str) or not message.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'message' must be non-empty."})
            return

        ctx = self.server.ctx
        with ctx.lock:
            outcome = ctx.chat_session.handle_input(message)

        self._send_json(
            HTTPStatus.OK,
            {
                "output": outcome.output,
                "should_exit": outcome.should_exit,
                "task_id": outcome.task_id,
                "model_name": outcome.model_name,
                "duration_ms": outcome.duration_ms,
            },
        )


def create_web_server(
    ctx: WebAppContext,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> LocalWebServer:
    """Create a loopback-bound ``LocalWebServer`` (rejects non-localhost bind addresses)."""
    if host not in _LOOPBACK_HOSTS:
        raise WebServerError(
            f"Refusing to bind to non-loopback host '{host}'. "
            f"Allowed hosts: {sorted(_LOOPBACK_HOSTS)}"
        )
    if port < 0 or port > 65535:
        raise WebServerError(f"Port must be in [0, 65535], got {port}.")
    return LocalWebServer((host, port), _RequestHandler, ctx)
