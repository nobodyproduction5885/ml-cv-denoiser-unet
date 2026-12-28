"""HTTP observability server exposing metrics and health endpoints."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Tuple

from denoisy_image.infrastructure.health import HealthReport
from denoisy_image.observability.logging import get_logger
from denoisy_image.observability.metrics import MetricsRegistry


class _ObservabilityRequestHandler(BaseHTTPRequestHandler):
    server_version = "DenoisyObservability/1.0"

    def log_message(self, format: str, *args) -> None:  # pragma: no cover - delegated to logger
        logger = get_logger("observability.http")
        logger.debug("HTTP access", extra={"message": format % args})

    def do_GET(self) -> None:  # pragma: no cover - exercised via tests
        server = getattr(self, "server")
        metrics: MetricsRegistry = getattr(server, "metrics_registry")
        health_callback: Callable[[], HealthReport] = getattr(server, "health_callback")
        traces_provider = getattr(server, "traces_provider", None)
        logger = get_logger("observability.http")

        if self.path.rstrip("/") == "/metrics":
            payload = metrics.export_prometheus().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            logger.debug("Served metrics", extra={"bytes": len(payload)})
            return

        if self.path.rstrip("/") == "/health":
            report = health_callback()
            body = json.dumps(
                {
                    "status": "pass" if report.passed else "fail",
                    "checks": [
                        {"name": c.name, "passed": c.passed, "message": c.message}
                        for c in report.checks
                    ],
                }
            ).encode("utf-8")
            status = 200 if report.passed else 503
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            logger.debug("Served health", extra={"status": status})
            return

        if self.path.rstrip("/") == "/traces" and traces_provider is not None:
            traces: list[dict[str, object]] = traces_provider()
            body = json.dumps(traces).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            logger.debug("Served traces", extra={"count": len(traces)})
            return

        self.send_response(404)
        self.end_headers()


class ObservabilityServer:
    """Threaded HTTP server exposing health and metrics endpoints."""

    def __init__(
        self,
        metrics_registry: MetricsRegistry,
        health_callback: Callable[[], HealthReport],
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        traces_provider: Callable[[], list[dict[str, object]]] | None = None,
    ) -> None:
        self._metrics = metrics_registry
        self._health_callback = health_callback
        self._logger = get_logger("observability.server")
        self._server = ThreadingHTTPServer((host, port), _ObservabilityRequestHandler)
        setattr(self._server, "metrics_registry", metrics_registry)
        setattr(self._server, "health_callback", health_callback)
        setattr(self._server, "traces_provider", traces_provider)
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> Tuple[str, int]:
        host, port = self._server.server_address
        return str(host), int(port)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self.address
        self._logger.info("Observability server started", extra={"host": host, "port": port})

    def stop(self) -> None:
        if self._thread is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
        self._logger.info("Observability server stopped")


__all__ = ["ObservabilityServer"]
