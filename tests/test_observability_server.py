from __future__ import annotations

import json
import urllib.request

from denoisy_image.infrastructure.health import HealthCheckResult, HealthReport
from denoisy_image.infrastructure.observability import ObservabilityServer
from denoisy_image.observability.metrics import MetricsRegistry


def _healthy() -> HealthReport:
    return HealthReport([HealthCheckResult(name="dummy", passed=True, message="ok")])


def test_observability_server_serves_metrics_and_health() -> None:
    registry = MetricsRegistry()
    registry.counter("test_counter", description="Counter for testing").inc()

    server = ObservabilityServer(registry, _healthy, host="127.0.0.1", port=0)
    server.start()
    host, port = server.address
    try:
        metrics_response = urllib.request.urlopen(f"http://{host}:{port}/metrics", timeout=2)
        metrics_body = metrics_response.read().decode()
        assert "test_counter" in metrics_body

        health_response = urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2)
        body = json.loads(health_response.read().decode())
        assert body["status"] == "pass"
        assert body["checks"]
    finally:
        server.stop()


def test_observability_server_serves_traces() -> None:
    registry = MetricsRegistry()
    traces = [{"name": "span", "duration": 0.1, "attributes": {}, "parent": None}]

    server = ObservabilityServer(
        registry,
        _healthy,
        host="127.0.0.1",
        port=0,
        traces_provider=lambda: traces,
    )
    server.start()
    host, port = server.address
    try:
        traces_response = urllib.request.urlopen(f"http://{host}:{port}/traces", timeout=2)
        body = json.loads(traces_response.read().decode())
        assert body == traces
    finally:
        server.stop()
