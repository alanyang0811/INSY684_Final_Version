import asyncio
import json
from pathlib import Path
from typing import Any

from src.app import app
from src.dashboard_data import load_dashboard_context, load_performance


def get(path: str) -> tuple[int, dict[str, str], str]:
    async def call_app() -> tuple[int, dict[str, str], str]:
        messages: list[dict[str, Any]] = []
        request_sent = False

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if request_sent:
                return {"type": "http.disconnect"}
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(b"host", b"testserver")],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
        }

        await app(scope, receive, send)

        start = next(message for message in messages if message["type"] == "http.response.start")
        body = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
        headers = {key.decode(): value.decode() for key, value in start.get("headers", [])}
        return start["status"], headers, body.decode()

    return asyncio.run(call_app())


def test_health_returns_200():
    status_code, _headers, body = get("/health")

    assert status_code == 200
    assert json.loads(body)["status"] == "ok"


def test_dashboard_homepage_returns_200():
    status_code, _headers, body = get("/")

    assert status_code == 200
    assert "E-Commerce Churn Intelligence Dashboard" in body
    assert "Project Overview" in body


def test_dashboard_data_loaders_do_not_crash_when_files_are_missing(tmp_path: Path):
    dataset = load_performance(base_dir=tmp_path)
    context = load_dashboard_context(base_dir=tmp_path)

    assert dataset.records == []
    assert dataset.warning is not None
    assert context["performance"].records == []
    assert context["feature_importance"].records == []


def test_dashboard_json_endpoints_return_lists():
    endpoint_paths = [
        "/api/performance",
        "/api/feature-importance",
        "/api/fairness",
        "/api/drift",
        "/api/monitoring-summary",
    ]

    for path in endpoint_paths:
        status_code, _headers, body = get(path)

        assert status_code == 200
        assert isinstance(json.loads(body), list)
