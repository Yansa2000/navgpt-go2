"""Distributed local timing: episode trace, per-call spans, no prompt/credential logging.

Services write independent append-only files. Headers carry only opaque ids;
clients cannot select a server-side output path. perf_counter durations are
local; cross-host clock offsets are never interpreted as network latency.
"""
from __future__ import annotations
import contextvars
import functools
import inspect
import json
import os
from pathlib import Path
import re
import socket
import time
import uuid
from contextlib import contextmanager

_context = contextvars.ContextVar("navgpt_timing", default=None)
_HOST = socket.gethostname()
_ID = re.compile(r"^[0-9a-f]{32}$")


def timing_dir():
    return Path(os.environ.get("NAVGPT_TIMING_DIR", str(Path(__file__).resolve().parents[1] / "outputs/timing"))).resolve()


def current():
    value = _context.get()
    if value is not None:
        return value
    trace = os.environ.get("NAVGPT_TRACE_ID", "")
    return {"trace_id": trace, "span_id": os.environ.get("NAVGPT_PARENT_SPAN_ID")} if _ID.fullmatch(trace) else None


def active():
    return current() is not None


@contextmanager
def trace_context(trace_id, parent_id=None):
    if not _ID.fullmatch(trace_id or ""):
        yield
        return
    token = _context.set({"trace_id": trace_id, "span_id": parent_id if _ID.fullmatch(parent_id or "") else None})
    try:
        yield
    finally:
        _context.reset(token)


def headers():
    value = current()
    if not value:
        return {}
    return {"X-NavGPT-Trace-Id": value["trace_id"],
            "X-NavGPT-Parent-Span-Id": value.get("span_id") or ""}


def child_env():
    value = current()
    if not value:
        return {}
    return {"NAVGPT_TRACE_ID": value["trace_id"],
            "NAVGPT_PARENT_SPAN_ID": value.get("span_id") or "",
            "NAVGPT_TIMING_DIR": str(timing_dir())}


class Span:
    def __init__(self, category, name, **attributes):
        parent = current()
        self.enabled = parent is not None
        self.attributes = attributes
        self.token = None
        self.finished = False
        if self.enabled:
            self.trace_id = parent["trace_id"]
            self.span_id = uuid.uuid4().hex
            self.parent_id = parent.get("span_id")
            self.category, self.name = category, name
            self.start = time.perf_counter()

    def __enter__(self):
        if self.enabled:
            self.token = _context.set({"trace_id": self.trace_id, "span_id": self.span_id})
        return self

    def finish(self, error=False):
        if not self.enabled or self.finished:
            return
        self.finished = True
        end = time.perf_counter()
        record = {"trace_id": self.trace_id, "span_id": self.span_id, "parent_id": self.parent_id,
                  "category": self.category, "name": self.name, "host": _HOST, "pid": os.getpid(),
                  "start": self.start, "end": end, "duration_s": end - self.start,
                  "error": bool(error), "attributes": self.attributes}
        try:
            directory = timing_dir()
            directory.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(directory / (str(os.getpid()) + ".jsonl")), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, (json.dumps(record) + "\n").encode())
            finally:
                os.close(fd)
        except OSError:
            # Diagnostics must never change a navigation outcome.
            pass

    def __exit__(self, typ, value, tb):
        self.finish(error=typ is not None)
        if self.token is not None:
            _context.reset(self.token)


def timed(category, name=None):
    def decorate(fn):
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapped(*args, **kwargs):
                with Span(category, name or fn.__name__):
                    return await fn(*args, **kwargs)
        else:
            @functools.wraps(fn)
            def wrapped(*args, **kwargs):
                with Span(category, name or fn.__name__):
                    return fn(*args, **kwargs)
        return wrapped
    return decorate


class _Requests:
    """requests facade for our clients only; never monkey-patches third parties."""
    def __getattr__(self, key):
        import requests as original
        if key not in ("get", "post", "put", "delete", "request"):
            return getattr(original, key)
        def request(*args, **kwargs):
            if not active():
                return getattr(original, key)(*args, **kwargs)
            from urllib.parse import urlsplit
            url = args[1] if key == "request" else args[0]
            path = urlsplit(url).path
            category = "http.environment" if path.startswith(("/call/", "/env-panel/")) or path == "/health" else "http.vla"
            with Span(category, (key.upper() + " " + path)) as span:
                kwargs["headers"] = {**(kwargs.get("headers") or {}), **headers()}
                response = getattr(original, key)(*args, **kwargs)
                span.attributes["status_code"] = response.status_code
            response.json = timed("client.decode", "response.json")(response.json)
            return response
        return request


requests = _Requests()


def collect(trace_id, output):
    """Report inclusive and self times. Inclusive categories must not be summed."""
    records = []
    for p in timing_dir().glob("*.jsonl"):
        try:
            for line in p.read_text().splitlines():
                try:
                    row = json.loads(line)
                    if row.get("trace_id") == trace_id and all(k in row for k in ("span_id", "duration_s", "category", "start", "end", "host")):
                        records.append(row)
                except ValueError:
                    continue
        except OSError:
            continue
    children = {}
    for row in records:
        children.setdefault(row.get("parent_id"), []).append(row)
    totals = {}
    residuals = {}
    gpu_stream_s = 0.0
    first_responses = []
    for row in records:
        spans = []
        for child in children.get(row["span_id"], []):
            if child["host"] == row["host"]:
                a, b = max(row["start"], child["start"]), min(row["end"], child["end"])
                if b > a:
                    spans.append((a, b))
        merged = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        own = max(0, row["duration_s"] - sum(b - a for a, b in merged))
        row["self_s"] = own
        entry = totals.setdefault(row["category"], {"count": 0, "total_s": 0, "self_s": 0, "max_s": 0})
        entry["count"] += 1
        entry["total_s"] += row["duration_s"]
        entry["self_s"] += own
        entry["max_s"] = max(entry["max_s"], row["duration_s"])
        attributes = row.get("attributes") or {}
        gpu_stream_s += float(attributes.get("cuda_elapsed_ms", 0.0)) / 1000
        for key in ("first_response_headers_s", "first_visible_event_s", "first_visible_stream_delta_s"):
            if key in attributes:
                first_responses.append({"span_id": row["span_id"], "measurement": key,
                                        "duration_s": attributes[key]})
        if row["category"].startswith("http."):
            server = [c for c in children.get(row["span_id"], []) if c["category"].endswith(".server")]
            if server:
                # Durations, not timestamps: meaningful even across hosts.
                key = row["category"]
                residuals[key] = residuals.get(key, 0) + max(0, row["duration_s"] - sum(c["duration_s"] for c in server))
    report = {"trace_id": trace_id, "categories": totals,
              "vla_gpu_stream_elapsed_s": gpu_stream_s,
              "first_response_measurements": first_responses,
              "coverage": {"vla_service": "vla.server" in totals,
                           "environment_service": "environment.server" in totals,
                           "planner_http_request": "planner.request" in totals},
              "communication_and_client_residual_s": residuals,
              "notes": ["Inclusive total_s values overlap; do not add nested categories.",
                        "self_s subtracts direct child interval union on the same host only.",
                        "Remote GPT pure inference, queueing and one-way network latency are not observable.",
                        "Missing service spans require restarting updated services; missing is not zero."],
              "spans": records}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    import csv
    with output.with_suffix(".csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["category", "count", "total_s", "self_s", "max_s"])
        writer.writeheader()
        writer.writerows({"category": category, **values} for category, values in sorted(totals.items()))
    return {"trace_id": trace_id, "file": str(output), "categories": totals,
            "vla_gpu_stream_elapsed_s": gpu_stream_s,
            "coverage": report["coverage"], "communication_and_client_residual_s": residuals}
