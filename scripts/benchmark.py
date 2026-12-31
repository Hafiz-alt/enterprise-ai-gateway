#!/usr/bin/env python3
"""Run an isolated, sequential localhost-only gateway smoke test and latency sample.

Build the real gateway first. No API keys, paid LLM calls or load on a remote
service are needed. On first launch, FastEmbed may download public model files.
"""
import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import tempfile
import threading
import time

HOST = "127.0.0.1"
ROUTE = "/v1/chat/completions"
MODEL = "fixture-model"
PROMPT = "Explain the phases of the moon."
CONTENT = "A deterministic mock completion."
FIXTURE = {
    "id": "chatcmpl-local",
    "object": "chat.completion",
    "created": 1,
    "model": MODEL,
    "choices": [{
        "index": 0,
        "message": {"role": "assistant", "content": CONTENT},
        "finish_reason": "stop",
    }],
    "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
}


class MockHandler(BaseHTTPRequestHandler):
    """Respond only to the local gateway's completion and telemetry requests."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def reply(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/v1/traces":
            self.reply(HTTPStatus.OK, b"", "application/x-protobuf")
            return
        if self.path != ROUTE:
            self.reply(HTTPStatus.NOT_FOUND, b"{}")
            return
        if self.headers.get("Authorization") != "Bearer local-benchmark-only":
            self.reply(HTTPStatus.UNAUTHORIZED, b"{}")
            return
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError):
            self.reply(HTTPStatus.BAD_REQUEST, b"{}")
            return
        if payload.get("model") != MODEL:
            self.reply(HTTPStatus.BAD_REQUEST, b"{}")
            return
        with self.server.count_lock:
            self.server.completion_calls += 1
        if payload.get("stream"):
            chunks = [
                {"role": "assistant"},
                {"content": CONTENT},
                {},
            ]
            events = [
                "data: " + json.dumps({
                    "id": FIXTURE["id"],
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": MODEL,
                    "choices": [{"index": 0, "delta": delta,
                                 "finish_reason": "stop" if not delta else None}],
                }) + "\n\n"
                for delta in chunks
            ]
            self.reply(HTTPStatus.OK, ("".join(events) + "data: [DONE]\n\n").encode(),
                       "text/event-stream")
        else:
            self.reply(HTTPStatus.OK, json.dumps(FIXTURE).encode())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def free_port():
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


def request(port, method, route, payload=None, timeout=60):
    connection = http.client.HTTPConnection(HOST, port, timeout=timeout)
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    start = time.perf_counter_ns()
    try:
        connection.request(method, route, body=body, headers=headers)
        response = connection.getresponse()
        data = response.read()
        elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
        return response.status, response.headers, data, elapsed_ms
    finally:
        connection.close()


def wait_for_health(port, process, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        require(process.poll() is None, "Gateway exited before becoming ready.")
        try:
            status, _, body, _ = request(port, "GET", "/health", timeout=1)
            if status == 200 and json.loads(body).get("status") == "ok":
                return
        except (OSError, http.client.HTTPException, ValueError):
            pass
        time.sleep(0.25)
    raise RuntimeError("Gateway did not become ready before startup timeout.")


def completion(port, prompt=PROMPT, stream=False):
    return request(port, "POST", ROUTE, {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
    })


def check_json(result, expected_cache):
    status, headers, body, elapsed = result
    require(status == 200, f"Expected HTTP 200, got {status}: {body[:300]!r}")
    require(headers.get("X-Cache") == expected_cache,
            f"Expected X-Cache {expected_cache}, got {headers.get('X-Cache')}")
    data = json.loads(body)
    require(data["choices"][0]["message"]["content"] == CONTENT, "Unexpected completion.")
    require(data["model"] == MODEL, "Unexpected completion model.")
    return elapsed


def check_sse(result, expected_cache):
    status, headers, body, _ = result
    require(status == 200, f"Expected SSE HTTP 200, got {status}")
    require(headers.get("X-Cache") == expected_cache, "Unexpected SSE cache status.")
    require(headers.get("Content-Type", "").startswith("text/event-stream"),
            "Expected text/event-stream.")
    events = [line[5:].strip() for line in body.decode().splitlines() if line.startswith("data:")]
    require(bool(events) and events[-1] == "[DONE]", "SSE stream missing [DONE].")
    content = "".join(
        json.loads(event)["choices"][0]["delta"].get("content", "")
        for event in events[:-1]
    )
    require(content == CONTENT, "Unexpected SSE replay content.")


def run_smoke(port, mock, samples):
    first_ms = check_json(completion(port), "MISS")
    check_json(completion(port), "HIT")  # untimed warm-up
    latencies = [check_json(completion(port), "HIT") for _ in range(samples)]
    check_sse(completion(port, stream=True), "HIT")
    with mock.count_lock:
        require(mock.completion_calls == 1, "Expected only one upstream completion call.")
    other_prompt = "List five ingredients used to bake sourdough bread."
    check_sse(completion(port, prompt=other_prompt, stream=True), "MISS")
    check_json(completion(port, prompt=other_prompt), "HIT")
    with mock.count_lock:
        require(mock.completion_calls == 2, "Expected exactly two upstream completion calls.")
    ordered = sorted(latencies)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
    return {
        "environment": {"platform": platform.platform(),
                        "python": platform.python_version(),
                        "logical_cpu_count": os.cpu_count()},
        "workload": {"provider": "localhost mock, no artificial delay",
                     "concurrency": 1, "warm_hit_samples": samples,
                     "similarity_threshold": 0.99,
                     "http_timing": "new local HTTP connection; full response body",
                     "excluded": "gateway startup and first warm-up hit"},
        "first_miss_ms": round(first_ms, 3),
        "warm_hit_p50_ms": round(statistics.median(latencies), 3),
        "warm_hit_p95_ms": round(p95, 3),
        "warm_hit_min_ms": round(min(latencies), 3),
        "warm_hit_max_ms": round(max(latencies), 3),
        "upstream_completion_calls": 2,
        "checks": "MISS, repeated HIT, cached SSE replay, upstream SSE, and SSE-to-JSON cache",
    }


def bounded_int(minimum, maximum):
    def parse(value):
        number = int(value)
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"Expected {minimum}–{maximum}")
        return number
    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", type=Path, required=True, help="Built ai-gateway binary")
    parser.add_argument("--samples", type=bounded_int(1, 1000), default=30)
    parser.add_argument("--startup-timeout", type=bounded_int(1, 900), default=180)
    args = parser.parse_args()
    binary = args.gateway.resolve(strict=True)
    with ThreadingHTTPServer((HOST, 0), MockHandler) as mock:
        mock.completion_calls = 0
        mock.count_lock = threading.Lock()
        thread = threading.Thread(target=mock.serve_forever, daemon=True)
        thread.start()
        mock_url = f"http://{HOST}:{mock.server_port}"
        gateway_port = free_port()
        while gateway_port == mock.server_port:
            gateway_port = free_port()
        env = os.environ.copy()
        for name in ("OPENAI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                     "OTEL_EXPORTER_OTLP_HEADERS", "OTEL_EXPORTER_OTLP_TRACES_HEADERS"):
            env.pop(name, None)
        env.update({
            "GATEWAY_HOST": HOST,
            "GATEWAY_PORT": str(gateway_port),
            "UPSTREAM_URL": mock_url + ROUTE,
            "OPENAI_API_KEY": "local-benchmark-only",
            "OTEL_EXPORTER_OTLP_ENDPOINT": mock_url,
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": mock_url + "/v1/traces",
            "NO_PROXY": HOST + ",localhost",
            "no_proxy": HOST + ",localhost",
            "SIMILARITY_THRESHOLD": "0.99",
            "CACHE_MAX_CAPACITY": "100",
            "CACHE_TTL_SECS": "3600",
            "RUST_LOG": "warn",
        })
        with tempfile.TemporaryFile(mode="w+b") as log:
            process = subprocess.Popen([str(binary)], env=env, stdout=log,
                                       stderr=subprocess.STDOUT)
            try:
                wait_for_health(gateway_port, process, args.startup_timeout)
                result = run_smoke(gateway_port, mock, args.samples)
                print(json.dumps(result, indent=2))
            except Exception:
                log.seek(0)
                print(log.read().decode(errors="replace")[-8000:])
                raise
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                mock.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
