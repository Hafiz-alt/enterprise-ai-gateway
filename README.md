<div align="center">

# ⚡ Enterprise AI Gateway (Rust)

**Asynchronous OpenAI-compatible LLM proxy with local semantic response caching, Server-Sent Events (SSE), and OpenTelemetry tracing.**

[![Rust](https://img.shields.io/badge/Rust-2021-orange?logo=rust)](https://www.rust-lang.org/)
[![Axum](https://img.shields.io/badge/Axum-0.7-blue?logo=tokio)](https://github.com/tokio-rs/axum)
[![Tokio](https://img.shields.io/badge/Tokio-Async-black?logo=tokio)](https://tokio.rs/)
[![Moka](https://img.shields.io/badge/Moka-In--Memory_Cache-brightgreen)](https://github.com/moka-rs/moka)
[![FastEmbed](https://img.shields.io/badge/FastEmbed-Local_ONNX-purple)](https://github.com/Anush008/fastembed-rs)
[![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-Langfuse_OTLP-blueviolet?logo=opentelemetry)](https://langfuse.com)
[![Docker](https://img.shields.io/badge/Docker-Immutable_Multi--Stage-2496ED?logo=docker)](https://www.docker.com/)

</div>

---

## What it demonstrates

- **Semantic response caching:** local AllMiniLML6V2 embeddings via FastEmbed/ONNX, cosine similarity, and an in-memory Moka cache with TTL and capacity settings. A hit can avoid forwarding the request to the LLM provider.
- **Streaming:** proxies upstream Server-Sent Events and replays compatible cached text responses word by word (with a 10 ms inter-chunk delay).
- **Observability:** OpenTelemetry spans record cache hit/miss, similarity, token usage where available, and embedding/search work; OTLP export can target Langfuse or a local collector.
- **Deployment:** a multi-stage Dockerfile is designed to download the embedding model at build time, then run the gateway as non-root. Local Cargo execution is also supported.

### Architecture

```
Client (OpenAI SDK / curl)
         │
         ▼
Axum /v1/chat/completions
         │
         ▼
Local embedding → cosine similarity vector scan
         │
         ├─ HIT  → Moka cached JSON → JSON or SSE replay
         │
         └─ MISS → upstream LLM
                      ├─ JSON response → cache
                      └─ SSE → forward, buffer text → synthetic cached JSON

OpenTelemetry spans → configurable OTLP exporter
```

| Component | Implementation |
|---|---|
| HTTP and async runtime | Axum, Tokio, Reqwest |
| Embedding and similarity | FastEmbed / ONNX, cosine similarity |
| Response store | Moka async cache |
| Telemetry | OpenTelemetry, tracing, Langfuse-compatible OTLP |
| Packaging | Cargo and multi-stage Docker |

## Reproduce a local smoke test and latency sample

This uses the real gateway binary against a deterministic local HTTP fixture instead of a paid LLM provider. The runner configures a local telemetry sink and a dummy API key, checks response bodies and cache headers, and independently counts upstream completion calls. The first run may download public ONNX runtime/model dependencies.

Prerequisites: Rust/Cargo (tested with Rust 1.101.0), Python 3.8+ (standard library only), and enough memory for the embedding model.

```bash
git clone https://github.com/Hafiz-alt/enterprise-ai-gateway.git
cd enterprise-ai-gateway

cargo test --locked --bins
cargo build --locked --release --bin ai-gateway

python3 scripts/benchmark.py --gateway target/release/ai-gateway --samples 30
```

On Windows PowerShell, use `python scripts/benchmark.py --gateway target/release/ai-gateway.exe --samples 30` after the same Cargo commands.

The script launches and stops its own gateway and mock provider on loopback addresses. It verifies:

1. Fresh request returns `X-Cache: MISS` with the expected JSON.
2. Repeated prompts return `X-Cache: HIT` and the same completion.
3. A cached completion can be replayed as SSE, ending with `[DONE]`.
4. A distinct streaming request is forwarded upstream, then available as cached non-streaming JSON.
5. Exactly two completion calls reached the mock for the entire run.

It reports the first miss separately and p50/p95/min/max for repeated warm hits, in milliseconds, with the host environment and sample size. These are **sequential local fixture measurements**, not an external-provider latency reduction or a production concurrency claim. No artificial streaming delay is included in the non-streaming hit timings. Results vary with CPU, build mode, embedding model and cache size.

**Verified local run (2026-12-31):** five Rust unit tests passed; the real gateway passed every HTTP/SSE/cache check in the local harness. On Linux x86-64, 9 logical CPUs, Rust 1.101.0 debug build and system ONNX Runtime 1.21.0, 30 warm-hit requests had p50 **6.264 ms** and p95 **18.337 ms**; exactly two requests reached the mock provider. See [run details and raw results](docs/local-benchmark.md), including the model-cache setup and environment. This is one local run, not a general claim or an optimized-release benchmark.

The legacy `load_test.js` is a separate k6 stress-test example, not the source of verified results. It requires an explicit local-mock opt-in. Do not run it against a paid provider or a service you do not operate; the local Python runner is the recommended starting point.

## Run the gateway

For a manual test with a real provider, supply your own credentials (requests may incur charges). Keep API keys in environment variables, not source files. A local mock is preferable for evaluations.

```bash
export OPENAI_API_KEY="your-api-key"
export GATEWAY_HOST=127.0.0.1
# Set the desired OTLP endpoint before running.
export OTEL_EXPORTER_OTLP_ENDPOINT="http://127.0.0.1:4318"
cargo run --locked --release --bin ai-gateway
```

```bash
curl http://127.0.0.1:8080/health

curl -i http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"Hello!"}]}'

curl -N -i http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"Hello!"}]}'
```

Docker image build (downloads dependencies/model at build time):

```bash
docker build -t enterprise-ai-gateway:latest .
docker run --rm -p 127.0.0.1:8080:8080 \
  -e OPENAI_API_KEY \
  -e LANGFUSE_PUBLIC_KEY \
  -e LANGFUSE_SECRET_KEY \
  enterprise-ai-gateway:latest
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | Required for cache misses | Upstream API key |
| `UPSTREAM_URL` | OpenAI chat completions URL | Target provider endpoint |
| `GATEWAY_HOST` | `0.0.0.0` | Listening address; set to `127.0.0.1` for local development |
| `GATEWAY_PORT` | `8080` | Listen port |
| `SIMILARITY_THRESHOLD` | `0.92` | Minimum cosine similarity |
| `CACHE_MAX_CAPACITY` | `10000` | Moka cache capacity |
| `CACHE_TTL_SECS` | `3600` | Moka cache TTL |
| `FASTEMBED_CACHE_PATH` | FastEmbed default (Docker: `/app/fastembed_cache`) | Local embedding model files |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Langfuse cloud | Configure explicitly for local testing |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | — | Optional Langfuse credentials |

## Prototype limitations

This is a portfolio/engineering prototype, not a production-ready multi-tenant gateway:

- The cache key currently uses the last user message only. It does not isolate tenants, models, system prompts, conversation history or generation parameters. Never share this cache between users or use it with private or sensitive prompts. Similar prompts can also require different answers; matching embeddings does not prove answer equivalence.
- The vector index is a linear scan; latency and memory use depend on cache size. Cache entries are local to a process and are not persisted across restarts.
- SSE handling is aimed at basic text completions; it does not establish full OpenAI API compatibility.
- There is no client authentication, authorization, rate limiting, or production security review. Telemetry export is configurable but may send metadata externally; use local fixtures or approved collectors.
- Docker runtime model pre-baking is a deployment design, not a guarantee of audited air-gapped operation.

Future work: scoped cache keys, safer streaming failure handling, authentication, benchmark baselines across cache sizes, and automated integration tests.
