# Local verification — 2026-12-31

One reproducible development run against the real gateway, using a deterministic mock LLM provider and a loopback OTLP sink. **No paid LLM calls were made.** The result is evidence of this particular local path, not a production SLA, a comprehensive API compatibility test, or a measured reduction against a commercial LLM provider.

## Environment and setup

- Linux x86-64 (kernel 6.18.64, glibc 2.41), shared instance exposing 9 logical CPUs on AMD EPYC 7763.
- Rust 1.101.0, Cargo locked dependency set from this repository, debug/unoptimized build (`CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_INCREMENTAL=0`).
- Python 3.12.16.
- System ONNX Runtime 1.21.0 dynamically linked through `ORT_LIB_LOCATION`, with the pinned Rust `ort-sys = 2.0.0-rc.4` bindings.
- AllMiniLML6V2 model from [Qdrant/all-MiniLM-L6-v2-onnx](https://huggingface.co/Qdrant/all-MiniLM-L6-v2-onnx/tree/d13954661f83248295ba75c1ed411eef3b7b936e), revision `d13954661f83248295ba75c1ed411eef3b7b936e`. Downloaded `model.onnx` SHA-256 `bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5`.
- The run used a fresh gateway process, a single sequential client, fresh HTTP connection per sample, 30 measured warm hits and one unmeasured warm-up, two distinct prompts, no artificial provider delay and threshold 0.99.

## Commands

```bash
# Use Rust 1.101.0 and a compatible installed ONNX Runtime library.
# FASTEMBED_CACHE_PATH optionally points to pre-downloaded model files.
export ORT_LIB_LOCATION=/path/to/onnxruntime/lib
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0
cargo test --locked --bins
cargo build --locked --bin ai-gateway
python3 scripts/benchmark.py --gateway target/debug/ai-gateway --samples 30 --startup-timeout 120
```

The automatic legacy ONNX binary download failed TLS verification in this environment; a system ONNX library was already installed, so its directory was used instead (with a `libonnxruntime.so` symlink in that temporary directory). The automatic Hugging Face model download also failed. The files were fetched over verified HTTPS from the exact public model revision above into a normal HF Hub cache. To reproduce the latter fallback with curl on Linux:

```bash
revision=d13954661f83248295ba75c1ed411eef3b7b936e
export FASTEMBED_CACHE_PATH="$PWD/fastembed_cache"
cache="$FASTEMBED_CACHE_PATH/models--Qdrant--all-MiniLM-L6-v2-onnx"
mkdir -p "$cache/refs" "$cache/snapshots/$revision"
printf '%s' "$revision" > "$cache/refs/main"
for f in model.onnx tokenizer.json config.json special_tokens_map.json tokenizer_config.json; do
  curl --fail --location "https://huggingface.co/Qdrant/all-MiniLM-L6-v2-onnx/resolve/$revision/$f" \
    -o "$cache/snapshots/$revision/$f" || exit 1
done
```

## Rust unit tests

```text
running 5 tests
test cache::tests::test_cosine_similarity_empty_or_mismatched ... ok
test cache::tests::test_cosine_similarity_opposite ... ok
test cache::tests::test_cosine_similarity_identical ... ok
test cache::tests::test_cosine_similarity_scaled_vectors ... ok
test cache::tests::test_cosine_similarity_orthogonal ... ok

test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

Both binary targets compiled. The pre-download binary has no independent Rust unit tests.

## Raw benchmark result

```json
{
  "environment": {
    "platform": "Linux-6.18.64-x86_64-with-glibc2.41",
    "python": "3.12.16",
    "logical_cpu_count": 9
  },
  "workload": {
    "provider": "localhost mock, no artificial delay",
    "concurrency": 1,
    "warm_hit_samples": 30,
    "similarity_threshold": 0.99,
    "http_timing": "new local HTTP connection; full response body",
    "excluded": "gateway startup and first warm-up hit"
  },
  "first_miss_ms": 42.346,
  "warm_hit_p50_ms": 6.264,
  "warm_hit_p95_ms": 18.337,
  "warm_hit_min_ms": 3.366,
  "warm_hit_max_ms": 25.614,
  "upstream_completion_calls": 2,
  "checks": "MISS, repeated HIT, cached SSE replay, upstream SSE, and SSE-to-JSON cache"
}
```

All HTTP and SSE checks passed, and the independent mock counter recorded two completion calls for the whole run. Latency timings include the client's new loopback HTTP connection and full response body. SSE checks are functional; their replay duration is not included in the non-streaming latency sample.

The Docker build, Windows execution, optimized release performance, concurrent workloads, semantic equivalence across varied prompts, and commercial-provider requests were **not** verified by this run. Re-run on your own hardware before drawing performance conclusions.
