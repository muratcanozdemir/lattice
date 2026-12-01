#!/usr/bin/env bash
# Run a small LLM and an embedding model locally, CPU only, for the live
# tests:
#
#   scripts/live/llm.sh start     # pull and start (first start downloads ~1.2 GB)
#   uv run pytest tests/live -m live
#   scripts/live/llm.sh stop
#
# One llama.cpp server in router mode on 127.0.0.1:${LATTICE_LIVE_PORT:-8080},
# serving the models in models.ini. Models are cached in ~/.cache/llama.cpp.
set -euo pipefail

# pinned by digest: the server's behaviour (grammars, router) is what's tested
image=ghcr.io/ggml-org/llama.cpp@sha256:01f079003282151449ae212b690633a1493c892d1828e69f5cf6adbb4e76e2ef
name=lattice-live-llm
port=${LATTICE_LIVE_PORT:-8080}
here=$(cd "$(dirname "$0")" && pwd)

case ${1:-} in
  start)
    docker rm -f "$name" >/dev/null 2>&1 || true
    mkdir -p "$HOME/.cache/llama.cpp"
    docker run -d --name "$name" -p "127.0.0.1:$port:8080" \
      -v "$HOME/.cache/llama.cpp:/root/.cache/llama.cpp" \
      -v "$here/models.ini:/models.ini:ro" \
      "$image" --models-preset /models.ini --host 0.0.0.0 --port 8080 >/dev/null
    echo "waiting for http://127.0.0.1:$port ..."
    for _ in $(seq 1 120); do
      if curl -sf "http://127.0.0.1:$port/health" >/dev/null; then
        echo "ready. Run the live tests with:"
        echo "  LATTICE_LIVE_BASE_URL=http://127.0.0.1:$port uv run pytest tests/live -m live"
        exit 0
      fi
      sleep 2
    done
    echo "server did not become ready; see: docker logs $name" >&2
    exit 1
    ;;
  stop)
    docker rm -f "$name" >/dev/null 2>&1 || true
    echo stopped
    ;;
  *)
    echo "usage: $0 start|stop" >&2
    exit 2
    ;;
esac
