#!/usr/bin/env bash

set -euo pipefail

readonly SSH_TARGET="${CUBA_SSH_TARGET:-}"
readonly LOCAL_PORT="11435"
readonly OLLAMA_URL="http://127.0.0.1:${LOCAL_PORT}"
readonly MODEL="qwen3:8b"

if [[ -z "${SSH_TARGET}" ]]; then
  echo "Set CUBA_SSH_TARGET first (for example: user@server.example.com)." >&2
  exit 1
fi

if [[ $# -gt 0 ]]; then
  question="$*"
else
  read -r -p "Question: " question
fi

if [[ -z "${question//[[:space:]]/}" ]]; then
  echo "Question cannot be empty." >&2
  exit 1
fi

if ! curl --silent --fail --max-time 2 "${OLLAMA_URL}/api/tags" >/dev/null; then
  echo "Opening SSH tunnel to ${SSH_TARGET}..." >&2
  ssh -f -N \
    -L "${LOCAL_PORT}:127.0.0.1:11434" \
    -o ExitOnForwardFailure=yes \
    "${SSH_TARGET}"

  for _ in {1..10}; do
    if curl --silent --fail --max-time 2 "${OLLAMA_URL}/api/tags" >/dev/null; then
      break
    fi
    sleep 1
  done
fi

if ! curl --silent --fail --max-time 2 "${OLLAMA_URL}/api/tags" >/dev/null; then
  echo "Could not connect to Ollama through the SSH tunnel." >&2
  exit 1
fi

OLLAMA_HOST="${OLLAMA_URL}" ollama run --hidethinking "${MODEL}" "${question}"
