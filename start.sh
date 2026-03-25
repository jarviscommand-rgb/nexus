#!/bin/bash
# NEXUS — Bulletproof Startup Script
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PORT=${NEXUS_PORT:-7788}
PYTHON=""

# Find Python
for cmd in python3.11 python3.10 python3.9 python3; do
    if command -v $cmd &>/dev/null; then
        PYTHON=$cmd
        break
    fi
done

if [[ -z "$PYTHON" ]]; then
    echo "ERROR: Python 3 not found"
    exit 1
fi

# Auto-generate certs
if [[ ! -f cert.pem ]] || [[ ! -f key.pem ]]; then
    openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem -days 365 -nodes \
        -subj "/C=US/ST=Local/L=Local/O=NEXUS/CN=localhost" 2>/dev/null
fi

# Create directories
mkdir -p data/photos data/face_id_cache

# Kill existing instance on same port
lsof -ti :$PORT 2>/dev/null | xargs kill -9 2>/dev/null || true
sleep 1

# API Keys
export SERPAPI_KEY="266579edd70294250e3baa65a10c72e60cb15b027794db3d875e04ccd89e0f59"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"

# Start
echo "Starting NEXUS on port $PORT..."
exec $PYTHON -m uvicorn main:app \
    --host 0.0.0.0 \
    --port $PORT \
    --ssl-keyfile key.pem \
    --ssl-certfile cert.pem \
    --log-level info
