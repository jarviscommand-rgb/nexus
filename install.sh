#!/bin/bash
# NEXUS Behavioral Intelligence Platform — Installer
# Usage: curl -sSL https://... | bash
# Or: bash install.sh

set -e
BOLD="\033[1m"
GREEN="\033[0;32m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
NC="\033[0m"

echo -e "${BOLD}${GREEN}NEXUS Behavioral Intelligence Platform — Installer${NC}"
echo ""

# Check macOS
if [[ "$(uname)" != "Darwin" ]]; then
    echo -e "${RED}Error: NEXUS requires macOS (Apple Silicon recommended)${NC}"
    exit 1
fi

# Check Python 3.9+
PYTHON=""
for cmd in python3.11 python3.10 python3.9 python3; do
    if command -v $cmd &>/dev/null; then
        ver=$($cmd --version 2>&1 | grep -oE "[0-9]+\.[0-9]+")
        major=$(echo $ver | cut -d. -f1)
        minor=$(echo $ver | cut -d. -f2)
        if (( major >= 3 && minor >= 9 )); then
            PYTHON=$cmd
            break
        fi
    fi
done

if [[ -z "$PYTHON" ]]; then
    echo -e "${RED}Error: Python 3.9+ required. Install with: brew install python@3.11${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python: $($PYTHON --version)${NC}"

# Check/install dependencies
echo -e "\n${BOLD}Installing Python dependencies...${NC}"
$PYTHON -m pip install --upgrade pip
$PYTHON -m pip install -r requirements.txt

# Download nltk data
echo -e "\n${BOLD}Downloading NLTK data...${NC}"
$PYTHON -c "import nltk; nltk.download('vader_lexicon', quiet=True)" 2>/dev/null || true

# Generate self-signed certs if missing
if [[ ! -f cert.pem ]] || [[ ! -f key.pem ]]; then
    echo -e "\n${BOLD}Generating SSL certificates...${NC}"
    openssl req -x509 -newkey rsa:2048 -keyout key.pem -out cert.pem -days 365 -nodes \
        -subj "/C=US/ST=Local/L=Local/O=NEXUS/CN=localhost" 2>/dev/null
    echo -e "${GREEN}✓ SSL certificates generated${NC}"
fi

# Create data directory
mkdir -p data/photos data/face_id_cache

# Detect port
PORT=${NEXUS_PORT:-7788}

# Check if OpenAI key is set
if [[ -z "$OPENAI_API_KEY" ]]; then
    echo -e "\n${YELLOW}⚠ OPENAI_API_KEY not set — transcription and GPT-4o reports will be disabled${NC}"
    echo -e "${YELLOW}  Set it with: export OPENAI_API_KEY=your-key${NC}"
fi

echo -e "\n${BOLD}${GREEN}═══════════════════════════════════════${NC}"
echo -e "${BOLD}${GREEN}  NEXUS is ready!${NC}"
echo -e "${BOLD}${GREEN}═══════════════════════════════════════${NC}"
echo -e ""
echo -e "  Start: $PYTHON -m uvicorn main:app --host 0.0.0.0 --port $PORT --ssl-keyfile key.pem --ssl-certfile cert.pem"
echo -e "  Or:    bash start.sh"
echo -e ""
echo -e "  URLs:"
echo -e "    Main UI:    https://$(hostname):$PORT/"
echo -e "    Dashboard:  https://$(hostname):$PORT/dashboard.html"
echo -e "    Tactical:   https://$(hostname):$PORT/tactical.html?key=nexus2024"
echo -e ""
