#!/bin/bash
set -e

PLIST_NAME="com.nexus.attendance.plist"
PLIST_SRC="$(cd "$(dirname "$0")" && pwd)/${PLIST_NAME}"
PLIST_DEST="$HOME/Library/LaunchAgents/${PLIST_NAME}"
SERVICE_LABEL="com.nexus.attendance"

echo "=== NEXUS Attendance Service Installer ==="
echo ""

# Ensure LaunchAgents directory exists
mkdir -p "$HOME/Library/LaunchAgents"

# Copy plist to LaunchAgents
echo "[1/4] Copying ${PLIST_NAME} to ~/Library/LaunchAgents/ ..."
cp "$PLIST_SRC" "$PLIST_DEST"
echo "       Done."

# Unload existing service (ignore errors if not loaded)
echo "[2/4] Unloading existing service (if any) ..."
launchctl unload "$PLIST_DEST" 2>/dev/null || true
echo "       Done."

# Load the service
echo "[3/4] Loading service ..."
launchctl load "$PLIST_DEST"
echo "       Done."

# Wait and verify
echo "[4/4] Verifying service is running ..."
sleep 2

if launchctl list | grep -q "$SERVICE_LABEL"; then
    echo ""
    echo "SUCCESS: ${SERVICE_LABEL} is running."
    echo ""
    launchctl list | grep "$SERVICE_LABEL"
    echo ""
    echo "Logs: /tmp/nexus-attendance.log"
    echo "URL:  https://localhost:7788"
else
    echo ""
    echo "FAILURE: ${SERVICE_LABEL} does not appear to be running."
    echo "Check logs at /tmp/nexus-attendance.log"
    exit 1
fi
