#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "📦 Installing dependencies..."
pip3 install -r requirements.txt -q
mkdir -p data/photos
# macOS: enable AVFoundation auth request so camera permission dialog appears
export OPENCV_AVFOUNDATION_SKIP_AUTH=0
echo "🚀 Starting Attendance App on http://0.0.0.0:7788"
python3 -m uvicorn main:app --host 0.0.0.0 --port 7788 --reload
