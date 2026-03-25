#!/bin/bash
# Deploy attendance-app to Max (100.64.92.46)
set -e
MAX="max@100.64.92.46"
SSH="ssh -i ~/.ssh/beliplus_mac"
RSYNC="rsync -avz -e 'ssh -i ~/.ssh/beliplus_mac'"

echo "📦 Syncing files to Max..."
rsync -avz -e "ssh -i ~/.ssh/beliplus_mac" \
  ~/attendance-app/ ${MAX}:~/attendance-app/ \
  --exclude='.git' --exclude='data/' --exclude='__pycache__'

echo "🔑 Generating SSL cert on Max (if not present)..."
$SSH $MAX 'cd ~/attendance-app && [ ! -f cert.pem ] && openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes -subj "/CN=attendance-app" -addext "subjectAltName=IP:100.64.92.46,IP:192.168.1.130,IP:127.0.0.1" || echo "Cert already exists"'

echo "🔄 Restarting app on Max..."
$SSH $MAX 'pkill -f "uvicorn main:app" || true; cd ~/attendance-app && nohup python3 -m uvicorn main:app --host 0.0.0.0 --port 7788 --ssl-keyfile key.pem --ssl-certfile cert.pem > /tmp/attendance.log 2>&1 &'

echo "✅ Deployed! App at https://100.64.92.46:7788"
echo "   (Accept self-signed cert warning on first visit)"
