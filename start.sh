#!/bin/bash
# Start the CodeForge AI analyzer server
echo "🚀 Starting CodeForge AI..."
cd "$(dirname "$0")"
python3 -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
