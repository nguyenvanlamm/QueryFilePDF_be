#!/bin/bash

cd "$(dirname "$0")"

echo "Installing Python dependencies..."
pip install -q -r requirements.txt

echo "Starting PDF Query Backend Server..."
echo "API Documentation: http://localhost:8000/docs"
echo "Base URL: http://localhost:8000"
echo ""

python -m app.main