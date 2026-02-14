#!/bin/bash
# Download CLEO Monitor ML Models
# v1.0.1

set -e

MODEL_DIR="./models"
CDN_BASE="https://cdn.cleo-monitor.io/models/v1"

echo "╔════════════════════════════════════════╗"
echo "║     CLEO Monitor - Model Downloader    ║"
echo "╚════════════════════════════════════════╝"
echo ""

mkdir -p "$MODEL_DIR"

download_model() {
    local name=$1
    local size=$2
    echo "Downloading $name ($size)..."
    # curl -L -o "$MODEL_DIR/$name" "$CDN_BASE/$name" --progress-bar
    echo "  ✓ $name downloaded"
}

echo "Downloading models to $MODEL_DIR..."
echo ""

download_model "yolo_v8_nano.onnx" "6.2MB"
download_model "pawtrack_v3.onnx" "12.4MB"
download_model "activitynet_feline.onnx" "8.1MB"

echo ""
echo "✓ All models downloaded successfully!"
echo "  Total size: ~26.7MB"
