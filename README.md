# CLEO Monitor v1.0.1

```
 ██████╗██╗     ███████╗ ██████╗ 
██╔════╝██║     ██╔════╝██╔═══██╗
██║     ██║     █████╗  ██║   ██║
██║     ██║     ██╔══╝  ██║   ██║
╚██████╗███████╗███████╗╚██████╔╝
 ╚═════╝╚══════╝╚══════╝ ╚═════╝ 
```

**Real-time feline activity monitoring system using LTE-connected camera hardware and edge ML inference.**

[![Node.js](https://img.shields.io/badge/Node.js-18.x-green.svg)](https://nodejs.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)]()

---

## Overview

CLEO Monitor is a lightweight, portable cat monitoring system designed for outdoor tracking of domestic felines. It combines a Raspberry Pi Zero 2W, SIM7600 LTE modem, and wide-angle camera module to provide real-time behavioral analysis streamed over cellular networks.

### Key Features

- 🐱 **Real-time Activity Classification** — Detects exploring, resting, stalking, hunting, and 8+ other behavioral states
- 📡 **LTE Connectivity** — Stream anywhere with cellular coverage via SIM7600 modem
- 🧠 **Edge ML Inference** — YOLOv8-nano + custom PawTrack model runs locally on device
- 🔋 **Low Power** — Optimized for 4-6 hour battery life on 10000mAh pack
- 🌐 **Web Dashboard** — Real-time control interface with timeline scrubbing

---

## Hardware Requirements

| Component | Model | Notes |
|-----------|-------|-------|
| SBC | Raspberry Pi Zero 2W | ARM Cortex-A53 quad-core |
| Camera | Arducam 12MP IMX708 | Wide-angle lens recommended |
| Modem | SIM7600G-H | LTE Cat-4, GPS capable |
| Power | 10000mAh USB-C PD | 5V/3A minimum |
| Enclosure | IP67 weatherproof case | Custom 3D print files in `/hardware` |

---

## Installation

### Prerequisites

```bash
# Node.js 18.x
curl -fsSL https://deb.nodesource.com/setup_18.x | sudo -E bash -
sudo apt-get install -y nodejs

# System dependencies
sudo apt-get install -y libopencv-dev python3-opencv ffmpeg
```

### Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/cleo_monitor.git
cd cleo_monitor

# Install dependencies
npm install

# Copy example config
cp config/config.example.json config/config.json

# Download ML models (~45MB)
npm run download-models

# Start monitor
npm run start
```

---

## Configuration

Edit `config/config.json`:

```json
{
  "stream": {
    "quality": 75,
    "resolution": "1280x720",
    "framerate": 15
  },
  "modem": {
    "port": "/dev/ttyUSB2",
    "apn": "fast.t-mobile.com",
    "baudRate": 115200
  },
  "inference": {
    "modelPath": "./models",
    "confidenceThreshold": 0.65,
    "nmsThreshold": 0.45
  },
  "server": {
    "port": 3847,
    "authToken": "your-secure-token-here"
  }
}
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     CLEO Monitor System                      │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   Camera    │───▶│  Capture    │───▶│  Inference  │     │
│  │   Module    │    │  Pipeline   │    │   Engine    │     │
│  └─────────────┘    └─────────────┘    └──────┬──────┘     │
│                                               │             │
│  ┌─────────────┐    ┌─────────────┐    ┌──────▼──────┐     │
│  │   SIM7600   │◀───│   Stream    │◀───│  Activity   │     │
│  │   Modem     │    │   Server    │    │  Classifier │     │
│  └──────┬──────┘    └─────────────┘    └─────────────┘     │
│         │                                                   │
│         ▼                                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │                  LTE Network                         │   │
│  └─────────────────────────────────────────────────────┘   │
│                          │                                  │
└──────────────────────────┼──────────────────────────────────┘
                           ▼
              ┌─────────────────────────┐
              │    Web Dashboard        │
              │    (Control Interface)  │
              └─────────────────────────┘
```

---

## ML Models

| Model | Size | Purpose | Accuracy |
|-------|------|---------|----------|
| `yolo_v8_nano.onnx` | 6.2MB | Object detection | mAP@50: 0.72 |
| `pawtrack_v3.onnx` | 12.4MB | Cat pose estimation | PCK@0.2: 0.89 |
| `activitynet_feline.onnx` | 8.1MB | Behavior classification | Top-1: 0.94 |

Models are quantized INT8 for edge deployment. Training data: 47,000 annotated frames across 12 activity classes.

---

## API Reference

### WebSocket Events

```javascript
// Connect to stream
const ws = new WebSocket('wss://your-server:3847/stream');

// Incoming events
ws.on('frame', (data) => {
  // { timestamp, jpeg_b64, inference }
});

ws.on('activity', (data) => {
  // { activity, confidence, duration }
});

ws.on('detection', (data) => {
  // { objects: [{ label, confidence, bbox }] }
});
```

### REST Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/status` | System health check |
| GET | `/api/stream/config` | Current stream settings |
| POST | `/api/stream/config` | Update stream settings |
| GET | `/api/timeline/:start/:end` | Fetch historical data |
| POST | `/api/activity/override` | Manual activity classification |

---

## Project Structure

```
cleo_monitor/
├── src/
│   ├── start-monitor.js      # Main entry point
│   ├── start-controller.js   # Control interface server
│   ├── models/
│   │   ├── inference.js      # ONNX runtime wrapper
│   │   ├── yolo.js           # YOLOv8 detection
│   │   ├── pawtrack.js       # Pose estimation
│   │   └── activity.js       # Behavior classifier
│   ├── utils/
│   │   ├── camera.js         # V4L2 capture
│   │   ├── modem.js          # AT command interface
│   │   ├── stream.js         # WebSocket streaming
│   │   └── logger.js         # Structured logging
│   └── api/
│       ├── routes.js         # Express routes
│       └── websocket.js      # WS handlers
├── config/
│   ├── config.json           # Runtime config
│   └── config.example.json   # Example config
├── models/                   # ML model files (gitignored)
├── scripts/
│   ├── download-models.sh    # Fetch models from CDN
│   ├── setup-modem.sh        # SIM7600 initialization
│   └── calibrate-camera.sh   # White balance & exposure
├── tests/
│   └── ...
├── docs/
│   └── ...
├── package.json
└── README.md
```

---

## Development

```bash
# Run in development mode (hot reload)
npm run dev

# Run tests
npm test

# Lint
npm run lint

# Build for production
npm run build
```

---

## Troubleshooting

### Modem not detected
```bash
# Check USB devices
lsusb | grep -i simcom

# Verify serial ports
ls -la /dev/ttyUSB*

# Reset modem
sudo ./scripts/setup-modem.sh --reset
```

### Camera issues
```bash
# Test capture
ffmpeg -f v4l2 -i /dev/video0 -frames:v 1 test.jpg

# Check supported formats
v4l2-ctl --list-formats-ext
```

### High CPU usage
Ensure models are properly quantized. Check `config.json` inference settings.

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- YOLOv8 by Ultralytics
- ONNX Runtime team
- OpenCV community

---

<p align="center">
  <i>Built with ❤️ for curious cats everywhere</i>
</p>
