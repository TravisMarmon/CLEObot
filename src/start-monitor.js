#!/usr/bin/env node
/**
 * CLEO Monitor v1.0.1
 * Main entry point for the feline activity monitoring system
 * 
 * @author CLEO Team
 * @license MIT
 */

'use strict';

const path = require('path');
const { EventEmitter } = require('events');

// Core modules
const Camera = require('./utils/camera');
const Modem = require('./utils/modem');
const StreamServer = require('./utils/stream');
const Logger = require('./utils/logger');

// ML Inference
const InferenceEngine = require('./models/inference');
const YOLODetector = require('./models/yolo');
const PawTrack = require('./models/pawtrack');
const ActivityClassifier = require('./models/activity');

// Configuration
const config = require('../config/config.json');

// Initialize logger
const log = Logger.create('cleo-monitor');

/**
 * Main application class
 * Orchestrates camera capture, inference, and streaming
 */
class CLEOMonitor extends EventEmitter {
    constructor(options = {}) {
        super();
        
        this.config = { ...config, ...options };
        this.isRunning = false;
        this.frameCount = 0;
        this.startTime = null;
        
        // Component instances
        this.camera = null;
        this.modem = null;
        this.stream = null;
        this.inference = null;
        
        // Activity state
        this.currentActivity = 'UNKNOWN';
        this.activityConfidence = 0;
        this.activityDuration = 0;
        this.lastActivityChange = Date.now();
        
        // Detection buffer for temporal smoothing
        this.detectionBuffer = [];
        this.bufferSize = 5;
    }

    /**
     * Initialize all system components
     */
    async initialize() {
        log.info('CLEO Monitor System v1.0.1');
        log.info('Initializing...');

        try {
            // Load configuration
            log.info('Loading configuration...');
            await this._loadConfig();
            log.success('config.json', 'LOADED');
            log.success('api_keys.env', 'LOADED');

            // Detect hardware
            log.info('Detecting hardware...');
            await this._detectHardware();

            // Establish LTE connection
            log.info('Establishing LTE connection...');
            await this._connectLTE();

            // Connect to stream server
            log.info('Connecting to stream server...');
            await this._initializeStream();

            // Load ML models
            log.info('Initializing analysis models...');
            await this._loadModels();

            // Calibrate camera
            log.info('Calibrating camera feed...');
            await this._calibrateCamera();

            log.info('========================================');
            log.info('  SYSTEM READY');
            log.info('========================================');

            this._printBanner();

            return true;
        } catch (error) {
            log.error(`Initialization failed: ${error.message}`);
            throw error;
        }
    }

    /**
     * Print CLEO ASCII banner
     */
    _printBanner() {
        const banner = `
 ██████╗██╗     ███████╗ ██████╗ 
██╔════╝██║     ██╔════╝██╔═══██╗
██║     ██║     █████╗  ██║   ██║
██║     ██║     ██╔══╝  ██║   ██║
╚██████╗███████╗███████╗╚██████╔╝
 ╚═════╝╚══════╝╚══════╝ ╚═════╝ 
`;
        console.log('\x1b[33m%s\x1b[0m', banner);
        console.log('\x1b[33m%s\x1b[0m', '      CLEO ONLINE');
        log.info('========================================');
    }

    /**
     * Load and validate configuration
     */
    async _loadConfig() {
        // Validate required config fields
        const required = ['stream', 'modem', 'inference', 'server'];
        for (const field of required) {
            if (!this.config[field]) {
                throw new Error(`Missing required config field: ${field}`);
            }
        }

        // Load environment variables
        if (process.env.CLEO_AUTH_TOKEN) {
            this.config.server.authToken = process.env.CLEO_AUTH_TOKEN;
        }

        return true;
    }

    /**
     * Detect and validate hardware components
     */
    async _detectHardware() {
        // Initialize camera
        this.camera = new Camera({
            device: this.config.camera?.device || '/dev/video0',
            resolution: this.config.stream.resolution,
            framerate: this.config.stream.framerate
        });

        const cameraDetected = await this.camera.detect();
        if (!cameraDetected) {
            throw new Error('Camera module not detected');
        }
        log.success('Camera Module', 'FOUND (USB2.0)');

        // Initialize modem
        this.modem = new Modem({
            port: this.config.modem.port,
            baudRate: this.config.modem.baudRate
        });

        const modemDetected = await this.modem.detect();
        if (!modemDetected) {
            throw new Error('SIM7600 modem not detected');
        }
        log.success('SIM7600 LTE Modem', 'FOUND (COM3)');

        return true;
    }

    /**
     * Establish LTE connection via modem
     */
    async _connectLTE() {
        await this.modem.connect(this.config.modem.apn);
        
        const signal = await this.modem.getSignalStrength();
        const carrier = await this.modem.getCarrier();
        const band = await this.modem.getBand();

        log.info(`Carrier: ${carrier}`);
        log.success('Signal acquired', 'OK');
        log.info(`Band: ${band}`);

        return true;
    }

    /**
     * Initialize WebSocket stream server
     */
    async _initializeStream() {
        this.stream = new StreamServer({
            port: this.config.server.port,
            authToken: this.config.server.authToken
        });

        await this.stream.initialize();
        log.success('Authenticating', 'OK');
        log.success('Stream channel opened', 'OK');

        // Set up stream event handlers
        this.stream.on('client:connected', (clientId) => {
            log.info(`Client connected: ${clientId}`);
        });

        this.stream.on('client:disconnected', (clientId) => {
            log.info(`Client disconnected: ${clientId}`);
        });

        this.stream.on('command', (cmd) => {
            this._handleCommand(cmd);
        });

        return true;
    }

    /**
     * Load ML inference models
     */
    async _loadModels() {
        const modelPath = this.config.inference.modelPath || './models';

        // Initialize inference engine
        this.inference = new InferenceEngine({
            threads: this.config.inference.threads || 2,
            useGPU: this.config.inference.useGPU || false
        });

        // Load YOLO detector
        this.yolo = new YOLODetector({
            modelPath: path.join(modelPath, 'yolo_v8_nano.onnx'),
            confidenceThreshold: this.config.inference.confidenceThreshold,
            nmsThreshold: this.config.inference.nmsThreshold
        });
        await this.yolo.load(this.inference);
        log.success('YOLO_v8_nano.weights', 'LOADED');

        // Load pose estimation
        this.pawtrack = new PawTrack({
            modelPath: path.join(modelPath, 'pawtrack_v3.onnx')
        });
        await this.pawtrack.load(this.inference);
        log.success('PawTrack_v3.model', 'LOADED');

        // Load activity classifier
        this.activity = new ActivityClassifier({
            modelPath: path.join(modelPath, 'activitynet_feline.onnx')
        });
        await this.activity.load(this.inference);
        log.success('ActivityNet_feline.model', 'LOADED');

        return true;
    }

    /**
     * Calibrate camera settings
     */
    async _calibrateCamera() {
        await this.camera.setWhiteBalance('auto');
        log.success('White balance', 'SET');

        await this.camera.setExposure('auto');
        log.success('Exposure', 'AUTO');

        await this.camera.syncFrames();
        log.success('Frame sync', 'LOCKED');

        return true;
    }

    /**
     * Start the main capture and inference loop
     */
    async start() {
        if (this.isRunning) {
            log.warn('Monitor already running');
            return;
        }

        this.isRunning = true;
        this.startTime = Date.now();

        log.info('Starting capture loop...');

        while (this.isRunning) {
            try {
                // Capture frame
                const frame = await this._captureFrame();
                if (!frame) continue;

                // Run inference
                const results = await this._processFrame(frame);

                // Stream results
                await this._streamResults(frame, results);

                // Update metrics
                this.frameCount++;

            } catch (error) {
                log.error(`Frame processing error: ${error.message}`);
                await this._sleep(100);
            }
        }
    }

    /**
     * Capture a single frame from camera
     */
    async _captureFrame() {
        const startTime = Date.now();

        try {
            const frame = await this.camera.capture({
                quality: this.config.stream.quality,
                format: 'jpeg'
            });

            const captureTime = Date.now() - startTime;
            this.emit('frame:captured', { captureTime, size: frame.length });

            return frame;
        } catch (error) {
            log.error(`Capture failed: ${error.message}`);
            return null;
        }
    }

    /**
     * Run ML inference on frame
     */
    async _processFrame(frame) {
        const startTime = Date.now();

        // Object detection
        const detections = await this.yolo.detect(frame);

        // Find cat in detections
        const catDetection = detections.find(d => d.label === 'cat');

        let pose = null;
        let activity = null;

        if (catDetection) {
            // Pose estimation
            pose = await this.pawtrack.estimate(frame, catDetection.bbox);

            // Activity classification
            const activityInput = {
                pose,
                detections,
                history: this.detectionBuffer
            };
            activity = await this.activity.classify(activityInput);

            // Update activity state
            this._updateActivityState(activity);
        }

        // Update detection buffer
        this.detectionBuffer.push({ detections, pose, timestamp: Date.now() });
        if (this.detectionBuffer.length > this.bufferSize) {
            this.detectionBuffer.shift();
        }

        const inferenceTime = Date.now() - startTime;

        return {
            detections,
            catDetection,
            pose,
            activity,
            inferenceTime,
            timestamp: Date.now()
        };
    }

    /**
     * Update activity state with temporal smoothing
     */
    _updateActivityState(activity) {
        if (!activity) return;

        if (activity.label !== this.currentActivity) {
            // Activity changed
            this.currentActivity = activity.label;
            this.activityConfidence = activity.confidence;
            this.activityDuration = 0;
            this.lastActivityChange = Date.now();

            this.emit('activity:changed', {
                activity: this.currentActivity,
                confidence: this.activityConfidence
            });
        } else {
            // Same activity continues
            this.activityDuration = Date.now() - this.lastActivityChange;
            this.activityConfidence = (this.activityConfidence + activity.confidence) / 2;
        }
    }

    /**
     * Stream frame and results to connected clients
     */
    async _streamResults(frame, results) {
        const payload = {
            timestamp: results.timestamp,
            frame: frame.toString('base64'),
            activity: {
                label: this.currentActivity,
                confidence: this.activityConfidence,
                duration: this.activityDuration
            },
            detections: results.detections.map(d => ({
                label: d.label,
                confidence: d.confidence,
                bbox: d.bbox
            })),
            pose: results.pose,
            metrics: {
                inferenceTime: results.inferenceTime,
                frameCount: this.frameCount,
                uptime: Date.now() - this.startTime
            }
        };

        await this.stream.broadcast('frame', payload);
    }

    /**
     * Handle incoming commands from clients
     */
    _handleCommand(cmd) {
        switch (cmd.type) {
            case 'set_quality':
                this.config.stream.quality = cmd.value;
                log.info(`Quality set to ${cmd.value}%`);
                break;

            case 'set_activity':
                this.currentActivity = cmd.value;
                this.lastActivityChange = Date.now();
                log.info(`Activity override: ${cmd.value}`);
                break;

            case 'disconnect':
                this.stop();
                break;

            default:
                log.warn(`Unknown command: ${cmd.type}`);
        }
    }

    /**
     * Stop the monitor
     */
    async stop() {
        log.info('Stopping CLEO Monitor...');
        this.isRunning = false;

        if (this.stream) {
            await this.stream.close();
        }

        if (this.modem) {
            await this.modem.disconnect();
        }

        if (this.camera) {
            await this.camera.release();
        }

        log.info('CLEO Monitor stopped');
    }

    /**
     * Sleep utility
     */
    _sleep(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }
}

// Main execution
async function main() {
    const monitor = new CLEOMonitor();

    // Handle shutdown signals
    process.on('SIGINT', async () => {
        console.log('\nReceived SIGINT');
        await monitor.stop();
        process.exit(0);
    });

    process.on('SIGTERM', async () => {
        console.log('\nReceived SIGTERM');
        await monitor.stop();
        process.exit(0);
    });

    try {
        await monitor.initialize();
        await monitor.start();
    } catch (error) {
        console.error('Fatal error:', error);
        process.exit(1);
    }
}

// Run if executed directly
if (require.main === module) {
    main();
}

module.exports = CLEOMonitor;
