#!/usr/bin/env node
/**
 * CLEO Control Interface v1.0.1
 * Web-based control panel for CLEO Monitor
 * 
 * @author CLEO Team
 * @license MIT
 */

'use strict';

const express = require('express');
const http = require('http');
const WebSocket = require('ws');
const path = require('path');
const cors = require('cors');
const helmet = require('helmet');
const compression = require('compression');
const rateLimit = require('express-rate-limit');

const Logger = require('./utils/logger');
const config = require('../config/config.json');

const log = Logger.create('cleo-controller');

/**
 * Control Interface Server
 */
class CLEOController {
    constructor(options = {}) {
        this.config = { ...config.controller, ...options };
        this.port = this.config.port || 3848;
        
        this.app = null;
        this.server = null;
        this.wss = null;
        
        this.monitorConnection = null;
        this.clients = new Map();
        
        // State
        this.currentActivity = 'EXPLORING';
        this.selectedEnvironments = [];
        this.selectedObjects = [];
        this.autoMode = true;
        this.streamQuality = 75;
    }

    /**
     * Initialize the control server
     */
    async initialize() {
        log.info('CLEO Control Interface v1.0.1');

        // Create Express app
        this.app = express();
        this._setupMiddleware();
        this._setupRoutes();

        // Create HTTP server
        this.server = http.createServer(this.app);

        // Create WebSocket server
        this.wss = new WebSocket.Server({ 
            server: this.server,
            path: '/ws'
        });

        this._setupWebSocket();

        // Connect to monitor service
        await this._connectToMonitor();

        return true;
    }

    /**
     * Configure Express middleware
     */
    _setupMiddleware() {
        // Security
        this.app.use(helmet({
            contentSecurityPolicy: false // Allow inline scripts for dashboard
        }));

        // Compression
        this.app.use(compression());

        // CORS
        this.app.use(cors({
            origin: this.config.allowedOrigins || '*',
            credentials: true
        }));

        // Rate limiting
        const limiter = rateLimit({
            windowMs: 15 * 60 * 1000, // 15 minutes
            max: 100
        });
        this.app.use('/api/', limiter);

        // Body parsing
        this.app.use(express.json());
        this.app.use(express.urlencoded({ extended: true }));

        // Static files
        this.app.use(express.static(path.join(__dirname, '../public')));

        // Request logging
        this.app.use((req, res, next) => {
            log.debug(`${req.method} ${req.path}`);
            next();
        });
    }

    /**
     * Set up API routes
     */
    _setupRoutes() {
        const router = express.Router();

        // Health check
        router.get('/health', (req, res) => {
            res.json({
                status: 'ok',
                version: '1.0.1',
                uptime: process.uptime(),
                monitorConnected: this.monitorConnection !== null
            });
        });

        // Get current state
        router.get('/state', (req, res) => {
            res.json({
                activity: this.currentActivity,
                environments: this.selectedEnvironments,
                objects: this.selectedObjects,
                autoMode: this.autoMode,
                quality: this.streamQuality
            });
        });

        // Set activity
        router.post('/activity', (req, res) => {
            const { activity } = req.body;
            
            const validActivities = [
                'EXPLORING', 'RESTING', 'ALERT', 'RUNNING', 'STALKING',
                'PREY_CAUGHT', 'PREY_ESCAPED', 'CLIMBING', 'GROOMING',
                'EATING', 'DRINKING'
            ];

            if (!validActivities.includes(activity)) {
                return res.status(400).json({ error: 'Invalid activity' });
            }

            this.currentActivity = activity;
            this._sendToMonitor({ type: 'set_activity', value: activity });
            this._broadcastState();

            res.json({ success: true, activity });
        });

        // Set environments
        router.post('/environments', (req, res) => {
            const { environments } = req.body;

            if (!Array.isArray(environments) || environments.length > 3) {
                return res.status(400).json({ error: 'Invalid environments' });
            }

            this.selectedEnvironments = environments;
            this.autoMode = false;
            this._sendToMonitor({ type: 'set_environments', value: environments });
            this._broadcastState();

            res.json({ success: true, environments });
        });

        // Set objects
        router.post('/objects', (req, res) => {
            const { objects } = req.body;

            if (!Array.isArray(objects)) {
                return res.status(400).json({ error: 'Invalid objects' });
            }

            this.selectedObjects = objects;
            this.autoMode = false;
            this._sendToMonitor({ type: 'set_objects', value: objects });
            this._broadcastState();

            res.json({ success: true, objects });
        });

        // Set quality
        router.post('/quality', (req, res) => {
            const { quality } = req.body;

            if (typeof quality !== 'number' || quality < 10 || quality > 90) {
                return res.status(400).json({ error: 'Quality must be 10-90' });
            }

            this.streamQuality = quality;
            this._sendToMonitor({ type: 'set_quality', value: quality });
            this._broadcastState();

            res.json({ success: true, quality });
        });

        // Toggle auto mode
        router.post('/auto', (req, res) => {
            this.autoMode = true;
            this.selectedEnvironments = [];
            this.selectedObjects = [];
            this._sendToMonitor({ type: 'set_auto', value: true });
            this._broadcastState();

            res.json({ success: true, autoMode: true });
        });

        // Timeline
        router.get('/timeline/:start/:end', async (req, res) => {
            const { start, end } = req.params;
            
            // Fetch timeline data from monitor
            const data = await this._fetchTimeline(parseInt(start), parseInt(end));
            res.json(data);
        });

        // Disconnect/reconnect
        router.post('/disconnect', (req, res) => {
            this._sendToMonitor({ type: 'disconnect' });
            res.json({ success: true });
        });

        router.post('/reconnect', async (req, res) => {
            await this._connectToMonitor();
            res.json({ success: true, connected: this.monitorConnection !== null });
        });

        this.app.use('/api', router);

        // Serve dashboard
        this.app.get('/', (req, res) => {
            res.sendFile(path.join(__dirname, '../public/index.html'));
        });

        // 404 handler
        this.app.use((req, res) => {
            res.status(404).json({ error: 'Not found' });
        });

        // Error handler
        this.app.use((err, req, res, next) => {
            log.error(`API error: ${err.message}`);
            res.status(500).json({ error: 'Internal server error' });
        });
    }

    /**
     * Set up WebSocket handlers
     */
    _setupWebSocket() {
        this.wss.on('connection', (ws, req) => {
            const clientId = this._generateClientId();
            
            log.info(`Client connected: ${clientId}`);
            this.clients.set(clientId, ws);

            // Send current state
            ws.send(JSON.stringify({
                type: 'state',
                data: {
                    activity: this.currentActivity,
                    environments: this.selectedEnvironments,
                    objects: this.selectedObjects,
                    autoMode: this.autoMode,
                    quality: this.streamQuality,
                    connected: this.monitorConnection !== null
                }
            }));

            ws.on('message', (message) => {
                try {
                    const data = JSON.parse(message);
                    this._handleClientMessage(clientId, data);
                } catch (e) {
                    log.warn(`Invalid message from ${clientId}`);
                }
            });

            ws.on('close', () => {
                log.info(`Client disconnected: ${clientId}`);
                this.clients.delete(clientId);
            });

            ws.on('error', (error) => {
                log.error(`WebSocket error for ${clientId}: ${error.message}`);
                this.clients.delete(clientId);
            });
        });
    }

    /**
     * Handle messages from control clients
     */
    _handleClientMessage(clientId, data) {
        switch (data.type) {
            case 'set_activity':
                this.currentActivity = data.value;
                this._sendToMonitor(data);
                this._broadcastState();
                break;

            case 'set_quality':
                this.streamQuality = data.value;
                this._sendToMonitor(data);
                this._broadcastState();
                break;

            case 'ping':
                const ws = this.clients.get(clientId);
                if (ws) {
                    ws.send(JSON.stringify({ type: 'pong' }));
                }
                break;

            default:
                this._sendToMonitor(data);
        }
    }

    /**
     * Connect to the CLEO Monitor service
     */
    async _connectToMonitor() {
        const monitorUrl = this.config.monitorUrl || 'ws://localhost:3847/control';

        return new Promise((resolve) => {
            log.info('Connecting to monitor service...');

            this.monitorConnection = new WebSocket(monitorUrl);

            this.monitorConnection.on('open', () => {
                log.success('Connected to monitor service');
                this._broadcastToClients({
                    type: 'monitor_status',
                    connected: true
                });
                resolve(true);
            });

            this.monitorConnection.on('message', (message) => {
                try {
                    const data = JSON.parse(message);
                    this._handleMonitorMessage(data);
                } catch (e) {
                    log.warn('Invalid message from monitor');
                }
            });

            this.monitorConnection.on('close', () => {
                log.warn('Monitor connection closed');
                this.monitorConnection = null;
                this._broadcastToClients({
                    type: 'monitor_status',
                    connected: false
                });
            });

            this.monitorConnection.on('error', (error) => {
                log.error(`Monitor connection error: ${error.message}`);
                this.monitorConnection = null;
                resolve(false);
            });

            // Timeout
            setTimeout(() => {
                if (!this.monitorConnection || this.monitorConnection.readyState !== WebSocket.OPEN) {
                    log.warn('Monitor connection timeout');
                    resolve(false);
                }
            }, 5000);
        });
    }

    /**
     * Handle messages from monitor service
     */
    _handleMonitorMessage(data) {
        switch (data.type) {
            case 'frame':
                // Forward frames to all clients
                this._broadcastToClients(data);
                break;

            case 'activity':
                if (this.autoMode) {
                    this.currentActivity = data.label;
                    this._broadcastState();
                }
                break;

            case 'detection':
                if (this.autoMode) {
                    this.selectedEnvironments = data.environments || [];
                    this.selectedObjects = data.objects || [];
                    this._broadcastState();
                }
                break;

            case 'stats':
                this._broadcastToClients({
                    type: 'stats',
                    data: data.stats
                });
                break;

            default:
                this._broadcastToClients(data);
        }
    }

    /**
     * Send command to monitor
     */
    _sendToMonitor(data) {
        if (this.monitorConnection && this.monitorConnection.readyState === WebSocket.OPEN) {
            this.monitorConnection.send(JSON.stringify(data));
        }
    }

    /**
     * Broadcast state to all clients
     */
    _broadcastState() {
        this._broadcastToClients({
            type: 'state',
            data: {
                activity: this.currentActivity,
                environments: this.selectedEnvironments,
                objects: this.selectedObjects,
                autoMode: this.autoMode,
                quality: this.streamQuality,
                connected: this.monitorConnection !== null
            }
        });
    }

    /**
     * Broadcast message to all connected clients
     */
    _broadcastToClients(data) {
        const message = JSON.stringify(data);
        
        for (const [clientId, ws] of this.clients) {
            if (ws.readyState === WebSocket.OPEN) {
                ws.send(message);
            }
        }
    }

    /**
     * Fetch timeline data
     */
    async _fetchTimeline(start, end) {
        // This would fetch from a database in production
        return {
            start,
            end,
            events: []
        };
    }

    /**
     * Generate unique client ID
     */
    _generateClientId() {
        return `client_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    }

    /**
     * Start the server
     */
    async start() {
        return new Promise((resolve) => {
            this.server.listen(this.port, () => {
                log.info(`Control interface running on port ${this.port}`);
                log.success('Ready');
                resolve();
            });
        });
    }

    /**
     * Stop the server
     */
    async stop() {
        log.info('Stopping control interface...');

        // Close all client connections
        for (const [clientId, ws] of this.clients) {
            ws.close();
        }
        this.clients.clear();

        // Close monitor connection
        if (this.monitorConnection) {
            this.monitorConnection.close();
        }

        // Close WebSocket server
        if (this.wss) {
            this.wss.close();
        }

        // Close HTTP server
        if (this.server) {
            this.server.close();
        }

        log.info('Control interface stopped');
    }
}

// Main execution
async function main() {
    const controller = new CLEOController();

    process.on('SIGINT', async () => {
        console.log('\nReceived SIGINT');
        await controller.stop();
        process.exit(0);
    });

    process.on('SIGTERM', async () => {
        console.log('\nReceived SIGTERM');
        await controller.stop();
        process.exit(0);
    });

    try {
        await controller.initialize();
        await controller.start();
    } catch (error) {
        console.error('Fatal error:', error);
        process.exit(1);
    }
}

if (require.main === module) {
    main();
}

module.exports = CLEOController;
