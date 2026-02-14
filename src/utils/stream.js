/**
 * WebSocket Stream Server
 * @module utils/stream
 */
'use strict';

const http = require('http');
const WebSocket = require('ws');
const { EventEmitter } = require('events');
const { v4: uuidv4 } = require('uuid');
const Logger = require('./logger');

const log = Logger.create('stream');

class StreamServer extends EventEmitter {
    constructor(options = {}) {
        super();
        this.options = { port: options.port || 3847, authToken: options.authToken || null, ...options };
        this.server = null;
        this.wss = null;
        this.clients = new Map();
    }

    async initialize() {
        return new Promise((resolve, reject) => {
            this.server = http.createServer();
            this.wss = new WebSocket.Server({ server: this.server });

            this.wss.on('connection', (ws) => {
                const clientId = uuidv4();
                this.clients.set(clientId, { ws, connectedAt: Date.now() });
                this.emit('client:connected', clientId);

                ws.on('message', (data) => {
                    try { this.emit('command', JSON.parse(data)); } catch (e) {}
                });
                ws.on('close', () => {
                    this.clients.delete(clientId);
                    this.emit('client:disconnected', clientId);
                });
            });

            this.server.listen(this.options.port, () => resolve());
            this.server.on('error', reject);
        });
    }

    async broadcast(type, data) {
        const msg = JSON.stringify({ type, data, timestamp: Date.now() });
        for (const [, client] of this.clients) {
            if (client.ws.readyState === WebSocket.OPEN) client.ws.send(msg);
        }
    }

    async close() {
        for (const [, client] of this.clients) client.ws.close();
        this.clients.clear();
        if (this.wss) this.wss.close();
        if (this.server) this.server.close();
    }
}

module.exports = StreamServer;
