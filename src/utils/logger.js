/**
 * Structured Logger
 * @module utils/logger
 */
'use strict';

const winston = require('winston');

const colors = { info: '\x1b[36m', success: '\x1b[32m', warn: '\x1b[33m', error: '\x1b[31m', debug: '\x1b[90m', reset: '\x1b[0m' };

class Logger {
    constructor(name) {
        this.name = name;
        this.winston = winston.createLogger({
            level: process.env.LOG_LEVEL || 'info',
            format: winston.format.combine(winston.format.timestamp(), winston.format.json()),
            transports: [new winston.transports.Console({ format: winston.format.simple() })]
        });
    }

    _ts() { return new Date().toISOString().slice(11, 23); }
    _log(level, msg) { console.log(`${colors[level]}[${this._ts()}] [${this.name}] ${msg}${colors.reset}`); }

    info(msg) { this._log('info', msg); }
    success(item, status) { this._log('success', `  - ${item} ... ${status}`); }
    warn(msg) { this._log('warn', msg); }
    error(msg) { this._log('error', msg); }
    debug(msg) { if (process.env.DEBUG) this._log('debug', msg); }

    static create(name) { return new Logger(name); }
}

module.exports = Logger;
