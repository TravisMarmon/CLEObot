/**
 * SIM7600 LTE Modem Interface
 * AT command interface for cellular connectivity
 * 
 * @module utils/modem
 */

'use strict';

const { SerialPort } = require('serialport');
const { ReadlineParser } = require('@serialport/parser-readline');
const { EventEmitter } = require('events');
const Logger = require('./logger');

const log = Logger.create('modem');

/**
 * Modem class
 * Handles AT command communication with SIM7600 module
 */
class Modem extends EventEmitter {
    constructor(options = {}) {
        super();

        this.options = {
            port: options.port || '/dev/ttyUSB2',
            baudRate: options.baudRate || 115200,
            commandTimeout: options.commandTimeout || 10000,
            ...options
        };

        this.serial = null;
        this.parser = null;
        this.isConnected = false;
        this.isOpen = false;

        // Connection info
        this.connectionInfo = {
            carrier: null,
            signal: 0,
            band: null,
            ip: null,
            apn: null
        };

        // Command queue for serialization
        this.commandQueue = [];
        this.isProcessingCommand = false;
    }

    /**
     * Detect if modem is available
     * @returns {Promise<boolean>}
     */
    async detect() {
        try {
            await this._openPort();
            
            // Send basic AT command
            const response = await this._sendCommand('AT');
            
            if (response.includes('OK')) {
                log.debug('Modem detected and responding');
                return true;
            }
            
            return false;
        } catch (error) {
            log.warn(`Modem detection failed: ${error.message}`);
            return false;
        }
    }

    /**
     * Open serial port
     * @private
     */
    async _openPort() {
        if (this.isOpen) return;

        return new Promise((resolve, reject) => {
            this.serial = new SerialPort({
                path: this.options.port,
                baudRate: this.options.baudRate
            });

            this.parser = this.serial.pipe(new ReadlineParser({ delimiter: '\r\n' }));

            this.serial.on('open', () => {
                this.isOpen = true;
                log.debug(`Serial port opened: ${this.options.port}`);
                resolve();
            });

            this.serial.on('error', (error) => {
                log.error(`Serial error: ${error.message}`);
                this.emit('error', error);
                reject(error);
            });

            this.serial.on('close', () => {
                this.isOpen = false;
                this.isConnected = false;
                log.debug('Serial port closed');
                this.emit('disconnected');
            });

            // Handle incoming data
            this.parser.on('data', (data) => {
                this.emit('data', data);
            });
        });
    }

    /**
     * Send AT command and wait for response
     * @private
     */
    async _sendCommand(command, timeout = null) {
        return new Promise((resolve, reject) => {
            // Queue the command
            this.commandQueue.push({
                command,
                timeout: timeout || this.options.commandTimeout,
                resolve,
                reject
            });

            this._processQueue();
        });
    }

    /**
     * Process command queue
     * @private
     */
    async _processQueue() {
        if (this.isProcessingCommand || this.commandQueue.length === 0) {
            return;
        }

        this.isProcessingCommand = true;
        const { command, timeout, resolve, reject } = this.commandQueue.shift();

        let responseBuffer = '';
        let timeoutId = null;

        const dataHandler = (data) => {
            responseBuffer += data + '\n';

            // Check for command completion
            if (responseBuffer.includes('OK') || 
                responseBuffer.includes('ERROR') ||
                responseBuffer.includes('>')) {
                cleanup();
                resolve(responseBuffer);
            }
        };

        const cleanup = () => {
            if (timeoutId) clearTimeout(timeoutId);
            this.parser.removeListener('data', dataHandler);
            this.isProcessingCommand = false;
            setImmediate(() => this._processQueue());
        };

        // Set up timeout
        timeoutId = setTimeout(() => {
            cleanup();
            reject(new Error(`Command timeout: ${command}`));
        }, timeout);

        // Set up data handler
        this.parser.on('data', dataHandler);

        // Send command
        this.serial.write(command + '\r');
        log.debug(`TX: ${command}`);
    }

    /**
     * Connect to cellular network
     * @param {string} apn - Access Point Name
     */
    async connect(apn) {
        await this._openPort();

        log.debug('Initializing modem...');

        // Reset modem
        await this._sendCommand('ATZ');
        await this._sleep(500);

        // Disable echo
        await this._sendCommand('ATE0');

        // Check SIM status
        const simStatus = await this._sendCommand('AT+CPIN?');
        if (!simStatus.includes('READY')) {
            throw new Error('SIM card not ready');
        }
        log.debug('SIM card ready');

        // Set network mode (LTE preferred)
        await this._sendCommand('AT+CNMP=38');

        // Check registration
        let registered = false;
        for (let i = 0; i < 30; i++) {
            const regStatus = await this._sendCommand('AT+CREG?');
            if (regStatus.includes(',1') || regStatus.includes(',5')) {
                registered = true;
                break;
            }
            await this._sleep(1000);
        }

        if (!registered) {
            throw new Error('Network registration failed');
        }
        log.debug('Network registered');

        // Configure PDP context
        await this._sendCommand(`AT+CGDCONT=1,"IP","${apn}"`);
        this.connectionInfo.apn = apn;

        // Activate PDP context
        const activateResponse = await this._sendCommand('AT+CGACT=1,1', 30000);
        if (activateResponse.includes('ERROR')) {
            throw new Error('PDP activation failed');
        }

        // Get IP address
        const ipResponse = await this._sendCommand('AT+CGPADDR=1');
        const ipMatch = ipResponse.match(/\+CGPADDR: 1,"([^"]+)"/);
        if (ipMatch) {
            this.connectionInfo.ip = ipMatch[1];
            log.debug(`IP address: ${this.connectionInfo.ip}`);
        }

        // Get carrier and signal info
        await this._updateConnectionInfo();

        this.isConnected = true;
        this.emit('connected', this.connectionInfo);

        log.info('LTE connection established');
        return this.connectionInfo;
    }

    /**
     * Update connection information
     * @private
     */
    async _updateConnectionInfo() {
        // Get carrier
        const operatorResponse = await this._sendCommand('AT+COPS?');
        const operatorMatch = operatorResponse.match(/\+COPS: \d,\d,"([^"]+)"/);
        if (operatorMatch) {
            this.connectionInfo.carrier = operatorMatch[1];
        }

        // Get signal strength
        const signalResponse = await this._sendCommand('AT+CSQ');
        const signalMatch = signalResponse.match(/\+CSQ: (\d+)/);
        if (signalMatch) {
            const rssi = parseInt(signalMatch[1]);
            // Convert to percentage (0-31 scale)
            this.connectionInfo.signal = Math.round((rssi / 31) * 100);
        }

        // Get band info
        const bandResponse = await this._sendCommand('AT+CPSI?');
        const bandMatch = bandResponse.match(/LTE,([^,]+)/);
        if (bandMatch) {
            this.connectionInfo.band = bandMatch[1];
        }
    }

    /**
     * Get signal strength
     * @returns {Promise<number>} Signal strength 0-100
     */
    async getSignalStrength() {
        const response = await this._sendCommand('AT+CSQ');
        const match = response.match(/\+CSQ: (\d+)/);
        
        if (match) {
            const rssi = parseInt(match[1]);
            return Math.round((rssi / 31) * 100);
        }
        
        return 0;
    }

    /**
     * Get carrier name
     * @returns {Promise<string>}
     */
    async getCarrier() {
        const response = await this._sendCommand('AT+COPS?');
        const match = response.match(/\+COPS: \d,\d,"([^"]+)"/);
        return match ? match[1] : 'Unknown';
    }

    /**
     * Get current band
     * @returns {Promise<string>}
     */
    async getBand() {
        const response = await this._sendCommand('AT+CPSI?');
        
        // Parse band from response
        if (response.includes('LTE')) {
            const bandMatch = response.match(/Band(\d+)/i);
            if (bandMatch) {
                return `LTE-B${bandMatch[1]}`;
            }
            return 'LTE';
        }
        
        return 'Unknown';
    }

    /**
     * Get GPS coordinates
     * @returns {Promise<Object>} { latitude, longitude, altitude }
     */
    async getGPS() {
        // Enable GPS if not already
        await this._sendCommand('AT+CGPS=1');
        await this._sleep(1000);

        const response = await this._sendCommand('AT+CGPSINFO');
        const match = response.match(/\+CGPSINFO: ([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+)/);
        
        if (match && match[1]) {
            const latDeg = parseFloat(match[1].slice(0, 2));
            const latMin = parseFloat(match[1].slice(2));
            const latDir = match[2];
            
            const lonDeg = parseFloat(match[3].slice(0, 3));
            const lonMin = parseFloat(match[3].slice(3));
            const lonDir = match[4];
            
            let latitude = latDeg + (latMin / 60);
            let longitude = lonDeg + (lonMin / 60);
            
            if (latDir === 'S') latitude *= -1;
            if (lonDir === 'W') longitude *= -1;
            
            return {
                latitude,
                longitude,
                altitude: parseFloat(match[6]) || 0
            };
        }
        
        return null;
    }

    /**
     * Send SMS
     * @param {string} number - Phone number
     * @param {string} message - Message text
     */
    async sendSMS(number, message) {
        // Set text mode
        await this._sendCommand('AT+CMGF=1');
        
        // Set recipient
        await this._sendCommand(`AT+CMGS="${number}"`);
        await this._sleep(100);
        
        // Send message (Ctrl+Z to end)
        this.serial.write(message + String.fromCharCode(26));
        
        await this._sleep(5000);
        log.debug(`SMS sent to ${number}`);
    }

    /**
     * Disconnect from network
     */
    async disconnect() {
        if (!this.isConnected) return;

        log.debug('Disconnecting...');

        // Deactivate PDP context
        await this._sendCommand('AT+CGACT=0,1');

        this.isConnected = false;
        this.emit('disconnected');

        log.debug('Disconnected from network');
    }

    /**
     * Close modem connection
     */
    async close() {
        if (this.isConnected) {
            await this.disconnect();
        }

        if (this.serial && this.isOpen) {
            this.serial.close();
        }

        this.isOpen = false;
        log.debug('Modem closed');
    }

    /**
     * Sleep utility
     * @private
     */
    _sleep(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    /**
     * Get modem status
     */
    getStatus() {
        return {
            port: this.options.port,
            isOpen: this.isOpen,
            isConnected: this.isConnected,
            ...this.connectionInfo
        };
    }
}

module.exports = Modem;
