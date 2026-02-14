/**
 * Camera Module Interface
 * V4L2 video capture for Raspberry Pi camera
 * 
 * @module utils/camera
 */

'use strict';

const { spawn } = require('child_process');
const { EventEmitter } = require('events');
const fs = require('fs');
const Logger = require('./logger');

const log = Logger.create('camera');

/**
 * Camera class
 * Handles video capture from V4L2 devices
 */
class Camera extends EventEmitter {
    constructor(options = {}) {
        super();

        this.options = {
            device: options.device || '/dev/video0',
            resolution: options.resolution || '1280x720',
            framerate: options.framerate || 15,
            format: options.format || 'mjpeg',
            bufferSize: options.bufferSize || 4,
            ...options
        };

        this.isOpen = false;
        this.captureProcess = null;
        this.frameBuffer = [];
        this.frameCount = 0;

        // Parse resolution
        const [width, height] = this.options.resolution.split('x').map(Number);
        this.width = width;
        this.height = height;

        // Camera settings
        this.settings = {
            brightness: 128,
            contrast: 128,
            saturation: 128,
            whiteBalance: 'auto',
            exposure: 'auto',
            gain: 0
        };
    }

    /**
     * Detect if camera is available
     * @returns {Promise<boolean>}
     */
    async detect() {
        return new Promise((resolve) => {
            fs.access(this.options.device, fs.constants.R_OK, (err) => {
                if (err) {
                    log.warn(`Camera not found at ${this.options.device}`);
                    resolve(false);
                } else {
                    log.debug(`Camera detected at ${this.options.device}`);
                    resolve(true);
                }
            });
        });
    }

    /**
     * Open camera and start capture
     */
    async open() {
        if (this.isOpen) {
            log.warn('Camera already open');
            return;
        }

        log.debug('Opening camera...');

        // Build ffmpeg command for capture
        const args = [
            '-f', 'v4l2',
            '-input_format', this.options.format,
            '-video_size', this.options.resolution,
            '-framerate', String(this.options.framerate),
            '-i', this.options.device,
            '-f', 'image2pipe',
            '-vcodec', 'mjpeg',
            '-q:v', '5',
            '-'
        ];

        this.captureProcess = spawn('ffmpeg', args, {
            stdio: ['pipe', 'pipe', 'pipe']
        });

        // Handle stdout (frames)
        let buffer = Buffer.alloc(0);
        const SOI = Buffer.from([0xFF, 0xD8]); // JPEG start
        const EOI = Buffer.from([0xFF, 0xD9]); // JPEG end

        this.captureProcess.stdout.on('data', (data) => {
            buffer = Buffer.concat([buffer, data]);

            // Find complete JPEG frames
            while (true) {
                const startIdx = buffer.indexOf(SOI);
                if (startIdx === -1) break;

                const endIdx = buffer.indexOf(EOI, startIdx);
                if (endIdx === -1) break;

                // Extract frame
                const frame = buffer.slice(startIdx, endIdx + 2);
                buffer = buffer.slice(endIdx + 2);

                this.frameCount++;
                this._handleFrame(frame);
            }
        });

        // Handle stderr (ffmpeg logs)
        this.captureProcess.stderr.on('data', (data) => {
            const msg = data.toString().trim();
            if (msg.includes('error') || msg.includes('Error')) {
                log.error(`FFmpeg: ${msg}`);
            }
        });

        this.captureProcess.on('close', (code) => {
            log.debug(`FFmpeg process exited with code ${code}`);
            this.isOpen = false;
            this.emit('closed', code);
        });

        this.captureProcess.on('error', (error) => {
            log.error(`FFmpeg error: ${error.message}`);
            this.emit('error', error);
        });

        this.isOpen = true;
        log.debug('Camera opened');
    }

    /**
     * Handle incoming frame
     * @private
     */
    _handleFrame(frame) {
        // Add to buffer
        this.frameBuffer.push({
            data: frame,
            timestamp: Date.now()
        });

        // Limit buffer size
        while (this.frameBuffer.length > this.options.bufferSize) {
            this.frameBuffer.shift();
        }

        this.emit('frame', frame);
    }

    /**
     * Capture a single frame
     * @param {Object} options - Capture options
     * @returns {Promise<Buffer>} JPEG buffer
     */
    async capture(options = {}) {
        const quality = options.quality || 75;

        // If capture is running, return latest buffered frame
        if (this.isOpen && this.frameBuffer.length > 0) {
            const latest = this.frameBuffer[this.frameBuffer.length - 1];
            return latest.data;
        }

        // Otherwise, do a one-shot capture
        return this._captureOneShot(quality);
    }

    /**
     * One-shot capture (when continuous capture isn't running)
     * @private
     */
    async _captureOneShot(quality) {
        return new Promise((resolve, reject) => {
            const args = [
                '-f', 'v4l2',
                '-input_format', this.options.format,
                '-video_size', this.options.resolution,
                '-i', this.options.device,
                '-frames:v', '1',
                '-f', 'image2pipe',
                '-vcodec', 'mjpeg',
                '-q:v', String(Math.round((100 - quality) / 10) + 1),
                '-'
            ];

            const capture = spawn('ffmpeg', args, {
                stdio: ['pipe', 'pipe', 'pipe']
            });

            const chunks = [];

            capture.stdout.on('data', (data) => {
                chunks.push(data);
            });

            capture.on('close', (code) => {
                if (code === 0 && chunks.length > 0) {
                    resolve(Buffer.concat(chunks));
                } else {
                    reject(new Error(`Capture failed with code ${code}`));
                }
            });

            capture.on('error', reject);

            // Timeout
            setTimeout(() => {
                capture.kill();
                reject(new Error('Capture timeout'));
            }, 5000);
        });
    }

    /**
     * Set white balance
     * @param {string} mode - 'auto' or numeric value
     */
    async setWhiteBalance(mode) {
        this.settings.whiteBalance = mode;
        
        if (mode === 'auto') {
            await this._setControl('white_balance_temperature_auto', 1);
        } else {
            await this._setControl('white_balance_temperature_auto', 0);
            await this._setControl('white_balance_temperature', parseInt(mode));
        }
    }

    /**
     * Set exposure
     * @param {string} mode - 'auto' or numeric value
     */
    async setExposure(mode) {
        this.settings.exposure = mode;

        if (mode === 'auto') {
            await this._setControl('exposure_auto', 3); // Aperture priority
        } else {
            await this._setControl('exposure_auto', 1); // Manual
            await this._setControl('exposure_absolute', parseInt(mode));
        }
    }

    /**
     * Set brightness
     * @param {number} value - 0-255
     */
    async setBrightness(value) {
        this.settings.brightness = value;
        await this._setControl('brightness', value);
    }

    /**
     * Set contrast
     * @param {number} value - 0-255
     */
    async setContrast(value) {
        this.settings.contrast = value;
        await this._setControl('contrast', value);
    }

    /**
     * Sync frames (placeholder for frame timing)
     */
    async syncFrames() {
        // In a real implementation, this would sync to a timing source
        log.debug('Frame sync initialized');
        return true;
    }

    /**
     * Set V4L2 control
     * @private
     */
    async _setControl(control, value) {
        return new Promise((resolve, reject) => {
            const args = [
                '-d', this.options.device,
                '-c', `${control}=${value}`
            ];

            const proc = spawn('v4l2-ctl', args);

            proc.on('close', (code) => {
                if (code === 0) {
                    log.debug(`Set ${control}=${value}`);
                    resolve();
                } else {
                    log.warn(`Failed to set ${control}`);
                    resolve(); // Don't fail, just warn
                }
            });

            proc.on('error', () => {
                resolve(); // Don't fail if v4l2-ctl not available
            });
        });
    }

    /**
     * Get camera information
     */
    async getInfo() {
        return {
            device: this.options.device,
            resolution: this.options.resolution,
            framerate: this.options.framerate,
            format: this.options.format,
            settings: this.settings,
            frameCount: this.frameCount,
            isOpen: this.isOpen,
            bufferSize: this.frameBuffer.length
        };
    }

    /**
     * Release camera resources
     */
    async release() {
        if (this.captureProcess) {
            this.captureProcess.kill('SIGTERM');
            this.captureProcess = null;
        }

        this.frameBuffer = [];
        this.isOpen = false;
        
        log.debug('Camera released');
    }
}

module.exports = Camera;
