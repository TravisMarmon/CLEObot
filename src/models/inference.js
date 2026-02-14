/**
 * ONNX Inference Engine Wrapper
 * Handles model loading and inference execution
 * 
 * @module models/inference
 */

'use strict';

const ort = require('onnxruntime-node');
const Logger = require('../utils/logger');

const log = Logger.create('inference');

/**
 * InferenceEngine class
 * Manages ONNX runtime sessions and tensor operations
 */
class InferenceEngine {
    constructor(options = {}) {
        this.options = {
            threads: options.threads || 2,
            useGPU: options.useGPU || false,
            memoryLimit: options.memoryLimit || 512 * 1024 * 1024, // 512MB
            ...options
        };

        this.sessions = new Map();
        this.initialized = false;
    }

    /**
     * Initialize the inference engine
     */
    async initialize() {
        if (this.initialized) return;

        log.debug('Initializing ONNX Runtime...');

        // Configure session options
        this.sessionOptions = {
            intraOpNumThreads: this.options.threads,
            interOpNumThreads: 1,
            graphOptimizationLevel: 'all'
        };

        // Configure execution providers
        if (this.options.useGPU) {
            this.sessionOptions.executionProviders = ['cuda', 'cpu'];
        } else {
            this.sessionOptions.executionProviders = ['cpu'];
        }

        this.initialized = true;
        log.debug('ONNX Runtime initialized');
    }

    /**
     * Load an ONNX model
     * @param {string} name - Model identifier
     * @param {string} modelPath - Path to .onnx file
     * @returns {Object} Model metadata
     */
    async loadModel(name, modelPath) {
        await this.initialize();

        log.debug(`Loading model: ${name}`);

        try {
            const session = await ort.InferenceSession.create(
                modelPath,
                this.sessionOptions
            );

            // Get model metadata
            const inputNames = session.inputNames;
            const outputNames = session.outputNames;

            this.sessions.set(name, {
                session,
                inputNames,
                outputNames,
                path: modelPath
            });

            log.debug(`Model ${name} loaded successfully`);
            log.debug(`  Inputs: ${inputNames.join(', ')}`);
            log.debug(`  Outputs: ${outputNames.join(', ')}`);

            return {
                name,
                inputNames,
                outputNames
            };
        } catch (error) {
            log.error(`Failed to load model ${name}: ${error.message}`);
            throw error;
        }
    }

    /**
     * Run inference on a model
     * @param {string} name - Model identifier
     * @param {Object} inputs - Input tensors
     * @returns {Object} Output tensors
     */
    async run(name, inputs) {
        const model = this.sessions.get(name);
        
        if (!model) {
            throw new Error(`Model not loaded: ${name}`);
        }

        try {
            // Convert inputs to ONNX tensors
            const feeds = {};
            for (const [key, value] of Object.entries(inputs)) {
                if (value instanceof ort.Tensor) {
                    feeds[key] = value;
                } else if (Array.isArray(value.data)) {
                    feeds[key] = new ort.Tensor(
                        value.type || 'float32',
                        value.data,
                        value.dims
                    );
                } else {
                    feeds[key] = new ort.Tensor('float32', value.data, value.dims);
                }
            }

            // Run inference
            const results = await model.session.run(feeds);

            // Convert outputs to plain objects
            const outputs = {};
            for (const [key, tensor] of Object.entries(results)) {
                outputs[key] = {
                    data: Array.from(tensor.data),
                    dims: tensor.dims,
                    type: tensor.type
                };
            }

            return outputs;
        } catch (error) {
            log.error(`Inference error for ${name}: ${error.message}`);
            throw error;
        }
    }

    /**
     * Create a tensor from image data
     * @param {Buffer} imageData - Raw image buffer (RGB)
     * @param {number} width - Image width
     * @param {number} height - Image height
     * @param {boolean} normalize - Whether to normalize to [0,1]
     * @returns {Tensor} ONNX tensor
     */
    createImageTensor(imageData, width, height, normalize = true) {
        const channels = 3;
        const size = width * height * channels;
        const data = new Float32Array(size);

        // Convert to CHW format (channels first)
        for (let c = 0; c < channels; c++) {
            for (let h = 0; h < height; h++) {
                for (let w = 0; w < width; w++) {
                    const srcIdx = (h * width + w) * channels + c;
                    const dstIdx = c * height * width + h * width + w;
                    
                    let value = imageData[srcIdx];
                    if (normalize) {
                        value = value / 255.0;
                    }
                    data[dstIdx] = value;
                }
            }
        }

        return new ort.Tensor('float32', data, [1, channels, height, width]);
    }

    /**
     * Apply softmax to logits
     * @param {number[]} logits - Raw model outputs
     * @returns {number[]} Probabilities
     */
    softmax(logits) {
        const maxLogit = Math.max(...logits);
        const scores = logits.map(l => Math.exp(l - maxLogit));
        const sum = scores.reduce((a, b) => a + b, 0);
        return scores.map(s => s / sum);
    }

    /**
     * Apply sigmoid activation
     * @param {number} x - Input value
     * @returns {number} Sigmoid output
     */
    sigmoid(x) {
        return 1 / (1 + Math.exp(-x));
    }

    /**
     * Non-maximum suppression for bounding boxes
     * @param {Object[]} boxes - Array of {bbox, score, label}
     * @param {number} iouThreshold - IoU threshold for suppression
     * @returns {Object[]} Filtered boxes
     */
    nms(boxes, iouThreshold = 0.45) {
        if (boxes.length === 0) return [];

        // Sort by score descending
        const sorted = [...boxes].sort((a, b) => b.score - a.score);
        const selected = [];

        while (sorted.length > 0) {
            const current = sorted.shift();
            selected.push(current);

            // Remove overlapping boxes
            for (let i = sorted.length - 1; i >= 0; i--) {
                const iou = this._computeIoU(current.bbox, sorted[i].bbox);
                if (iou > iouThreshold) {
                    sorted.splice(i, 1);
                }
            }
        }

        return selected;
    }

    /**
     * Compute Intersection over Union
     * @private
     */
    _computeIoU(box1, box2) {
        const [x1, y1, w1, h1] = box1;
        const [x2, y2, w2, h2] = box2;

        const intersectX = Math.max(0, Math.min(x1 + w1, x2 + w2) - Math.max(x1, x2));
        const intersectY = Math.max(0, Math.min(y1 + h1, y2 + h2) - Math.max(y1, y2));
        const intersectArea = intersectX * intersectY;

        const area1 = w1 * h1;
        const area2 = w2 * h2;
        const unionArea = area1 + area2 - intersectArea;

        return intersectArea / unionArea;
    }

    /**
     * Unload a model from memory
     * @param {string} name - Model identifier
     */
    async unloadModel(name) {
        const model = this.sessions.get(name);
        if (model) {
            // ONNX Runtime doesn't have explicit dispose, but we can remove reference
            this.sessions.delete(name);
            log.debug(`Model ${name} unloaded`);
        }
    }

    /**
     * Unload all models and cleanup
     */
    async dispose() {
        for (const name of this.sessions.keys()) {
            await this.unloadModel(name);
        }
        this.initialized = false;
        log.debug('Inference engine disposed');
    }

    /**
     * Get memory usage statistics
     */
    getStats() {
        const memUsage = process.memoryUsage();
        return {
            modelsLoaded: this.sessions.size,
            heapUsed: Math.round(memUsage.heapUsed / 1024 / 1024),
            heapTotal: Math.round(memUsage.heapTotal / 1024 / 1024),
            external: Math.round(memUsage.external / 1024 / 1024)
        };
    }
}

module.exports = InferenceEngine;
