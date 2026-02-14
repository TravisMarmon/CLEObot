/**
 * YOLOv8 Object Detection Module
 * Optimized for edge deployment with INT8 quantization
 * 
 * @module models/yolo
 */

'use strict';

const sharp = require('sharp');
const Logger = require('../utils/logger');

const log = Logger.create('yolo');

// COCO class labels (subset relevant to outdoor cat monitoring)
const COCO_LABELS = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
];

// Labels of interest for cat monitoring
const RELEVANT_LABELS = [
    'person', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'backpack', 'umbrella', 'bottle', 'chair', 'potted plant'
];

/**
 * YOLOv8 Detector class
 */
class YOLODetector {
    constructor(options = {}) {
        this.options = {
            modelPath: options.modelPath || './models/yolo_v8_nano.onnx',
            inputSize: options.inputSize || 640,
            confidenceThreshold: options.confidenceThreshold || 0.25,
            nmsThreshold: options.nmsThreshold || 0.45,
            ...options
        };

        this.engine = null;
        this.modelName = 'yolo_v8_nano';
        this.loaded = false;
    }

    /**
     * Load the YOLO model
     * @param {InferenceEngine} engine - Inference engine instance
     */
    async load(engine) {
        this.engine = engine;

        log.debug('Loading YOLOv8-nano model...');

        await this.engine.loadModel(this.modelName, this.options.modelPath);
        this.loaded = true;

        log.debug('YOLOv8-nano model loaded');
    }

    /**
     * Detect objects in an image
     * @param {Buffer} imageBuffer - JPEG image buffer
     * @returns {Object[]} Array of detections
     */
    async detect(imageBuffer) {
        if (!this.loaded) {
            throw new Error('Model not loaded');
        }

        const startTime = Date.now();

        // Preprocess image
        const { tensor, scale, padX, padY, origWidth, origHeight } = 
            await this._preprocessImage(imageBuffer);

        // Run inference
        const outputs = await this.engine.run(this.modelName, {
            images: tensor
        });

        // Post-process outputs
        const detections = this._postprocess(
            outputs,
            scale,
            padX,
            padY,
            origWidth,
            origHeight
        );

        const inferenceTime = Date.now() - startTime;
        log.debug(`Detection completed in ${inferenceTime}ms, found ${detections.length} objects`);

        return detections;
    }

    /**
     * Preprocess image for YOLO input
     * @private
     */
    async _preprocessImage(imageBuffer) {
        const inputSize = this.options.inputSize;

        // Decode and get metadata
        const image = sharp(imageBuffer);
        const metadata = await image.metadata();
        const origWidth = metadata.width;
        const origHeight = metadata.height;

        // Calculate scaling and padding (letterbox)
        const scale = Math.min(inputSize / origWidth, inputSize / origHeight);
        const newWidth = Math.round(origWidth * scale);
        const newHeight = Math.round(origHeight * scale);
        const padX = Math.round((inputSize - newWidth) / 2);
        const padY = Math.round((inputSize - newHeight) / 2);

        // Resize and pad
        const resized = await image
            .resize(newWidth, newHeight, { fit: 'fill' })
            .extend({
                top: padY,
                bottom: inputSize - newHeight - padY,
                left: padX,
                right: inputSize - newWidth - padX,
                background: { r: 114, g: 114, b: 114 }
            })
            .removeAlpha()
            .raw()
            .toBuffer();

        // Create tensor
        const tensor = this.engine.createImageTensor(
            resized,
            inputSize,
            inputSize,
            true
        );

        return {
            tensor: { data: tensor.data, dims: tensor.dims },
            scale,
            padX,
            padY,
            origWidth,
            origHeight
        };
    }

    /**
     * Post-process YOLO outputs
     * @private
     */
    _postprocess(outputs, scale, padX, padY, origWidth, origHeight) {
        const output = outputs.output0 || outputs[Object.keys(outputs)[0]];
        const data = output.data;
        const dims = output.dims;

        // YOLOv8 output shape: [1, 84, 8400] where 84 = 4 (bbox) + 80 (classes)
        const numClasses = dims[1] - 4;
        const numDetections = dims[2];

        const detections = [];

        for (let i = 0; i < numDetections; i++) {
            // Extract bbox (center_x, center_y, width, height)
            const cx = data[0 * numDetections + i];
            const cy = data[1 * numDetections + i];
            const w = data[2 * numDetections + i];
            const h = data[3 * numDetections + i];

            // Find best class
            let maxScore = 0;
            let maxIdx = 0;
            for (let c = 0; c < numClasses; c++) {
                const score = data[(4 + c) * numDetections + i];
                if (score > maxScore) {
                    maxScore = score;
                    maxIdx = c;
                }
            }

            // Filter by confidence
            if (maxScore < this.options.confidenceThreshold) {
                continue;
            }

            // Convert to corner format and scale back to original
            let x1 = (cx - w / 2 - padX) / scale;
            let y1 = (cy - h / 2 - padY) / scale;
            let x2 = (cx + w / 2 - padX) / scale;
            let y2 = (cy + h / 2 - padY) / scale;

            // Clip to image bounds
            x1 = Math.max(0, Math.min(origWidth, x1));
            y1 = Math.max(0, Math.min(origHeight, y1));
            x2 = Math.max(0, Math.min(origWidth, x2));
            y2 = Math.max(0, Math.min(origHeight, y2));

            const label = COCO_LABELS[maxIdx] || `class_${maxIdx}`;

            detections.push({
                label,
                confidence: maxScore,
                bbox: [x1, y1, x2 - x1, y2 - y1],
                classId: maxIdx
            });
        }

        // Apply NMS
        const nmsDetections = this.engine.nms(
            detections.map(d => ({ ...d, score: d.confidence })),
            this.options.nmsThreshold
        );

        // Filter to relevant labels
        return nmsDetections.filter(d => 
            RELEVANT_LABELS.includes(d.label)
        );
    }

    /**
     * Detect and track cat specifically
     * @param {Buffer} imageBuffer - JPEG image buffer
     * @returns {Object|null} Cat detection or null
     */
    async detectCat(imageBuffer) {
        const detections = await this.detect(imageBuffer);
        
        // Find cat with highest confidence
        const cats = detections.filter(d => d.label === 'cat');
        
        if (cats.length === 0) {
            return null;
        }

        return cats.reduce((best, current) => 
            current.confidence > best.confidence ? current : best
        );
    }

    /**
     * Get detection statistics
     */
    getStats() {
        return {
            modelName: this.modelName,
            inputSize: this.options.inputSize,
            confidenceThreshold: this.options.confidenceThreshold,
            loaded: this.loaded
        };
    }
}

module.exports = YOLODetector;
