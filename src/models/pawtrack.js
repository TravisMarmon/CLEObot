/**
 * PawTrack v3 - Feline Pose Estimation
 * Custom pose model trained on cat keypoint data
 * 
 * @module models/pawtrack
 */

'use strict';

const sharp = require('sharp');
const Logger = require('../utils/logger');

const log = Logger.create('pawtrack');

// Keypoint definitions for feline pose
const KEYPOINTS = {
    0: 'nose',
    1: 'left_eye',
    2: 'right_eye',
    3: 'left_ear',
    4: 'right_ear',
    5: 'left_shoulder',
    6: 'right_shoulder',
    7: 'left_elbow',
    8: 'right_elbow',
    9: 'left_wrist',      // front paw
    10: 'right_wrist',    // front paw
    11: 'left_hip',
    12: 'right_hip',
    13: 'left_knee',
    14: 'right_knee',
    15: 'left_ankle',     // back paw
    16: 'right_ankle',    // back paw
    17: 'tail_base',
    18: 'tail_mid',
    19: 'tail_tip'
};

// Skeleton connections for visualization
const SKELETON = [
    [0, 1], [0, 2], [1, 3], [2, 4],           // head
    [5, 6], [5, 7], [6, 8], [7, 9], [8, 10],  // front legs
    [5, 11], [6, 12],                          // spine
    [11, 12], [11, 13], [12, 14],              // hips
    [13, 15], [14, 16],                        // back legs
    [11, 17], [17, 18], [18, 19]               // tail
];

/**
 * PawTrack pose estimation class
 */
class PawTrack {
    constructor(options = {}) {
        this.options = {
            modelPath: options.modelPath || './models/pawtrack_v3.onnx',
            inputSize: options.inputSize || 256,
            confidenceThreshold: options.confidenceThreshold || 0.3,
            ...options
        };

        this.engine = null;
        this.modelName = 'pawtrack_v3';
        this.loaded = false;
        this.numKeypoints = Object.keys(KEYPOINTS).length;
    }

    /**
     * Load the PawTrack model
     * @param {InferenceEngine} engine - Inference engine instance
     */
    async load(engine) {
        this.engine = engine;

        log.debug('Loading PawTrack v3 model...');

        await this.engine.loadModel(this.modelName, this.options.modelPath);
        this.loaded = true;

        log.debug('PawTrack v3 model loaded');
    }

    /**
     * Estimate pose from cropped cat region
     * @param {Buffer} imageBuffer - Full image buffer
     * @param {number[]} bbox - Bounding box [x, y, width, height]
     * @returns {Object} Pose estimation result
     */
    async estimate(imageBuffer, bbox) {
        if (!this.loaded) {
            throw new Error('Model not loaded');
        }

        const startTime = Date.now();

        // Crop and preprocess
        const { tensor, cropInfo } = await this._preprocessCrop(imageBuffer, bbox);

        // Run inference
        const outputs = await this.engine.run(this.modelName, {
            input: tensor
        });

        // Post-process keypoints
        const pose = this._postprocess(outputs, cropInfo, bbox);

        const inferenceTime = Date.now() - startTime;
        log.debug(`Pose estimation completed in ${inferenceTime}ms`);

        return pose;
    }

    /**
     * Crop and preprocess image region
     * @private
     */
    async _preprocessCrop(imageBuffer, bbox) {
        const [x, y, w, h] = bbox;
        const inputSize = this.options.inputSize;

        // Add padding around bbox
        const padRatio = 0.25;
        const padX = w * padRatio;
        const padY = h * padRatio;

        const cropX = Math.max(0, Math.round(x - padX));
        const cropY = Math.max(0, Math.round(y - padY));
        const cropW = Math.round(w + 2 * padX);
        const cropH = Math.round(h + 2 * padY);

        // Crop, resize, and extract raw pixels
        const image = sharp(imageBuffer);
        const metadata = await image.metadata();

        const actualCropW = Math.min(cropW, metadata.width - cropX);
        const actualCropH = Math.min(cropH, metadata.height - cropY);

        const cropped = await image
            .extract({
                left: cropX,
                top: cropY,
                width: actualCropW,
                height: actualCropH
            })
            .resize(inputSize, inputSize, { fit: 'fill' })
            .removeAlpha()
            .raw()
            .toBuffer();

        // Create tensor
        const tensor = this.engine.createImageTensor(
            cropped,
            inputSize,
            inputSize,
            true
        );

        const cropInfo = {
            cropX,
            cropY,
            cropW: actualCropW,
            cropH: actualCropH,
            scaleX: actualCropW / inputSize,
            scaleY: actualCropH / inputSize
        };

        return {
            tensor: { data: tensor.data, dims: tensor.dims },
            cropInfo
        };
    }

    /**
     * Post-process model outputs to keypoints
     * @private
     */
    _postprocess(outputs, cropInfo, bbox) {
        const heatmaps = outputs.heatmaps || outputs[Object.keys(outputs)[0]];
        const data = heatmaps.data;
        const dims = heatmaps.dims;

        // Heatmap shape: [1, num_keypoints, H, W]
        const numKeypoints = dims[1];
        const heatmapH = dims[2];
        const heatmapW = dims[3];

        const keypoints = [];
        let validCount = 0;

        for (let k = 0; k < numKeypoints; k++) {
            // Find max location in heatmap
            let maxVal = -Infinity;
            let maxX = 0;
            let maxY = 0;

            for (let y = 0; y < heatmapH; y++) {
                for (let x = 0; x < heatmapW; x++) {
                    const idx = k * heatmapH * heatmapW + y * heatmapW + x;
                    const val = data[idx];
                    if (val > maxVal) {
                        maxVal = val;
                        maxX = x;
                        maxY = y;
                    }
                }
            }

            // Apply sigmoid for confidence
            const confidence = this.engine.sigmoid(maxVal);

            // Scale back to image coordinates
            const imgX = (maxX / heatmapW) * cropInfo.cropW + cropInfo.cropX;
            const imgY = (maxY / heatmapH) * cropInfo.cropH + cropInfo.cropY;

            const isValid = confidence >= this.options.confidenceThreshold;
            if (isValid) validCount++;

            keypoints.push({
                name: KEYPOINTS[k],
                x: imgX,
                y: imgY,
                confidence,
                visible: isValid
            });
        }

        // Calculate pose metrics
        const poseMetrics = this._calculatePoseMetrics(keypoints);

        return {
            keypoints,
            skeleton: SKELETON,
            validKeypoints: validCount,
            totalKeypoints: numKeypoints,
            completeness: validCount / numKeypoints,
            metrics: poseMetrics,
            bbox
        };
    }

    /**
     * Calculate pose-based metrics
     * @private
     */
    _calculatePoseMetrics(keypoints) {
        const metrics = {};

        // Head orientation
        const leftEye = keypoints[1];
        const rightEye = keypoints[2];
        const nose = keypoints[0];

        if (leftEye.visible && rightEye.visible && nose.visible) {
            const eyeMidX = (leftEye.x + rightEye.x) / 2;
            const eyeMidY = (leftEye.y + rightEye.y) / 2;
            
            metrics.headAngle = Math.atan2(
                nose.y - eyeMidY,
                nose.x - eyeMidX
            ) * (180 / Math.PI);
            
            metrics.headTilt = Math.atan2(
                rightEye.y - leftEye.y,
                rightEye.x - leftEye.x
            ) * (180 / Math.PI);
        }

        // Body posture (spine angle)
        const shoulders = this._getMidpoint(keypoints[5], keypoints[6]);
        const hips = this._getMidpoint(keypoints[11], keypoints[12]);

        if (shoulders && hips) {
            metrics.bodyAngle = Math.atan2(
                hips.y - shoulders.y,
                hips.x - shoulders.x
            ) * (180 / Math.PI);
            
            metrics.bodyLength = Math.sqrt(
                Math.pow(hips.x - shoulders.x, 2) +
                Math.pow(hips.y - shoulders.y, 2)
            );
        }

        // Tail position
        const tailBase = keypoints[17];
        const tailTip = keypoints[19];

        if (tailBase.visible && tailTip.visible) {
            metrics.tailAngle = Math.atan2(
                tailTip.y - tailBase.y,
                tailTip.x - tailBase.x
            ) * (180 / Math.PI);
            
            metrics.tailExtension = Math.sqrt(
                Math.pow(tailTip.x - tailBase.x, 2) +
                Math.pow(tailTip.y - tailBase.y, 2)
            );
        }

        // Leg positions (crouching vs standing)
        const leftWrist = keypoints[9];
        const rightWrist = keypoints[10];
        const leftAnkle = keypoints[15];
        const rightAnkle = keypoints[16];

        const frontPawsVisible = leftWrist.visible && rightWrist.visible;
        const backPawsVisible = leftAnkle.visible && rightAnkle.visible;

        if (frontPawsVisible && backPawsVisible && shoulders && hips) {
            const frontPawY = (leftWrist.y + rightWrist.y) / 2;
            const backPawY = (leftAnkle.y + rightAnkle.y) / 2;
            const bodyY = (shoulders.y + hips.y) / 2;

            metrics.frontLegExtension = frontPawY - shoulders.y;
            metrics.backLegExtension = backPawY - hips.y;
            metrics.groundLevel = (frontPawY + backPawY) / 2;
            metrics.bodyHeight = metrics.groundLevel - bodyY;
        }

        return metrics;
    }

    /**
     * Get midpoint of two keypoints
     * @private
     */
    _getMidpoint(kp1, kp2) {
        if (!kp1.visible || !kp2.visible) return null;
        return {
            x: (kp1.x + kp2.x) / 2,
            y: (kp1.y + kp2.y) / 2,
            confidence: (kp1.confidence + kp2.confidence) / 2
        };
    }

    /**
     * Check if cat is likely in a crouching position
     * @param {Object} pose - Pose estimation result
     * @returns {boolean}
     */
    isCrouching(pose) {
        const metrics = pose.metrics;
        
        if (!metrics.bodyHeight || !metrics.bodyLength) {
            return false;
        }

        // Low body height relative to length indicates crouching
        const heightRatio = metrics.bodyHeight / metrics.bodyLength;
        return heightRatio < 0.3;
    }

    /**
     * Check if cat's tail is raised (alert/happy)
     * @param {Object} pose - Pose estimation result
     * @returns {boolean}
     */
    isTailRaised(pose) {
        const metrics = pose.metrics;
        
        if (metrics.tailAngle === undefined) {
            return false;
        }

        // Tail angle pointing upward
        return metrics.tailAngle < -30 && metrics.tailAngle > -150;
    }

    /**
     * Get statistics
     */
    getStats() {
        return {
            modelName: this.modelName,
            numKeypoints: this.numKeypoints,
            inputSize: this.options.inputSize,
            loaded: this.loaded
        };
    }
}

module.exports = PawTrack;
