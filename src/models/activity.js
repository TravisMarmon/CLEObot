/**
 * ActivityNet Feline - Behavior Classification
 * Classifies cat activities from pose and temporal features
 * 
 * @module models/activity
 */

'use strict';

const Logger = require('../utils/logger');

const log = Logger.create('activity');

// Activity class definitions
const ACTIVITIES = {
    0: 'EXPLORING',
    1: 'RESTING',
    2: 'ALERT',
    3: 'RUNNING',
    4: 'STALKING',
    5: 'PREY_CAUGHT',
    6: 'PREY_ESCAPED',
    7: 'CLIMBING',
    8: 'GROOMING',
    9: 'EATING',
    10: 'DRINKING'
};

// Activity descriptions for logging
const ACTIVITY_DESCRIPTIONS = {
    EXPLORING: 'Moving through environment, investigating surroundings',
    RESTING: 'Stationary, relaxed posture, may be sleeping',
    ALERT: 'Stationary but attentive, ears forward, focused',
    RUNNING: 'Fast locomotion, extended stride',
    STALKING: 'Low crouch, slow deliberate movement, hunting posture',
    PREY_CAUGHT: 'Prey item detected in possession',
    PREY_ESCAPED: 'Rapid movement following prey interaction',
    CLIMBING: 'Vertical movement, elevated position',
    GROOMING: 'Self-cleaning behavior, licking motions',
    EATING: 'Consuming food item',
    DRINKING: 'Consuming liquid, head lowered to water source'
};

/**
 * ActivityClassifier class
 * Uses pose features and temporal context for behavior classification
 */
class ActivityClassifier {
    constructor(options = {}) {
        this.options = {
            modelPath: options.modelPath || './models/activitynet_feline.onnx',
            temporalWindow: options.temporalWindow || 5,
            minConfidence: options.minConfidence || 0.4,
            smoothingFactor: options.smoothingFactor || 0.7,
            ...options
        };

        this.engine = null;
        this.modelName = 'activitynet_feline';
        this.loaded = false;

        // Temporal state
        this.activityHistory = [];
        this.lastActivity = null;
        this.activityStartTime = null;

        // Feature statistics for normalization
        this.featureStats = {
            velocity: { mean: 0.1, std: 0.2 },
            acceleration: { mean: 0, std: 0.1 },
            bodyAngle: { mean: 90, std: 30 },
            tailAngle: { mean: 0, std: 45 },
            headAngle: { mean: 0, std: 30 }
        };
    }

    /**
     * Load the ActivityNet model
     * @param {InferenceEngine} engine - Inference engine instance
     */
    async load(engine) {
        this.engine = engine;

        log.debug('Loading ActivityNet-Feline model...');

        await this.engine.loadModel(this.modelName, this.options.modelPath);
        this.loaded = true;

        log.debug('ActivityNet-Feline model loaded');
    }

    /**
     * Classify activity from pose and context
     * @param {Object} input - Classification input
     * @param {Object} input.pose - Current pose estimation
     * @param {Object[]} input.detections - Object detections
     * @param {Object[]} input.history - Recent detection history
     * @returns {Object} Activity classification result
     */
    async classify(input) {
        if (!this.loaded) {
            throw new Error('Model not loaded');
        }

        const { pose, detections, history } = input;

        // Extract features
        const features = this._extractFeatures(pose, detections, history);

        // Prepare input tensor
        const tensor = this._prepareTensor(features);

        // Run inference
        const outputs = await this.engine.run(this.modelName, {
            features: tensor
        });

        // Post-process outputs
        const result = this._postprocess(outputs, features);

        // Update temporal state
        this._updateState(result);

        return result;
    }

    /**
     * Extract features for classification
     * @private
     */
    _extractFeatures(pose, detections, history) {
        const features = {
            // Pose features
            pose: this._extractPoseFeatures(pose),
            
            // Motion features
            motion: this._extractMotionFeatures(pose, history),
            
            // Context features
            context: this._extractContextFeatures(detections),
            
            // Temporal features
            temporal: this._extractTemporalFeatures(history)
        };

        return features;
    }

    /**
     * Extract pose-based features
     * @private
     */
    _extractPoseFeatures(pose) {
        if (!pose || !pose.metrics) {
            return this._getDefaultPoseFeatures();
        }

        const m = pose.metrics;

        return {
            // Posture
            bodyAngle: m.bodyAngle || 90,
            bodyHeight: m.bodyHeight || 0,
            bodyLength: m.bodyLength || 0,
            heightRatio: m.bodyHeight && m.bodyLength 
                ? m.bodyHeight / m.bodyLength 
                : 0.5,

            // Head
            headAngle: m.headAngle || 0,
            headTilt: m.headTilt || 0,

            // Tail
            tailAngle: m.tailAngle || 0,
            tailExtension: m.tailExtension || 0,
            tailRaised: m.tailAngle !== undefined && m.tailAngle < -30 ? 1 : 0,

            // Legs
            frontLegExtension: m.frontLegExtension || 0,
            backLegExtension: m.backLegExtension || 0,
            crouching: m.bodyHeight && m.bodyLength && 
                (m.bodyHeight / m.bodyLength) < 0.3 ? 1 : 0,

            // Keypoint completeness
            poseCompleteness: pose.completeness || 0
        };
    }

    /**
     * Get default pose features when pose is not available
     * @private
     */
    _getDefaultPoseFeatures() {
        return {
            bodyAngle: 90,
            bodyHeight: 0,
            bodyLength: 0,
            heightRatio: 0.5,
            headAngle: 0,
            headTilt: 0,
            tailAngle: 0,
            tailExtension: 0,
            tailRaised: 0,
            frontLegExtension: 0,
            backLegExtension: 0,
            crouching: 0,
            poseCompleteness: 0
        };
    }

    /**
     * Extract motion-based features
     * @private
     */
    _extractMotionFeatures(currentPose, history) {
        if (!history || history.length < 2 || !currentPose) {
            return {
                velocity: 0,
                acceleration: 0,
                angularVelocity: 0,
                movementDirection: 0,
                isMoving: 0,
                movementMagnitude: 0
            };
        }

        // Get previous pose
        const prevFrame = history[history.length - 1];
        const prevPose = prevFrame.pose;

        if (!prevPose || !prevPose.bbox || !currentPose.bbox) {
            return {
                velocity: 0,
                acceleration: 0,
                angularVelocity: 0,
                movementDirection: 0,
                isMoving: 0,
                movementMagnitude: 0
            };
        }

        // Calculate center positions
        const currCenter = this._getBboxCenter(currentPose.bbox);
        const prevCenter = this._getBboxCenter(prevPose.bbox);

        // Time delta (assuming ~15fps)
        const dt = 1 / 15;

        // Velocity
        const dx = currCenter.x - prevCenter.x;
        const dy = currCenter.y - prevCenter.y;
        const velocity = Math.sqrt(dx * dx + dy * dy) / dt;

        // Acceleration (if we have enough history)
        let acceleration = 0;
        if (history.length >= 3) {
            const prevPrevFrame = history[history.length - 2];
            const prevPrevPose = prevPrevFrame.pose;
            if (prevPrevPose && prevPrevPose.bbox) {
                const prevPrevCenter = this._getBboxCenter(prevPrevPose.bbox);
                const prevDx = prevCenter.x - prevPrevCenter.x;
                const prevDy = prevCenter.y - prevPrevCenter.y;
                const prevVelocity = Math.sqrt(prevDx * prevDx + prevDy * prevDy) / dt;
                acceleration = (velocity - prevVelocity) / dt;
            }
        }

        // Angular velocity (body rotation)
        let angularVelocity = 0;
        if (currentPose.metrics && prevPose.metrics &&
            currentPose.metrics.bodyAngle !== undefined &&
            prevPose.metrics.bodyAngle !== undefined) {
            angularVelocity = Math.abs(
                currentPose.metrics.bodyAngle - prevPose.metrics.bodyAngle
            ) / dt;
        }

        // Movement direction
        const movementDirection = Math.atan2(dy, dx) * (180 / Math.PI);

        return {
            velocity,
            acceleration,
            angularVelocity,
            movementDirection,
            isMoving: velocity > 10 ? 1 : 0,
            movementMagnitude: Math.min(velocity / 100, 1)
        };
    }

    /**
     * Get center of bounding box
     * @private
     */
    _getBboxCenter(bbox) {
        const [x, y, w, h] = bbox;
        return {
            x: x + w / 2,
            y: y + h / 2
        };
    }

    /**
     * Extract context features from detections
     * @private
     */
    _extractContextFeatures(detections) {
        if (!detections || detections.length === 0) {
            return {
                nearBird: 0,
                nearRodent: 0,
                nearHuman: 0,
                nearWater: 0,
                nearFood: 0,
                numObjects: 0
            };
        }

        // Check for presence of specific objects
        const hasLabel = (label) => detections.some(d => 
            d.label.toLowerCase().includes(label)
        );

        return {
            nearBird: hasLabel('bird') ? 1 : 0,
            nearRodent: (hasLabel('mouse') || hasLabel('rat')) ? 1 : 0,
            nearHuman: hasLabel('person') ? 1 : 0,
            nearWater: hasLabel('bowl') ? 0.5 : 0,  // Could be water bowl
            nearFood: hasLabel('bowl') ? 0.5 : 0,   // Could be food bowl
            numObjects: Math.min(detections.length / 5, 1)
        };
    }

    /**
     * Extract temporal features from history
     * @private
     */
    _extractTemporalFeatures(history) {
        if (!history || history.length === 0) {
            return {
                historyLength: 0,
                positionVariance: 0,
                velocityVariance: 0,
                activityDuration: 0,
                recentActivityChanges: 0
            };
        }

        // Calculate position variance
        const positions = history
            .filter(h => h.pose && h.pose.bbox)
            .map(h => this._getBboxCenter(h.pose.bbox));

        let positionVariance = 0;
        if (positions.length > 1) {
            const meanX = positions.reduce((s, p) => s + p.x, 0) / positions.length;
            const meanY = positions.reduce((s, p) => s + p.y, 0) / positions.length;
            positionVariance = positions.reduce((s, p) => 
                s + Math.pow(p.x - meanX, 2) + Math.pow(p.y - meanY, 2), 0
            ) / positions.length;
            positionVariance = Math.sqrt(positionVariance);
        }

        // Activity duration
        const activityDuration = this.activityStartTime 
            ? (Date.now() - this.activityStartTime) / 1000
            : 0;

        // Recent activity changes
        const recentActivities = this.activityHistory.slice(-10);
        const uniqueActivities = new Set(recentActivities.map(a => a.label)).size;

        return {
            historyLength: Math.min(history.length / 10, 1),
            positionVariance: Math.min(positionVariance / 100, 1),
            velocityVariance: 0, // Would need to calculate
            activityDuration: Math.min(activityDuration / 60, 1),
            recentActivityChanges: uniqueActivities / 10
        };
    }

    /**
     * Prepare feature tensor for model input
     * @private
     */
    _prepareTensor(features) {
        // Flatten and normalize features
        const flat = [];

        // Pose features
        const pose = features.pose;
        flat.push(
            this._normalize(pose.bodyAngle, 'bodyAngle'),
            this._normalize(pose.headAngle, 'headAngle'),
            this._normalize(pose.tailAngle, 'tailAngle'),
            pose.heightRatio,
            pose.tailRaised,
            pose.crouching,
            pose.poseCompleteness
        );

        // Motion features
        const motion = features.motion;
        flat.push(
            this._normalize(motion.velocity, 'velocity'),
            this._normalize(motion.acceleration, 'acceleration'),
            motion.isMoving,
            motion.movementMagnitude
        );

        // Context features
        const context = features.context;
        flat.push(
            context.nearBird,
            context.nearRodent,
            context.nearHuman,
            context.nearWater,
            context.nearFood,
            context.numObjects
        );

        // Temporal features
        const temporal = features.temporal;
        flat.push(
            temporal.historyLength,
            temporal.positionVariance,
            temporal.activityDuration,
            temporal.recentActivityChanges
        );

        return {
            data: Float32Array.from(flat),
            dims: [1, flat.length]
        };
    }

    /**
     * Normalize feature value
     * @private
     */
    _normalize(value, feature) {
        const stats = this.featureStats[feature];
        if (!stats) return value;
        return (value - stats.mean) / (stats.std + 1e-6);
    }

    /**
     * Post-process model outputs
     * @private
     */
    _postprocess(outputs, features) {
        const logits = outputs.logits || outputs[Object.keys(outputs)[0]];
        const probs = this.engine.softmax(Array.from(logits.data));

        // Find top prediction
        let maxProb = 0;
        let maxIdx = 0;
        for (let i = 0; i < probs.length; i++) {
            if (probs[i] > maxProb) {
                maxProb = probs[i];
                maxIdx = i;
            }
        }

        // Apply temporal smoothing
        let smoothedLabel = ACTIVITIES[maxIdx];
        let smoothedConfidence = maxProb;

        if (this.lastActivity && maxProb < this.options.smoothingFactor) {
            // Keep previous activity if new one isn't confident enough
            smoothedLabel = this.lastActivity;
            smoothedConfidence = this.options.minConfidence;
        }

        // Apply rule-based corrections
        const corrected = this._applyRules(smoothedLabel, smoothedConfidence, features, probs);

        return {
            label: corrected.label,
            confidence: corrected.confidence,
            probabilities: Object.fromEntries(
                Object.entries(ACTIVITIES).map(([i, name]) => [name, probs[i]])
            ),
            description: ACTIVITY_DESCRIPTIONS[corrected.label],
            features: {
                isMoving: features.motion.isMoving,
                isCrouching: features.pose.crouching,
                nearPrey: features.context.nearBird || features.context.nearRodent
            }
        };
    }

    /**
     * Apply rule-based corrections to classification
     * @private
     */
    _applyRules(label, confidence, features, probs) {
        let correctedLabel = label;
        let correctedConfidence = confidence;

        const motion = features.motion;
        const pose = features.pose;
        const context = features.context;

        // Rule: Fast movement overrides to RUNNING
        if (motion.velocity > 200 && label !== 'RUNNING') {
            correctedLabel = 'RUNNING';
            correctedConfidence = Math.max(confidence, 0.7);
        }

        // Rule: Crouching + slow movement near prey = STALKING
        if (pose.crouching && motion.velocity > 0 && motion.velocity < 30 &&
            (context.nearBird || context.nearRodent)) {
            correctedLabel = 'STALKING';
            correctedConfidence = Math.max(confidence, 0.8);
        }

        // Rule: No movement for extended period = RESTING
        if (!motion.isMoving && features.temporal.activityDuration > 30 &&
            features.temporal.positionVariance < 10) {
            correctedLabel = 'RESTING';
            correctedConfidence = Math.max(confidence, 0.6);
        }

        // Rule: Near water + head lowered = DRINKING
        if (context.nearWater && pose.headAngle > 30) {
            correctedLabel = 'DRINKING';
            correctedConfidence = Math.max(confidence, 0.7);
        }

        return {
            label: correctedLabel,
            confidence: correctedConfidence
        };
    }

    /**
     * Update temporal state
     * @private
     */
    _updateState(result) {
        // Check for activity change
        if (result.label !== this.lastActivity) {
            this.lastActivity = result.label;
            this.activityStartTime = Date.now();
        }

        // Add to history
        this.activityHistory.push({
            label: result.label,
            confidence: result.confidence,
            timestamp: Date.now()
        });

        // Limit history size
        if (this.activityHistory.length > 100) {
            this.activityHistory.shift();
        }
    }

    /**
     * Get current activity state
     */
    getState() {
        return {
            currentActivity: this.lastActivity,
            activityDuration: this.activityStartTime 
                ? Date.now() - this.activityStartTime 
                : 0,
            historyLength: this.activityHistory.length
        };
    }

    /**
     * Reset temporal state
     */
    reset() {
        this.activityHistory = [];
        this.lastActivity = null;
        this.activityStartTime = null;
    }

    /**
     * Get statistics
     */
    getStats() {
        return {
            modelName: this.modelName,
            numClasses: Object.keys(ACTIVITIES).length,
            loaded: this.loaded,
            ...this.getState()
        };
    }
}

module.exports = ActivityClassifier;
