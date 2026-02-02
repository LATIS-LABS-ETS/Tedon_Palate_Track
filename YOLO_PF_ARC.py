import torch
import cv2
import numpy as np
import argparse
import logging
import json
from pathlib import Path
from collections import deque
from ultralytics import YOLO
from scipy.signal import savgol_filter
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TendonParticleFilter:
    """
    Particle filter for tendon tracking using a Constant Velocity model with 
    biomechanical damping and path curvature constraints.
    State: [x, y, vx, vy]
    """
    
    def __init__(self, n_particles=200, pixel_size_mm=0.083):
        self.n_particles = n_particles
        self.pixel_size_mm = pixel_size_mm

        # Particle state: [x, y, vx, vy]
        self.particles = None 
        self.weights = np.ones(n_particles) / n_particles
        self.initialized = False
        
        self.max_velocity = 0.05
        self.velocity_damping = 0.95
        self.curvature_bias = 0.005
        
        self.position_bounds = {
            'x': (0.15, 0.85),
            'y': (0.25, 0.90)
        }
        
        self.process_noise_base = {
            'position': 0.002,
            'velocity': 0.005,
        }
        
        self.confidence_history = deque(maxlen=10)
        self.effective_particles = 0
        
        logger.info(f"Particle Filter initialized with {n_particles} particles")
    
    def initialize(self, initial_bbox, confidence=0.5):
        """Initialize particles around initial detection."""
        if initial_bbox is None:
            return
        
        # State size is 4
        self.particles = np.zeros((self.n_particles, 4)) 
        
        # Position initialization with small spread
        position_std = 0.01 * (2.0 - confidence)  # Less spread for higher confidence
        self.particles[:, 0] = np.random.normal(initial_bbox[0], position_std, self.n_particles)
        self.particles[:, 1] = np.random.normal(initial_bbox[1], position_std, self.n_particles)
        
        # Velocity initialization (small random velocities)
        self.particles[:, 2] = np.random.normal(0, 0.001, self.n_particles)
        self.particles[:, 3] = np.random.normal(0, 0.001, self.n_particles)
        
        # Apply anatomical constraints
        self._apply_anatomical_constraints()
        
        self.weights = np.ones(self.n_particles) / self.n_particles
        self.initialized = True
        self.confidence_history.append(confidence)
        
        logger.debug(f"Particles initialized at [{initial_bbox[0]:.3f}, {initial_bbox[1]:.3f}]")
    
    def _apply_anatomical_constraints(self):
        """Apply anatomical and kinematic constraints to particles."""
        # Position bounds
        self.particles[:, 0] = np.clip(self.particles[:, 0], 
                                       self.position_bounds['x'][0], 
                                       self.position_bounds['x'][1])
        self.particles[:, 1] = np.clip(self.particles[:, 1], 
                                       self.position_bounds['y'][0], 
                                       self.position_bounds['y'][1])
        
        # Velocity constraints (indices 2 and 3)
        velocity_magnitude = np.sqrt(self.particles[:, 2]**2 + self.particles[:, 3]**2)
        mask = velocity_magnitude > self.max_velocity
        if np.any(mask):
            scale = self.max_velocity / (velocity_magnitude[mask] + 1e-6)
            self.particles[mask, 2] *= scale
            self.particles[mask, 3] *= scale
    
    def predict(self, dt=1/30.0):
        if not self.initialized:
            return None
        
        # Adaptive noise based on recent confidence
        if len(self.confidence_history) > 0:
            avg_confidence = np.mean(list(self.confidence_history))
            noise_scale = 2.0 - avg_confidence 
        else:
            noise_scale = 1.0
        
        pos_noise = self.process_noise_base['position'] * noise_scale
        vel_noise = self.process_noise_base['velocity'] * noise_scale
        
        # Apply Damping
        self.particles[:, 2] *= self.velocity_damping
        self.particles[:, 3] *= self.velocity_damping
        
        # Apply Curvature Bias
        vx = self.particles[:, 2]
        vy = self.particles[:, 3]
        
        curvature_vx = -vy * self.curvature_bias 
        curvature_vy = vx * self.curvature_bias
        
        self.particles[:, 2] += curvature_vx
        self.particles[:, 3] += curvature_vy
        
        # Add Process Noise
        self.particles[:, 2] += np.random.normal(0, vel_noise, self.n_particles)
        self.particles[:, 3] += np.random.normal(0, vel_noise, self.n_particles)

        # Update Position
        self.particles[:, 0] += self.particles[:, 2] * dt
        self.particles[:, 1] += self.particles[:, 3] * dt
        
        self.particles[:, 0] += np.random.normal(0, pos_noise, self.n_particles)
        self.particles[:, 1] += np.random.normal(0, pos_noise, self.n_particles)
        
        self._apply_anatomical_constraints()
        
        return self.get_estimate()
    
    def update(self, measurement, confidence=0.5):
        """Update particle weights based on measurement."""
        if not self.initialized:
            if measurement is not None:
                self.initialize(measurement, confidence)
            return None
        
        if measurement is None:
            # No measurement - just decay weights slightly
            self.weights = np.maximum(self.weights, 1e-300)  # Prevent underflow
            self.weights /= (self.weights.sum() + 1e-300)
            return self.get_estimate()
        
        # Calculate likelihood for each particle
        measurement_std = 0.02 / (confidence + 0.1)  # Tighter for high confidence
        
        # Distance from particle position (indices 0 and 1) to measurement
        dx = self.particles[:, 0] - measurement[0]
        dy = self.particles[:, 1] - measurement[1]
        distance_sq = dx**2 + dy**2
        
        # Gaussian likelihood
        likelihood = np.exp(-distance_sq / (2 * measurement_std**2))
        
        # Weight update
        self.weights *= likelihood
        
        # Add small uniform probability to avoid particle depletion
        self.weights += 1e-10
        
        # Normalize weights
        weight_sum = self.weights.sum()
        if weight_sum > 0:
            self.weights /= weight_sum
        else:
            self.weights = np.ones(self.n_particles) / self.n_particles
        
        # Track confidence
        self.confidence_history.append(confidence)
        
        # Calculate effective number of particles
        self.effective_particles = 1.0 / np.sum(self.weights**2)
        
        # Resample if effective particles too low
        if self.effective_particles < self.n_particles * 0.3:
            self.resample()
        
        return self.get_estimate()
    
    def resample(self):
        """Resample particles using systematic resampling."""
        # Systematic resampling
        positions = (np.arange(self.n_particles) + np.random.random()) / self.n_particles
        cumulative_sum = np.cumsum(self.weights)
        
        new_particles = np.zeros_like(self.particles)
        i, j = 0, 0
        
        while i < self.n_particles:
            if positions[i] < cumulative_sum[j]:
                new_particles[i] = self.particles[j].copy()
                
                # Add small noise to maintain diversity (indices 0 to 3 for [x, y, vx, vy])
                new_particles[i, :2] += np.random.normal(0, 0.001, 2)  # Position noise
                new_particles[i, 2:4] += np.random.normal(0, 0.0005, 2)  # Velocity noise
                
                i += 1
            else:
                j += 1
        
        self.particles = new_particles
        self.weights = np.ones(self.n_particles) / self.n_particles
        
        # Apply constraints after resampling
        self._apply_anatomical_constraints()
    
    def get_estimate(self):
        """
        Get weighted mean estimate of position with confidence.
        Returns [x, y, width, height] for compatibility.
        """
        if not self.initialized:
            return None
        
        # Weighted mean position
        x_est = np.average(self.particles[:, 0], weights=self.weights)
        y_est = np.average(self.particles[:, 1], weights=self.weights)
        
        # Estimate uncertainty from particle spread
        x_std = np.sqrt(np.average((self.particles[:, 0] - x_est)**2, weights=self.weights))
        y_std = np.sqrt(np.average((self.particles[:, 1] - y_est)**2, weights=self.weights))
        
        # Width/height based on uncertainty
        width = max(0.05, min(0.2, x_std * 10))
        height = max(0.05, min(0.2, y_std * 10))
        
        return [x_est, y_est, width, height]
    
    def get_confidence(self):
        """
        Calculate tracking confidence based on particle coherence.
        """
        if not self.initialized:
            return 0.0
        
        # Factor 1: Effective particle ratio
        effectiveness = self.effective_particles / self.n_particles
        
        # Factor 2: Weight concentration (higher = more confident)
        weight_entropy = -np.sum(self.weights * np.log(self.weights + 1e-10))
        max_entropy = np.log(self.n_particles)
        concentration = 1.0 - (weight_entropy / max_entropy)
        
        # Factor 3: Particle spread (lower = more confident)
        positions = self.particles[:, :2]
        weighted_mean = self.get_estimate()[:2] if self.get_estimate() else [0.5, 0.5]
        spread = np.sqrt(np.average(np.sum((positions - weighted_mean)**2, axis=1), weights=self.weights))
        spread_confidence = 1.0 / (1.0 + spread * 20)
        
        # Combine factors
        confidence = 0.4 * effectiveness + 0.4 * concentration + 0.2 * spread_confidence
        
        return float(np.clip(confidence, 0.0, 1.0))


class ParticleFilterVideoProcessor:
    """
    Video processor using particle filter instead of LSTM.
    Maintains self-supervised adaptive fusion architecture.
    """
    
    def __init__(self, yolo_model_path, video_dir, output_dir="particle_filter_output",
                 confidence_threshold=0.25, pixel_size_mm=0.083, fps=30, n_particles=200):
        
        self.yolo_model_path = Path(yolo_model_path)
        self.video_dir = Path(video_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.confidence_threshold = confidence_threshold
        self.pixel_size_mm = pixel_size_mm
        self.fps = fps
        self.n_particles = n_particles
        
        self.yolo_model = YOLO(str(self.yolo_model_path))
        
        self.particle_filter = TendonParticleFilter(n_particles=n_particles, pixel_size_mm=pixel_size_mm)
        
        self.quality_history = deque(maxlen=30)
        self.yolo_history = deque(maxlen=10)
        self.fusion_history = deque(maxlen=10)
        
        self.adaptive_yolo_threshold = confidence_threshold
        self.fusion_weights = {'yolo': 0.7, 'particle': 0.3}
        
        self.colors = {
            'yolo': (255, 0, 0),
            'particle': (0, 255, 255),
            'fused': (255, 0, 255),
            'trail': (128, 128, 128)
        }
        
        self.frame_results = []
        self.prediction_trail = deque(maxlen=60)
        
        logger.info(f"Video Processor initialized with {n_particles} particles")
    
    def _run_yolo_detection(self, frame):
        """Run YOLO detection on frame."""
        try:
            # We enforce a slightly lower confidence threshold here to capture more possible measurements,
            # and then decide whether to use it in _fuse_predictions using the adaptive threshold.
            results = self.yolo_model(frame, conf=0.1, verbose=False) 
            
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                confidences = boxes.conf.cpu().numpy()
                best_idx = np.argmax(confidences)
                
                box = boxes.xywhn[best_idx].cpu().numpy()
                confidence = float(confidences[best_idx])
                
                return {
                    'bbox': box.tolist(),
                    'confidence': confidence,
                    'detected': True
                }
            else:
                return {'detected': False, 'bbox': None, 'confidence': 0.0}
                
        except Exception as e:
            logger.error(f"YOLO detection error: {e}")
            return {'detected': False, 'bbox': None, 'confidence': 0.0}
        
    def _calculate_fusion_weights(self, yolo_result):
        """Dynamically calculate fusion weights."""
        w_yolo = 0.0
        
        if yolo_result and yolo_result['detected']:
            w_yolo = 0.8  # Default high trust
            
            # Check for sudden, large jumps (poor temporal consistency)
            if self.frame_results and self.frame_results[-1].get('fused_bbox'):
                prev_bbox = self.frame_results[-1]['fused_bbox']
                curr_center = np.array(yolo_result['bbox'][:2])
                prev_center = np.array(prev_bbox[:2])
                dist = np.linalg.norm(curr_center - prev_center)
                
                # If distance is too large, reduce YOLO weight to stabilize with PF
                if dist > 0.1:  
                    w_yolo = 0.5 
                elif dist > 0.05: # Moderate jump
                    w_yolo = 0.7

        w_pf = 1.0 - w_yolo
        
        # Ensure particle filter always contributes at least a small amount
        if w_pf < 0.2:
             w_pf = 0.2
             w_yolo = 0.8
        
        # Apply the current adaptive weights
        self.fusion_weights['yolo'] = w_yolo
        self.fusion_weights['particle'] = w_pf
        
        return w_yolo, w_pf

    def _calculate_quality_score(self, yolo_result, particle_result):
        """Calculate tracking quality score."""
        score = 0.0
        
        # YOLO confidence component
        if yolo_result and yolo_result['detected']:
            score += yolo_result['confidence'] * 0.4
        
        # Particle filter confidence
        particle_conf = self.particle_filter.get_confidence()
        score += particle_conf * 0.3
        
        # Agreement between YOLO and particle filter
        if yolo_result and yolo_result['detected'] and particle_result:
            distance = np.linalg.norm(
                np.array(yolo_result['bbox'][:2]) - np.array(particle_result[:2])
            )
            # Agreement is high if distance is low
            agreement = np.exp(-distance * 10) 
            score += agreement * 0.3
        
        return min(1.0, score)
    
    def _adapt_parameters(self):
        """Adapt fusion parameters based on recent quality."""
        if len(self.quality_history) < 5:
            return
        
        recent_quality = np.mean(list(self.quality_history)[-5:])
        
        # Adapt YOLO confidence threshold: Relax threshold if quality is high, tighten if low.
        if recent_quality > 0.7:
            self.adaptive_yolo_threshold = max(0.2, self.adaptive_yolo_threshold * 0.98) # Lower threshold
        elif recent_quality < 0.4:
            self.adaptive_yolo_threshold = min(0.4, self.adaptive_yolo_threshold * 1.02) # Higher threshold
        
        self.adaptive_yolo_threshold = np.clip(self.adaptive_yolo_threshold, 0.15, 0.45)
        
        # The fusion weights are now primarily handled by _calculate_fusion_weights 
        # based on real-time detection quality, not just long-term quality history.
        
    def _fuse_predictions(self, yolo_result, particle_result):
        """Fuse YOLO and particle filter predictions."""
        # Adapt parameters (specifically the confidence threshold)
        self._adapt_parameters()
        
        # Determine validity using the ADAPTIVE threshold
        yolo_valid = yolo_result and yolo_result['detected'] and yolo_result['confidence'] > self.adaptive_yolo_threshold
        particle_valid = particle_result is not None
        
        if yolo_valid and particle_valid:
            # Calculate dynamic fusion weights
            w_yolo, w_pf = self._calculate_fusion_weights(yolo_result)

            yolo_bbox = yolo_result['bbox']
            
            # Weighted fusion for center (x, y)
            fused_bbox = [
                w_yolo * yolo_bbox[0] + w_pf * particle_result[0],
                w_yolo * yolo_bbox[1] + w_pf * particle_result[1],
                # Average width/height, as they are estimates of uncertainty
                (yolo_bbox[2] + particle_result[2]) / 2,
                (yolo_bbox[3] + particle_result[3]) / 2
            ]
            confidence = (w_yolo * yolo_result['confidence'] + 
                          w_pf * self.particle_filter.get_confidence())
            
            source = 'fusion'
            
        elif yolo_valid:
            fused_bbox = yolo_result['bbox']
            confidence = yolo_result['confidence']
            source = 'yolo_only'
            
        elif particle_valid:
            fused_bbox = particle_result
            confidence = self.particle_filter.get_confidence()
            source = 'particle_only'
            
        else:
            return None
        
        
        return {
            'bbox': fused_bbox,
            'confidence': confidence,
            'source': source,
            'metadata': {
                'yolo_weight': self.fusion_weights['yolo'],
                'particle_weight': self.fusion_weights['particle'],
                'adaptive_threshold': self.adaptive_yolo_threshold,
                'particle_confidence': self.particle_filter.get_confidence()
            }
        }
    
    def process_video(self, video_path):
        """Process video with particle filter tracking."""
        logger.info(f"🎬 Processing video with particle filter: {video_path}")
        
        # Reset state for new video
        self.frame_results = []
        self.prediction_trail.clear()
        self.particle_filter.initialized = False
        self.particle_filter.confidence_history.clear()
        self.quality_history.clear()
        self.yolo_history.clear()
        
        # Video setup
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Output video setup
        output_path = self.output_dir / f"particle_{video_path.stem}.mp4"
        
        # Get frame dimensions
        ret, first_frame = cap.read()
        if not ret:
            raise ValueError("Cannot read first frame")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        h, w = first_frame.shape[:2]
        
        # Resize for processing
        target_size = 640
        scale = target_size / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, self.fps, (new_w, new_h))
        
        frame_idx = 0
        
        logger.info(f"  Total frames: {total_frames}")
        logger.info(f"  Tracking: ACTIVE")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize frame
            frame_resized = cv2.resize(frame, (new_w, new_h))
            
            # YOLO detection
            yolo_result = self._run_yolo_detection(frame_resized)
            self.yolo_history.append(yolo_result)
            
            # Particle filter prediction (uses Constant Velocity model now)
            particle_prediction = self.particle_filter.predict()
            
            # Update particle filter with YOLO measurement
            if yolo_result['detected']:
                particle_result = self.particle_filter.update(
                    yolo_result['bbox'][:2],  # Only pass [x, y] to PF update
                    yolo_result['confidence']
                )
            else:
                particle_result = self.particle_filter.update(None, 0.0)
            
            # Fuse predictions
            fused_result = self._fuse_predictions(yolo_result, particle_result)
            
            # Calculate quality score
            quality = self._calculate_quality_score(yolo_result, particle_result)
            self.quality_history.append(quality)
            
            # Store results
            frame_result = {
                'frame_idx': frame_idx,
                'yolo_bbox': yolo_result['bbox'] if yolo_result['detected'] else None,
                'particle_bbox': particle_result,
                'fused_bbox': fused_result['bbox'] if fused_result else None,
                'fused_confidence': fused_result['confidence'] if fused_result else 0,
                'quality_score': quality
            }
            self.frame_results.append(frame_result)
            
            # Update trail
            if fused_result:
                self.prediction_trail.append(fused_result['bbox'])
            
            # Visualization
            vis_frame = frame_resized.copy()
            
            # Draw trail
            if len(self.prediction_trail) > 1:
                for i in range(1, len(self.prediction_trail)):
                    pt1 = (int(self.prediction_trail[i-1][0] * new_w), 
                           int(self.prediction_trail[i-1][1] * new_h))
                    pt2 = (int(self.prediction_trail[i][0] * new_w), 
                           int(self.prediction_trail[i][1] * new_h))
                    alpha = i / len(self.prediction_trail)
                    color = tuple(int(c * alpha * 255) for c in self.colors['trail']) # Adjusted alpha scaling for visibility
                    #cv2.line(vis_frame, pt1, pt2, color, 2)
            
            # Draw predictions
            if fused_result:
                bbox = fused_result['bbox']
                x_center, y_center = int(bbox[0] * new_w), int(bbox[1] * new_h)
                w_half, h_half = int(bbox[2] * new_w / 2), int(bbox[3] * new_h / 2)
                
                # Draw a large, solid red circle like in the ultrasound image
                red_color = (0, 0, 255)  # BGR format: pure red
                circle_radius = 5  # Larger radius for better visibility
                cv2.circle(vis_frame, (x_center, y_center), circle_radius, red_color, -1)
                '''
                # Add label
                label = f"{fused_result['source']} ({fused_result['confidence']:.2f})"
                cv2.putText(vis_frame, label, (x_center - w_half, y_center - h_half - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            '''
                '''
            # Add info overlay
            info_text = [
                f"Frame: {frame_idx}/{total_frames}",
                f"Quality: {quality:.2f}",
                f"Particles: {self.particle_filter.effective_particles:.0f}/{self.n_particles}",
                f"Threshold: {self.adaptive_yolo_threshold:.2f}",
                f"W(Yolo): {self.fusion_weights['yolo']:.2f} W(PF): {self.fusion_weights['particle']:.2f}"
            ]
            
            y_offset = 30
            for text in info_text:
                cv2.putText(vis_frame, text, (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_offset += 25
            '''
            # Write frame
            out.write(vis_frame)
            
            frame_idx += 1
            
            if frame_idx % 50 == 0:
                logger.info(f"  Processed {frame_idx}/{total_frames} frames")
        
        # Cleanup
        cap.release()
        out.release()
        
        logger.info(f"✅ Video processed: {output_path}")
        
        # Print summary
        self._print_summary()
        
        return self.frame_results
    
    def _print_summary(self):
        """Print processing summary."""
        if not self.frame_results:
            return
        
        quality_scores = [r['quality_score'] for r in self.frame_results]
        confidences = [r['fused_confidence'] for r in self.frame_results if r['fused_confidence'] > 0]
        
        print("\n" + "="*60)
        print("🎯 PARTICLE FILTER TRACKING SUMMARY")
        print("="*60)
        print(f"📊 Frames processed: {len(self.frame_results)}")
        print(f"✨ Average quality: {np.mean(quality_scores):.3f} ± {np.std(quality_scores):.3f}")
        print(f"🎯 Average confidence: {np.mean(confidences):.3f}" if confidences else "N/A")
        print(f"🔧 Final threshold: {self.adaptive_yolo_threshold:.3f}")
        print(f"⚖️ Final weights - YOLO: {self.fusion_weights['yolo']:.2f}, Particle: {self.fusion_weights['particle']:.2f}")
        print("="*60)


def main():
    """Main function for particle filter video processing."""
    parser = argparse.ArgumentParser(description='Particle Filter Video Processor')
    parser.add_argument('--yolo_model', default='best.pt', help='Path to YOLO model')
    parser.add_argument('--video_dir', default='C:/Users/AU20510/Desktop/Tempo_YOLO/data/Videos/test_videos',
                        help='Path to test videos')
    parser.add_argument('--output_dir', default='particle_filter_videos_arc_wothout', help='Output directory')
    parser.add_argument('--confidence', type=float, default=0.2, help='Initial YOLO confidence threshold')
    parser.add_argument('--n_particles', type=int, default=200, help='Number of particles')
    parser.add_argument('--pixel_size', type=float, default=0.083, help='Pixel size in mm')
    parser.add_argument('--fps', type=int, default=30, help='Output frame rate')
    parser.add_argument('--single_video', help='Process only a specific video file')
    
    args = parser.parse_args()
    
    try:
        processor = ParticleFilterVideoProcessor(
            yolo_model_path=args.yolo_model,
            video_dir=args.video_dir,
            output_dir=args.output_dir,
            confidence_threshold=args.confidence,
            pixel_size_mm=args.pixel_size,
            fps=args.fps,
            n_particles=args.n_particles
        )
        if args.single_video:
            video_path = Path(args.single_video)
            if not video_path.is_file():
                raise ValueError(f"Video file does not exist: {video_path}")
            processor.process_video(video_path)
        else:
            video_files = list(Path(args.video_dir).glob("*.mp4")) + list(Path(args.video_dir).glob("*.mov"))
            if not video_files:
                raise ValueError(f"No video files found in directory: {args.video_dir}")
            
            for video_file in video_files:
                processor.process_video(video_file)
    except Exception as e:
        logger.error(f"Error during processing: {e}")


if __name__ == "__main__":
    main()
